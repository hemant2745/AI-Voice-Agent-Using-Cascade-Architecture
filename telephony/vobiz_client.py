"""Async Vobiz REST API client, VobizXML builder, and HMAC-SHA256 webhook verifier."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import ipaddress
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol
from urllib.parse import quote, urlparse, urlunparse
from xml.sax.saxutils import escape, quoteattr

import httpx

from telephony.base import (
    CallInitiationResult,
    TelephonyAuthError,
    TelephonyCallDirection,
    TelephonyCallRecord,
    TelephonyCallStatus,
    TelephonyConfigurationError,
    TelephonyPermanentError,
    TelephonyRateLimitError,
    TelephonyRetryableError,
    TelephonyTimeoutError,
    sanitize_telephony_text,
)

logger = logging.getLogger("college_vidya_agent.telephony.vobiz_client")

DEFAULT_VOBIZ_API_BASE_URL = "https://api.vobiz.ai/api/v1"


class NonceReplayStoreProtocol(Protocol):
    """Protocol for replay-attack protection on Vobiz webhook nonces."""

    async def check_and_mark_nonce(self, nonce: str, *, ttl_seconds: int = 300) -> bool:
        """Return True if `nonce` is fresh and now recorded; False if replayed."""
        ...


@dataclass(frozen=True)
class VobizClientConfig:
    """Configuration for Vobiz REST client (auth credentials excluded from repr)."""

    auth_id: str
    auth_token: str = ""
    api_base_url: str = DEFAULT_VOBIZ_API_BASE_URL
    timeout_seconds: float = 10.0
    connect_timeout_seconds: float = 5.0
    max_retries: int = 2
    retry_backoff_seconds: float = 0.25
    max_connections: int = 50

    def __repr__(self) -> str:
        masked_id = f"{self.auth_id[:4]}***" if len(self.auth_id) > 4 else "***"
        return (
            f"VobizClientConfig(auth_id={masked_id!r}, api_base_url={self.api_base_url!r}, "
            f"timeout_seconds={self.timeout_seconds}, max_retries={self.max_retries})"
        )


def _strip_query(url: str) -> str:
    parsed = urlparse(url)
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))


def _ip_matches_trusted_proxies(client_host: str | None, trusted_entries: tuple[str, ...]) -> bool:
    if not client_host or not trusted_entries:
        return False
    cleaned = client_host.strip()
    if not cleaned:
        return False
    try:
        client_ip = ipaddress.ip_address(cleaned)
    except ValueError:
        return cleaned in trusted_entries

    for item in trusted_entries:
        entry = item.strip()
        if not entry:
            continue
        try:
            if "/" in entry:
                if client_ip in ipaddress.ip_network(entry, strict=False):
                    return True
            else:
                if client_ip == ipaddress.ip_address(entry):
                    return True
        except ValueError:
            if cleaned == entry:
                return True
    return False


def resolve_webhook_base_url(
    *,
    request_url: str,
    headers: Mapping[str, str],
    configured_public_base_url: str | None = None,
    trust_proxy_headers: bool = False,
    trusted_proxy_ips: tuple[str, ...] = ("127.0.0.1", "::1"),
    client_host: str | None = None,
) -> str:
    """Resolve the canonical HTTPS base URL signed by Vobiz without trusting spoofed headers."""
    parsed_req = urlparse(request_url)
    req_path = parsed_req.path or "/"

    if configured_public_base_url and configured_public_base_url.strip():
        pub = urlparse(configured_public_base_url.strip().rstrip("/"))
        if not pub.scheme or not pub.netloc:
            raise TelephonyConfigurationError("Configured Vobiz public webhook base URL is invalid.")
        # Preserve mount prefix if configured_public_base_url includes one not repeated in req_path
        prefix = pub.path.rstrip("/")
        if prefix and not req_path.startswith(prefix):
            full_path = f"{prefix}{req_path}"
        else:
            full_path = req_path
        return urlunparse((pub.scheme, pub.netloc, full_path, "", "", ""))

    scheme = parsed_req.scheme or "https"
    netloc = parsed_req.netloc
    if trust_proxy_headers and _ip_matches_trusted_proxies(client_host, trusted_proxy_ips):
        fwd_proto = (headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        fwd_host = (headers.get("x-forwarded-host") or "").split(",")[0].strip()
        if fwd_proto in ("http", "https"):
            scheme = fwd_proto
        if fwd_host and "/" not in fwd_host and "@" not in fwd_host:
            netloc = fwd_host

    return urlunparse((scheme, netloc, req_path, "", "", ""))


def compute_vobiz_signature_v3(*, base_url: str, nonce: str, auth_token: str) -> str:
    """Compute Base64 HMAC-SHA256 for Vobiz V3: HMAC(auth_token, f'{base_url}.{nonce}')."""
    clean_base = _strip_query(base_url)
    message = f"{clean_base}.{nonce}".encode("utf-8")
    digest = hmac.new(auth_token.encode("utf-8"), message, hashlib.sha256).digest()
    return base64.b64encode(digest).decode("ascii")


def compute_vobiz_signature_v2(*, base_url: str, nonce: str, auth_token: str) -> str:
    """Compute Base64 HMAC-SHA256 for Vobiz V2: HMAC(auth_token, f'{base_url}{nonce}')."""
    clean_base = _strip_query(base_url)
    message = f"{clean_base}{nonce}".encode("utf-8")
    digest = hmac.new(auth_token.encode("utf-8"), message, hashlib.sha256).digest()
    return base64.b64encode(digest).decode("ascii")


@dataclass(frozen=True)
class WebhookSignatureResult:
    """Outcome of verifying incoming Vobiz voice callback headers."""

    valid: bool
    version: str | None = None
    nonce: str | None = None
    reason: str | None = None


async def verify_vobiz_webhook_request(
    *,
    request_url: str,
    headers: Mapping[str, str],
    auth_token: str,
    configured_public_base_url: str | None = None,
    trust_proxy_headers: bool = False,
    trusted_proxy_ips: tuple[str, ...] = ("127.0.0.1", "::1"),
    client_host: str | None = None,
    replay_store: NonceReplayStoreProtocol | None = None,
    replay_ttl_seconds: int = 300,
    allow_v2_fallback: bool = False,
) -> WebhookSignatureResult:
    """Verify Vobiz `X-Vobiz-Signature-V3` strictly (optional explicit `V2` fallback).

    Note: Per official Vobiz documentation, V2 and V3 signatures sign only the
    query-stripped callback base URL and nonce (not query parameters or body fields).
    Callers must validate query/body parameters independently via call correlation.
    """
    if not auth_token or not auth_token.strip():
        return WebhookSignatureResult(valid=False, reason="missing_auth_token")

    lowered = {str(k).lower(): str(v).strip() for k, v in headers.items()}
    sig_v3 = lowered.get("x-vobiz-signature-v3", "")
    nonce_v3 = lowered.get("x-vobiz-signature-v3-nonce", "")
    sig_v2 = lowered.get("x-vobiz-signature-v2", "")
    nonce_v2 = lowered.get("x-vobiz-signature-v2-nonce", "")

    base_url = resolve_webhook_base_url(
        request_url=request_url,
        headers=lowered,
        configured_public_base_url=configured_public_base_url,
        trust_proxy_headers=trust_proxy_headers,
        trusted_proxy_ips=trusted_proxy_ips,
        client_host=client_host,
    )

    if sig_v3 or nonce_v3:
        if not sig_v3 or not nonce_v3:
            return WebhookSignatureResult(valid=False, version="v3", reason="incomplete_v3_headers")
        expected = compute_vobiz_signature_v3(
            base_url=base_url,
            nonce=nonce_v3,
            auth_token=auth_token.strip(),
        )
        if not hmac.compare_digest(expected, sig_v3):
            return WebhookSignatureResult(valid=False, version="v3", reason="signature_mismatch")
        if replay_store is not None:
            fresh = await replay_store.check_and_mark_nonce(
                f"v3:{nonce_v3}", ttl_seconds=replay_ttl_seconds
            )
            if not fresh:
                return WebhookSignatureResult(
                    valid=False, version="v3", nonce=nonce_v3, reason="replayed_nonce"
                )
        return WebhookSignatureResult(valid=True, version="v3", nonce=nonce_v3)

    if sig_v2 or nonce_v2:
        if not allow_v2_fallback:
            return WebhookSignatureResult(
                valid=False,
                version="v2",
                reason="v2_fallback_disabled",
            )
        if not sig_v2 or not nonce_v2:
            return WebhookSignatureResult(valid=False, version="v2", reason="incomplete_v2_headers")
        expected = compute_vobiz_signature_v2(
            base_url=base_url,
            nonce=nonce_v2,
            auth_token=auth_token.strip(),
        )
        if not hmac.compare_digest(expected, sig_v2):
            return WebhookSignatureResult(valid=False, version="v2", reason="signature_mismatch")
        if replay_store is not None:
            fresh = await replay_store.check_and_mark_nonce(
                f"v2:{nonce_v2}", ttl_seconds=replay_ttl_seconds
            )
            if not fresh:
                return WebhookSignatureResult(
                    valid=False, version="v2", nonce=nonce_v2, reason="replayed_nonce"
                )
        return WebhookSignatureResult(valid=True, version="v2", nonce=nonce_v2)

    return WebhookSignatureResult(valid=False, reason="missing_signature_headers")


def build_vobiz_stream_xml(
    *,
    websocket_url: str,
    content_type: str = "audio/x-l16;rate=16000",
    bidirectional: bool = True,
    keep_call_alive: bool = True,
    status_callback_url: str | None = None,
    extra_headers: Mapping[str, str] | None = None,
) -> str:
    """Render properly escaped VobizXML `<Response><Stream>...</Stream></Response>`."""
    cleaned_ws = (websocket_url or "").strip()
    if not cleaned_ws.startswith("wss://") and not cleaned_ws.startswith("ws://"):
        raise TelephonyConfigurationError("Vobiz <Stream> URL must be a ws:// or wss:// URI.")

    attrs = [
        f"bidirectional={quoteattr('true' if bidirectional else 'false')}",
        f"keepCallAlive={quoteattr('true' if keep_call_alive else 'false')}",
        f"contentType={quoteattr(content_type)}",
    ]
    if status_callback_url and status_callback_url.strip():
        attrs.append(f"statusCallbackUrl={quoteattr(status_callback_url.strip())}")
    if extra_headers:
        header_str = ",".join(f"{k}={v}" for k, v in extra_headers.items() if k and v)
        if header_str:
            attrs.append(f"extraHeaders={quoteattr(header_str)}")

    attr_blob = " ".join(attrs)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        f"  <Stream {attr_blob}>{escape(cleaned_ws)}</Stream>\n"
        "</Response>"
    )


def map_vobiz_call_status(raw_status: str | None) -> TelephonyCallStatus:
    lowered = (raw_status or "").strip().lower().replace("_", "-")
    if lowered in ("ringing", "ring"):
        return TelephonyCallStatus.RINGING
    if lowered in ("in-progress", "answered", "active", "connected"):
        return TelephonyCallStatus.IN_PROGRESS
    if lowered in ("completed", "normal-clearing"):
        return TelephonyCallStatus.COMPLETED
    if lowered in ("busy", "user-busy"):
        return TelephonyCallStatus.BUSY
    if lowered in ("no-answer", "noanswer"):
        return TelephonyCallStatus.NO_ANSWER
    if lowered in ("cancel", "canceled", "cancelled", "originator-cancel"):
        return TelephonyCallStatus.CANCELLED
    if lowered == "timeout":
        return TelephonyCallStatus.TIMEOUT
    if lowered in ("failed", "rejected", "error", "violates-media-anchoring"):
        return TelephonyCallStatus.FAILED
    return TelephonyCallStatus.INITIATED


def _parse_iso_dt(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _opt_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _opt_int(raw: Any, default: int = 0) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return int(float(raw))
    except (TypeError, ValueError):
        return default


def parse_vobiz_cdr_payload(raw_item: Mapping[str, Any]) -> TelephonyCallRecord:
    """Normalize a Vobiz CDR or Call status JSON object into `TelephonyCallRecord`."""
    data = raw_item.get("data") if isinstance(raw_item.get("data"), Mapping) else raw_item
    ext_id = str(
        data.get("uuid")
        or data.get("call_uuid")
        or data.get("CallUUID")
        or data.get("request_uuid")
        or ""
    ).strip()
    raw_dir = str(data.get("call_direction") or data.get("direction") or "outbound").strip().lower()
    direction = (
        TelephonyCallDirection.INBOUND
        if raw_dir == "inbound"
        else TelephonyCallDirection.OUTBOUND
    )
    hangup_cause = (
        str(data.get("hangup_cause") or data.get("HangupCause") or "").strip() or None
    )
    raw_status = data.get("status") or data.get("CallStatus")
    if raw_status:
        status = map_vobiz_call_status(str(raw_status))
    elif hangup_cause:
        cause_lower = hangup_cause.lower()
        if "busy" in cause_lower:
            status = TelephonyCallStatus.BUSY
        elif "no_answer" in cause_lower or "noanswer" in cause_lower:
            status = TelephonyCallStatus.NO_ANSWER
        elif "cancel" in cause_lower:
            status = TelephonyCallStatus.CANCELLED
        elif "normal" in cause_lower:
            status = TelephonyCallStatus.COMPLETED
        else:
            status = TelephonyCallStatus.FAILED
    else:
        status = TelephonyCallStatus.COMPLETED if _opt_int(data.get("duration")) > 0 else TelephonyCallStatus.INITIATED

    raw_cost = _opt_float(data.get("total_cost"))
    if raw_cost is None:
        raw_cost = _opt_float(data.get("cost"))

    mos_raw = _opt_float(data.get("mos"))
    # Vobiz documents MOS=0 when no media path existed; keep None rather than false 0.0 score
    mos_score = mos_raw if (mos_raw is not None and mos_raw > 0.0) else None

    return TelephonyCallRecord(
        provider_name="vobiz",
        external_call_id=ext_id,
        status=status,
        direction=direction,
        sip_call_id=str(data.get("sip_call_id") or "").strip() or None,
        from_number=str(data.get("from_number") or data.get("from") or "").strip() or None,
        to_number=str(data.get("destination_number") or data.get("to") or "").strip() or None,
        duration_seconds=max(0, _opt_int(data.get("duration"), 0)),
        billable_seconds=max(0, _opt_int(data.get("billsec"), _opt_int(data.get("duration"), 0))),
        ring_seconds=max(0, _opt_int(data.get("ring_time"), 0)),
        hangup_cause=hangup_cause,
        hangup_source=str(data.get("hangup_source") or "").strip() or None,
        codec=str(data.get("codec") or "").strip() or None,
        mos_score=mos_score,
        jitter_ms=_opt_float(data.get("jitter")),
        packet_loss_pct=_opt_float(data.get("packet_loss")),
        recording_url=str(data.get("recording_url") or "").strip() or None,
        provider_cost=raw_cost,
        currency=str(data.get("currency") or "").strip() or None,
        region=str(data.get("region") or "").strip() or None,
        started_at=_parse_iso_dt(data.get("start_time")),
        answered_at=_parse_iso_dt(data.get("answer_time")),
        ended_at=_parse_iso_dt(data.get("end_time")),
        raw_metadata=dict(data),
    )


class VobizRestClient:
    """Async Vobiz REST API client implementing `TelephonyProvider`."""

    def __init__(
        self,
        config: VobizClientConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not config.auth_id or not config.auth_id.strip():
            raise TelephonyConfigurationError("Vobiz auth_id is required.")
        if not config.auth_token or not config.auth_token.strip():
            raise TelephonyConfigurationError("Vobiz auth_token is required.")

        self._config = config
        self._secrets = tuple(dict.fromkeys([config.auth_token.strip(), config.auth_id.strip()]))
        self._base_url = config.api_base_url.rstrip("/")
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(
                config.timeout_seconds,
                connect=config.connect_timeout_seconds,
            ),
            limits=httpx.Limits(
                max_connections=config.max_connections,
                max_keepalive_connections=min(20, config.max_connections),
            ),
        )

    @property
    def provider_name(self) -> str:
        return "vobiz"

    def _headers(self) -> dict[str, str]:
        return {
            "X-Auth-ID": self._config.auth_id.strip(),
            "X-Auth-Token": self._config.auth_token.strip(),
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _account_url(self, suffix: str) -> str:
        clean_suffix = suffix.lstrip("/")
        return f"{self._base_url}/Account/{quote(self._config.auth_id.strip(), safe='')}/{clean_suffix}"

    async def _request_json(
        self,
        method: str,
        suffix: str,
        *,
        json_body: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = self._account_url(suffix)
        attempts = max(1, int(self._config.max_retries) + 1)
        last_exc: Exception | None = None

        for attempt in range(attempts):
            try:
                resp = await self._client.request(
                    method,
                    url,
                    headers=self._headers(),
                    json=dict(json_body) if json_body is not None else None,
                    params=dict(params) if params is not None else None,
                )
            except httpx.TimeoutException as exc:
                last_exc = TelephonyTimeoutError(
                    sanitize_telephony_text(f"Vobiz API timeout on {method} {suffix}", secrets=self._secrets)
                )
                if attempt + 1 < attempts:
                    await asyncio.sleep(self._config.retry_backoff_seconds * (2**attempt))
                    continue
                raise last_exc from exc
            except httpx.HTTPError as exc:
                last_exc = TelephonyRetryableError(
                    sanitize_telephony_text(
                        f"Vobiz HTTP transport error on {method} {suffix}: {type(exc).__name__}",
                        secrets=self._secrets,
                    )
                )
                if attempt + 1 < attempts:
                    await asyncio.sleep(self._config.retry_backoff_seconds * (2**attempt))
                    continue
                raise last_exc from exc

            safe_body = sanitize_telephony_text(resp.text[:500], secrets=self._secrets)
            if resp.status_code in (401, 403):
                raise TelephonyAuthError(
                    f"Vobiz authentication failed (HTTP {resp.status_code})."
                )
            if resp.status_code == 429:
                err = TelephonyRateLimitError(
                    f"Vobiz rate limit exceeded (HTTP 429): {safe_body}"
                )
                if attempt + 1 < attempts:
                    await asyncio.sleep(self._config.retry_backoff_seconds * (2**attempt))
                    continue
                raise err
            if 500 <= resp.status_code < 600:
                err = TelephonyRetryableError(
                    f"Vobiz upstream error (HTTP {resp.status_code}): {safe_body}"
                )
                if attempt + 1 < attempts:
                    await asyncio.sleep(self._config.retry_backoff_seconds * (2**attempt))
                    continue
                raise err
            if 400 <= resp.status_code < 500:
                raise TelephonyPermanentError(
                    f"Vobiz rejected request (HTTP {resp.status_code}): {safe_body}"
                )

            if resp.status_code == 204 or not resp.content:
                return {}
            try:
                parsed = resp.json()
                return dict(parsed) if isinstance(parsed, Mapping) else {"data": parsed}
            except ValueError as exc:
                raise TelephonyRetryableError(
                    f"Vobiz returned malformed JSON response (HTTP {resp.status_code})."
                ) from exc

        assert last_exc is not None
        raise last_exc

    async def initiate_call(
        self,
        *,
        from_number: str,
        to_number: str,
        answer_url: str,
        answer_method: str = "POST",
        ring_url: str | None = None,
        hangup_url: str | None = None,
        caller_name: str | None = None,
        extra_params: Mapping[str, Any] | None = None,
    ) -> CallInitiationResult:
        if not from_number.strip() or not to_number.strip():
            raise TelephonyPermanentError("Both from_number and to_number are required.")
        if not answer_url.strip():
            raise TelephonyConfigurationError("answer_url is required to initiate a Vobiz call.")

        payload: dict[str, Any] = {
            "from": from_number.strip(),
            "to": to_number.strip(),
            "answer_url": answer_url.strip(),
            "answer_method": (answer_method or "POST").upper(),
        }
        if ring_url:
            payload["ring_url"] = ring_url.strip()
        if hangup_url:
            payload["hangup_url"] = hangup_url.strip()
        if caller_name:
            payload["caller_name"] = caller_name.strip()
        if extra_params:
            for k, v in extra_params.items():
                if k not in payload and v is not None:
                    payload[str(k)] = v

        res = await self._request_json("POST", "Call/", json_body=payload)
        ext_id = str(
            res.get("request_uuid")
            or res.get("call_uuid")
            or (res.get("data") or {}).get("call_uuid")
            or ""
        ).strip()
        if not ext_id:
            raise TelephonyRetryableError("Vobiz Call API response did not include request_uuid/call_uuid.")

        return CallInitiationResult(
            provider_name="vobiz",
            external_call_id=ext_id,
            status=TelephonyCallStatus.INITIATED,
            from_number=from_number.strip(),
            to_number=to_number.strip(),
            direction=TelephonyCallDirection.OUTBOUND,
            message=str(res.get("message") or ""),
            raw_metadata=res,
        )

    async def start_call_stream(
        self,
        external_call_id: str,
        *,
        service_url: str,
        bidirectional: bool = True,
        audio_track: str = "both",
    ) -> dict[str, Any]:
        return await self._request_json(
            "POST",
            f"Call/{quote(external_call_id, safe='')}/Stream/",
            json_body={
                "service_url": service_url,
                "bidirectional": bool(bidirectional),
                "audio_track": audio_track,
            },
        )

    async def get_call_status(self, external_call_id: str) -> TelephonyCallRecord:
        res = await self._request_json(
            "GET",
            f"Call/{quote(external_call_id, safe='')}/",
        )
        return parse_vobiz_cdr_payload(res)

    async def hangup_call(self, external_call_id: str) -> bool:
        await self._request_json(
            "DELETE",
            f"Call/{quote(external_call_id, safe='')}/",
        )
        return True

    async def get_recording(self, recording_id_or_call_uuid: str) -> Mapping[str, Any] | None:
        try:
            res = await self._request_json(
                "GET",
                f"Recording/{quote(recording_id_or_call_uuid, safe='')}/",
            )
            return res
        except TelephonyPermanentError:
            return None

    async def get_cdr(self, external_call_id: str) -> TelephonyCallRecord | None:
        try:
            res = await self._request_json(
                "GET",
                f"cdr/{quote(external_call_id, safe='')}",
            )
        except TelephonyPermanentError:
            return None
        rec = parse_vobiz_cdr_payload(res)
        if not rec.external_call_id:
            return None
        return rec

    async def list_cdrs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[TelephonyCallRecord]:
        res = await self._request_json(
            "GET",
            "cdr",
            params={"limit": max(1, min(100, int(limit))), "offset": max(0, int(offset))},
        )
        raw_list = res.get("objects") or res.get("data") or []
        if not isinstance(raw_list, list):
            return []
        return [
            parse_vobiz_cdr_payload(item)
            for item in raw_list
            if isinstance(item, Mapping)
        ]

    async def list_numbers(self) -> list[dict[str, Any]]:
        res = await self._request_json("GET", "numbers")
        raw_list = res.get("objects") or res.get("data") or []
        return [dict(item) for item in raw_list if isinstance(item, Mapping)]

    async def list_trunks(self) -> list[dict[str, Any]]:
        res = await self._request_json("GET", "trunks")
        raw_list = res.get("objects") or res.get("data") or []
        return [dict(item) for item in raw_list if isinstance(item, Mapping)]

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()
