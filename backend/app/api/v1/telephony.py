"""Secure Vobiz voice webhook endpoints and bidirectional WebSocket media router."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_app_settings, get_db, get_encryptor, get_redis_manager
from app.core.config import REPO_ROOT_DIR, BackendSettings
from app.core.redis_client import RedisManager
from app.core.security import CredentialEncryptor, redact_sensitive_text
from app.models.entities import Call, Campaign, CampaignConfigSnapshot, ProviderProfile
from app.services.telephony_registry import (
    DuplicateStreamAttachmentError,
    InMemoryReplayNonceCache,
    RedisReplayNonceCache,
    RedisWorkerRouteStore,
    ReplayCacheUnavailableError,
    StreamTokenValidationError,
    TelephonySessionError,
    TelephonySessionRegistry,
    WorkerRouteUnavailableError,
    WrongWorkerRouteError,
)

if str(REPO_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_DIR))

from telephony.vobiz_client import (  # noqa: E402
    build_vobiz_stream_xml,
    map_vobiz_call_status,
    verify_vobiz_webhook_request,
)

router = APIRouter(tags=["Telephony"])


_TERMINAL_CALL_STATUSES = frozenset(
    {
        "completed",
        "failed",
        "incomplete",
        "busy",
        "no_answer",
        "cancelled",
        "timeout",
        "compliance_blocked",
        "telephony_disabled",
    }
)


def _get_redis_client(app: Any) -> Any | None:
    redis_mgr = getattr(app.state, "redis_manager", None)
    return getattr(redis_mgr, "client", None) if redis_mgr is not None else None


def get_or_init_telephony_registry(app: Any, settings: BackendSettings) -> TelephonySessionRegistry:
    redis_client = _get_redis_client(app)
    has_redis_ops = bool(
        redis_client is not None
        and callable(getattr(redis_client, "set", None))
        and callable(getattr(redis_client, "get", None))
        and callable(getattr(redis_client, "delete", None))
    )
    reg = getattr(app.state, "telephony_registry", None)
    if reg is None:
        route_store = RedisWorkerRouteStore(redis_client) if has_redis_ops else None
        reg = TelephonySessionRegistry(
            worker_id=settings.worker_routing_id,
            default_ws_base_url=settings.vobiz_public_ws_base_url,
            route_store=route_store,
            require_route_store=settings.telephony_multi_worker_routing_required,
            route_ttl_seconds=settings.vobiz_route_ttl_seconds,
        )
        app.state.telephony_registry = reg
    return reg


def get_or_init_replay_cache(app: Any, settings: BackendSettings | None = None) -> Any:
    cache = getattr(app.state, "telephony_replay_cache", None)
    if cache is not None:
        return cache
    redis_client = _get_redis_client(app)
    if redis_client is not None and callable(getattr(redis_client, "set", None)):
        cache = RedisReplayNonceCache(redis_client)
        app.state.telephony_replay_cache = cache
        return cache

    require_redis = bool(
        settings is not None
        and (
            settings.vobiz_require_redis_replay_cache
            or settings.telephony_multi_worker_routing_required
            or settings.app_env in ("staging", "production")
        )
    )
    if require_redis:
        raise ReplayCacheUnavailableError(
            "Mandatory Redis webhook replay cache is unavailable."
        )
    cache = InMemoryReplayNonceCache()
    app.state.telephony_replay_cache = cache
    return cache


async def _parse_webhook_payload(request: Request) -> dict[str, Any]:
    payload: dict[str, Any] = dict(request.query_params)
    if request.method == "GET":
        return payload

    content_type = (request.headers.get("content-type") or "").lower()
    raw_body = await request.body()
    if not raw_body:
        return payload

    if "application/json" in content_type:
        try:
            decoded = await request.json()
            if isinstance(decoded, Mapping):
                payload.update({str(k): v for k, v in decoded.items()})
                return payload
        except ValueError:
            pass

    if "application/x-www-form-urlencoded" in content_type or b"=" in raw_body:
        try:
            form = await request.form()
            for k, v in form.items():
                payload[str(k)] = v
        except Exception:  # noqa: BLE001
            pass
    return payload


_PLACEHOLDER_EXTERNAL_ID_PREFIXES = ("pending-", "disabled-", "blocked-")


def _is_placeholder_external_id(value: str | None) -> bool:
    cleaned = (value or "").strip().lower()
    return not cleaned or cleaned.startswith(_PLACEHOLDER_EXTERNAL_ID_PREFIXES)


async def _lookup_and_correlate_call(
    db: AsyncSession,
    *,
    call_id_str: str | None,
    external_call_id: str | None,
) -> Call:
    """Resolve `Call` strictly via persisted `CallUUID` (unsigned `call_id` cannot select a Call)."""
    cleaned_ext = (external_call_id or "").strip()
    if not cleaned_ext:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Missing required CallUUID.",
        )
    if _is_placeholder_external_id(cleaned_ext):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Placeholder external_call_id is not accepted.",
        )

    call_uuid: UUID | None = None
    if call_id_str is not None and call_id_str.strip():
        try:
            call_uuid = UUID(call_id_str.strip())
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Malformed call_id parameter.",
            ) from exc

    by_ext = await db.scalar(
        select(Call).where(Call.external_call_id == cleaned_ext)
    )
    if by_ext is None:
        if call_uuid is not None:
            by_id = await db.get(Call, call_uuid)
            if by_id is not None:
                prevs = (by_id.summary or {}).get("previous_attempts") if isinstance(by_id.summary, Mapping) else None
                if isinstance(prevs, list) and any(
                    isinstance(item, Mapping) and str(item.get("external_call_id") or "").strip() == cleaned_ext
                    for item in prevs
                ):
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail="Stale archived CallUUID rejected.",
                    )
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="CallUUID is not bound to the referenced call session.",
                )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Unknown CallUUID.",
        )

    if by_ext.telephony_provider not in (None, "vobiz"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Telephony provider mismatch for external_call_id.",
        )

    if call_uuid is not None and by_ext.id != call_uuid:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Call correlation conflict between call_id and CallUUID.",
        )

    return by_ext


def _validate_active_attempt(
    call_row: Call,
    *,
    attempt_id: str | None,
    external_call_id: str,
) -> str:
    """Enforce mandatory active `attempt_id` correlation and reject missing/mismatched/archived attempts."""
    summary = call_row.summary if isinstance(call_row.summary, Mapping) else {}
    active_attempt = str(summary.get("active_attempt_id") or "").strip() or None
    got_attempt = (attempt_id or "").strip() or None

    prevs = summary.get("previous_attempts")
    archived_attempts: set[str] = set()
    archived_exts: set[str] = set()
    if isinstance(prevs, list):
        for item in prevs:
            if not isinstance(item, Mapping):
                continue
            p_att = str(item.get("attempt_id") or "").strip()
            p_ext = str(item.get("external_call_id") or "").strip()
            if p_att:
                archived_attempts.add(p_att)
            if p_ext:
                archived_exts.add(p_ext)

    if external_call_id in archived_exts:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Stale archived CallUUID rejected.",
        )
    if not got_attempt:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Missing required attempt_id.",
        )
    if got_attempt in archived_attempts:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Stale archived attempt_id rejected.",
        )
    if not active_attempt:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Call session has no registered active_attempt_id.",
        )
    if got_attempt != active_attempt:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Webhook attempt_id does not match active attempt.",
        )
    return got_attempt


async def _authenticate_and_correlate_webhook(
    request: Request,
    *,
    db: AsyncSession,
    encryptor: CredentialEncryptor,
    settings: BackendSettings,
    payload: Mapping[str, Any],
    query_call_id: str | None,
) -> tuple[Call, str, str]:
    """Authenticate V3 signature + replay cache first, then enforce mandatory CallUUID & attempt_id."""
    ext_call_id = str(payload.get("CallUUID") or payload.get("call_uuid") or "").strip() or None
    sig_call_row: Call | None = None
    if ext_call_id and not _is_placeholder_external_id(ext_call_id):
        candidate = await db.scalar(select(Call).where(Call.external_call_id == ext_call_id))
        if candidate is not None and candidate.telephony_provider in (None, "vobiz"):
            sig_call_row = candidate

    await _verify_signed_vobiz_callback(
        request,
        db=db,
        encryptor=encryptor,
        settings=settings,
        call_row=sig_call_row,
    )

    resolved_call_id_param = query_call_id or (
        str(payload.get("call_id") or "").strip() or None
    )
    call_row = await _lookup_and_correlate_call(
        db,
        call_id_str=resolved_call_id_param,
        external_call_id=ext_call_id,
    )
    assert ext_call_id is not None
    raw_attempt = str(
        payload.get("attempt_id") or request.query_params.get("attempt_id") or ""
    ).strip() or None
    verified_attempt = _validate_active_attempt(
        call_row,
        attempt_id=raw_attempt,
        external_call_id=ext_call_id,
    )
    return call_row, ext_call_id, verified_attempt


async def _resolve_vobiz_auth_token(
    db: AsyncSession,
    *,
    encryptor: CredentialEncryptor,
    call_row: Call | None,
) -> str:
    # 1. Prefer CampaignConfigSnapshot telephony profile referenced by the call's campaign
    if call_row is not None and call_row.campaign_id is not None:
        snap = await db.scalar(
            select(CampaignConfigSnapshot).where(
                CampaignConfigSnapshot.campaign_id == call_row.campaign_id
            )
        )
        if snap is not None and isinstance(snap.provider_configuration_snapshot, Mapping):
            tel_entry = snap.provider_configuration_snapshot.get("telephony")
            if isinstance(tel_entry, Mapping) and tel_entry.get("profile_id"):
                try:
                    prof = await db.get(ProviderProfile, UUID(str(tel_entry["profile_id"])))
                    if prof is not None and prof.encrypted_credentials:
                        tok = encryptor.decrypt(prof.encrypted_credentials).strip()
                        if tok:
                            return tok
                except Exception:  # noqa: BLE001
                    pass

    # 2. Fallback to active default Vobiz telephony ProviderProfile (for inbound or standalone)
    prof = await db.scalar(
        select(ProviderProfile)
        .where(
            ProviderProfile.provider_type == "telephony",
            ProviderProfile.provider_name == "vobiz",
            ProviderProfile.is_active.is_(True),
        )
        .order_by(ProviderProfile.is_default.desc(), ProviderProfile.created_at.desc())
        .limit(1)
    )
    if prof is not None and prof.encrypted_credentials:
        try:
            return encryptor.decrypt(prof.encrypted_credentials).strip()
        except Exception:  # noqa: BLE001
            return ""
    return ""


async def _verify_signed_vobiz_callback(
    request: Request,
    *,
    db: AsyncSession,
    encryptor: CredentialEncryptor,
    settings: BackendSettings,
    call_row: Call | None,
) -> None:
    auth_token = await _resolve_vobiz_auth_token(db, encryptor=encryptor, call_row=call_row)
    if not auth_token:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Telephony webhook authentication token is not configured.",
        )

    try:
        replay_cache = get_or_init_replay_cache(request.app, settings)
    except ReplayCacheUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Webhook replay protection backend is unavailable.",
        ) from exc

    client_host = request.client.host if request.client else None
    try:
        sig_res = await verify_vobiz_webhook_request(
            request_url=str(request.url),
            headers=request.headers,
            auth_token=auth_token,
            configured_public_base_url=settings.vobiz_public_webhook_base_url or None,
            trust_proxy_headers=settings.vobiz_trust_proxy_headers,
            trusted_proxy_ips=settings.trusted_proxy_ip_tuple,
            client_host=client_host,
            replay_store=replay_cache,
            replay_ttl_seconds=settings.vobiz_webhook_replay_ttl_seconds,
            allow_v2_fallback=settings.vobiz_allow_v2_signature_fallback,
        )
    except ReplayCacheUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Webhook replay protection backend is unavailable.",
        ) from exc

    if not sig_res.valid:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Invalid Vobiz webhook signature ({sig_res.reason or 'rejected'}).",
        )


def _derive_ws_stream_url(
    request: Request,
    *,
    settings: BackendSettings,
    public_ws_base_url: str,
    call_id: str,
    stream_token: str,
) -> str:
    base = (public_ws_base_url or settings.vobiz_public_ws_base_url or "").strip().rstrip("/")
    if not base:
        pub_http = (settings.vobiz_public_webhook_base_url or "").strip().rstrip("/")
        if pub_http.startswith("https://"):
            base = "wss://" + pub_http[len("https://") :]
        elif pub_http.startswith("http://"):
            base = "ws://" + pub_http[len("http://") :]
        else:
            scheme = "wss" if request.url.scheme == "https" else "ws"
            base = f"{scheme}://{request.url.netloc}"
    return f"{base}/ws/telephony/vobiz/{quote(call_id, safe='')}?token={quote(stream_token, safe='')}"


def _mark_event_if_fresh(call_row: Call, event_key: str) -> tuple[bool, dict[str, Any]]:
    summary = dict(call_row.summary or {})
    tel = dict(summary.get("telephony") or {})
    seen = list(tel.get("processed_events") or [])
    if event_key in seen:
        return False, summary
    seen.append(event_key)
    tel["processed_events"] = seen[-50:]
    summary["telephony"] = tel
    return True, summary


def _is_stale_attempt_webhook(
    call_row: Call | None,
    *,
    attempt_id: str | None,
    external_call_id: str | None,
) -> bool:
    """Reject late webhooks from prior retry attempts before they affect an active attempt."""
    if call_row is None or not isinstance(call_row.summary, Mapping):
        return False
    summary = call_row.summary
    active_attempt = str(summary.get("active_attempt_id") or "").strip() or None
    got_attempt = (attempt_id or "").strip() or None
    if got_attempt and active_attempt and got_attempt != active_attempt:
        return True

    got_ext = (external_call_id or "").strip() or None
    active_ext = (call_row.external_call_id or "").strip() or None
    if got_ext and got_ext != active_ext:
        prevs = summary.get("previous_attempts")
        if isinstance(prevs, list):
            for item in prevs:
                if isinstance(item, Mapping):
                    prev_ext = str(item.get("external_call_id") or "").strip()
                    if prev_ext and prev_ext == got_ext:
                        return True
    return False


@router.get("/api/v1/telephony/vobiz/readiness")
async def vobiz_sandbox_readiness(
    db: AsyncSession = Depends(get_db),
    encryptor: CredentialEncryptor = Depends(get_encryptor),
    settings: BackendSettings = Depends(get_app_settings),
    redis_mgr: RedisManager = Depends(get_redis_manager),
) -> dict[str, Any]:
    """Read-only non-secret staging/sandbox readiness check (zero external network calls)."""
    redis_ok, _ = await redis_mgr.check_health()
    vobiz_prof = await db.scalar(
        select(ProviderProfile)
        .where(
            ProviderProfile.provider_type == "telephony",
            ProviderProfile.provider_name == "vobiz",
            ProviderProfile.is_active.is_(True),
        )
        .order_by(ProviderProfile.is_default.desc(), ProviderProfile.created_at.desc())
        .limit(1)
    )
    cfg = dict(vobiz_prof.configuration or {}) if vobiz_prof is not None else {}
    has_auth_id = bool(str(cfg.get("auth_id") or "").strip())
    has_from_number = bool(str(cfg.get("from_number") or cfg.get("caller_id") or "").strip())
    has_encrypted_token = bool(vobiz_prof is not None and vobiz_prof.encrypted_credentials)
    webhook_base_ok = bool(settings.vobiz_public_webhook_base_url.strip().startswith("https://"))
    ws_base_ok = bool(settings.vobiz_public_ws_base_url.strip().startswith("wss://"))

    missing: list[str] = []
    if not encryptor.is_configured:
        missing.append("CREDENTIAL_ENCRYPTION_KEY")
    if vobiz_prof is None:
        missing.append("active_vobiz_provider_profile")
    else:
        if not has_encrypted_token:
            missing.append("vobiz_auth_token")
        if not has_auth_id:
            missing.append("vobiz_auth_id")
        if not has_from_number:
            missing.append("vobiz_from_number")
    if not webhook_base_ok:
        missing.append("VOBIZ_PUBLIC_WEBHOOK_BASE_URL (https://)")
    if not ws_base_ok:
        missing.append("VOBIZ_PUBLIC_WS_BASE_URL (wss://)")
    if not redis_ok:
        missing.append("redis_connectivity")

    return {
        "provider": "vobiz",
        "app_env": settings.app_env,
        "telephony_enabled": bool(settings.telephony_enabled),
        "deployment_region": settings.telephony_deployment_region,
        "encryption_configured": encryptor.is_configured,
        "redis_healthy": redis_ok,
        "redis_replay_required": bool(
            settings.vobiz_require_redis_replay_cache
            or settings.telephony_multi_worker_routing_required
            or settings.app_env in ("staging", "production")
        ),
        "multi_worker_routing_required": bool(settings.telephony_multi_worker_routing_required),
        "webhook_base_configured": webhook_base_ok,
        "ws_base_configured": ws_base_ok,
        "vobiz_profile_configured": vobiz_prof is not None and has_encrypted_token and has_auth_id and has_from_number,
        "ready_for_sandbox_enable": len(missing) == 0,
        "missing_prerequisites": missing,
    }


@router.api_route("/api/v1/telephony/vobiz/answer", methods=["GET", "POST"])
async def vobiz_answer_webhook(
    request: Request,
    call_id: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
    encryptor: CredentialEncryptor = Depends(get_encryptor),
    settings: BackendSettings = Depends(get_app_settings),
) -> Response:
    payload = await _parse_webhook_payload(request)
    call_row, ext_call_id, _attempt_id = await _authenticate_and_correlate_webhook(
        request,
        db=db,
        encryptor=encryptor,
        settings=settings,
        payload=payload,
        query_call_id=call_id,
    )
    registry = get_or_init_telephony_registry(request.app, settings)
    await registry.bind_external_call_id(
        call_id=str(call_row.id),
        external_call_id=ext_call_id,
    )

    event_key = f"answer:{ext_call_id}"
    is_fresh, summary_map = _mark_event_if_fresh(call_row, event_key)
    if is_fresh:
        tel = dict(summary_map.get("telephony") or {})
        tel["answered_webhook_received"] = True
        summary_map["telephony"] = tel
        call_row.summary = summary_map
        await db.commit()

    try:
        token, route = await registry.issue_stream_token(
            call_id=str(call_row.id),
            ttl_seconds=settings.vobiz_stream_token_ttl_seconds,
        )
    except WorkerRouteUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except WrongWorkerRouteError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except DuplicateStreamAttachmentError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except TelephonySessionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    ws_url = _derive_ws_stream_url(
        request,
        settings=settings,
        public_ws_base_url=route.public_ws_base_url,
        call_id=str(call_row.id),
        stream_token=token,
    )
    xml_body = build_vobiz_stream_xml(
        websocket_url=ws_url,
        content_type="audio/x-l16;rate=16000",
        bidirectional=True,
        keep_call_alive=True,
    )
    return Response(content=xml_body, media_type="application/xml")


@router.post("/api/v1/telephony/vobiz/ring")
async def vobiz_ring_webhook(
    request: Request,
    call_id: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
    encryptor: CredentialEncryptor = Depends(get_encryptor),
    settings: BackendSettings = Depends(get_app_settings),
) -> dict[str, Any]:
    payload = await _parse_webhook_payload(request)
    call_row, ext_call_id, _attempt_id = await _authenticate_and_correlate_webhook(
        request,
        db=db,
        encryptor=encryptor,
        settings=settings,
        payload=payload,
        query_call_id=call_id,
    )

    event_key = f"ring:{ext_call_id}:{payload.get('CallStatus') or 'ringing'}"
    is_fresh, summary_map = _mark_event_if_fresh(call_row, event_key)
    if not is_fresh:
        return {"ok": True, "duplicate": True, "call_id": str(call_row.id)}

    if call_row.call_status in ("pending", "dispatching", "initiated"):
        call_row.call_status = "ringing"
    tel = dict(summary_map.get("telephony") or {})
    tel["ringing_seen"] = True
    summary_map["telephony"] = tel
    call_row.summary = summary_map
    await db.commit()
    return {"ok": True, "duplicate": False, "call_id": str(call_row.id)}


@router.post("/api/v1/telephony/vobiz/hangup")
async def vobiz_hangup_webhook(
    request: Request,
    call_id: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
    encryptor: CredentialEncryptor = Depends(get_encryptor),
    settings: BackendSettings = Depends(get_app_settings),
) -> dict[str, Any]:
    payload = await _parse_webhook_payload(request)
    call_row, ext_call_id, attempt_id = await _authenticate_and_correlate_webhook(
        request,
        db=db,
        encryptor=encryptor,
        settings=settings,
        payload=payload,
        query_call_id=call_id,
    )

    raw_status = str(payload.get("CallStatus") or payload.get("status") or "").strip()
    hangup_cause = str(payload.get("HangupCause") or payload.get("hangup_cause") or "").strip() or None
    hangup_source = str(payload.get("HangupSource") or payload.get("hangup_source") or "").strip() or None
    raw_dir = str(payload.get("Direction") or payload.get("direction") or "").strip().lower() or None
    raw_dur = payload.get("Duration") or payload.get("duration")

    event_key = f"hangup:{ext_call_id}:{raw_status}:{hangup_cause or ''}"
    is_fresh, summary_map = _mark_event_if_fresh(call_row, event_key)
    if not is_fresh:
        return {"ok": True, "duplicate": True, "call_id": str(call_row.id)}

    mapped = map_vobiz_call_status(raw_status or hangup_cause)
    if raw_dir in ("outbound", "inbound") and not call_row.call_direction:
        call_row.call_direction = raw_dir
    if hangup_cause:
        call_row.hangup_cause = hangup_cause
    if hangup_source:
        call_row.hangup_source = hangup_source
    if raw_dur is not None:
        try:
            dur_int = max(0, int(float(raw_dur)))
            if dur_int > (call_row.duration_seconds or 0):
                call_row.duration_seconds = dur_int
        except (TypeError, ValueError):
            pass

    tel = dict(summary_map.get("telephony") or {})
    tel["hangup_status"] = mapped.value
    tel["hangup_cause"] = hangup_cause
    tel["hangup_source"] = hangup_source
    summary_map["telephony"] = tel
    call_row.summary = summary_map

    if call_row.call_status not in _TERMINAL_CALL_STATUSES and mapped.value in (
        "busy",
        "no_answer",
        "cancelled",
        "failed",
        "timeout",
    ):
        call_row.call_status = "failed" if mapped.value == "failed" else mapped.value

    await db.commit()

    registry = get_or_init_telephony_registry(request.app, settings)
    await registry.notify_call_terminal(
        call_id=str(call_row.id),
        external_call_id=ext_call_id,
        attempt_id=attempt_id,
        outcome=mapped.value,
        reason=hangup_cause or raw_status or "hangup_webhook",
    )
    return {"ok": True, "duplicate": False, "call_id": str(call_row.id), "status": mapped.value}


@router.post("/api/v1/telephony/vobiz/recording")
async def vobiz_recording_webhook(
    request: Request,
    call_id: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
    encryptor: CredentialEncryptor = Depends(get_encryptor),
    settings: BackendSettings = Depends(get_app_settings),
) -> dict[str, Any]:
    payload = await _parse_webhook_payload(request)
    call_row, ext_call_id, _attempt_id = await _authenticate_and_correlate_webhook(
        request,
        db=db,
        encryptor=encryptor,
        settings=settings,
        payload=payload,
        query_call_id=call_id,
    )

    raw_rec_url = str(
        payload.get("RecordUrl")
        or payload.get("RecordingURL")
        or payload.get("recording_url")
        or ""
    ).strip()
    rec_id = str(
        payload.get("RecordingID") or payload.get("recording_id") or ""
    ).strip()
    event_key = f"recording:{ext_call_id}:{rec_id or raw_rec_url[:64]}"
    is_fresh, summary_map = _mark_event_if_fresh(call_row, event_key)
    if not is_fresh:
        return {"ok": True, "duplicate": True, "call_id": str(call_row.id)}

    if raw_rec_url:
        call_row.recording_url = redact_sensitive_text(raw_rec_url)[:512]
    tel = dict(summary_map.get("telephony") or {})
    tel["recording_id"] = rec_id or None
    summary_map["telephony"] = tel
    call_row.summary = summary_map
    await db.commit()
    return {"ok": True, "duplicate": False, "call_id": str(call_row.id)}


@router.websocket("/ws/telephony/vobiz/{call_id}")
async def vobiz_media_websocket(
    websocket: WebSocket,
    call_id: str,
) -> None:
    """Authenticated bidirectional Vobiz WebSocket media stream endpoint."""
    app_settings: BackendSettings = websocket.app.state.settings
    registry = get_or_init_telephony_registry(websocket.app, app_settings)
    token = websocket.query_params.get("token", "")

    try:
        bridge = await registry.consume_stream_token_and_attach(
            call_id=call_id,
            token=token,
        )
    except WorkerRouteUnavailableError:
        await websocket.close(code=1013, reason="Distributed worker routing unavailable")
        return
    except DuplicateStreamAttachmentError:
        await websocket.close(code=4409, reason="Duplicate stream attachment rejected")
        return
    except WrongWorkerRouteError:
        await websocket.close(code=4421, reason="Wrong backend worker route")
        return
    except (StreamTokenValidationError, TelephonySessionError):
        await websocket.close(code=4401, reason="Unauthorized or expired stream token")
        return

    await websocket.accept()
    try:
        await bridge.handle_websocket(websocket)
    except WebSocketDisconnect:
        await bridge.close()
    finally:
        await bridge.close()
