"""Async Gnani Timbre TTS client supporting SSE, WebSocket streaming, and REST."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import replace
from typing import Any

import httpx
import numpy as np
import websockets
import websockets.exceptions

from config.settings import Settings
from services.provider_errors import (
    TTSAudioError,
    TTSAuthenticationError,
    TTSConfigurationError,
    TTSError,
    TTSNetworkError,
    TTSRateLimitError,
    TTSTimeoutError,
)
from services.sarvam_tts import (
    TTSResult,
    _decode_single_wav,
    prepare_tts_text_and_language,
    split_tts_text,
)

logger = logging.getLogger("college_vidya_agent.gnani_timbre_tts")


class GnaniTTSError(TTSError):
    """Base error for Gnani Timbre TTS operations."""


class GnaniTTSAuthenticationError(GnaniTTSError, TTSAuthenticationError):
    """Raised when Gnani API key is missing or rejected."""


class GnaniTTSConfigurationError(GnaniTTSError, TTSConfigurationError):
    """Raised when Gnani rejects TTS voice/model/audio parameters."""


class GnaniTTSRateLimitError(GnaniTTSError, TTSRateLimitError):
    """Raised when Gnani TTS rate limit or quota is exceeded."""


class GnaniTTSTimeoutError(GnaniTTSError, TTSTimeoutError):
    """Raised when Gnani TTS synthesis times out."""


class GnaniTTSNetworkError(GnaniTTSError, TTSNetworkError):
    """Raised on network/transport errors while contacting Gnani TTS."""


class GnaniTTSAudioError(GnaniTTSError, TTSAudioError):
    """Raised when Gnani TTS returns empty, malformed, or undecodable audio."""


def _classify_http_status(status_code: int, detail: str) -> GnaniTTSError:
    if status_code in (401, 403):
        return GnaniTTSAuthenticationError(
            f"Gnani TTS authentication failed (HTTP {status_code}). Verify GNANI_API_KEY in .env."
        )
    if status_code == 429:
        return GnaniTTSRateLimitError(
            f"Gnani TTS rate limit or quota exceeded (HTTP 429): {detail}"
        )
    if status_code in (400, 422):
        return GnaniTTSConfigurationError(
            f"Gnani TTS rejected configuration (HTTP {status_code}): {detail}"
        )
    if status_code in (408, 504):
        return GnaniTTSTimeoutError(
            f"Gnani TTS request timed out (HTTP {status_code}): {detail}"
        )
    return GnaniTTSNetworkError(
        f"Gnani TTS HTTP error (HTTP {status_code}): {detail}"
    )


def _classify_exception(exc: Exception) -> GnaniTTSError:
    if isinstance(exc, GnaniTTSError):
        return exc
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
        return GnaniTTSTimeoutError("Gnani TTS request timed out.")
    if isinstance(exc, (httpx.HTTPError, websockets.exceptions.WebSocketException, OSError)):
        return GnaniTTSNetworkError(f"Gnani TTS transport error: {exc}")
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return _classify_http_status(status_code, str(exc))
    return GnaniTTSError(f"Gnani TTS error: {exc}")


def _decode_timbre_audio_bytes(raw_bytes: bytes, *, sample_rate: int) -> tuple[np.ndarray, int, int]:
    """Decode raw s16le PCM or RIFF/WAV bytes from Timbre into 1D int16 samples."""
    if not raw_bytes:
        raise GnaniTTSAudioError("Gnani TTS returned an empty audio chunk.")
    if raw_bytes.startswith(b"RIFF"):
        return _decode_single_wav(raw_bytes)
    if len(raw_bytes) % 2 != 0:
        raw_bytes = raw_bytes[:-1]
    if not raw_bytes:
        raise GnaniTTSAudioError("Gnani TTS PCM buffer contained zero whole frames.")
    samples = np.frombuffer(raw_bytes, dtype="<i2").copy()
    return samples, sample_rate, 1


class GnaniTimbreTTS:
    """Async Gnani Timbre TTS adapter matching `TTSProvider` and `SarvamTTS` contracts."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client_factory: Callable[[float], httpx.AsyncClient] | None = None,
        ws_connect: Callable[..., Any] | None = None,
    ) -> None:
        api_key = settings.resolved_tts_api_key()
        if not api_key:
            raise GnaniTTSAuthenticationError(
                "Missing GNANI_API_KEY in .env. Set GNANI_API_KEY before using Gnani TTS."
            )

        self._settings = settings
        self._api_key = api_key
        self._transport = (
            getattr(settings, "gnani_tts_transport", "sse") or "sse"
        ).strip().lower()
        self._model = getattr(settings, "gnani_tts_model", "timbre-v3.0")
        self._voice = getattr(settings, "gnani_tts_voice", "Shivani")
        self._language_mode = getattr(settings, "gnani_tts_language_mode", "auto")
        self._sample_rate = int(getattr(settings, "gnani_tts_sample_rate", 22050))
        self._timeout_seconds = float(
            getattr(settings, "gnani_tts_timeout_seconds", 30.0)
        )
        self._ws_url = getattr(settings, "gnani_tts_url", "wss://api.vachana.ai/api/v1/tts")
        self._sse_url = getattr(
            settings, "gnani_tts_sse_url", "https://api.vachana.ai/api/v1/tts/sse"
        )
        self._rest_url = getattr(
            settings, "gnani_tts_rest_url", "https://api.vachana.ai/api/v1/tts/inference"
        )

        self._http_client_factory = http_client_factory or (
            lambda timeout: httpx.AsyncClient(timeout=timeout)
        )
        self._ws_connect = ws_connect or websockets.connect
        self._http_client: httpx.AsyncClient | None = None
        self._audio_cache: OrderedDict[tuple[Any, ...], TTSResult] = OrderedDict()

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None or getattr(self._http_client, "is_closed", False):
            self._http_client = self._http_client_factory(self._timeout_seconds)
        return self._http_client

    def _headers(self, *, accept: str = "application/json") -> dict[str, str]:
        return {
            "X-API-Key-ID": self._api_key,
            "Content-Type": "application/json",
            "Accept": accept,
        }

    def _build_payload(
        self,
        text: str,
        resolved_lang: str,
        *,
        container: str = "raw",
    ) -> dict[str, Any]:
        return {
            "text": text,
            "voice": self._voice,
            "model": self._model,
            "language": resolved_lang,
            "audio_config": {
                "sample_rate": self._sample_rate,
                "container": container,
            },
        }

    def _cache_key(self, cleaned_text: str, resolved_lang: str) -> tuple[Any, ...]:
        return (
            cleaned_text,
            resolved_lang,
            self._model,
            self._voice,
            self._sample_rate,
        )

    def _get_prewarmed(self, cleaned_text: str, resolved_lang: str) -> TTSResult | None:
        key = self._cache_key(cleaned_text, resolved_lang)
        hit = self._audio_cache.get(key)
        if hit is not None:
            self._audio_cache.move_to_end(key)
        return hit

    def _store_prewarmed(self, cleaned_text: str, resolved_lang: str, result: TTSResult) -> None:
        key = self._cache_key(cleaned_text, resolved_lang)
        self._audio_cache[key] = result
        self._audio_cache.move_to_end(key)
        while len(self._audio_cache) > 64:
            self._audio_cache.popitem(last=False)

    def get_cached_backchannel(self, *, language_code: str | None = None) -> TTSResult | None:
        """Return pre-cached zero-latency backchannel clip when available."""
        candidates = ("Okay.", "ठीक है।") if language_code == "en-IN" else ("ठीक है।", "Okay.")
        for phrase in candidates:
            cleaned, resolved_lang = prepare_tts_text_and_language(
                phrase,
                language_mode=self._language_mode,
                language_code=language_code,
            )
            if not cleaned:
                continue
            cached = self._get_prewarmed(cleaned, resolved_lang)
            if cached is not None:
                return cached
        return None

    async def prewarm(
        self,
        phrases: Sequence[str],
        *,
        language_code: str | None = None,
    ) -> int:
        """Synthesize and cache static phrases ahead of turns."""
        warmed = 0
        for raw in phrases:
            if not isinstance(raw, str) or not raw.strip():
                continue
            cleaned, resolved_lang = prepare_tts_text_and_language(
                raw,
                language_mode=self._language_mode,
                language_code=language_code,
            )
            if not cleaned or len(cleaned) > 220:
                continue
            if self._get_prewarmed(cleaned, resolved_lang) is not None:
                continue
            try:
                res = await self.synthesize(raw, language_code=language_code)
                if res is not None:
                    self._store_prewarmed(cleaned, resolved_lang, res)
                    warmed += 1
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring Gnani TTS prewarm failure: %s", exc)
        return warmed

    async def prewarm_ws(self, language_code: str = "hi-IN") -> None:
        """Warm underlying HTTP connection pool when SSE streaming is active."""
        del language_code
        if self._transport == "sse":
            client = self._get_http_client()
            try:
                await asyncio.wait_for(
                    client.head(self._sse_url, headers={"X-API-Key-ID": self._api_key}, timeout=2.5),
                    timeout=3.0,
                )
            except Exception:  # noqa: BLE001
                pass

    def _parse_stream_event(
        self,
        msg: dict[str, Any],
        *,
        resolved_lang: str,
        chars_synthesized: int,
        last_request_id: str | None,
    ) -> tuple[str, TTSResult | None, str | None]:
        """Parse one Timbre JSON event into `(action, TTSResult | None, request_id)`."""
        msg_type = str(msg.get("type") or "").strip().lower()
        req_id = msg.get("request_id") or last_request_id
        data = msg.get("data")
        if isinstance(data, dict) and data.get("request_id"):
            req_id = str(data["request_id"])

        if msg_type == "start":
            return "start", None, str(req_id) if req_id else None

        if msg_type == "audio":
            b64_audio: str | None = None
            if isinstance(data, dict):
                raw_a = data.get("audio")
                if isinstance(raw_a, str):
                    b64_audio = raw_a
            elif isinstance(msg.get("audio"), str):
                b64_audio = msg["audio"]

            if not b64_audio or not b64_audio.strip():
                return "skip", None, str(req_id) if req_id else None
            raw_bytes = base64.b64decode(b64_audio, validate=True)
            samples, sr, ch = _decode_timbre_audio_bytes(
                raw_bytes, sample_rate=self._sample_rate
            )
            return (
                "audio",
                TTSResult(
                    samples=samples,
                    sample_rate=sr,
                    channels=ch,
                    language_code=resolved_lang,
                    duration_seconds=len(samples) / float(sr),
                    request_id=str(req_id) if req_id else None,
                    chars_synthesized=chars_synthesized,
                    cache_hit=False,
                ),
                str(req_id) if req_id else None,
            )

        if msg_type in ("complete", "done", "final"):
            return "complete", None, str(req_id) if req_id else None

        if msg_type == "error":
            err_msg = msg.get("message") or (
                data.get("message") if isinstance(data, dict) else None
            ) or "Gnani Timbre TTS error."
            raise GnaniTTSError(str(err_msg))

        return "skip", None, str(req_id) if req_id else None

    async def _stream_sse(
        self,
        chunk_text: str,
        resolved_lang: str,
        *,
        chars_synthesized: int,
    ) -> AsyncIterator[TTSResult]:
        client = self._get_http_client()
        payload = self._build_payload(chunk_text, resolved_lang, container="raw")
        last_req_id: str | None = None
        async with asyncio.timeout(self._timeout_seconds + 2.0):
            async with client.stream(
                "POST",
                self._sse_url,
                headers=self._headers(accept="text/event-stream"),
                json=payload,
                timeout=self._timeout_seconds,
            ) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    raise _classify_http_status(
                        response.status_code,
                        body.decode("utf-8", errors="replace")[:300],
                    )
                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        msg = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    action, res, last_req_id = self._parse_stream_event(
                        msg,
                        resolved_lang=resolved_lang,
                        chars_synthesized=chars_synthesized,
                        last_request_id=last_req_id,
                    )
                    if action == "audio" and res is not None:
                        yield res
                    elif action == "complete":
                        break

    async def _stream_ws(
        self,
        chunk_text: str,
        resolved_lang: str,
        *,
        chars_synthesized: int,
    ) -> AsyncIterator[TTSResult]:
        payload = self._build_payload(chunk_text, resolved_lang, container="raw")
        headers = {"X-API-Key-ID": self._api_key}
        last_req_id: str | None = None
        ws_cm = self._ws_connect(self._ws_url, additional_headers=headers)
        async with ws_cm as ws:
            await asyncio.wait_for(
                ws.send(json.dumps(payload)),
                timeout=self._timeout_seconds,
            )
            while True:
                raw_msg = await asyncio.wait_for(
                    ws.recv(),
                    timeout=self._timeout_seconds + 2.0,
                )
                if isinstance(raw_msg, bytes):
                    samples, sr, ch = _decode_timbre_audio_bytes(
                        raw_msg, sample_rate=self._sample_rate
                    )
                    yield TTSResult(
                        samples=samples,
                        sample_rate=sr,
                        channels=ch,
                        language_code=resolved_lang,
                        duration_seconds=len(samples) / float(sr),
                        request_id=last_req_id,
                        chars_synthesized=chars_synthesized,
                        cache_hit=False,
                    )
                    continue
                msg = json.loads(raw_msg)
                if not isinstance(msg, dict):
                    continue
                action, res, last_req_id = self._parse_stream_event(
                    msg,
                    resolved_lang=resolved_lang,
                    chars_synthesized=chars_synthesized,
                    last_request_id=last_req_id,
                )
                if action == "audio" and res is not None:
                    yield res
                elif action == "complete":
                    break

    async def synthesize_stream(
        self,
        text: str,
        *,
        turn_id: int | None = None,
        language_code: str | None = None,
    ) -> AsyncIterator[TTSResult]:
        """Stream decoded PCM chunks from Gnani Timbre (SSE or WS), falling back to REST before first chunk."""
        cleaned, resolved_lang = prepare_tts_text_and_language(
            text,
            language_mode=self._language_mode,
            language_code=language_code,
        )
        if not cleaned:
            return

        cached = self._get_prewarmed(cleaned, resolved_lang)
        if cached is not None:
            yield replace(cached, chars_synthesized=len(cleaned), cache_hit=True)
            return

        turn_label = f"TURN {turn_id:03d}" if turn_id is not None else "TURN ---"
        text_chunks = split_tts_text(cleaned)
        yielded_any = False

        try:
            for chunk_text in text_chunks:
                stream_fn = (
                    self._stream_ws if self._transport == "ws" else self._stream_sse
                )
                async with contextlib.aclosing(
                    stream_fn(
                        chunk_text,
                        resolved_lang,
                        chars_synthesized=len(cleaned),
                    )
                ) as chunk_stream:
                    async for item in chunk_stream:
                        yielded_any = True
                        yield item
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            classified = _classify_exception(exc)
            if yielded_any or isinstance(
                classified,
                (
                    GnaniTTSAuthenticationError,
                    GnaniTTSConfigurationError,
                    GnaniTTSRateLimitError,
                ),
            ):
                raise classified from exc
            logger.warning(
                "[%s] Gnani %s TTS unavailable (%s); falling back to REST TTS.",
                turn_label,
                self._transport.upper(),
                exc,
            )

        fallback_res = await self.synthesize(
            text, turn_id=turn_id, language_code=language_code
        )
        if fallback_res is not None:
            yield fallback_res

    async def synthesize(
        self,
        text: str,
        *,
        turn_id: int | None = None,
        language_code: str | None = None,
    ) -> TTSResult | None:
        """Synthesize full speech clip via Gnani Timbre REST endpoint."""
        cleaned, resolved_lang = prepare_tts_text_and_language(
            text,
            language_mode=self._language_mode,
            language_code=language_code,
        )
        if not cleaned:
            return None

        cached = self._get_prewarmed(cleaned, resolved_lang)
        if cached is not None:
            return replace(cached, chars_synthesized=len(cleaned), cache_hit=True)

        turn_label = f"TURN {turn_id:03d}" if turn_id is not None else "TURN ---"
        text_chunks = split_tts_text(cleaned)
        client = self._get_http_client()
        pcm_parts: list[np.ndarray] = []
        sample_rate = self._sample_rate
        last_req_id: str | None = None
        started_at = time.perf_counter()

        try:
            for chunk_text in text_chunks:
                payload = self._build_payload(chunk_text, resolved_lang, container="raw")
                async with asyncio.timeout(self._timeout_seconds + 2.0):
                    response = await client.post(
                        self._rest_url,
                        headers=self._headers(),
                        json=payload,
                        timeout=self._timeout_seconds,
                    )
                if response.status_code >= 400:
                    raise _classify_http_status(
                        response.status_code,
                        response.text[:300],
                    )
                ctype = (response.headers.get("content-type") or "").lower()
                if "application/json" in ctype:
                    body = response.json()
                    req_id = body.get("request_id") if isinstance(body, dict) else None
                    if req_id:
                        last_req_id = str(req_id)
                    b64_list: list[str] = []
                    if isinstance(body, dict):
                        if isinstance(body.get("audio"), str):
                            b64_list.append(body["audio"])
                        elif isinstance(body.get("audios"), list):
                            b64_list.extend(str(x) for x in body["audios"] if x)
                        elif isinstance(body.get("data"), dict) and isinstance(
                            body["data"].get("audio"), str
                        ):
                            b64_list.append(body["data"]["audio"])
                    if not b64_list:
                        raise GnaniTTSAudioError("Gnani TTS JSON response contained no audio.")
                    for b64_str in b64_list:
                        raw_bytes = base64.b64decode(b64_str, validate=True)
                        arr, sr, _ch = _decode_timbre_audio_bytes(
                            raw_bytes, sample_rate=self._sample_rate
                        )
                        sample_rate = sr
                        pcm_parts.append(arr)
                else:
                    arr, sr, _ch = _decode_timbre_audio_bytes(
                        response.content, sample_rate=self._sample_rate
                    )
                    sample_rate = sr
                    pcm_parts.append(arr)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            classified = _classify_exception(exc)
            logger.error("[%s] Gnani TTS failed: %s", turn_label, classified)
            raise classified from exc

        combined = np.concatenate(pcm_parts) if len(pcm_parts) > 1 else pcm_parts[0]
        duration_s = len(combined) / float(sample_rate)
        logger.info(
            "[%s] Gnani TTS succeeded in %.2fs (audio_duration=%.2fs, rate=%d Hz).",
            turn_label,
            time.perf_counter() - started_at,
            duration_s,
            sample_rate,
        )
        return TTSResult(
            samples=combined,
            sample_rate=sample_rate,
            channels=1,
            language_code=resolved_lang,
            duration_seconds=duration_s,
            request_id=last_req_id,
            chars_synthesized=len(cleaned),
            cache_hit=False,
        )

    async def close(self) -> None:
        """Close underlying async HTTP client."""
        if self._http_client is not None:
            try:
                await self._http_client.aclose()
            except Exception:  # noqa: BLE001
                pass
            self._http_client = None
