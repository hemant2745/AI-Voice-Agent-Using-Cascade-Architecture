"""Real-time Speech-to-Text service using Gnani Prisma WebSocket streaming API."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import websockets
import websockets.exceptions

from audio.audio_utils import validate_pcm_chunk
from config.settings import Settings
from services.provider_errors import (
    STTAuthenticationError,
    STTConfigurationError,
    STTConnectionError,
    STTError,
    STTRateLimitError,
)
from services.sarvam_stt import TranscriptEvent
from storage.models import sanitize_transcript_for_log

logger = logging.getLogger("college_vidya_agent.gnani_prisma_stt")

PRISMA_FRAME_BYTES = 1024  # Recommended raw PCM frame size in Gnani Prisma docs (32ms @ 16kHz s16le)


class GnaniSTTError(STTError):
    """Base error for Gnani Prisma real-time STT operations."""


class GnaniAuthenticationError(GnaniSTTError, STTAuthenticationError):
    """Raised when Gnani credentials are missing or rejected."""


class GnaniConfigurationError(GnaniSTTError, STTConfigurationError):
    """Raised when Gnani rejects STT streaming configuration."""


class GnaniRateLimitError(GnaniSTTError, STTRateLimitError):
    """Raised when Gnani STT rate limits or quotas are hit."""


class GnaniConnectionError(GnaniSTTError, STTConnectionError):
    """Raised on recoverable WebSocket/network failures during Prisma streaming."""


def _classify_status(status_code: int | None, detail: str) -> GnaniSTTError:
    if status_code in (401, 403):
        return GnaniAuthenticationError(
            f"Gnani STT authentication failed (HTTP {status_code}). Verify GNANI_API_KEY in .env."
        )
    if status_code == 429:
        return GnaniRateLimitError(
            f"Gnani STT rate limit or quota exceeded (HTTP 429): {detail}"
        )
    if status_code in (400, 422):
        return GnaniConfigurationError(
            f"Gnani STT rejected streaming configuration (HTTP {status_code}): {detail}"
        )
    return GnaniConnectionError(
        f"Gnani STT WebSocket error (HTTP {status_code}): {detail}"
    )


def _classify_server_error(event: TranscriptEvent) -> GnaniSTTError:
    code = event.code or "unknown_error"
    message = event.message or "Unknown server error"
    status = event.status_code
    lowered = f"{code} {message}".lower()

    if status in (401, 403) or "auth" in lowered or "unauthorized" in lowered:
        return GnaniAuthenticationError(f"Gnani authentication error ({code}): {message}")
    if status == 429 or "rate" in lowered or "quota" in lowered or "limit" in lowered:
        return GnaniRateLimitError(f"Gnani rate/quota error ({code}): {message}")
    if status in (400, 422) or "unsupported" in lowered or "invalid" in lowered:
        return GnaniConfigurationError(f"Gnani configuration error ({code}): {message}")
    return GnaniConnectionError(f"Gnani stream error ({code}): {message}")


class GnaniPrismaSTT:
    """Async Gnani Prisma real-time WebSocket STT client matching `STTProvider`."""

    def __init__(
        self,
        settings: Settings,
        *,
        ws_connect: Callable[..., Any] | None = None,
    ) -> None:
        self._settings = settings
        self._ws_connect = ws_connect or websockets.connect
        self._ws_ctx: Any = None
        self._socket: Any = None
        self._closing = False
        self._chunks_sent = 0
        self._events_received = 0
        self._bytes_sent = 0
        self._requests_total = 0
        self._requests_succeeded = 0
        self._requests_failed = 0
        self._current_request_finalized = True
        self._final_transcripts = 0
        self._provider_audio_duration_s: float | None = None
        self._provider_total_utterances: int | None = None
        self._provider_request_ids: list[str] = []
        self._next_utterance_idx = 1
        self._current_utterance_idx: int | None = None
        self._segment_to_utterance: dict[str, int] = {}
        self._pcm_remainder = bytearray()

    def _finalize_current_request(self, *, success: bool) -> None:
        if not self._current_request_finalized:
            self._current_request_finalized = True
            if success:
                self._requests_succeeded += 1
            else:
                self._requests_failed += 1

    def get_usage_metrics(self) -> dict[str, Any]:
        """Return per-instance Gnani STT usage counters without exposing credentials."""
        return {
            "provider_name": "gnani",
            "model_name": getattr(self._settings, "gnani_stt_model", "prisma-v3.0"),
            "requests_total": self._requests_total,
            "requests_succeeded": self._requests_succeeded,
            "requests_failed": self._requests_failed,
            "chunks_sent": self._chunks_sent,
            "bytes_sent": self._bytes_sent,
            "events_received": self._events_received,
            "final_transcripts": self._final_transcripts,
            "provider_audio_duration_seconds": self._provider_audio_duration_s,
            "provider_total_utterances": self._provider_total_utterances,
            "provider_request_ids": list(self._provider_request_ids),
            "sample_rate": int(getattr(self._settings, "audio_sample_rate", 16000)),
            "channels": int(getattr(self._settings, "audio_channels", 1)),
        }

    @property
    def is_connected(self) -> bool:
        """Return True when a live WebSocket client is open."""
        return self._socket is not None

    @property
    def chunks_sent(self) -> int:
        """Number of microphone PCM chunks transmitted in this session."""
        return self._chunks_sent

    @property
    def events_received(self) -> int:
        """Number of parsed Gnani events received in this session."""
        return self._events_received

    def _allocate_utterance_idx(self, segment_id: str | None = None) -> int:
        if segment_id and segment_id in self._segment_to_utterance:
            return self._segment_to_utterance[segment_id]
        if segment_id:
            uid = self._next_utterance_idx
            self._next_utterance_idx += 1
            if len(self._segment_to_utterance) >= 256:
                oldest = next(iter(self._segment_to_utterance))
                self._segment_to_utterance.pop(oldest, None)
            self._segment_to_utterance[segment_id] = uid
            self._current_utterance_idx = uid
            return uid
        if self._current_utterance_idx is None:
            self._current_utterance_idx = self._next_utterance_idx
            self._next_utterance_idx += 1
        return self._current_utterance_idx

    def _finish_utterance_idx(self, segment_id: str | None = None) -> int:
        uid = self._allocate_utterance_idx(segment_id)
        if not segment_id or segment_id not in self._segment_to_utterance:
            self._current_utterance_idx = None
        else:
            # New subsequent segments get fresh higher IDs cleanly
            if self._current_utterance_idx == uid:
                self._current_utterance_idx = None
        return uid

    def parse_event(self, raw_event: Any) -> TranscriptEvent | None:
        """Map a Gnani Prisma JSON event (or dict) into normalized `TranscriptEvent`."""
        event: dict[str, Any] | None = None
        if isinstance(raw_event, (str, bytes)):
            try:
                decoded = json.loads(raw_event)
                if isinstance(decoded, dict):
                    event = decoded
            except json.JSONDecodeError:
                return None
        elif isinstance(raw_event, dict):
            event = raw_event
        else:
            return None

        if event is None:
            return None

        ev_type = str(event.get("type") or event.get("event") or "").strip().lower()
        seg_raw = event.get("segment_id") or event.get("utterance_id")
        seg_id = str(seg_raw) if seg_raw else None

        if ev_type in ("connected", "session_begin", "session.begin"):
            req_id = event.get("request_id") or event.get("session_id")
            return TranscriptEvent(
                kind="session_begin",
                request_id=str(req_id) if req_id else None,
            )

        if ev_type in ("speech_start", "vad_start", "vad.speech_start"):
            uid = self._allocate_utterance_idx(seg_id)
            return TranscriptEvent(kind="vad_speech_start", utterance_idx=uid)

        if ev_type in ("speech_end", "vad_end", "vad.speech_end"):
            uid = self._allocate_utterance_idx(seg_id)
            return TranscriptEvent(kind="vad_speech_end", utterance_idx=uid)

        if ev_type in ("transcript", "transcript.partial", "transcript.final"):
            is_final = (
                True
                if ev_type == "transcript.final"
                else (False if ev_type == "transcript.partial" else bool(event.get("is_final", True)))
            )
            text = str(event.get("text") or event.get("transcript") or "")
            lang = (
                event.get("detected_language_code")
                or event.get("language_code")
                or event.get("language")
            )
            conf = event.get("language_confidence")
            uid = (
                self._finish_utterance_idx(seg_id)
                if is_final
                else self._allocate_utterance_idx(seg_id)
            )
            return TranscriptEvent(
                kind="final" if is_final else "partial",
                text=text,
                language=str(lang) if lang else None,
                language_confidence=float(conf) if isinstance(conf, (int, float)) else None,
                utterance_idx=uid,
            )

        if ev_type in ("session_end", "session.end"):
            req_id = event.get("request_id")
            return TranscriptEvent(
                kind="session_end",
                request_id=str(req_id) if req_id else None,
            )

        if ev_type == "error":
            return TranscriptEvent(
                kind="error",
                code=str(event.get("code") or "unknown_error"),
                message=str(event.get("message") or event.get("error") or "Unknown Gnani STT error"),
                is_fatal=bool(event.get("is_fatal", False)),
                status_code=event.get("status_code"),
            )

        return None

    async def connect(self) -> Any:
        """Open Gnani Prisma WebSocket connection with configuration headers."""
        api_key = self._settings.resolved_stt_api_key()
        if not api_key:
            self._requests_total += 1
            self._requests_failed += 1
            self._current_request_finalized = True
            raise GnaniAuthenticationError(
                "Missing GNANI_API_KEY in .env. Set GNANI_API_KEY before streaming."
            )

        self._closing = False
        self._chunks_sent = 0
        self._events_received = 0
        self._requests_total += 1
        self._current_request_finalized = False
        self._next_utterance_idx = 1
        self._current_utterance_idx = None
        self._segment_to_utterance.clear()
        self._pcm_remainder.clear()

        url = getattr(self._settings, "gnani_stt_url", "wss://api.vachana.ai/stt/v3/stream")
        model = getattr(self._settings, "gnani_stt_model", "prisma-v3.0")
        language = getattr(self._settings, "gnani_stt_language", "hi-IN")
        sample_rate = str(self._settings.audio_sample_rate)
        headers = {
            "x-api-key-id": api_key,
            "model": model,
            "language_code": language,
            "x-sample-rate": sample_rate,
        }

        self._ws_ctx = self._ws_connect(url, additional_headers=headers)
        try:
            self._socket = await self._ws_ctx.__aenter__()
        except BaseException as exc:  # noqa: BLE001
            self._ws_ctx = None
            self._socket = None
            self._finalize_current_request(success=False)
            if isinstance(exc, asyncio.CancelledError):
                raise
            status = getattr(getattr(exc, "response", None), "status_code", None) or getattr(
                exc, "status_code", None
            )
            if isinstance(status, int):
                raise _classify_status(status, str(exc)) from exc
            raise GnaniConnectionError(
                f"Failed to connect to Gnani Prisma STT WebSocket: {type(exc).__name__}: {exc}"
            ) from exc

        logger.info(
            "Connected to Gnani Prisma STT (model=%s, language=%s, sample_rate=%s)",
            model,
            language,
            sample_rate,
        )
        return self._socket

    async def _flush_pcm_remainder(self) -> None:
        socket = self._socket
        if socket is None or self._closing or not self._pcm_remainder:
            self._pcm_remainder.clear()
            return
        frame = bytes(self._pcm_remainder).ljust(PRISMA_FRAME_BYTES, b"\0")
        self._pcm_remainder.clear()
        await socket.send(frame)

    async def send_speech_start(self) -> None:
        """No-op compatibility hook for callers checking manual endpointing hooks."""
        return None

    async def send_speech_end(self) -> None:
        """Flush buffered audio and send Prisma commit payload when utterance ends."""
        await self.send_flush()

    async def send_flush(self) -> None:
        """Flush remainder PCM bytes and transmit `{\"type\": \"commit\"}`."""
        socket = self._socket
        if socket is None or self._closing:
            return
        try:
            await self._flush_pcm_remainder()
            await socket.send(json.dumps({"type": "commit"}))
        except (websockets.exceptions.WebSocketException, OSError) as exc:
            if not self._closing:
                logger.debug("Ignoring error sending Gnani Prisma commit: %s", exc)

    async def stream_audio(
        self,
        audio_queue: asyncio.Queue[bytes | None],
        stop_event: asyncio.Event | None = None,
        on_chunk_sent: Callable[[bytes, int], None] | None = None,
    ) -> None:
        """Consume raw PCM chunks from `audio_queue` and transmit 1,024-byte binary frames."""
        if self._socket is None:
            raise GnaniConnectionError("Cannot stream audio before connecting to Gnani Prisma.")

        try:
            while not (stop_event is not None and stop_event.is_set()):
                try:
                    chunk = await asyncio.wait_for(audio_queue.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    continue

                if chunk is None:
                    await self._flush_pcm_remainder()
                    break

                validate_pcm_chunk(
                    chunk,
                    sample_rate=self._settings.audio_sample_rate,
                    channels=self._settings.audio_channels,
                )
                self._pcm_remainder.extend(chunk)
                while len(self._pcm_remainder) >= PRISMA_FRAME_BYTES:
                    frame = bytes(self._pcm_remainder[:PRISMA_FRAME_BYTES])
                    del self._pcm_remainder[:PRISMA_FRAME_BYTES]
                    await self._socket.send(frame)

                self._chunks_sent += 1
                self._bytes_sent += len(chunk)
                if on_chunk_sent is not None:
                    on_chunk_sent(chunk, self._chunks_sent)
        except asyncio.CancelledError:
            raise
        except (websockets.exceptions.WebSocketException, OSError) as exc:
            if self._closing:
                self._finalize_current_request(success=True)
                return
            self._finalize_current_request(success=False)
            raise GnaniConnectionError(
                f"Gnani WebSocket audio send error: {type(exc).__name__}: {exc}"
            ) from exc

    async def receive_transcripts(
        self,
        on_event: Callable[[TranscriptEvent], Awaitable[None] | None],
    ) -> None:
        """Receive and dispatch Gnani Prisma real-time transcript/VAD events."""
        if self._socket is None:
            raise GnaniConnectionError("Cannot receive transcripts before connecting to Gnani.")

        try:
            async for raw_event in self._socket:
                parsed = self.parse_event(raw_event)
                if parsed is None:
                    continue
                self._events_received += 1
                if parsed.kind == "final":
                    self._final_transcripts += 1
                elif parsed.kind == "session_begin" and parsed.request_id:
                    if parsed.request_id not in self._provider_request_ids:
                        self._provider_request_ids.append(parsed.request_id)
                elif parsed.kind == "session_end":
                    if parsed.request_id and parsed.request_id not in self._provider_request_ids:
                        self._provider_request_ids.append(parsed.request_id)
                    if isinstance(parsed.audio_duration_s, (int, float)):
                        self._provider_audio_duration_s = round(
                            (self._provider_audio_duration_s or 0.0) + float(parsed.audio_duration_s),
                            6,
                        )
                    if isinstance(parsed.total_utterances, int):
                        self._provider_total_utterances = (
                            (self._provider_total_utterances or 0) + parsed.total_utterances
                        )
                if parsed.kind == "partial":
                    logger.debug(
                        "Incoming Gnani STT event: type=%s utterance=%s lang=%s text=%r",
                        parsed.kind,
                        parsed.utterance_idx,
                        parsed.language,
                        sanitize_transcript_for_log(parsed.text),
                    )
                else:
                    logger.info(
                        "Incoming Gnani STT event: type=%s utterance=%s lang=%s",
                        parsed.kind,
                        parsed.utterance_idx,
                        parsed.language,
                    )

                result = on_event(parsed)
                if asyncio.iscoroutine(result):
                    await result

                if parsed.kind == "error":
                    err = _classify_server_error(parsed)
                    if parsed.is_fatal or isinstance(
                        err,
                        (
                            GnaniAuthenticationError,
                            GnaniConfigurationError,
                            GnaniRateLimitError,
                        ),
                    ):
                        self._finalize_current_request(success=False)
                        raise err
        except asyncio.CancelledError:
            self._finalize_current_request(success=True)
            raise
        except websockets.exceptions.ConnectionClosedOK:
            self._finalize_current_request(success=True)
            logger.info("Gnani STT WebSocket closed cleanly by server.")
        except websockets.exceptions.ConnectionClosedError as exc:
            if self._closing:
                self._finalize_current_request(success=True)
                return
            self._finalize_current_request(success=False)
            raise GnaniConnectionError(
                f"Gnani STT WebSocket closed unexpectedly (code={exc.code}): {exc.reason or 'no reason'}"
            ) from exc
        except (websockets.exceptions.WebSocketException, OSError, TimeoutError) as exc:
            if self._closing:
                self._finalize_current_request(success=True)
                return
            self._finalize_current_request(success=False)
            raise GnaniConnectionError(
                f"Gnani STT WebSocket receive error: {type(exc).__name__}: {exc}"
            ) from exc

    async def close(self) -> None:
        """Best-effort commit flush and graceful WebSocket shutdown."""
        self._closing = True
        self._finalize_current_request(success=True)
        socket = self._socket
        ws_ctx = self._ws_ctx
        self._socket = None
        self._ws_ctx = None

        if socket is not None:
            try:
                await socket.send(json.dumps({"type": "commit"}))
            except Exception:  # noqa: BLE001
                pass

        if ws_ctx is not None:
            try:
                await ws_ctx.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass
        elif socket is not None:
            close_fn = getattr(socket, "close", None)
            if callable(close_fn):
                try:
                    await close_fn()
                except Exception:  # noqa: BLE001
                    pass
