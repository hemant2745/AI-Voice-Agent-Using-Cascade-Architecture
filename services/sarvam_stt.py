"""Real-time Speech-to-Text service using Sarvam AI Saaras v4 WebSocket API."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import websockets.exceptions
from sarvamai import (
    AsyncSarvamAI,
    RealtimeAudioInput,
    RealtimeEnd,
    RealtimeError,
    RealtimeFlush,
    RealtimeSessionBegin,
    RealtimeSessionEnd,
    RealtimeSpeechEnd,
    RealtimeSpeechStart,
    RealtimeTranscriptFinal,
    RealtimeTranscriptPartial,
    RealtimeVadSpeechEnd,
    RealtimeVadSpeechStart,
)
from sarvamai.core.api_error import ApiError

from audio.audio_utils import pcm_to_base64, validate_pcm_chunk
from config.settings import Settings
from services.provider_errors import (
    STTAuthenticationError,
    STTConfigurationError,
    STTConnectionError,
    STTError,
    STTRateLimitError,
)
from storage.models import sanitize_transcript_for_log

logger = logging.getLogger("college_vidya_agent.sarvam_stt")


class SarvamSTTError(STTError):
    """Base error for Sarvam real-time STT operations."""


class SarvamAuthenticationError(SarvamSTTError, STTAuthenticationError):
    """Raised when Sarvam credentials are missing or rejected."""


class SarvamConfigurationError(SarvamSTTError, STTConfigurationError):
    """Raised when Sarvam rejects stream configuration parameters."""


class SarvamRateLimitError(SarvamSTTError, STTRateLimitError):
    """Raised when Sarvam rate limits or quota limits are hit."""


class SarvamConnectionError(SarvamSTTError, STTConnectionError):
    """Raised on recoverable WebSocket/network failures during streaming."""


@dataclass(frozen=True)
class TranscriptEvent:
    """Normalized representation of a Sarvam real-time STT server event."""

    kind: str
    text: str = ""
    language: str | None = None
    language_confidence: float | None = None
    utterance_idx: int | None = None
    request_id: str | None = None
    code: str | None = None
    message: str | None = None
    is_fatal: bool = False
    status_code: int | None = None
    audio_duration_s: float | None = None
    total_utterances: int | None = None


def _classify_api_error(exc: ApiError) -> SarvamSTTError:
    """Classify an SDK ApiError without exposing request headers or API keys."""
    status = exc.status_code
    body = exc.body if exc.body is not None else "No error details provided."
    if status in (401, 403):
        return SarvamAuthenticationError(
            f"Sarvam authentication failed (HTTP {status}). Verify SARVAM_API_KEY in .env."
        )
    if status == 429:
        return SarvamRateLimitError(
            f"Sarvam rate limit or quota exceeded (HTTP {status}): {body}"
        )
    if status == 400:
        return SarvamConfigurationError(
            f"Sarvam rejected streaming configuration (HTTP {status}): {body}"
        )
    return SarvamConnectionError(
        f"Sarvam WebSocket handshake failed (HTTP {status}): {body}"
    )


def _classify_server_error(event: TranscriptEvent) -> SarvamSTTError:
    """Classify a RealtimeError payload from the Sarvam WebSocket."""
    code = event.code or "unknown_error"
    message = event.message or "Unknown server error"
    status = event.status_code
    lowered = f"{code} {message}".lower()

    if status in (401, 403) or "auth" in lowered or "unauthorized" in lowered:
        return SarvamAuthenticationError(
            f"Sarvam authentication error ({code}): {message}"
        )
    if status == 429 or "rate" in lowered or "quota" in lowered:
        return SarvamRateLimitError(f"Sarvam rate/quota error ({code}): {message}")
    if status == 400 or "unsupported" in lowered or "invalid" in lowered:
        return SarvamConfigurationError(
            f"Sarvam configuration error ({code}): {message}"
        )
    return SarvamConnectionError(f"Sarvam stream error ({code}): {message}")


class SarvamSTT:
    """Async Sarvam Saaras v4 real-time streaming STT client."""

    def __init__(
        self,
        settings: Settings,
        *,
        client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._client_factory = client_factory or (
            lambda api_key: AsyncSarvamAI(api_subscription_key=api_key)
        )
        self._client: Any = None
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

    def _finalize_current_request(self, *, success: bool) -> None:
        if not self._current_request_finalized:
            self._current_request_finalized = True
            if success:
                self._requests_succeeded += 1
            else:
                self._requests_failed += 1

    def get_usage_metrics(self) -> dict[str, Any]:
        """Return per-instance STT usage counters without exposing credentials."""
        return {
            "provider_name": "sarvam",
            "model_name": getattr(self._settings, "sarvam_stt_model", "saaras:v4"),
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
        """Number of PCM audio chunks transmitted to Sarvam in this session."""
        return self._chunks_sent

    @property
    def events_received(self) -> int:
        """Number of parsed Sarvam events received in this session."""
        return self._events_received

    def build_audio_message(self, pcm_bytes: bytes) -> RealtimeAudioInput:
        """Validate raw PCM bytes and construct a RealtimeAudioInput payload."""
        validate_pcm_chunk(
            pcm_bytes,
            sample_rate=self._settings.audio_sample_rate,
            channels=self._settings.audio_channels,
        )
        encoded = pcm_to_base64(pcm_bytes)
        return RealtimeAudioInput(audio=encoded)

    @staticmethod
    def parse_event(event: Any) -> TranscriptEvent | None:
        """Parse an SDK model or dictionary event into a normalized TranscriptEvent."""
        if isinstance(event, RealtimeTranscriptPartial):
            return TranscriptEvent(
                kind="partial",
                text=event.text,
                language=event.language,
                utterance_idx=event.utterance_idx,
            )
        if isinstance(event, RealtimeTranscriptFinal):
            return TranscriptEvent(
                kind="final",
                text=event.text,
                language=event.language,
                language_confidence=event.language_confidence,
                utterance_idx=event.utterance_idx,
            )
        if isinstance(event, RealtimeVadSpeechStart):
            return TranscriptEvent(
                kind="vad_speech_start",
                utterance_idx=event.utterance_idx,
            )
        if isinstance(event, RealtimeVadSpeechEnd):
            return TranscriptEvent(
                kind="vad_speech_end",
                utterance_idx=event.utterance_idx,
            )
        if isinstance(event, RealtimeSessionBegin):
            return TranscriptEvent(
                kind="session_begin",
                request_id=event.request_id,
            )
        if isinstance(event, RealtimeSessionEnd):
            return TranscriptEvent(
                kind="session_end",
                request_id=event.request_id,
                audio_duration_s=event.audio_duration_s,
                total_utterances=event.total_utterances,
            )
        if isinstance(event, RealtimeError):
            return TranscriptEvent(
                kind="error",
                code=event.code,
                message=event.message,
                is_fatal=event.is_fatal,
                status_code=event.status_code,
            )

        if isinstance(event, dict):
            event_type = str(event.get("event", ""))
            if event_type == "transcript.partial":
                return TranscriptEvent(
                    kind="partial",
                    text=str(event.get("text", "")),
                    language=event.get("language"),
                    utterance_idx=event.get("utterance_idx"),
                )
            if event_type == "transcript.final":
                return TranscriptEvent(
                    kind="final",
                    text=str(event.get("text", "")),
                    language=event.get("language"),
                    language_confidence=event.get("language_confidence"),
                    utterance_idx=event.get("utterance_idx"),
                )
            if event_type == "vad.speech_start":
                return TranscriptEvent(
                    kind="vad_speech_start",
                    utterance_idx=event.get("utterance_idx"),
                )
            if event_type == "vad.speech_end":
                return TranscriptEvent(
                    kind="vad_speech_end",
                    utterance_idx=event.get("utterance_idx"),
                )
            if event_type == "session.begin":
                return TranscriptEvent(
                    kind="session_begin",
                    request_id=event.get("request_id"),
                )
            if event_type == "session.end":
                return TranscriptEvent(
                    kind="session_end",
                    request_id=event.get("request_id"),
                    audio_duration_s=event.get("audio_duration_s"),
                    total_utterances=event.get("total_utterances"),
                )
            if event_type == "error":
                return TranscriptEvent(
                    kind="error",
                    code=str(event.get("code", "unknown_error")),
                    message=str(event.get("message", "Unknown server error")),
                    is_fatal=bool(event.get("is_fatal", False)),
                    status_code=event.get("status_code"),
                )
        return None

    async def connect(self) -> Any:
        """Open the Sarvam Saaras v4 real-time WebSocket connection."""
        resolved_key_fn = getattr(self._settings, "resolved_stt_api_key", None)
        api_key = (
            resolved_key_fn()
            if callable(resolved_key_fn)
            else getattr(self._settings, "sarvam_api_key", "")
        )
        if not api_key:
            self._requests_total += 1
            self._requests_failed += 1
            self._current_request_finalized = True
            raise SarvamAuthenticationError(
                "Missing SARVAM_API_KEY in .env. Set SARVAM_API_KEY before streaming."
            )

        self._closing = False
        self._chunks_sent = 0
        self._events_received = 0
        self._requests_total += 1
        self._current_request_finalized = False
        self._client = self._client_factory(api_key)
        connect_kwargs: dict[str, Any] = {
            "language_code": self._settings.sarvam_stt_language,
            "model": self._settings.sarvam_stt_model,
            "stream_type": self._settings.sarvam_stt_stream_type,
            "mode": self._settings.sarvam_stt_mode,
            "endpointing": self._settings.sarvam_stt_endpointing,
            "encoding": "linear16",
            "sample_rate": str(self._settings.audio_sample_rate),
        }
        if self._settings.sarvam_stt_endpointing == "vad":
            if self._settings.sarvam_stt_threshold is not None:
                connect_kwargs["threshold"] = str(self._settings.sarvam_stt_threshold)
            if self._settings.sarvam_stt_silence_duration_ms is not None:
                connect_kwargs["silence_duration_ms"] = str(
                    self._settings.sarvam_stt_silence_duration_ms
                )
            if self._settings.sarvam_stt_min_speech_duration_ms is not None:
                connect_kwargs["min_speech_duration_ms"] = str(
                    self._settings.sarvam_stt_min_speech_duration_ms
                )
        self._ws_ctx = self._client.speech_to_text_realtime_streaming.connect(
            **connect_kwargs
        )
        try:
            self._socket = await self._ws_ctx.__aenter__()
        except ApiError as exc:
            self._ws_ctx = None
            self._socket = None
            self._finalize_current_request(success=False)
            raise _classify_api_error(exc) from exc
        except (websockets.exceptions.WebSocketException, OSError, TimeoutError) as exc:
            self._ws_ctx = None
            self._socket = None
            self._finalize_current_request(success=False)
            raise SarvamConnectionError(
                f"Failed to connect to Sarvam real-time STT WebSocket: {type(exc).__name__}: {exc}"
            ) from exc
        except BaseException:
            self._ws_ctx = None
            self._socket = None
            self._finalize_current_request(success=False)
            raise

        logger.info(
            "Connected to Sarvam real-time STT (model=%s, language=%s, mode=%s, stream_type=%s, endpointing=%s, sample_rate=%s)",
            self._settings.sarvam_stt_model,
            self._settings.sarvam_stt_language,
            self._settings.sarvam_stt_mode,
            self._settings.sarvam_stt_stream_type,
            self._settings.sarvam_stt_endpointing,
            self._settings.audio_sample_rate,
        )
        return self._socket

    async def send_speech_start(self) -> None:
        """Signal utterance start to Sarvam when manual endpointing is active."""
        socket = self._socket
        if socket is None or self._closing:
            return
        send_fn = getattr(socket, "send_realtime_speech_start", None)
        if callable(send_fn):
            try:
                await send_fn(RealtimeSpeechStart())
            except (websockets.exceptions.WebSocketException, OSError) as exc:
                if not self._closing:
                    logger.debug("Ignoring error sending RealtimeSpeechStart: %s", exc)

    async def send_speech_end(self) -> None:
        """Signal utterance end to Sarvam to finalize buffered audio promptly."""
        socket = self._socket
        if socket is None or self._closing:
            return
        send_fn = getattr(socket, "send_realtime_speech_end", None)
        if callable(send_fn):
            try:
                await send_fn(RealtimeSpeechEnd())
            except (websockets.exceptions.WebSocketException, OSError) as exc:
                if not self._closing:
                    logger.debug("Ignoring error sending RealtimeSpeechEnd: %s", exc)

    async def send_flush(self) -> None:
        """Force-flush buffered STT audio when manual endpointing is active."""
        socket = self._socket
        if socket is None or self._closing:
            return
        send_fn = getattr(socket, "send_realtime_flush", None)
        if callable(send_fn):
            try:
                await send_fn(RealtimeFlush())
            except (websockets.exceptions.WebSocketException, OSError) as exc:
                if not self._closing:
                    logger.debug("Ignoring error sending RealtimeFlush: %s", exc)

    async def stream_audio(
        self,
        audio_queue: asyncio.Queue[bytes | None],
        stop_event: asyncio.Event | None = None,
        on_chunk_sent: Callable[[bytes, int], None] | None = None,
    ) -> None:
        """Continuously consume PCM chunks from `audio_queue` and transmit to Sarvam."""
        if self._socket is None:
            raise SarvamConnectionError("Cannot stream audio before connecting to Sarvam.")

        try:
            while not (stop_event is not None and stop_event.is_set()):
                try:
                    chunk = await asyncio.wait_for(audio_queue.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    continue

                if chunk is None:
                    logger.info("Audio stream sentinel received; stopping audio sender.")
                    break

                message = self.build_audio_message(chunk)
                await self._socket.send_realtime_audio_input(message)
                self._chunks_sent += 1
                self._bytes_sent += len(chunk)
                if on_chunk_sent is not None:
                    on_chunk_sent(chunk, self._chunks_sent)
                if self._chunks_sent == 1 or self._chunks_sent % 50 == 0:
                    logger.info(
                        "Sarvam audio sender stats: chunks_sent=%d, queue_remaining=%d, ws_connected=%s",
                        self._chunks_sent,
                        audio_queue.qsize(),
                        self.is_connected,
                    )
        except asyncio.CancelledError:
            logger.info("Sarvam audio sender task cancelled (chunks_sent=%d).", self._chunks_sent)
            raise
        except (websockets.exceptions.WebSocketException, OSError) as exc:
            if self._closing:
                self._finalize_current_request(success=True)
                return
            self._finalize_current_request(success=False)
            raise SarvamConnectionError(
                f"Sarvam WebSocket audio send error: {type(exc).__name__}: {exc}"
            ) from exc

    async def receive_transcripts(
        self,
        on_event: Callable[[TranscriptEvent], Awaitable[None] | None],
    ) -> None:
        """Continuously receive and dispatch Sarvam real-time STT events."""
        if self._socket is None:
            raise SarvamConnectionError(
                "Cannot receive transcripts before connecting to Sarvam."
            )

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
                        "Incoming Sarvam event: type=%s utterance=%s lang=%s text=%r",
                        parsed.kind,
                        parsed.utterance_idx,
                        parsed.language,
                        sanitize_transcript_for_log(parsed.text),
                    )
                else:
                    logger.info(
                        "Incoming Sarvam event: type=%s utterance=%s lang=%s",
                        parsed.kind,
                        parsed.utterance_idx,
                        parsed.language,
                    )

                result = on_event(parsed)
                if asyncio.iscoroutine(result):
                    await result

                if parsed.kind == "error":
                    error = _classify_server_error(parsed)
                    if parsed.is_fatal or isinstance(
                        error,
                        (
                            SarvamAuthenticationError,
                            SarvamConfigurationError,
                            SarvamRateLimitError,
                        ),
                    ):
                        self._finalize_current_request(success=False)
                        raise error
        except asyncio.CancelledError:
            self._finalize_current_request(success=True)
            logger.info(
                "Sarvam transcript receiver task cancelled (events_received=%d).",
                self._events_received,
            )
            raise
        except websockets.exceptions.ConnectionClosedOK:
            self._finalize_current_request(success=True)
            logger.info(
                "Sarvam WebSocket closed cleanly by server (events_received=%d).",
                self._events_received,
            )
        except websockets.exceptions.ConnectionClosedError as exc:
            if self._closing:
                self._finalize_current_request(success=True)
                return
            self._finalize_current_request(success=False)
            if exc.code == 4000:
                raise SarvamConfigurationError(
                    f"Sarvam closed WebSocket due to invalid configuration (code=4000): {exc.reason}"
                ) from exc
            raise SarvamConnectionError(
                f"Sarvam WebSocket closed unexpectedly (code={exc.code}): {exc.reason or 'no reason'}"
            ) from exc
        except (websockets.exceptions.WebSocketException, OSError, TimeoutError) as exc:
            if self._closing:
                self._finalize_current_request(success=True)
                return
            self._finalize_current_request(success=False)
            raise SarvamConnectionError(
                f"Sarvam WebSocket receive error: {type(exc).__name__}: {exc}"
            ) from exc

    async def close(self) -> None:
        """Gracefully end the Sarvam real-time session and close the WebSocket."""
        self._closing = True
        self._finalize_current_request(success=True)
        socket = self._socket
        ws_ctx = self._ws_ctx
        self._socket = None
        self._ws_ctx = None

        if socket is not None:
            try:
                await socket.send_realtime_end(RealtimeEnd())
            except Exception as exc:  # noqa: BLE001 - best-effort graceful close frame
                logger.debug("Ignoring error while sending RealtimeEnd: %s", exc)

        if ws_ctx is not None:
            try:
                await ws_ctx.__aexit__(None, None, None)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Error closing Sarvam WebSocket context: %s", exc)

        client = self._client
        self._client = None
        if client is not None:
            client_wrapper = getattr(client, "_client_wrapper", None)
            httpx_client = getattr(client_wrapper, "httpx_client", None)
            aclose = getattr(httpx_client, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Error closing Sarvam STT HTTP client: %s", exc)

        logger.info("Sarvam real-time STT connection closed.")
