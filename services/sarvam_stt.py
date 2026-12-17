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
from storage.models import sanitize_transcript_for_log

logger = logging.getLogger("college_vidya_agent.sarvam_stt")


class SarvamSTTError(RuntimeError):
    """Base error for Sarvam real-time STT operations."""


class SarvamAuthenticationError(SarvamSTTError):
    """Raised when Sarvam credentials are missing or rejected."""


class SarvamConfigurationError(SarvamSTTError):
    """Raised when Sarvam rejects stream configuration parameters."""


class SarvamRateLimitError(SarvamSTTError):
    """Raised when Sarvam rate limits or quota limits are hit."""


class SarvamConnectionError(SarvamSTTError):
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
        if not self._settings.sarvam_api_key:
            raise SarvamAuthenticationError(
                "Missing SARVAM_API_KEY in .env. Set SARVAM_API_KEY before streaming."
            )

        self._closing = False
        self._chunks_sent = 0
        self._events_received = 0
        self._client = self._client_factory(self._settings.sarvam_api_key)
        self._ws_ctx = self._client.speech_to_text_realtime_streaming.connect(
            language_code=self._settings.sarvam_stt_language,
            model=self._settings.sarvam_stt_model,
            stream_type=self._settings.sarvam_stt_stream_type,
            mode=self._settings.sarvam_stt_mode,
            endpointing=self._settings.sarvam_stt_endpointing,
            encoding="linear16",
            sample_rate=str(self._settings.audio_sample_rate),
        )
        try:
            self._socket = await self._ws_ctx.__aenter__()
        except ApiError as exc:
            self._ws_ctx = None
            self._socket = None
            raise _classify_api_error(exc) from exc
        except (websockets.exceptions.WebSocketException, OSError, TimeoutError) as exc:
            self._ws_ctx = None
            self._socket = None
            raise SarvamConnectionError(
                f"Failed to connect to Sarvam real-time STT WebSocket: {type(exc).__name__}: {exc}"
            ) from exc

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
                return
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
                        raise error
        except asyncio.CancelledError:
            logger.info(
                "Sarvam transcript receiver task cancelled (events_received=%d).",
                self._events_received,
            )
            raise
        except websockets.exceptions.ConnectionClosedOK:
            logger.info(
                "Sarvam WebSocket closed cleanly by server (events_received=%d).",
                self._events_received,
            )
        except websockets.exceptions.ConnectionClosedError as exc:
            if self._closing:
                return
            if exc.code == 4000:
                raise SarvamConfigurationError(
                    f"Sarvam closed WebSocket due to invalid configuration (code=4000): {exc.reason}"
                ) from exc
            raise SarvamConnectionError(
                f"Sarvam WebSocket closed unexpectedly (code={exc.code}): {exc.reason or 'no reason'}"
            ) from exc
        except (websockets.exceptions.WebSocketException, OSError, TimeoutError) as exc:
            if self._closing:
                return
            raise SarvamConnectionError(
                f"Sarvam WebSocket receive error: {type(exc).__name__}: {exc}"
            ) from exc

    async def close(self) -> None:
        """Gracefully end the Sarvam real-time session and close the WebSocket."""
        self._closing = True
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

        logger.info("Sarvam real-time STT connection closed.")
