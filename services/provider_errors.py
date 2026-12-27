"""Provider-agnostic STT and TTS contracts and error hierarchies."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any, Protocol, runtime_checkable


class STTError(RuntimeError):
    """Base error for real-time Speech-to-Text providers."""


class STTAuthenticationError(STTError):
    """Raised when STT provider credentials are missing or rejected."""


class STTConfigurationError(STTError):
    """Raised when STT provider rejects streaming configuration."""


class STTRateLimitError(STTError):
    """Raised when STT provider rate limits or quotas are exceeded."""


class STTConnectionError(STTError):
    """Raised on recoverable WebSocket/network failures during STT streaming."""


class TTSError(RuntimeError):
    """Base error for Text-to-Speech providers."""


class TTSAuthenticationError(TTSError):
    """Raised when TTS provider credentials are missing or rejected."""


class TTSConfigurationError(TTSError):
    """Raised when TTS provider configuration or voice parameters are invalid."""


class TTSRateLimitError(TTSError):
    """Raised when TTS provider rate limits or quotas are exceeded."""


class TTSTimeoutError(TTSError):
    """Raised when TTS synthesis times out."""


class TTSNetworkError(TTSError):
    """Raised on network or transport failures during TTS synthesis."""


class TTSAudioError(TTSError):
    """Raised when TTS returns empty, malformed, or undecodable audio."""


@runtime_checkable
class STTProvider(Protocol):
    """Provider-independent asynchronous real-time STT interface."""

    @property
    def is_connected(self) -> bool:
        """Return True when a live STT stream connection is open."""
        ...

    @property
    def chunks_sent(self) -> int:
        """Number of PCM chunks transmitted in this session."""
        ...

    @property
    def events_received(self) -> int:
        """Number of parsed STT events received in this session."""
        ...

    async def connect(self) -> Any:
        """Establish the real-time STT connection."""
        ...

    async def stream_audio(
        self,
        audio_queue: asyncio.Queue[bytes | None],
        stop_event: asyncio.Event | None = None,
        on_chunk_sent: Callable[[bytes, int], None] | None = None,
    ) -> None:
        """Stream PCM audio chunks from `audio_queue` to the STT provider."""
        ...

    async def receive_transcripts(
        self,
        on_event: Callable[[Any], Awaitable[None] | None],
    ) -> None:
        """Receive and dispatch normalized STT transcript/VAD events."""
        ...

    async def close(self) -> None:
        """Gracefully end the STT stream session and close resources."""
        ...


@runtime_checkable
class TTSProvider(Protocol):
    """Provider-independent asynchronous TTS interface."""

    async def synthesize(
        self,
        text: str,
        *,
        turn_id: int | None = None,
        language_code: str | None = None,
    ) -> Any:
        """Synthesize playback-ready audio for `text`."""
        ...

    def synthesize_stream(
        self,
        text: str,
        *,
        turn_id: int | None = None,
        language_code: str | None = None,
    ) -> AsyncIterator[Any]:
        """Yield streamed playback-ready PCM chunks for `text`."""
        ...

    async def prewarm(
        self,
        phrases: Sequence[str],
        *,
        language_code: str | None = None,
    ) -> int:
        """Optionally synthesize and cache static phrases ahead of turns."""
        ...

    async def close(self) -> None:
        """Release any underlying HTTP/WebSocket resources."""
        ...
