"""Offline tests for Gnani Prisma WebSocket STT adapter."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from config.settings import Settings
from services.gnani_prisma_stt import (
    PRISMA_FRAME_BYTES,
    GnaniAuthenticationError,
    GnaniConfigurationError,
    GnaniPrismaSTT,
    GnaniRateLimitError,
)
from services.provider_errors import STTAuthenticationError, STTError


def test_gnani_prisma_binary_1024_framing_headers_and_monotonic_events() -> None:
    """Prisma STT sends auth/config headers, slices 3200B chunks into 1024B PCM frames, and maps events."""
    sent_frames: list[bytes | str] = []
    seen_headers: dict[str, str] = {}
    received_events: list[Any] = []

    class _FakeSocket:
        def __init__(self) -> None:
            self._incoming = [
                json.dumps({"type": "connected", "request_id": "p-req-1"}),
                json.dumps({"type": "speech_start", "segment_id": "seg-a"}),
                json.dumps(
                    {
                        "type": "transcript",
                        "is_final": False,
                        "text": "हाँ मैंने",
                        "segment_id": "seg-a",
                        "detected_language_code": "hi-IN",
                    }
                ),
                json.dumps(
                    {
                        "type": "transcript",
                        "is_final": True,
                        "text": "हाँ मैंने diploma किया है।",
                        "segment_id": "seg-a",
                        "detected_language_code": "hi-IN",
                    }
                ),
                json.dumps(
                    {
                        "type": "transcript",
                        "is_final": True,
                        "text": "Mechanical में।",
                        "segment_id": "seg-b",
                        "detected_language_code": "hi-IN",
                    }
                ),
            ]

        async def send(self, data: bytes | str) -> None:
            sent_frames.append(data)

        def __aiter__(self) -> "_FakeSocket":
            return self

        async def __anext__(self) -> str:
            if not self._incoming:
                raise StopAsyncIteration
            return self._incoming.pop(0)

    class _FakeCtx:
        def __init__(self, sock: _FakeSocket) -> None:
            self._sock = sock

        async def __aenter__(self) -> _FakeSocket:
            return self._sock

        async def __aexit__(self, *_a: Any) -> None:
            return None

    def _ws_connect(_url: str, additional_headers: dict[str, str] | None = None) -> _FakeCtx:
        if additional_headers:
            seen_headers.update(additional_headers)
        return _FakeCtx(_FakeSocket())

    settings = Settings(
        gnani_api_key="gnani-stt-secret",
        stt_provider_id="gnani",
        gnani_stt_model="prisma-v3.0",
        gnani_stt_language="hi-IN",
        audio_sample_rate=16000,
    )
    stt = GnaniPrismaSTT(settings, ws_connect=_ws_connect)

    async def _run() -> None:
        await stt.connect()
        q: asyncio.Queue[bytes | None] = asyncio.Queue()
        # 100ms chunk @ 16kHz s16le mono = 3200 bytes -> 3 * 1024B + 128B remainder padded to 1024B on None
        await q.put(b"\x01\x00" * 1600)
        await q.put(None)
        await stt.stream_audio(q)
        await stt.receive_transcripts(lambda ev: received_events.append(ev))
        await stt.close()

    asyncio.run(_run())

    assert seen_headers["x-api-key-id"] == "gnani-stt-secret"
    assert seen_headers["model"] == "prisma-v3.0"
    assert seen_headers["language_code"] == "hi-IN"
    assert seen_headers["x-sample-rate"] == "16000"

    binary_frames = [f for f in sent_frames if isinstance(f, bytes)]
    assert len(binary_frames) == 4  # 3 full frames + 1 zero-padded flush frame
    assert all(len(f) == PRISMA_FRAME_BYTES for f in binary_frames)
    assert json.dumps({"type": "commit"}) in sent_frames

    assert [e.kind for e in received_events] == [
        "session_begin",
        "vad_speech_start",
        "partial",
        "final",
        "final",
    ]
    # Monotonic synthetic utterance_idx preserved across segments
    assert received_events[1].utterance_idx == 1
    assert received_events[2].utterance_idx == 1
    assert received_events[3].utterance_idx == 1
    assert received_events[4].utterance_idx == 2


def test_gnani_prisma_auth_and_error_classification() -> None:
    """Missing key or fatal server errors classify into STTError subclasses."""
    stt_no_key = GnaniPrismaSTT(Settings(stt_provider_id="gnani"))
    with pytest.raises(STTAuthenticationError):
        asyncio.run(stt_no_key.connect())

    class _ErrSocket:
        def __init__(self, msg: str) -> None:
            self._msgs = [msg]

        def __aiter__(self) -> "_ErrSocket":
            return self

        async def __anext__(self) -> str:
            if not self._msgs:
                raise StopAsyncIteration
            return self._msgs.pop(0)

    class _FakeCtx:
        def __init__(self, msg: str) -> None:
            self._msg = msg

        async def __aenter__(self) -> _ErrSocket:
            return _ErrSocket(self._msg)

        async def __aexit__(self, *_a: Any) -> None:
            return None

    settings = Settings(gnani_api_key="gk", stt_provider_id="gnani")
    stt_rate = GnaniPrismaSTT(
        settings,
        ws_connect=lambda _u, additional_headers=None: _FakeCtx(
            json.dumps({"type": "error", "status_code": 429, "message": "rate limit exceeded", "is_fatal": True})
        ),
    )

    async def _run_err(s: GnaniPrismaSTT) -> None:
        await s.connect()
        await s.receive_transcripts(lambda _e: None)

    with pytest.raises(GnaniRateLimitError):
        asyncio.run(_run_err(stt_rate))

    assert isinstance(GnaniAuthenticationError("401"), STTError)
    assert isinstance(GnaniConfigurationError("400"), STTError)
