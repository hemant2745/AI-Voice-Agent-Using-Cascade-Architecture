"""Unit tests for SarvamSTT real-time streaming service using mocked SDK objects."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import Any

import pytest
from sarvamai import (
    RealtimeAudioInput,
    RealtimeEnd,
    RealtimeError,
    RealtimeSessionBegin,
    RealtimeSessionEnd,
    RealtimeTranscriptFinal,
    RealtimeTranscriptPartial,
    RealtimeVadSpeechEnd,
    RealtimeVadSpeechStart,
)
from sarvamai.core.api_error import ApiError

from config.settings import Settings
from services.sarvam_stt import (
    SarvamAuthenticationError,
    SarvamConnectionError,
    SarvamSTT,
    TranscriptEvent,
)


def _make_settings(sarvam_api_key: str = "test-sarvam-key") -> Settings:
    return Settings(
        sarvam_api_key=sarvam_api_key,
        gemini_api_key="test-gemini-key",
        gemini_model="gemini-4-hydrogen",
        log_dir=Path("logs"),
    )


class _FakeSocket:
    def __init__(self, incoming: list[Any] | None = None) -> None:
        self.sent_audio: list[RealtimeAudioInput] = []
        self.sent_end: list[RealtimeEnd] = []
        self._incoming = list(incoming or [])

    async def send_realtime_audio_input(self, message: RealtimeAudioInput) -> None:
        self.sent_audio.append(message)

    async def send_realtime_end(self, message: RealtimeEnd) -> None:
        self.sent_end.append(message)

    def __aiter__(self) -> _FakeSocket:
        self._iter = iter(self._incoming)
        return self

    async def __anext__(self) -> Any:
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class _FakeWSContext:
    def __init__(self, socket: _FakeSocket | None = None, enter_error: Exception | None = None) -> None:
        self._socket = socket or _FakeSocket()
        self._enter_error = enter_error
        self.exited = False

    async def __aenter__(self) -> _FakeSocket:
        if self._enter_error is not None:
            raise self._enter_error
        return self._socket

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.exited = True


class _FakeClient:
    def __init__(self, ws_ctx: _FakeWSContext) -> None:
        self.ws_ctx = ws_ctx
        self.connect_kwargs: dict[str, Any] = {}
        self.speech_to_text_realtime_streaming = self

    def connect(self, **kwargs: Any) -> _FakeWSContext:
        self.connect_kwargs = kwargs
        return self.ws_ctx


def test_connect_uses_saaras_v4_configuration_and_closes_cleanly() -> None:
    """connect() passes expected Saaras v4 realtime parameters and close() sends RealtimeEnd."""
    socket = _FakeSocket()
    ws_ctx = _FakeWSContext(socket=socket)
    fake_client = _FakeClient(ws_ctx)
    stt = SarvamSTT(_make_settings(), client_factory=lambda _key: fake_client)

    async def exercise() -> None:
        await stt.connect()
        assert stt.is_connected is True
        assert fake_client.connect_kwargs == {
            "language_code": "auto",
            "model": "saaras:v4",
            "stream_type": "fast",
            "mode": "codemix",
            "endpointing": "vad",
            "encoding": "linear16",
            "sample_rate": "16000",
        }
        await stt.close()
        assert stt.is_connected is False
        assert len(socket.sent_end) == 1
        assert ws_ctx.exited is True

    asyncio.run(exercise())


def test_connect_authentication_errors_do_not_expose_key() -> None:
    """Missing key or HTTP 401 raises SarvamAuthenticationError without leaking headers."""
    stt_missing = SarvamSTT(_make_settings(sarvam_api_key=""))

    async def run_missing() -> None:
        with pytest.raises(SarvamAuthenticationError, match="SARVAM_API_KEY"):
            await stt_missing.connect()

    asyncio.run(run_missing())

    secret = "super-secret-sarvam-token"
    api_err = ApiError(
        status_code=401,
        headers={"Api-Subscription-Key": secret},
        body="Invalid API key",
    )
    fake_client = _FakeClient(_FakeWSContext(enter_error=api_err))
    stt_invalid = SarvamSTT(
        _make_settings(sarvam_api_key=secret),
        client_factory=lambda _key: fake_client,
    )

    async def run_invalid() -> None:
        with pytest.raises(SarvamAuthenticationError) as exc_info:
            await stt_invalid.connect()
        assert secret not in str(exc_info.value)

    asyncio.run(run_invalid())


def test_build_audio_message_and_stream_audio() -> None:
    """Raw PCM chunks are validated, base64-encoded, and transmitted until sentinel."""
    socket = _FakeSocket()
    ws_ctx = _FakeWSContext(socket=socket)
    fake_client = _FakeClient(ws_ctx)
    stt = SarvamSTT(_make_settings(), client_factory=lambda _key: fake_client)
    pcm = b"\x01\x00" * 1600  # 100 ms @ 16 kHz mono int16

    async def exercise() -> None:
        await stt.connect()
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        await queue.put(pcm)
        await queue.put(None)
        sent_counts: list[int] = []
        await stt.stream_audio(queue, on_chunk_sent=lambda _b, n: sent_counts.append(n))
        assert len(socket.sent_audio) == 1
        assert stt.chunks_sent == 1
        assert sent_counts == [1]
        assert base64.b64decode(socket.sent_audio[0].audio) == pcm
        await stt.close()

    asyncio.run(exercise())


def test_parse_and_receive_transcript_and_vad_events() -> None:
    """Partial, final, VAD, and session events parse and dispatch correctly."""
    incoming = [
        RealtimeSessionBegin(request_id="req-1"),
        RealtimeVadSpeechStart(utterance_idx=0),
        RealtimeTranscriptPartial(utterance_idx=0, text="Hello mera", language="hi-IN"),
        RealtimeVadSpeechEnd(utterance_idx=0),
        RealtimeTranscriptFinal(
            utterance_idx=0,
            text="Hello mera naam Hemant hai.",
            language="hi-IN",
            language_confidence=0.95,
        ),
        RealtimeSessionEnd(request_id="req-1", total_utterances=1, audio_duration_s=2.4),
    ]
    socket = _FakeSocket(incoming=incoming)
    fake_client = _FakeClient(_FakeWSContext(socket=socket))
    stt = SarvamSTT(_make_settings(), client_factory=lambda _key: fake_client)

    received: list[TranscriptEvent] = []

    async def exercise() -> None:
        await stt.connect()
        await stt.receive_transcripts(received.append)
        await stt.close()

    asyncio.run(exercise())

    assert [e.kind for e in received] == [
        "session_begin",
        "vad_speech_start",
        "partial",
        "vad_speech_end",
        "final",
        "session_end",
    ]
    assert received[2].text == "Hello mera"
    assert received[4].text == "Hello mera naam Hemant hai."
    assert received[4].language == "hi-IN"


def test_receive_fatal_server_error_raises() -> None:
    """Fatal RealtimeError events raise classified SarvamSTTError."""
    incoming = [
        RealtimeError(
            code="internal_error",
            message="Upstream processing failed",
            is_fatal=True,
            status_code=500,
        )
    ]
    socket = _FakeSocket(incoming=incoming)
    fake_client = _FakeClient(_FakeWSContext(socket=socket))
    stt = SarvamSTT(_make_settings(), client_factory=lambda _key: fake_client)

    async def exercise() -> None:
        await stt.connect()
        with pytest.raises(SarvamConnectionError, match="Upstream processing failed"):
            await stt.receive_transcripts(lambda _e: None)
        await stt.close()

    asyncio.run(exercise())


def test_streaming_session_reconnects_after_clean_server_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session stays alive across server closes and stops cleanly when stop_event is set."""
    import main as app_main

    stop_event = asyncio.Event()
    connect_calls = 0

    class FakeMic:
        device_name = "Fake Mic"
        is_active = True
        stream_error = None

        def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
            q: asyncio.Queue[bytes | None] = asyncio.Queue()
            q.put_nowait(b"\x01\x00" * 1600)
            return q

        def close(self) -> None:
            return None

    class FakeSTT:
        def __init__(self, _settings: Settings) -> None:
            self.chunks_sent = 0
            self.events_received = 0

        async def connect(self) -> None:
            nonlocal connect_calls
            connect_calls += 1

        async def stream_audio(
            self,
            _q: asyncio.Queue[bytes | None],
            stop_event: asyncio.Event | None = None,
            on_chunk_sent: Any = None,
        ) -> None:
            while stop_event is None or not stop_event.is_set():
                await asyncio.sleep(0.01)

        async def receive_transcripts(self, _on_event: Any) -> None:
            if connect_calls == 1:
                # Simulate unexpected server close on first connection.
                return
            await asyncio.sleep(0.02)
            stop_event.set()

        async def close(self) -> None:
            return None

    monkeypatch.setattr(app_main, "SarvamSTT", FakeSTT)
    monkeypatch.setattr(app_main, "INITIAL_BACKOFF_SECONDS", 0.01)

    async def exercise() -> None:
        import logging

        await app_main._run_streaming_session(  # noqa: SLF001
            _make_settings(),
            FakeMic(),  # type: ignore[arg-type]
            logging.getLogger("test"),
            stop_event,
        )

    asyncio.run(exercise())
    assert connect_calls == 2


def test_run_realtime_stt_handles_ctrl_c_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl+C (CancelledError) shuts down microphone cleanly and returns exit code 0."""
    import logging
    from types import SimpleNamespace

    import main as app_main

    closed = False

    class FakeMic:
        def __init__(self, **_kwargs: Any) -> None:
            self.needs_resampling = False
            self.capture_sample_rate = 16000
            self.capture_channels = 1

        def resolve_device(self) -> Any:
            return SimpleNamespace(name="Fake Mic", index=0, is_default=False)

        def close(self) -> None:
            nonlocal closed
            closed = True

    async def fake_session(*_args: Any, **_kwargs: Any) -> None:
        raise asyncio.CancelledError

    class FakeGemini:
        def __init__(self, _settings: Settings) -> None:
            return None

        async def generate_reply(self, _text: str) -> None:
            return None

        async def close(self) -> None:
            return None

    monkeypatch.setattr(app_main, "GeminiLLM", FakeGemini)
    monkeypatch.setattr(
        app_main,
        "SarvamTTS",
        lambda _s: SimpleNamespace(
            synthesize=lambda *_a, **_kw: asyncio.sleep(0, result=None),
            close=lambda: asyncio.sleep(0),
        ),
    )
    monkeypatch.setattr(app_main, "MicrophoneInput", FakeMic)
    monkeypatch.setattr(app_main, "get_windows_mic_mute_state", lambda: None)
    monkeypatch.setattr(app_main, "_run_streaming_session", fake_session)

    rc = asyncio.run(
        app_main.run_realtime_stt(_make_settings(), logging.getLogger("test"))
    )
    assert rc == 0
    assert closed is True
