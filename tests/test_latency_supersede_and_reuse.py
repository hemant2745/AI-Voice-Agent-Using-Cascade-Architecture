"""Offline regression tests for transcript merging, pre-audio supersede, timeouts, fallback, and HTTP connection reuse."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from google import genai
from google.genai import types as genai_types

import main as app_main
from config.settings import ConfigurationError, Settings, load_settings
from conversation.state import ConversationState, ConversationStateManager
from engine import ConversationEngine, GenericRoleAdapter
from llm import FallbackLLMRouter, LLMRequest, LLMResponse
from services.gemini_llm import (
    DEFAULT_MAX_503_RETRIES,
    GeminiLLM,
    GeminiServiceError,
    GeminiTimeoutError,
    _build_gemini_http_limits,
)
from services.http_transport_trace import TracingAsyncHTTPTransport
from services.sarvam_stt import TranscriptEvent
from services.sarvam_tts import TTSResult
from storage import SQLiteCallStorage


def _make_settings(
    tmp_path: Path,
    *,
    timeout_s: float = 10.0,
    first_token_timeout_s: float = 6.0,
) -> Settings:
    prompt_file = tmp_path / "prompt.txt"
    if not prompt_file.exists():
        prompt_file.write_text("You are Sara from College Vidya.", encoding="utf-8")
    return Settings(
        sarvam_api_key="test-sarvam-key",
        gemini_api_key="test-gemini-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_timeout_seconds=timeout_s,
        gemini_first_token_timeout_seconds=first_token_timeout_s,
        sara_system_prompt_path=prompt_file,
        log_dir=tmp_path,
        vad_enabled=False,
    )


class _DummyDisplay:
    def print_line(self, _text: str) -> None:
        return None

    def flush_deferred_finals(self, **_kw: Any) -> None:
        return None

    def set_active_agent_speech(self, _text: str) -> None:
        return None

    def clear_active_agent_speech(self) -> None:
        return None


def test_first_token_timeout_config_defaults_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GEMINI_FIRST_TOKEN_TIMEOUT_SECONDS defaults to 6.0, rejects <=0, and caps retries at 1."""
    monkeypatch.setenv("GEMINI_FIRST_TOKEN_TIMEOUT_SECONDS", "")
    monkeypatch.delenv("GEMINI_FIRST_TOKEN_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setenv("PRIMARY_LLM_RETRY_LIMIT", "")
    monkeypatch.delenv("PRIMARY_LLM_RETRY_LIMIT", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")
    defaults = load_settings(
        env_path=env_file,
        require_api_keys=False,
        require_gemini=False,
        override_env=True,
    )
    assert defaults.gemini_first_token_timeout_seconds == 6.0
    assert defaults.primary_llm_retry_limit == 1
    assert DEFAULT_MAX_503_RETRIES == 1

    env_file.write_text("GEMINI_FIRST_TOKEN_TIMEOUT_SECONDS=4.5\n", encoding="utf-8")
    custom = load_settings(
        env_path=env_file,
        require_api_keys=False,
        require_gemini=False,
        override_env=True,
    )
    assert custom.gemini_first_token_timeout_seconds == 4.5

    env_file.write_text("GEMINI_FIRST_TOKEN_TIMEOUT_SECONDS=0\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="GEMINI_FIRST_TOKEN_TIMEOUT_SECONDS"):
        load_settings(
            env_path=env_file,
            require_api_keys=False,
            require_gemini=False,
            override_env=True,
        )


def test_worker_merges_waiting_transcripts_in_order_without_dropping(
    caplog: pytest.CaptureFixture[str],
) -> None:
    """Multiple waiting transcripts (including older ones) merge in FIFO order with none silently dropped."""
    caplog.set_level(logging.INFO)
    seen_prompts: list[str] = []
    spoken: list[str] = []

    class _FakeRouter:
        system_prompt = "Sys"

        def snapshot_history(self) -> tuple[Any, ...]:
            return ()

        def restore_history(self, _snap: Any) -> None:
            return None

        async def generate_reply(self, user_text: str, **_kw: Any) -> str:
            seen_prompts.append(user_text)
            return "Merged turn reply!"

        def reset_conversation_history(self) -> None:
            return None

    class _FastTTS:
        async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
            spoken.append(text)
            return TTSResult(
                samples=np.ones(160, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.01,
            )

    class _FastSpeaker:
        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    q.put_nowait((1, 0, "Hello Sara"))
    q.put_nowait((2, 0, "I completed my diploma"))
    q.put_nowait((3, 0, "in Electrical Engineering."))
    q.put_nowait(None)

    now = 100.0
    # Simulate transcripts that waited > 3s (previously dropped by stale-age check).
    turn_stt_ts = {1: now - 10.0, 2: now - 6.0, 3: now - 4.0}
    turn_lang_meta = {1: ("en-IN", 0.9), 2: ("en-IN", 0.95), 3: ("hi-IN", 1.0)}
    turn_timing_meta = {
        1: {"stt_final_timestamp": now - 10.0},
        2: {"stt_final_timestamp": now - 6.0},
        3: {"stt_final_timestamp": now - 4.0},
    }

    asyncio.run(
        app_main._llm_tts_worker(  # noqa: SLF001
            q,
            _FakeRouter(),
            _FastTTS(),  # type: ignore[arg-type]
            _FastSpeaker(),  # type: ignore[arg-type]
            _DummyDisplay(),  # type: ignore[arg-type]
            asyncio.Event(),
            0.0,
            "Sara",
            logging.getLogger("test_merge"),
            asyncio.Event(),
            state_manager=ConversationStateManager(),
            turn_stt_timestamps=turn_stt_ts,
            turn_language_meta=turn_lang_meta,
            turn_stt_timing_meta=turn_timing_meta,
            coalesce_waiting_transcripts=True,
        )
    )

    assert seen_prompts == ["Hello Sara I completed my diploma in Electrical Engineering."]
    assert spoken == ["Merged turn reply!"]
    assert turn_stt_ts == {}
    assert turn_lang_meta == {}
    assert turn_timing_meta == {}
    assert "Skipping stale pre-response queued transcript" not in caplog.text
    assert "Merged 3 queued student transcripts in order" in caplog.text


def test_pre_audio_cancel_and_merge_keeps_identity_security_and_history_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New real transcript before reply audio cancels pending LLM turn, restores security/history, and sends one merged turn.

    Fillers/noise must NOT cancel the pending LLM turn.
    """
    gemini_calls: list[tuple[str, tuple[tuple[str, str], ...]]] = []
    spoken_replies: list[str] = []
    reply_started_event = asyncio.Event()
    turn1_cancelled = asyncio.Event()

    class _FakeLLM:
        def __init__(self, _s: Settings) -> None:
            self._history: list[tuple[str, str]] = []
            self.calls = 0

        def seed_opening_greeting(self, text: str, **_kw: Any) -> None:
            self._history.append(("assistant", text))

        def reset_conversation_history(self) -> None:
            self._history.clear()

        async def commit_streamed_turn(
            self, user_text: str, assistant_text: str, **_kw: Any
        ) -> bool:
            self._history.append(("user", user_text))
            self._history.append(("assistant", assistant_text))
            return True

        commit_turn = commit_streamed_turn

        async def generate_reply(
            self,
            user_text: str,
            *,
            system_instruction: str | None = None,
            commit_history: bool = True,
            **_kw: Any,
        ) -> str:
            del system_instruction
            self.calls += 1
            gemini_calls.append((user_text, tuple(self._history)))
            if self.calls == 1:
                try:
                    await asyncio.sleep(2.0)
                except asyncio.CancelledError:
                    turn1_cancelled.set()
                    raise
            if self.calls == 2:
                # Hold slightly while a filler arrives to prove fillers do NOT cancel!
                await asyncio.sleep(0.08)
            reply = f"Verified reply to: {user_text}"
            if commit_history:
                self._history.append(("user", user_text))
                self._history.append(("assistant", reply))
            return reply

        async def close(self) -> None:
            return None

    class _FakeTTS:
        def __init__(self, _s: Settings) -> None:
            return None

        async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
            spoken_replies.append(text)
            return TTSResult(
                samples=np.ones(160, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.02,
            )

        async def close(self) -> None:
            return None

    class _FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            reply_started_event.set()
            await asyncio.sleep(0.02)
            return SimpleNamespace(duration_seconds=0.02, interrupted=False, underflow_count=0)

    class _FakeMic:
        capture_sample_rate = 16000
        capture_channels = 1
        needs_resampling = False
        device_name = "DummyMic"
        is_active = True
        stream_error = None

        def __init__(self, **_kw: Any) -> None:
            self._q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=20)

        def resolve_device(self) -> Any:
            return SimpleNamespace(index=0, name="DummyMic", is_default=False)

        def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
            return self._q

        def close(self) -> None:
            self._q.put_nowait(None)

    created_llms: list[_FakeLLM] = []

    def _llm_factory(settings: Settings) -> _FakeLLM:
        inst = _FakeLLM(settings)
        created_llms.append(inst)
        return inst

    async def _fake_stream(
        _settings: Any,
        _mic: Any,
        _logger: Any,
        stop_event: asyncio.Event,
        *,
        display: Any,
        stream_ready_event: asyncio.Event,
        **_kw: Any,
    ) -> None:
        stream_ready_event.set()
        # 1. Partial/first real utterance (unverified yet) enters Gemini and blocks pre-audio.
        display.handle_event(
            TranscriptEvent(kind="final", text="Haan mera naam", utterance_idx=1, language="hi-IN")
        )
        await asyncio.sleep(0.02)
        # 2. New real utterance arrives BEFORE reply audio starts -> cancels Turn 1 & confirms Vikram Patel!
        display.handle_event(
            TranscriptEvent(kind="final", text="Vikram Patel hai.", utterance_idx=2, language="hi-IN")
        )
        await asyncio.wait_for(turn1_cancelled.wait(), timeout=1.0)
        # 3. Filler arrives while merged Turn 2 is pending -> must NOT cancel!
        await asyncio.sleep(0.02)
        display.handle_event(
            TranscriptEvent(kind="final", text="hmm", utterance_idx=3, language="hi-IN")
        )
        display.handle_event(
            TranscriptEvent(kind="final", text="...", utterance_idx=4, language="hi-IN")
        )
        await asyncio.wait_for(reply_started_event.wait(), timeout=2.0)
        await asyncio.sleep(0.10)
        stop_event.set()

    monkeypatch.setattr(app_main, "GeminiLLM", _llm_factory)
    monkeypatch.setattr(app_main, "SarvamTTS", _FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)
    monkeypatch.setattr(app_main, "MicrophoneInput", _FakeMic)
    monkeypatch.setattr(app_main, "_run_streaming_session", _fake_stream)

    adapter = GenericRoleAdapter(
        context_data={"student_name": "Vikram Patel", "course_name": "B.Tech Lateral"},
        context_fields=("student_name", "course_name"),
        agent_name="Sara",
        require_identity_verification=True,
    )
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("You are Sara.", encoding="utf-8")
    settings = Settings(
        sarvam_api_key="s",
        gemini_api_key="g",
        gemini_model="gemini-3.5-flash-lite",
        agent_prompt_path=prompt_file,
        sara_system_prompt_path=prompt_file,
        log_dir=tmp_path,
        vad_enabled=False,
        tts_post_playback_delay_seconds=0.0,
        agent_proactive_opening=False,
    )
    db_path = tmp_path / "supersede.db"

    rc = asyncio.run(
        app_main.run_realtime_stt(
            settings,
            logging.getLogger("test_supersede"),
            storage=SQLiteCallStorage(db_path),
            role_adapter=adapter,
        )
    )

    assert rc == 0
    assert turn1_cancelled.is_set()
    # Turn 1 was cancelled, Turn 2 merged both parts; fillers never cancelled Turn 2!
    assert [txt for txt, _hist in gemini_calls] == [
        "Haan mera naam",
        "Haan mera naam Vikram Patel hai.",
    ]
    # Adapter security verified identity on merged turn!
    assert adapter.identity_verified is True
    assert spoken_replies == ["Verified reply to: हाँ मेरा नाम Vikram Patel है."]
    # History contains only the merged turn (plus reply), never the orphaned partial turn.
    normalized_hist = [
        (t.role, t.text) if hasattr(t, "role") else t
        for t in created_llms[0]._history
    ]
    assert normalized_hist == [
        ("user", "Haan mera naam Vikram Patel hai."),
        ("assistant", "Verified reply to: Haan mera naam Vikram Patel hai."),
    ]
    # SQLite stored only the merged student turn + Sara reply (no duplicate unmerged partial).
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT speaker, message_text FROM transcript_messages ORDER BY rowid"
        ).fetchall()
    finally:
        conn.close()
    assert rows == [
        ("student", "Haan mera naam Vikram Patel hai."),
        ("sara", "Verified reply to: Haan mera naam Vikram Patel hai."),
    ]


def test_first_token_timeout_separate_from_total_timeout_and_retries_once(
    tmp_path: Path,
) -> None:
    """First-token timeout (short) triggers independently of total timeout and retries at most once."""
    attempt_idx = 0

    class _StreamSplitClient:
        def __init__(self, scenario: str) -> None:
            self._scenario = scenario
            self.calls = 0

        @property
        def aio(self) -> Any:
            outer = self

            class _Interactions:
                async def create(self, **_kw: Any) -> Any:
                    nonlocal attempt_idx
                    outer.calls += 1
                    call_no = outer.calls

                    async def _gen() -> AsyncIterator[Any]:
                        if outer._scenario == "recover_on_retry":
                            if call_no == 1:
                                # Sends start event quickly, then stalls before first text token -> hits first_token_timeout!
                                yield SimpleNamespace(event_type="interaction.start")
                                await asyncio.sleep(0.3)
                            # Retry succeeds quickly with first token, then takes >first_token_timeout (0.09s) before total finishes!
                            await asyncio.sleep(0.01)
                            yield SimpleNamespace(
                                event_type="step.delta",
                                index=0,
                                delta=SimpleNamespace(type="text", text="Namaste "),
                            )
                            await asyncio.sleep(0.08)
                            yield SimpleNamespace(
                                event_type="step.delta",
                                index=1,
                                delta=SimpleNamespace(type="text", text="Vikram!"),
                            )
                            yield SimpleNamespace(
                                event_type="interaction.completed",
                                interaction=SimpleNamespace(status="completed"),
                            )
                        else:
                            # Always stalls before first text token -> fails after max 1 retry (2 total calls).
                            await asyncio.sleep(0.3)
                            yield SimpleNamespace(event_type="interaction.start")

                    return _gen()

            return SimpleNamespace(interactions=_Interactions())

    settings = _make_settings(tmp_path, timeout_s=2.0, first_token_timeout_s=0.05)

    # 1. Recover on the single allowed retry, and continue streaming past first_token_timeout without timing out.
    recover_client = _StreamSplitClient("recover_on_retry")
    llm_ok = GeminiLLM(
        settings,
        client_factory=lambda _k: recover_client,
        retry_base_delay_seconds=0.0,
        retry_jitter_seconds=0.0,
    )

    async def _run_ok() -> list[str]:
        return [c async for c in llm_ok.generate_reply_stream("Hi", turn_id=1)]

    assert asyncio.run(_run_ok()) == ["Namaste ", "Vikram!"]
    assert recover_client.calls == 2

    # 2. Persistent first-token stall tries at most once more (2 total calls) then raises GeminiTimeoutError.
    fail_client = _StreamSplitClient("always_hang")
    llm_fail = GeminiLLM(
        settings,
        client_factory=lambda _k: fail_client,
        retry_base_delay_seconds=0.0,
        retry_jitter_seconds=0.0,
    )

    async def _run_fail() -> list[str]:
        return [c async for c in llm_fail.generate_reply_stream("Hi", turn_id=2)]

    with pytest.raises(GeminiTimeoutError, match="first_token timeout"):
        asyncio.run(_run_fail())
    assert fail_client.calls == 2


def test_streamed_and_non_streamed_timeout_speak_fallback_instead_of_silence(
    tmp_path: Path,
) -> None:
    """When LLM times out after retry exhaustion, Sara speaks a short fallback instead of silence."""
    # Case A: Streamed path (verified adapter)
    spoken_stream: list[str] = []
    stream_router = FallbackLLMRouter(
        primary=type(
            "_TimeoutProv",
            (),
            {
                "provider_name": "gemini",
                "model_name": "gemini-3.5-flash-lite",
                "last_usage": None,
                "last_timing": None,
                "generate": lambda *_a, **_kw: None,
                "generate_stream": lambda *_a, **_kw: (_ for _ in ()).throw(
                    GeminiTimeoutError("first_token timeout")
                ),
            },
        )(),
        system_prompt="You are Sara.",
    )
    adapter = GenericRoleAdapter(
        context_data={"student_name": "Vikram"},
        context_fields=("student_name",),
        agent_name="Sara",
        require_identity_verification=True,
    )
    # Verify identity first so streaming_eligible=True
    adapter.prepare_turn("Yes, I am Vikram")

    class _TTS:
        async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
            spoken_stream.append(text)
            return TTSResult(
                samples=np.ones(160, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="hi-IN",
                duration_seconds=0.01,
            )

    class _Speaker:
        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    engine_stream = ConversationEngine(
        stream_router,
        role_adapter=adapter,
        static_503_fallback_text=app_main.GEMINI_503_FALLBACK_TEXT,
        static_timeout_fallback_text=app_main.GEMINI_TIMEOUT_FALLBACK_TEXT,
    )

    q1: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    q1.put_nowait((1, 0, "Tell me more about job opportunities"))
    q1.put_nowait(None)

    asyncio.run(
        app_main._llm_tts_worker(  # noqa: SLF001
            q1,
            stream_router,
            _TTS(),  # type: ignore[arg-type]
            _Speaker(),  # type: ignore[arg-type]
            _DummyDisplay(),  # type: ignore[arg-type]
            asyncio.Event(),
            0.0,
            "Sara",
            logging.getLogger("test_timeout_fb_stream"),
            asyncio.Event(),
            state_manager=ConversationStateManager(),
            engine=engine_stream,
        )
    )
    assert len(spoken_stream) == 1
    assert spoken_stream[0] in (
        app_main.GEMINI_TIMEOUT_FALLBACK_TEXT,
        app_main.GEMINI_TIMEOUT_FALLBACK_TEXT_HI,
    )
    assert stream_router.history == ()

    # Case B: Non-streamed path (timeout speaks short fallback line)
    spoken_nonstream: list[str] = []
    nonstream_router = FallbackLLMRouter(
        primary=type(
            "_TimeoutNonStream",
            (),
            {
                "provider_name": "gemini",
                "model_name": "gemini-3.5-flash-lite",
                "last_usage": None,
                "last_timing": None,
                "generate": lambda *_a, **_kw: _raise_timeout(),
            },
        )(),
        system_prompt="You are Sara.",
    )
    engine_nonstream = ConversationEngine(
        nonstream_router,
        static_503_fallback_text=app_main.GEMINI_503_FALLBACK_TEXT,
        static_timeout_fallback_text=app_main.GEMINI_TIMEOUT_FALLBACK_TEXT,
    )

    class _TTSNonStream:
        async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
            spoken_nonstream.append(text)
            return TTSResult(
                samples=np.ones(160, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.01,
            )

    q2: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    q2.put_nowait((1, 0, "Hello"))
    q2.put_nowait(None)

    asyncio.run(
        app_main._llm_tts_worker(  # noqa: SLF001
            q2,
            nonstream_router,
            _TTSNonStream(),  # type: ignore[arg-type]
            _Speaker(),  # type: ignore[arg-type]
            _DummyDisplay(),  # type: ignore[arg-type]
            asyncio.Event(),
            0.0,
            "Sara",
            logging.getLogger("test_timeout_fb_nonstream"),
            asyncio.Event(),
            state_manager=ConversationStateManager(),
            engine=engine_nonstream,
        )
    )
    assert spoken_nonstream == [app_main.GEMINI_TIMEOUT_FALLBACK_TEXT]
    assert nonstream_router.history == ()


async def _raise_timeout() -> Any:
    raise GeminiTimeoutError("timed out")


def _run_two_turn_loopback_reuse(
    tmp_path: Path,
    *,
    limits: Any = None,
    between_turns: Any = None,
) -> tuple[int, list[int], list[dict[str, Any] | None], list[str]]:
    """Run two Interactions stream turns against an HTTP/1.1 keep-alive loopback server."""
    conn_count = 0
    reqs_per_conn: list[int] = []

    async def _run() -> tuple[list[dict[str, Any] | None], list[str]]:
        nonlocal conn_count

        async def _handle_conn(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            nonlocal conn_count
            conn_count += 1
            c_idx = len(reqs_per_conn)
            reqs_per_conn.append(0)
            try:
                while True:
                    req_head = await reader.readuntil(b"\r\n\r\n")
                    content_len = 0
                    for hline in req_head.decode("latin1").split("\r\n"):
                        if hline.lower().startswith("content-length:"):
                            content_len = int(hline.split(":", 1)[1].strip())
                    if content_len > 0:
                        await reader.readexactly(content_len)
                    reqs_per_conn[c_idx] += 1

                    ev1 = json.dumps(
                        {
                            "event_type": "step.delta",
                            "index": 0,
                            "delta": {"type": "text", "text": "Hello!"},
                        }
                    )
                    ev2 = json.dumps(
                        {
                            "event_type": "interaction.completed",
                            "interaction": {
                                "status": "completed",
                                "usage": {
                                    "total_input_tokens": 10,
                                    "total_output_tokens": 2,
                                    "total_tokens": 12,
                                },
                            },
                        }
                    )
                    sse_body = (
                        f"data: {ev1}\n\n"
                        f"data: {ev2}\n\n"
                        "data: [DONE]\n\n"
                    ).encode("utf-8")
                    headers = (
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream\r\n"
                        f"Content-Length: {len(sse_body)}\r\n"
                        "Connection: keep-alive\r\n"
                        "\r\n"
                    ).encode("ascii")
                    writer.write(headers + sse_body)
                    await writer.drain()
            except (asyncio.IncompleteReadError, ConnectionError):
                pass
            finally:
                writer.close()

        server = await asyncio.start_server(_handle_conn, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        transport = TracingAsyncHTTPTransport(limits=limits)
        settings = _make_settings(tmp_path)
        llm = GeminiLLM(
            settings,
            client_factory=lambda key: genai.Client(
                api_key=key,
                http_options=genai_types.HttpOptions(
                    base_url=f"http://127.0.0.1:{port}",
                    retry_options=genai_types.HttpRetryOptions(attempts=1),
                    async_client_args={"transport": transport},
                ),
            ),
            max_503_retries=0,
        )
        timings: list[dict[str, Any] | None] = []
        replies: list[str] = []
        try:
            turn1 = [c async for c in llm.generate_reply_stream("First question", turn_id=1)]
            timings.append(llm.last_timing)
            replies.append("".join(turn1))

            if callable(between_turns):
                between_turns(transport)

            turn2 = [c async for c in llm.generate_reply_stream("Second question", turn_id=2)]
            timings.append(llm.last_timing)
            replies.append("".join(turn2))
        finally:
            await llm.close()
            server.close()
            await server.wait_closed()
        return timings, replies

    timings, replies = asyncio.run(_run())
    return conn_count, reqs_per_conn, timings, replies


def test_interactions_stream_drain_reuses_http_connection_and_logs_it(
    tmp_path: Path, caplog: pytest.CaptureFixture[str]
) -> None:
    """Draining trailing [DONE] after interaction.completed lets httpcore2 reuse the TCP connection across turns."""
    caplog.set_level(logging.INFO)
    conn_count, reqs_per_conn, timings, replies = _run_two_turn_loopback_reuse(tmp_path)
    assert replies == ["Hello!", "Hello!"]
    assert conn_count == 1
    assert reqs_per_conn == [2]
    assert timings[0] is not None and timings[0]["llm_connection_reused"] is False
    assert timings[1] is not None and timings[1]["llm_connection_reused"] is True
    assert "reused=False" in caplog.text
    assert "reused=True" in caplog.text


def test_gemini_keepalive_expiry_60s_reuses_connection_after_idle_gap_over_5s(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.CaptureFixture[str],
) -> None:
    """Production GeminiLLM uses 60s keepalive_expiry (preserving other limits) and reuses idle sockets >5s later."""
    import time as std_time

    import httpcore2._async.http11 as httpcore_http11

    # 1. Verify production GeminiLLM pool settings: keepalive_expiry=60s, default limits preserved.
    prod_llm = GeminiLLM(_make_settings(tmp_path))
    try:
        transport = prod_llm._client._api_client._async_httpx_client._transport  # noqa: SLF001
        pool = transport.inner._pool  # type: ignore[attr-defined]
        assert getattr(pool, "_keepalive_expiry", None) == 60.0
        assert getattr(pool, "_max_connections", None) == 100
        assert getattr(pool, "_max_keepalive_connections", None) == 20
    finally:
        asyncio.run(prod_llm.close())

    # 2. Simulate a 15-second idle gap (> 5s default) in httpcore2's HTTP/1.1 expiry clock.
    offset_s = 0.0
    real_monotonic = std_time.monotonic
    monkeypatch.setattr(
        httpcore_http11.time,
        "monotonic",
        lambda: real_monotonic() + offset_s,
    )

    def _advance_idle_15s(_tr: Any) -> None:
        nonlocal offset_s
        offset_s += 15.0

    # Baseline 5s default expires and opens a second TCP connection (reused=False).
    conn_5s, reqs_5s, timings_5s, _ = _run_two_turn_loopback_reuse(
        tmp_path,
        limits=None,
        between_turns=_advance_idle_15s,
    )
    assert conn_5s == 2
    assert reqs_5s == [1, 1]
    assert timings_5s[1] is not None and timings_5s[1]["llm_connection_reused"] is False

    # 60s keepalive_expiry keeps the socket alive across the 15s idle gap (reused=True).
    caplog.clear()
    caplog.set_level(logging.INFO)
    conn_60s, reqs_60s, timings_60s, replies_60s = _run_two_turn_loopback_reuse(
        tmp_path,
        limits=_build_gemini_http_limits(),
        between_turns=_advance_idle_15s,
    )
    assert replies_60s == ["Hello!", "Hello!"]
    assert conn_60s == 1
    assert reqs_60s == [2]
    assert timings_60s[0] is not None and timings_60s[0]["llm_connection_reused"] is False
    assert timings_60s[1] is not None and timings_60s[1]["llm_connection_reused"] is True
    assert "reused=True" in caplog.text


def test_questions_with_nahi_do_not_trigger_call_closure_and_keep_streaming_enabled(
    tmp_path: Path,
) -> None:
    """Negations inside a question in QUESTIONS_AND_CONCERNS must stay stream-eligible and open."""
    from workflows.models import PostAdmissionStage, StudentContext
    from workflows.stages import is_closing_confirmation
    from engine.post_admission_adapter import PostAdmissionContextAdapter

    # Genuine closing phrases still return True
    assert is_closing_confirmation("No") is True
    assert is_closing_confirmation("No, nothing else thank you") is True
    assert is_closing_confirmation("No questions for now") is True
    assert is_closing_confirmation("नहीं, कोई doubt नहीं है।") is True

    # Real questions/statements containing 'नहीं' / 'no' must NOT trigger CALL_CLOSURE
    q = "नहीं हो रहा, quorum नहीं है। मेरी classes कब से start होंगी?"
    assert is_closing_confirmation(q) is False
    assert is_closing_confirmation("No, I have an issue with documents?") is False
    assert is_closing_confirmation("No, tell me when my classes will start") is False

    student = StudentContext(
        student_id="CV-STU-1042",
        full_name="Aarav Sharma",
        university_name="Amity University Online",
        program_name="Online MBA",
    )
    adapter = PostAdmissionContextAdapter(student)
    adapter.prepare_turn("Yes, Aarav Sharma speaking")
    adapter._stage = PostAdmissionStage.QUESTIONS_AND_CONCERNS  # noqa: SLF001

    stub_llm = SimpleNamespace(
        generate_reply_stream=lambda *_a, **_kw: None,
        reset_conversation_history=lambda: None,
    )
    engine = ConversationEngine(stub_llm, role_adapter=adapter)
    prepared = engine.prepare_turn(q)
    assert adapter.stage == PostAdmissionStage.QUESTIONS_AND_CONCERNS
    assert engine.is_streaming_eligible(prepared) is True
    assert adapter.is_call_closed is False
