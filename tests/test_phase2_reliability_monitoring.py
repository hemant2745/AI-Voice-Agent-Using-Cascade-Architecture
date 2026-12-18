"""Phase 2 tests for fallback LLM provider, timeout failover, per-call telemetry, and DB summary."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest

import main as app_main
from config.settings import ConfigurationError, Settings, load_settings
from engine import GenericRoleAdapter
from llm import (
    FallbackLLMRouter,
    GeminiProvider,
    LLMConfigurationError,
    LLMRequest,
    LLMTimeoutError,
    OpenAICompatibleProvider,
    build_fallback_llm_provider,
)
from services.gemini_llm import GeminiLLM
from services.sarvam_tts import TTSResult
from storage import CallMode, SessionOutcome, Speaker, SQLiteCallStorage, format_call_detail


def test_openai_compatible_provider_generate_stream_and_usage() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "gpt-4.1-mini"
        assert request.headers["Authorization"] == "Bearer sk-test-fallback"
        if body.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"नमस्ते "}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"मदद बताइए।"}}]}\n\n'
                'data: {"choices":[],"usage":{"prompt_tokens":42,"completion_tokens":11,"total_tokens":53}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse.encode("utf-8"),
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Hello fallback"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            },
        )

    transport = httpx.MockTransport(_handler)
    provider = OpenAICompatibleProvider(
        provider_name="openai",
        model_name="gpt-4.1-mini",
        api_key="sk-test-fallback",
        timeout_seconds=5.0,
        client_factory=lambda t: httpx.AsyncClient(transport=transport, timeout=t),
    )

    async def _run() -> tuple[Any, str, dict[str, int] | None]:
        resp = await provider.generate(
            LLMRequest(user_text="Hi", system_instruction="Be concise", turn_id=1)
        )
        chunks = [
            c
            async for c in provider.generate_stream(
                LLMRequest(user_text="Hi", system_instruction="Be concise", turn_id=2)
            )
        ]
        usage = provider.last_usage
        await provider.close()
        return resp, "".join(chunks), usage

    resp, streamed, stream_usage = asyncio.run(_run())
    assert resp.text == "Hello fallback"
    assert resp.provider == "openai"
    assert resp.model == "gpt-4.1-mini"
    assert resp.metadata["usage"] == {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25}
    assert streamed == "नमस्ते मदद बताइए।"
    assert stream_usage == {"input_tokens": 42, "output_tokens": 11, "total_tokens": 53}


def test_disallows_gemini_2_5_flash_as_fallback_and_builds_supported_providers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "SARVAM_API_KEY=k1\n"
        "GEMINI_API_KEY=k2\n"
        "GEMINI_MODEL=gemini-3.5-flash-lite\n"
        "FALLBACK_LLM_ENABLED=true\n"
        "FALLBACK_LLM_PROVIDER=gemini\n"
        "FALLBACK_LLM_MODEL=gemini-2.5-flash\n",
        encoding="utf-8",
    )
    for k in (
        "SARVAM_API_KEY",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "FALLBACK_LLM_ENABLED",
        "FALLBACK_LLM_PROVIDER",
        "FALLBACK_LLM_MODEL",
        "FALLBACK_LLM_API_KEY",
        "FALLBACK_LLM_BASE_URL",
    ):
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k, raising=False)

    with pytest.raises(ConfigurationError, match="gemini-2.5-flash"):
        load_settings(env_path=env_file, override_env=True)

    with pytest.raises(LLMConfigurationError, match="gemini-2.5-flash"):
        build_fallback_llm_provider(
            Settings(
                sarvam_api_key="k1",
                gemini_api_key="k2",
                fallback_llm_enabled=True,
                fallback_llm_provider="gemini",
                fallback_llm_model="gemini-2.5-flash",
            )
        )

    groq_fb = build_fallback_llm_provider(
        Settings(
            sarvam_api_key="k1",
            gemini_api_key="k2",
            fallback_llm_enabled=True,
            fallback_llm_provider="groq",
            fallback_llm_model="llama-3.3-70b-versatile",
            fallback_llm_api_key="gsk-test-123",
            fallback_llm_timeout_seconds=10.0,
        )
    )
    assert isinstance(groq_fb, OpenAICompatibleProvider)
    assert groq_fb.provider_name == "groq"
    assert groq_fb._base_url == "https://api.groq.com/openai/v1"
    asyncio.run(groq_fb.close())


def test_stream_timeout_fails_over_to_fallback_and_records_telemetry() -> None:
    class _SlowPrimaryClient:
        model = "gemini-3.5-flash-lite"
        system_prompt = "Sys"
        _history: list[Any] = []
        last_usage: dict[str, int] | None = None

        async def generate_reply(self, _user_text: str, **_kw: Any) -> str:
            await asyncio.sleep(1.0)
            return "too late"

        async def generate_reply_stream(self, _user_text: str, **_kw: Any) -> AsyncIterator[str]:
            await asyncio.sleep(1.0)
            yield "too late"

    class _FastFallbackProvider:
        provider_name = "openai"
        model_name = "gpt-4.1-mini"
        last_usage = {"input_tokens": 30, "output_tokens": 8, "total_tokens": 38}

        async def generate(self, _request: LLMRequest) -> Any:
            raise AssertionError("Streaming fallback should handle this turn")

        async def generate_stream(
            self, _request: LLMRequest, *, commit_history: bool = False
        ) -> AsyncIterator[str]:
            del commit_history
            yield "Fallback "
            yield "reply works."

        async def close(self) -> None:
            return None

    primary = GeminiProvider(
        _SlowPrimaryClient(),
        provider_name="gemini",
        model_name="gemini-3.5-flash-lite",
    )
    router = FallbackLLMRouter(
        primary=primary,
        fallback=_FastFallbackProvider(),
        fallback_enabled=True,
        primary_timeout_seconds=0.05,
        fallback_timeout_seconds=5.0,
        fallback_retry_limit=0,
    )

    async def _run() -> str:
        deltas = [
            chunk
            async for chunk in router.generate_stream(
                "Haan bataiye", turn_id=1, auto_commit=True
            )
        ]
        return "".join(deltas)

    reply = asyncio.run(_run())
    assert reply == "Fallback reply works."
    tele = router.last_turn_telemetry
    assert tele is not None
    assert tele["provider"] == "openai"
    assert tele["model"] == "gpt-4.1-mini"
    assert tele["used_fallback"] is True
    assert tele["primary_error_category"] == "timeout"
    assert tele["usage"] == {"input_tokens": 30, "output_tokens": 8, "total_tokens": 38}


def test_gemini_llm_extracts_usage_from_interaction_and_stream() -> None:
    fake_interaction = SimpleNamespace(
        output_text="Namaste!",
        usage=SimpleNamespace(
            total_input_tokens=110,
            total_output_tokens=15,
            total_tokens=125,
            total_cached_tokens=0,
            total_thought_tokens=2,
        ),
    )

    class _FakeInteractions:
        async def create(self, **kwargs: Any) -> Any:
            if kwargs.get("stream"):
                async def _sse() -> AsyncIterator[Any]:
                    yield SimpleNamespace(
                        event_type="step.delta",
                        delta=SimpleNamespace(type="text", text="Streamed "),
                    )
                    yield SimpleNamespace(
                        event_type="step.delta",
                        delta=SimpleNamespace(type="text", text="reply."),
                    )
                    yield SimpleNamespace(
                        event_type="interaction.completed",
                        interaction=SimpleNamespace(
                            status="completed",
                            usage=SimpleNamespace(
                                total_input_tokens=150,
                                total_output_tokens=20,
                                total_tokens=170,
                            ),
                        ),
                    )

                return _sse()
            return fake_interaction

    fake_client = SimpleNamespace(aio=SimpleNamespace(interactions=_FakeInteractions()))
    prompt_path = Path(__file__).resolve().parent.parent / "prompts" / "creator_club_system_prompt.txt"
    settings = Settings(
        sarvam_api_key="k1",
        gemini_api_key="k2",
        sara_system_prompt_path=prompt_path,
        agent_prompt_path=prompt_path,
    )
    llm = GeminiLLM(settings, system_prompt="Sys", client_factory=lambda _k: fake_client)

    async def _run() -> tuple[str | None, dict[str, int] | None, str, dict[str, int] | None]:
        non_stream = await llm.generate_reply("Hello", turn_id=1)
        u1 = llm.last_usage
        chunks = [c async for c in llm.generate_reply_stream("Next", turn_id=2)]
        u2 = llm.last_usage
        return non_stream, u1, "".join(chunks), u2

    r1, u1, r2, u2 = asyncio.run(_run())
    assert r1 == "Namaste!"
    assert u1 == {"input_tokens": 110, "output_tokens": 15, "total_tokens": 125, "thought_tokens": 2}
    assert r2 == "Streamed reply."
    assert u2 == {"input_tokens": 150, "output_tokens": 20, "total_tokens": 170}


def test_call_telemetry_and_conversation_summary_saved_to_sqlite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    prompt_path = tmp_path / "sys.txt"
    prompt_path.write_text("You are Sara.", encoding="utf-8")
    summary_prompt_path = tmp_path / "sum.txt"
    summary_prompt_path.write_text(
        "Return JSON with conversation_summary, key_points, follow_up_required, follow_up_details, details.",
        encoding="utf-8",
    )
    db_path = tmp_path / "calls.db"
    export_dir = tmp_path / "exports"

    settings = Settings(
        sarvam_api_key="s-key",
        gemini_api_key="g-key",
        gemini_model="gemini-3.5-flash-lite",
        primary_llm_provider="gemini",
        primary_llm_model="gemini-3.5-flash-lite",
        agent_id="test_agent",
        agent_name="Sara",
        agent_prompt_path=prompt_path,
        sara_system_prompt_path=prompt_path,
        agent_summary_prompt_path=summary_prompt_path,
        agent_summary_schema="generic",
        agent_role_adapter="generic",
        agent_context_fields=("student_name",),
        agent_runtime_metadata={"student_name": "Aarav Sharma"},
        tts_post_playback_delay_seconds=0.0,
    )

    class _FakeMic:
        def __init__(self, **_kw: Any) -> None:
            self.capture_sample_rate = 16000
            self.capture_channels = 1
            self.needs_resampling = False
            self.device_name = "FakeMic"
            self.stream_error = None
            self.is_active = True

        def resolve_device(self) -> Any:
            return SimpleNamespace(index=0, name="FakeMic", is_default=False)

        def start(self, _loop: Any) -> asyncio.Queue[bytes | None]:
            return asyncio.Queue()

        def close(self) -> None:
            return None

    class _FakeTTS:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self._settings = settings

        async def synthesize(
            self, text: str, *, turn_id: int | None = None, language_code: str = "en-IN"
        ) -> TTSResult:
            del turn_id
            return TTSResult(
                samples=np.zeros(400, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code=language_code,
                duration_seconds=0.025,
                chars_synthesized=len(text.strip()),
                cache_hit=(text.strip() == "Cached."),
            )

        async def synthesize_stream(
            self, text: str, *, turn_id: int | None = None, language_code: str = "en-IN"
        ) -> AsyncIterator[TTSResult]:
            yield await self.synthesize(text, turn_id=turn_id, language_code=language_code)

        async def close(self) -> None:
            return None

    class _FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(interrupted=False)

        async def play_stream(self, chunks: AsyncIterator[Any], **_kw: Any) -> Any:
            async for _c in chunks:
                pass
            return SimpleNamespace(interrupted=False)

        def stop(self) -> None:
            return None

    class _FakeLLM:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.last_usage: dict[str, int] | None = None
            self._history: list[Any] = []

        async def generate_reply(
            self, _text: str, *, system_instruction: str | None = None, **_kw: Any
        ) -> str:
            if "conversation_summary" in (system_instruction or ""):
                self.last_usage = {"input_tokens": 90, "output_tokens": 30, "total_tokens": 120}
                return json.dumps(
                    {
                        "conversation_summary": "Verified Aarav Sharma and answered onboarding question.",
                        "key_points": ["Confirmed Aarav Sharma"],
                        "follow_up_required": False,
                        "follow_up_details": None,
                        "details": {"identity_status": "verified", "call_outcome": "completed"},
                    }
                )
            self.last_usage = {"input_tokens": 80, "output_tokens": 12, "total_tokens": 92}
            return "Cached."

        async def generate_reply_stream(self, _text: str, **_kw: Any) -> AsyncIterator[str]:
            self.last_usage = {"input_tokens": 80, "output_tokens": 12, "total_tokens": 92}
            yield "Cached."

        def reset_conversation_history(self) -> None:
            self._history.clear()

        def clear_history(self) -> None:
            self._history.clear()

        async def close(self) -> None:
            return None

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
        from services.sarvam_stt import TranscriptEvent

        stream_ready_event.set()
        await asyncio.sleep(0.05)
        display.handle_event(
            TranscriptEvent(
                kind="final",
                text="Yes, I am Aarav Sharma, tell me more.",
                language="en-IN",
                utterance_idx=1,
            )
        )
        await asyncio.sleep(0.15)
        stop_event.set()

    monkeypatch.setattr(app_main, "MicrophoneInput", _FakeMic)
    monkeypatch.setattr(app_main, "SarvamTTS", _FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)
    monkeypatch.setattr(app_main, "GeminiLLM", _FakeLLM)
    monkeypatch.setattr(app_main, "_run_streaming_session", _fake_stream)
    monkeypatch.setattr(app_main, "DEFAULT_EXPORT_DIR", export_dir)

    storage = SQLiteCallStorage(db_path)
    adapter = GenericRoleAdapter(
        context_data={"student_name": "Aarav Sharma"},
        context_fields=("student_name",),
        opening_greeting="Hello {student_name}!",
    )

    test_logger = logging.getLogger("test.phase2.telemetry")
    with caplog.at_level(logging.INFO, logger="test.phase2.telemetry"):
        exit_code = asyncio.run(
            app_main.run_realtime_stt(
                settings,
                test_logger,
                role_adapter=adapter,
                storage=storage,
            )
        )
    assert exit_code == 0

    turn_events = [
        json.loads(r.message)
        for r in caplog.records
        if '"event": "turn_latency"' in r.message
    ]
    call_events = [
        json.loads(r.message)
        for r in caplog.records
        if '"event": "call_telemetry"' in r.message
    ]
    assert len(turn_events) == 1
    assert turn_events[0]["llm_provider"] == "gemini"
    assert turn_events[0]["llm_model"] == "gemini-3.5-flash-lite"
    assert turn_events[0]["input_tokens"] == 80
    assert turn_events[0]["output_tokens"] == 12
    assert turn_events[0]["total_tokens"] == 92
    assert turn_events[0]["tts_chars"] == len("Cached.")
    assert turn_events[0]["tts_billed_chars"] == 0

    assert len(call_events) == 1
    ce = call_events[0]
    assert ce["turns"] == 1
    assert ce["llm_models_used"] == ["gemini:gemini-3.5-flash-lite"]
    assert ce["input_tokens"] == 80
    assert ce["output_tokens"] == 12
    assert ce["total_tokens"] == 92
    assert ce["tts_chars"] == len("Hello Aarav Sharma!") + len("Cached.")
    assert ce["tts_billed_chars"] == len("Hello Aarav Sharma!")

    async def _check_db() -> tuple[Any, list[Any]]:
        verify_db = SQLiteCallStorage(db_path)
        await verify_db.initialize()
        sessions = await verify_db.list_sessions(limit=5)
        msgs = await verify_db.get_messages(sessions[0].session_id) if sessions else []
        await verify_db.close()
        return sessions[0], msgs

    saved_session, saved_msgs = asyncio.run(_check_db())
    assert saved_session.conversation_summary == "Verified Aarav Sharma and answered onboarding question."
    detail = format_call_detail(saved_session, saved_msgs)
    assert "Summary          : Verified Aarav Sharma and answered onboarding question." in detail
