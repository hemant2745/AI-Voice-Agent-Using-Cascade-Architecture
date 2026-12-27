"""Focused offline tests for Phase 2 Gemini prewarm, sub-stage telemetry, backchannel arbitration, and Stage 3 routing."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import time
import wave
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import main as app_main
from audio.speaker import PlaybackResult
from config.settings import BASE_DIR, Settings
from conversation.barge_in import SentenceAwareBargeInController
from conversation.state import ConversationState, ConversationStateManager
from engine import ConversationEngine, GenericRoleAdapter
from llm import FallbackLLMRouter, GeminiProvider
from runtime.call_loop import (
    TurnLatencyMetrics,
    _build_startup_prewarm_phrases,
    _populate_llm_turn_metrics,
    _split_tts_sentences,
)
from services.gemini_llm import GeminiLLM
from services.sarvam_tts import SarvamTTS, TTSResult


def _base_settings(tmp_path: Path, **overrides: Any) -> Settings:
    prompt_file = tmp_path / "prompt.txt"
    if not prompt_file.exists():
        prompt_file.write_text("You are Sara.", encoding="utf-8")
    kwargs: dict[str, Any] = {
        "sarvam_api_key": "s-test",
        "gemini_api_key": "g-test",
        "gemini_model": "gemini-3.5-flash-lite",
        "sara_system_prompt_path": prompt_file,
        "agent_prompt_path": prompt_file,
        "log_dir": tmp_path,
    }
    kwargs.update(overrides)
    return Settings(**kwargs)


def _make_wav_b64(*, sample_rate: int = 22050, frames: int = 220) -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.full(frames, 120, dtype="<i2").tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# 1. Gemini Prewarm Delegation Tests
# ---------------------------------------------------------------------------


def test_router_and_provider_prewarm_delegate_to_gemini_llm_with_zero_tokens(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """FallbackLLMRouter.prewarm -> GeminiProvider.prewarm -> GeminiLLM.prewarm executes HEAD cleanly."""
    caplog.set_level(logging.INFO)
    head_urls: list[str] = []
    interaction_calls: list[Any] = []

    async def _fake_head(url: str) -> Any:
        head_urls.append(url)
        return SimpleNamespace(status_code=404)

    fake_genai = SimpleNamespace(
        _api_client=SimpleNamespace(_async_httpx_client=SimpleNamespace(head=_fake_head)),
        aio=SimpleNamespace(
            interactions=SimpleNamespace(
                create=lambda **kw: interaction_calls.append(kw)
            )
        ),
    )
    settings = _base_settings(tmp_path)
    llm = GeminiLLM(settings, client_factory=lambda _k: fake_genai)
    provider = GeminiProvider(llm, provider_name="gemini", model_name="gemini-3.5-flash-lite")
    router = FallbackLLMRouter(primary=provider, system_prompt="You are Sara.")

    ok = asyncio.run(router.prewarm())
    assert ok is True
    assert head_urls == ["https://generativelanguage.googleapis.com"]
    assert interaction_calls == []
    assert any("Gemini connection prewarm completed" in rec.message for rec in caplog.records)
    assert any("LLM router prewarm completed" in rec.message for rec in caplog.records)


def test_prewarm_timeout_and_failure_never_block_or_raise(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Prewarm failures and timeouts log warnings cleanly without raising or blocking startup."""
    caplog.set_level(logging.WARNING)

    async def _failing_head(_url: str) -> Any:
        raise OSError("network unreachable")

    fake_fail_genai = SimpleNamespace(
        _api_client=SimpleNamespace(_async_httpx_client=SimpleNamespace(head=_failing_head))
    )
    llm_fail = GeminiLLM(_base_settings(tmp_path), client_factory=lambda _k: fake_fail_genai)
    router_fail = FallbackLLMRouter(
        primary=GeminiProvider(llm_fail), system_prompt="You are Sara."
    )
    assert asyncio.run(router_fail.prewarm()) is False

    # Slow provider-level prewarm exceeding asyncio.wait_for fails gracefully inside router.prewarm
    class _HangingPrimary:
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

        async def generate(self, _req: Any) -> Any:
            raise AssertionError("not used")

        async def prewarm(self) -> bool:
            await asyncio.sleep(5.0)
            return True

        async def close(self) -> None:
            return None

    router_slow = FallbackLLMRouter(primary=_HangingPrimary(), system_prompt="Sys")  # type: ignore[arg-type]

    async def _run_bounded() -> bool:
        return await asyncio.wait_for(router_slow.prewarm(), timeout=4.0)

    # Override internal wait_for target slightly via GeminiLLM error branch & test short provider fail
    class _FastFailPrimary:
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

        async def generate(self, _req: Any) -> Any:
            raise AssertionError("not used")

        async def prewarm(self) -> bool:
            raise asyncio.TimeoutError("simulated 3s timeout")

        async def close(self) -> None:
            return None

    router_timeout = FallbackLLMRouter(primary=_FastFailPrimary(), system_prompt="Sys")  # type: ignore[arg-type]
    assert asyncio.run(router_timeout.prewarm()) is False
    assert any("prewarm failed" in rec.message.lower() for rec in caplog.records)
    del _run_bounded


# ---------------------------------------------------------------------------
# 2. LLM Sub-Stage Telemetry Tests
# ---------------------------------------------------------------------------


def test_llm_substage_telemetry_separates_sse_from_first_token_without_double_counting(
    tmp_path: Path,
) -> None:
    """Sub-stage timestamps stay strictly ordered and separate SSE arrival, text delta, splitting, and tokens."""

    class _DelayedSSEResponse:
        def __init__(self) -> None:
            self._idx = 0

        def __aiter__(self) -> _DelayedSSEResponse:
            return self

        async def __anext__(self) -> Any:
            if self._idx == 0:
                self._idx += 1
                await asyncio.sleep(0.04)
                # Non-text SSE event arrives before the first text token!
                return SimpleNamespace(event_type="interaction.status_update", status="in_progress")
            if self._idx == 1:
                self._idx += 1
                await asyncio.sleep(0.045)
                return SimpleNamespace(
                    event_type="step.delta",
                    delta=SimpleNamespace(type="text", text="Namaste Vikram ji, "),
                )
            if self._idx == 2:
                self._idx += 1
                await asyncio.sleep(0.04)
                return SimpleNamespace(
                    event_type="step.delta",
                    delta=SimpleNamespace(type="text", text="kaise hain aap? "),
                )
            if self._idx == 3:
                self._idx += 1
                return SimpleNamespace(
                    event_type="interaction.completed",
                    interaction=SimpleNamespace(
                        status="completed",
                        usage=SimpleNamespace(
                            total_input_tokens=1200,
                            total_output_tokens=18,
                            total_tokens=1218,
                            total_thought_tokens=7,
                            total_cached_tokens=640,
                        ),
                    ),
                )
            raise StopAsyncIteration

        async def aclose(self) -> None:
            return None

    async def _create_stream(**_kw: Any) -> _DelayedSSEResponse:
        await asyncio.sleep(0.045)  # HTTP POST + headers latency
        return _DelayedSSEResponse()

    fake_genai = SimpleNamespace(
        aio=SimpleNamespace(interactions=SimpleNamespace(create=_create_stream))
    )
    settings = _base_settings(tmp_path)
    llm = GeminiLLM(settings, client_factory=lambda _k: fake_genai)
    provider = GeminiProvider(llm, provider_name="gemini", model_name="gemini-3.5-flash-lite")
    router = FallbackLLMRouter(primary=provider, system_prompt="You are Sara.")
    engine = ConversationEngine(router)

    class _SimpleTTS:
        async def synthesize_stream(self, text: str, **_kw: Any) -> AsyncIterator[TTSResult]:
            yield TTSResult(
                samples=np.full(160, 10, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="hi-IN",
                duration_seconds=0.01,
                chars_synthesized=len(text),
            )

    class _SimpleSpeaker:
        def stop(self) -> None:
            return None

        async def play_stream(self, chunks: Any, **_kw: Any) -> PlaybackResult:
            async for _c in chunks:
                pass
            now = time.perf_counter()
            return PlaybackResult(
                duration_seconds=0.02,
                started_at_perf=now,
                completed_at_perf=now + 0.02,
                playback_wall_ms=20.0,
            )

    async def _run() -> TurnLatencyMetrics:
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        sm.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
        playback_active = asyncio.Event()
        prepared = engine.prepare_turn("Hi")
        metrics = TurnLatencyMetrics(
            turn_id=1,
            streaming_used=True,
            t_stt_final=time.perf_counter(),
        )
        _, ok, interrupted = await app_main._speak_tts_stream(  # noqa: SLF001
            engine,
            prepared,
            turn_id=1,
            gen_id=sm.generation_id,
            tts=_SimpleTTS(),  # type: ignore[arg-type]
            speaker=_SimpleSpeaker(),  # type: ignore[arg-type]
            display=app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test_p2_tele")),  # noqa: SLF001
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_p2_tele"),
            latency_metrics=metrics,
        )
        assert ok is True and interrupted is False
        _populate_llm_turn_metrics(metrics, gemini=router, used_forced_reply=False)
        return metrics

    m = asyncio.run(_run())
    assert m.t_llm_request is not None
    assert m.t_llm_lock_acquired is not None
    assert m.t_llm_http_headers is not None
    assert m.t_llm_first_sse is not None
    assert m.t_llm_first_token is not None
    assert m.t_llm_first_sentence is not None
    assert m.t_tts_request is not None
    assert (
        m.t_llm_request
        <= m.t_llm_lock_acquired
        <= m.t_llm_http_headers
        <= m.t_llm_first_sse
        < m.t_llm_first_token
        <= m.t_llm_first_sentence
        <= m.t_tts_request
    )
    assert m.llm_lock_wait_ms is not None and m.llm_lock_wait_ms >= 0.0
    assert m.llm_http_headers_ms is not None and m.llm_http_headers_ms >= 25.0
    assert m.llm_first_sse_ms is not None and m.llm_first_sse_ms >= 20.0
    assert m.llm_ttft_ms is not None and m.llm_ttft_ms > (m.llm_http_headers_ms + m.llm_first_sse_ms)
    assert m.llm_sentence_split_ms is not None and m.llm_sentence_split_ms >= 20.0
    assert m.llm_thought_tokens == 7
    assert m.llm_cached_tokens == 640

    log_dict = m.to_log_dict()
    for key in (
        "llm_lock_wait_ms",
        "llm_http_headers_ms",
        "llm_first_sse_ms",
        "llm_ttft_ms",
        "llm_sentence_split_ms",
        "llm_thought_tokens",
        "llm_cached_tokens",
        "first_sentence_ms",
        "total_turn_ms",
    ):
        assert key in log_dict and log_dict[key] is not None


def test_missing_substage_timestamps_stay_null_never_zero() -> None:
    """Missing timestamps remain None (JSON null) instead of fabricated zeros."""
    m = TurnLatencyMetrics(turn_id=2, used_forced_reply=True, t_stt_final=time.perf_counter())
    _populate_llm_turn_metrics(m, gemini=object(), used_forced_reply=True)
    log_dict = m.to_log_dict()
    assert log_dict["llm_lock_wait_ms"] is None
    assert log_dict["llm_http_headers_ms"] is None
    assert log_dict["llm_first_sse_ms"] is None
    assert log_dict["llm_ttft_ms"] is None
    assert log_dict["llm_sentence_split_ms"] is None
    assert log_dict["llm_thought_tokens"] is None
    assert log_dict["llm_cached_tokens"] is None
    assert json.loads(json.dumps(log_dict))["llm_http_headers_ms"] is None


# ---------------------------------------------------------------------------
# 3. Backchannel Speaker Lock Arbitration Tests
# ---------------------------------------------------------------------------


class _ArbitrationSpeaker:
    """Mock speaker enforcing single active output stream + cooperative should_continue polling."""

    def __init__(self, *, block_ms: float = 0.015) -> None:
        self._block_ms = block_ms
        self._lock = asyncio.Lock()
        self.concurrent_writes = 0
        self.active_writers = 0
        self.played_tags: list[str] = []
        self.interrupted_tags: list[str] = []
        self.is_playing = False
        self.current_playback_rms = 300.0
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    async def play(
        self,
        samples: np.ndarray,
        _sr: int,
        _ch: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Any = None,
    ) -> PlaybackResult:
        del turn_id
        tag = f"play:{int(samples[0])}"
        async with self._lock:
            self._stop = False
            self.active_writers += 1
            if self.active_writers > 1:
                self.concurrent_writes += 1
            self.is_playing = True
            started = time.perf_counter()
            interrupted = False
            try:
                for _ in range(10):
                    if self._stop or (should_continue is not None and not should_continue()):
                        interrupted = True
                        break
                    await asyncio.sleep(self._block_ms)
                if interrupted:
                    self.interrupted_tags.append(tag)
                else:
                    self.played_tags.append(tag)
                ended = time.perf_counter()
                return PlaybackResult(
                    duration_seconds=max(0.0, ended - started),
                    interrupted=interrupted,
                    started_at_perf=started,
                    completed_at_perf=ended,
                    playback_wall_ms=round((ended - started) * 1000.0, 2),
                )
            finally:
                self.is_playing = False
                self.active_writers -= 1

    async def play_stream(
        self,
        chunks: Any,
        *,
        turn_id: int | None = None,
        should_continue: Any = None,
    ) -> PlaybackResult:
        del turn_id
        first = None
        async for candidate in chunks:
            first = candidate
            break
        if first is None:
            return PlaybackResult(duration_seconds=0.0, interrupted=False)
        return await self.play(
            first.samples,
            first.sample_rate,
            first.channels,
            should_continue=should_continue,
        )


class _BackchannelCapableTTS:
    def __init__(self, *, synth_delay_s: float = 0.0) -> None:
        self._synth_delay_s = synth_delay_s
        self.bc_fetches = 0

    def get_cached_backchannel(self, *, language_code: str | None = None) -> TTSResult:
        del language_code
        self.bc_fetches += 1
        return TTSResult(
            samples=np.full(160, 99, dtype=np.int16),  # tag play:99
            sample_rate=16000,
            channels=1,
            language_code="hi-IN",
            duration_seconds=0.15,
        )

    async def synthesize_stream(self, text: str, **_kw: Any) -> AsyncIterator[TTSResult]:
        if self._synth_delay_s > 0:
            await asyncio.sleep(self._synth_delay_s)
        yield TTSResult(
            samples=np.full(160, 7, dtype=np.int16),  # tag play:7
            sample_rate=16000,
            channels=1,
            language_code="hi-IN",
            duration_seconds=0.15,
            chars_synthesized=len(text),
        )


def test_backchannel_yields_when_sentence0_ready_before_and_during_scheduling() -> None:
    """Sentence 0 arriving before backchannel delay skips backchannel without lock contention."""

    class _FastLLM:
        async def generate_stream(self, _u: str, **_kw: Any) -> Any:
            await asyncio.sleep(0.01)
            yield "First real sentence ready quickly. "

        async def commit_streamed_turn(self, _u: str, _a: str, **_kw: Any) -> bool:
            return True

    async def _run() -> tuple[_ArbitrationSpeaker, _BackchannelCapableTTS]:
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        sm.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
        playback_active = asyncio.Event()
        speaker = _ArbitrationSpeaker()
        tts = _BackchannelCapableTTS()
        engine = ConversationEngine(_FastLLM(), is_generation_current=sm.is_generation_current)
        prepared = engine.prepare_turn("Hi")
        metrics = TurnLatencyMetrics(turn_id=1, streaming_used=True, t_stt_final=time.perf_counter())
        _, ok, interrupted = await app_main._speak_tts_stream(  # noqa: SLF001
            engine,
            prepared,
            turn_id=1,
            gen_id=sm.generation_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test_bc_fast")),  # noqa: SLF001
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_bc_fast"),
            latency_metrics=metrics,
            backchannel_delay_seconds=0.08,
        )
        assert ok is True and interrupted is False
        assert playback_active.is_set() is False
        assert speaker._lock.locked() is False
        return speaker, tts

    speaker, tts = asyncio.run(_run())
    assert speaker.played_tags == ["play:7"]
    assert speaker.concurrent_writes == 0
    assert tts.bc_fetches == 0


def test_backchannel_already_playing_yields_immediately_when_sentence0_arrives_no_concurrent_writes() -> None:
    """When backchannel is mid-clip, Sentence 0 stops it cleanly, frees lock, and plays without overlap."""

    class _MediumSlowLLM:
        async def generate_stream(self, _u: str, **_kw: Any) -> Any:
            await asyncio.sleep(0.08)  # slower than backchannel delay (0.02s)
            yield "Real answer ready now! "

        async def commit_streamed_turn(self, _u: str, _a: str, **_kw: Any) -> bool:
            return True

    async def _run() -> _ArbitrationSpeaker:
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        sm.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
        playback_active = asyncio.Event()
        speaker = _ArbitrationSpeaker(block_ms=0.02)
        tts = _BackchannelCapableTTS()
        engine = ConversationEngine(_MediumSlowLLM(), is_generation_current=sm.is_generation_current)
        prepared = engine.prepare_turn("Hi")
        metrics = TurnLatencyMetrics(turn_id=1, streaming_used=True, t_stt_final=time.perf_counter())
        _, ok, interrupted = await app_main._speak_tts_stream(  # noqa: SLF001
            engine,
            prepared,
            turn_id=1,
            gen_id=sm.generation_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test_bc_preempt")),  # noqa: SLF001
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_bc_preempt"),
            latency_metrics=metrics,
            backchannel_delay_seconds=0.02,
        )
        assert ok is True and interrupted is False
        assert playback_active.is_set() is False
        assert speaker._lock.locked() is False
        return speaker

    speaker = asyncio.run(_run())
    assert speaker.concurrent_writes == 0
    assert speaker.interrupted_tags == ["play:99"]
    assert speaker.played_tags == ["play:7"]


def test_barge_in_during_backchannel_releases_locks_and_stops_cleanly() -> None:
    """User barge-in while backchannel is playing stops playback cleanly with zero deadlocks."""

    class _VerySlowLLM:
        async def generate_stream(self, _u: str, **_kw: Any) -> Any:
            await asyncio.sleep(0.30)
            yield "Should not play after barge-in."

        async def commit_streamed_turn(self, _u: str, _a: str, **_kw: Any) -> bool:
            return True

    async def _run() -> _ArbitrationSpeaker:
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        sm.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
        playback_active = asyncio.Event()
        speaker = _ArbitrationSpeaker(block_ms=0.015)
        tts = _BackchannelCapableTTS()
        ctrl = SentenceAwareBargeInController()
        engine = ConversationEngine(_VerySlowLLM(), is_generation_current=sm.is_generation_current)
        prepared = engine.prepare_turn("Hi")
        metrics = TurnLatencyMetrics(turn_id=1, streaming_used=True, t_stt_final=time.perf_counter())

        async def _trigger_barge_in() -> None:
            await asyncio.sleep(0.05)
            ctrl.on_transcript_event(
                kind="final",
                text="Wait ek minute, mujhe ek doubt poochna hai please.",
                utterance_idx=1,
                playback_active=True,
            )
            sm.interrupt(reason="user barge-in")
            speaker.stop()

        barge_task = asyncio.create_task(_trigger_barge_in())
        _, ok, interrupted = await app_main._speak_tts_stream(  # noqa: SLF001
            engine,
            prepared,
            turn_id=1,
            gen_id=sm.generation_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test_bc_barge")),  # noqa: SLF001
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_bc_barge"),
            latency_metrics=metrics,
            barge_in_controller=ctrl,
            backchannel_delay_seconds=0.01,
        )
        await barge_task
        assert ok is False and interrupted is True
        assert playback_active.is_set() is False
        assert speaker._lock.locked() is False
        return speaker

    speaker = asyncio.run(_run())
    assert speaker.concurrent_writes == 0
    assert speaker.played_tags == []


# ---------------------------------------------------------------------------
# 4. Stage 3 Deterministic Routing & Prewarm Cache Tests
# ---------------------------------------------------------------------------


def _new_btech_adapter(tmp_path: Path, extra_ctx: dict[str, Any] | None = None) -> GenericRoleAdapter:
    loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "btech_qualification"]),
        base_settings=_base_settings(tmp_path),
    )
    data = dict(loaded.settings.agent_runtime_metadata)
    data["student_name"] = "Vikram Patel"
    if extra_ctx:
        data.update(extra_ctx)
    return GenericRoleAdapter(
        context_data=data,
        context_fields=loaded.profile.context_fields,
        close_on=loaded.profile.close_on,
        opening_greeting=loaded.settings.agent_opening_greeting,
        fallback_opening_greeting=loaded.settings.agent_fallback_opening_greeting,
        agent_name=loaded.settings.agent_name,
        mode_label=loaded.profile.mode_label,
        stage_1b_fast_reply=data.get("stage_1b_fast_reply"),
        stage_2_fast_reply=data.get("stage_2_fast_reply"),
        stage_3_fast_reply=data.get("stage_3_fast_reply"),
    )


@pytest.mark.parametrize(
    "affirmative",
    [
        "हाँ",
        "जी हाँ",
        "जी हाँ, लेना चाहूँगा।",
        "Yes",
        "Yes, I am interested.",
        "हाँ, मैं लेना चाहूँगा ये session।",
        "हाँ, मैं लेना चाहूँगा free session।",
        "हाँ, मैं लेना चाहूँगा free से sir।",
        "जी हाँ, लेना चाहूँगा ये free session।",
        "हाँ, mentorship session लेना चाहूँगा।",
        "Yes, I am interested in this session.",
        "हाँ, interested हूँ।",
        "बिल्कुल, लेना चाहूँगा।",
    ],
)
def test_stage3_pure_affirmative_routes_deterministically_with_exact_text(
    tmp_path: Path, affirmative: str
) -> None:
    """Explicit pure Stage 2 agreement routes deterministically with exact Stage 3 diploma question."""
    adapter = _new_btech_adapter(tmp_path)
    llm_calls: list[str] = []

    class _NoCallLLM:
        async def generate_reply(self, user_text: str, **_kw: Any) -> str:
            llm_calls.append(user_text)
            return "unexpected"

    engine = ConversationEngine(_NoCallLLM(), role_adapter=adapter)
    p1 = adapter.prepare_turn("जी मैं Vikram Patel बात कर रहा हूँ।")
    assert p1.forced_reply == adapter._stage_1b_fast_reply  # noqa: SLF001
    p2 = adapter.prepare_turn("जी बताइए।")
    assert p2.forced_reply == adapter._stage_2_fast_reply  # noqa: SLF001
    p3 = engine.prepare_turn(affirmative)
    assert (
        p3.forced_reply
        == "बहुत बढ़िया! चलिए, आपकी profile के बारे में कुछ छोटी-छोटी details समझ लेते हैं। क्या आपने अपना diploma complete कर लिया है?"
    )
    gen3 = asyncio.run(engine.generate_and_evaluate(p3, turn_id=3, generation_id=0))
    assert gen3 is not None and gen3.used_forced_reply is True
    assert llm_calls == []

    # Next turn must never re-fire stage_3_fast_reply
    p4 = adapter.prepare_turn("हाँ")
    assert p4.forced_reply is None

    # Wrong person must lock down and never receive stage_3_fast_reply
    wrong_adapter = _new_btech_adapter(tmp_path)
    wp = wrong_adapter.prepare_turn("Wrong number, Vikram nahi rehta yahan.")
    assert wp.wrong_person_detected is True
    assert wrong_adapter.prepare_turn(affirmative).forced_reply != adapter._stage_3_fast_reply  # noqa: SLF001


@pytest.mark.parametrize(
    "llm_required_reply",
    [
        "हाँ, लेकिन fees क्या है?",
        "हाँ लेकिन ये session कितने बजे होगा?",
        "हाँ, लेकिन fees कितनी है?",
        "हाँ, मैंने mechanical diploma किया है।",
        "हाँ, मैंने diploma mechanical में किया है।",
        "हाँ, मैं job करता हूँ और दो साल का experience है।",
        "अभी busy हूँ, बाद में बात करना।",
        "शायद, पहले details बताइए।",
        "हाँ, लेकिन मुझे पहले जानकारी चाहिए।",
        "शायद",
        "अभी sure नहीं हूँ।",
        "Yes, I am working with 2 years experience.",
        "Haan, mera career goal software engineer banna hai.",
        "Yes please, evening 6 PM callback works.",
        "हाँ, लेना चाहूँगा ये session और मुझे मेरे दोस्त के बारे में भी पूछना है।",
    ],
)
def test_stage3_questions_hesitations_and_combined_info_route_through_gemini(
    tmp_path: Path, llm_required_reply: str
) -> None:
    """Questions, hesitations, objections, and combined info must bypass stage_3_fast_reply."""
    adapter = _new_btech_adapter(tmp_path)
    assert adapter.prepare_turn("Haan main Vikram Patel bol raha hoon").forced_reply is not None
    assert adapter.prepare_turn("Haan bataiye").forced_reply is not None
    p = adapter.prepare_turn(llm_required_reply)
    assert p.forced_reply is None


def test_stage3_never_repeats_when_diploma_already_answered_earlier_or_in_resume_stage(
    tmp_path: Path,
) -> None:
    """Already volunteered diploma details or stage_3 resume stage prevent Stage 3 fast reply."""
    # Case A: Student volunteered diploma answer during Stage 2 agreement turn, followed by "Yes"
    adapter_a = _new_btech_adapter(tmp_path)
    adapter_a.prepare_turn("Haan main Vikram Patel bol raha hoon")
    adapter_a.prepare_turn("Haan bataiye")
    p_vol = adapter_a.prepare_turn("Haan, maine mechanical diploma complete kar liya hai")
    assert p_vol.forced_reply is None
    assert adapter_a.prepare_turn("Yes").forced_reply is None

    # Case B: Resuming call where last_completed_stage already passed Stage 2
    adapter_b = _new_btech_adapter(tmp_path, {"last_completed_stage": "stage_3_diploma_completed"})
    adapter_b.prepare_turn("Haan main Vikram Patel bol raha hoon")
    adapter_b.prepare_turn("Haan bataiye")
    assert adapter_b.prepare_turn("हाँ").forced_reply is None


def test_stage3_fast_reply_prewarm_cache_keys_match_runtime_exactly(
    tmp_path: Path,
) -> None:
    """btech_qualification stage_3_fast_reply hits TTS prewarm cache cleanly with 0 billed chars."""
    loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "btech_qualification"]),
        base_settings=_base_settings(tmp_path),
    )
    meta = dict(loaded.settings.agent_runtime_metadata)
    s3_reply = meta["stage_3_fast_reply"]
    phrases = _build_startup_prewarm_phrases(
        opening_greeting=loaded.settings.agent_opening_greeting,
        split_opening=False,
        runtime_metadata=meta,
    )
    for chunk in _split_tts_sentences(s3_reply):
        assert chunk in phrases

    wav_b64 = _make_wav_b64()
    rest_calls: list[str] = []

    class _CountingRestTTS:
        async def convert(self, **kwargs: Any) -> Any:
            rest_calls.append(kwargs["text"])
            return SimpleNamespace(request_id="req-s3", audios=[wav_b64])

    tts = SarvamTTS(
        loaded.settings,
        client_factory=lambda _k: SimpleNamespace(text_to_speech=_CountingRestTTS()),
    )

    class _FastSpeaker:
        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> PlaybackResult:
            now = time.perf_counter()
            return PlaybackResult(
                duration_seconds=0.01,
                started_at_perf=now,
                completed_at_perf=now + 0.01,
                playback_wall_ms=10.0,
            )

    async def _run() -> TurnLatencyMetrics:
        await tts.prewarm(phrases)
        calls_before = len(rest_calls)
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        ctrl = SentenceAwareBargeInController()
        metrics = TurnLatencyMetrics(turn_id=3, used_forced_reply=True, t_stt_final=time.perf_counter())
        ok, interrupted = await app_main._speak_tts_text(  # noqa: SLF001
            s3_reply,
            turn_id=3,
            gen_id=sm.generation_id,
            tts=tts,
            speaker=_FastSpeaker(),  # type: ignore[arg-type]
            display=app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test_s3_prewarm")),  # noqa: SLF001
            playback_active=asyncio.Event(),
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_s3_prewarm"),
            language_code="hi-IN",
            latency_metrics=metrics,
            barge_in_controller=ctrl,
        )
        assert ok is True and interrupted is False
        assert len(rest_calls) == calls_before
        return metrics

    metrics = asyncio.run(_run())
    assert metrics.tts_chars > 0
    assert metrics.tts_billed_chars == 0


def test_default_disables_automatic_thik_hai_backchannel_and_prewarm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatic 'ठीक है।' backchannel is off by default so the LLM decides flow-based replies."""
    from config.settings import load_settings

    env_file = tmp_path / ".env"
    env_file.write_text(
        "SARVAM_API_KEY=k1\nGEMINI_API_KEY=k2\nGEMINI_MODEL=gemini-3.5-flash-lite\n",
        encoding="utf-8",
    )
    for k in (
        "SARVAM_API_KEY",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "STREAMING_BACKCHANNEL_ENABLED",
    ):
        monkeypatch.delenv(k, raising=False)
    settings = load_settings(env_path=env_file, override_env=True)
    assert settings.streaming_backchannel_enabled is False

    env_file.write_text(
        "SARVAM_API_KEY=k1\nGEMINI_API_KEY=k2\nGEMINI_MODEL=gemini-3.5-flash-lite\n"
        "STREAMING_BACKCHANNEL_ENABLED=true\n",
        encoding="utf-8",
    )
    settings_enabled = load_settings(env_path=env_file, override_env=True)
    assert settings_enabled.streaming_backchannel_enabled is True

    phrases = _build_startup_prewarm_phrases(
        opening_greeting="नमस्ते",
        include_backchannel_phrases=False,
    )
    assert "ठीक है।" not in phrases
    assert "Okay." not in phrases
    assert "कोई बात नहीं। असुविधा के लिए क्षमा कीजिए। धन्यवाद।" in phrases

    async def _run() -> tuple[_ArbitrationSpeaker, _BackchannelCapableTTS]:
        class _SlowLLM:
            async def generate_stream(self, _u: str, **_kw: Any) -> Any:
                await asyncio.sleep(0.06)
                yield "बहुत बढ़िया, आगे बढ़ते हैं। "

            async def commit_streamed_turn(self, _u: str, _a: str, **_kw: Any) -> bool:
                return True

        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        sm.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
        engine = ConversationEngine(_SlowLLM(), is_generation_current=sm.is_generation_current)
        prepared = engine.prepare_turn("हाँ कर लिया है।")
        tts = _BackchannelCapableTTS()
        speaker = _ArbitrationSpeaker()
        metrics = TurnLatencyMetrics(turn_id=1, streaming_used=True, t_stt_final=time.perf_counter())
        _, ok, interrupted = await app_main._speak_tts_stream(  # noqa: SLF001
            engine,
            prepared,
            turn_id=1,
            gen_id=sm.generation_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test.no_bc")),  # noqa: SLF001
            playback_active=asyncio.Event(),
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test.no_bc"),
            latency_metrics=metrics,
            language_code="hi-IN",
            backchannel_enabled=False,
            backchannel_delay_seconds=0.01,
        )
        assert ok is True and interrupted is False
        return speaker, tts

    speaker, tts = asyncio.run(_run())
    assert tts.bc_fetches == 0
    assert speaker.played_tags == ["play:7"]
    prompt_text = (BASE_DIR / "prompts" / "btech_qualification_system_prompt.txt").read_text(
        encoding="utf-8"
    )
    assert 'Never say `"ठीक है"`' in prompt_text


@pytest.mark.parametrize(
    "ending_sentence",
    [
        "क्या आपने अपना diploma complete कर लिया है?",
        "आपकी सभी profile details मैंने note कर ली हैं।",
    ],
)
def test_single_sentence_terminator_records_t_first_sentence_before_stream_eof(
    ending_sentence: str,
) -> None:
    """t_first_sentence fires on the boundary chunk immediately without waiting for stream EOF."""

    class _DelayedEofLLM:
        def __init__(self, text: str) -> None:
            self._text = text

        async def generate_stream(self, _u: str, **_kw: Any) -> Any:
            yield self._text
            await asyncio.sleep(0.18)

        async def commit_streamed_turn(self, _u: str, _a: str, **_kw: Any) -> bool:
            return True

    async def _run() -> TurnLatencyMetrics:
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        sm.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
        engine = ConversationEngine(
            _DelayedEofLLM(ending_sentence),
            is_generation_current=sm.is_generation_current,
        )
        prepared = engine.prepare_turn("हाँ")
        tts = _BackchannelCapableTTS()
        speaker = _ArbitrationSpeaker()
        metrics = TurnLatencyMetrics(
            turn_id=1, streaming_used=True, t_stt_final=time.perf_counter()
        )
        _, ok, interrupted = await app_main._speak_tts_stream(  # noqa: SLF001
            engine,
            prepared,
            turn_id=1,
            gen_id=sm.generation_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=app_main._TerminalPipelineDisplay(
                "Sara", logging.getLogger("test.eof_timing")
            ),  # noqa: SLF001
            playback_active=asyncio.Event(),
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test.eof_timing"),
            latency_metrics=metrics,
            language_code="hi-IN",
            backchannel_enabled=False,
        )
        assert ok is True and interrupted is False
        return metrics

    metrics = asyncio.run(_run())
    assert metrics.t_first_sentence is not None
    assert metrics.t_llm_done is not None
    assert (metrics.t_llm_done - metrics.t_first_sentence) * 1000.0 >= 120.0
    assert (metrics.llm_sentence_split_ms or 0.0) < 50.0
