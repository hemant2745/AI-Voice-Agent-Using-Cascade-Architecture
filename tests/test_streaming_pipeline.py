"""Offline mocked unit tests for Phase 2.2 concurrent sentence TTS & playback."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import main as app_main
from audio.speaker import SpeakerPlaybackError
from conversation.state import ConversationState, ConversationStateManager
from engine.conversation_engine import ConversationEngine, PreparedTurn
from engine.pre_counselling_adapter import PreCounsellingAdapter
from llm import FallbackLLMRouter, GeminiProvider, LLMRequest, LLMResponse
from security import SecurityPolicy, SecurityState
from services.gemini_llm import GeminiServiceError
from services.sarvam_tts import SarvamTTSAudioError, SarvamTTSError, TTSResult


class _FakeDisplay:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.stale_marks = 0

    def print_line(self, message: str) -> None:
        self.lines.append(message)

    def mark_open_utterances_stale(self) -> None:
        self.stale_marks += 1


class _FakeStreamingLLM:
    def __init__(
        self,
        chunks: list[Any],
        *,
        delay_s: float = 0.0,
    ) -> None:
        self._chunks = list(chunks)
        self._delay_s = delay_s
        self.committed: list[tuple[str, str]] = []
        self.reset_called = 0

    def reset_conversation_history(self) -> None:
        self.reset_called += 1

    async def generate_stream(
        self,
        _user_text: str,
        **_kwargs: Any,
    ) -> AsyncIterator[str]:
        for item in self._chunks:
            if self._delay_s > 0:
                await asyncio.sleep(self._delay_s)
            if isinstance(item, BaseException):
                raise item
            yield item

    async def commit_streamed_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        generation_id: int | None = None,
    ) -> bool:
        del generation_id
        self.committed.append((user_text, assistant_text))
        return True


class _FakeTTS:
    def __init__(
        self,
        *,
        fail_on_call: int | None = None,
        fail_exc: Exception | None = None,
        return_none_on_call: int | None = None,
        delay_s: float = 0.0,
        on_synthesize: Any = None,
    ) -> None:
        self.calls: list[str] = []
        self._fail_on_call = fail_on_call
        self._fail_exc = fail_exc or SarvamTTSError("TTS failure")
        self._return_none_on_call = return_none_on_call
        self._delay_s = delay_s
        self._on_synthesize = on_synthesize

    async def synthesize(
        self,
        text: str,
        *,
        turn_id: int | None = None,
        language_code: str | None = None,
    ) -> TTSResult | None:
        del turn_id
        self.calls.append(text)
        call_num = len(self.calls)
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        if self._on_synthesize is not None:
            self._on_synthesize(call_num, text)
        if self._fail_on_call == call_num:
            raise self._fail_exc
        if self._return_none_on_call == call_num:
            return None
        return TTSResult(
            samples=np.full(160, call_num, dtype=np.int16),
            sample_rate=16000,
            channels=1,
            language_code=language_code or "en-IN",
            duration_seconds=0.01,
        )


class _FakeSpeaker:
    def __init__(
        self,
        *,
        fail_on_call: int | None = None,
        delay_s: float = 0.0,
        on_play: Any = None,
    ) -> None:
        self.played_tags: list[int] = []
        self._fail_on_call = fail_on_call
        self._delay_s = delay_s
        self._on_play = on_play
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True

    async def play(
        self,
        samples: np.ndarray,
        _sample_rate: int,
        _channels: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Any = None,
    ) -> Any:
        del turn_id
        call_num = len(self.played_tags) + 1
        if self._fail_on_call == call_num:
            raise SpeakerPlaybackError("Audio device disconnected")
        if self._on_play is not None:
            self._on_play(call_num)
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        if should_continue is not None and not should_continue():
            return SimpleNamespace(duration_seconds=0.0, interrupted=True, underflow_count=0)
        self.played_tags.append(int(samples[0]))
        return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)


def test_streaming_eligibility_matrix() -> None:
    """Centralized `is_streaming_eligible` enforces mode, identity, and forced-reply rules."""
    fake_llm = _FakeStreamingLLM([])
    prepared_normal = PreparedTurn(user_text="Tell me about MBA.")
    prepared_forced = PreparedTurn(user_text="Yes", forced_reply="Thank you for confirming.")

    # General mode -> eligible, forced reply -> ineligible
    gen_engine = ConversationEngine(fake_llm)
    assert gen_engine.is_streaming_eligible(prepared_normal) is True
    assert gen_engine.is_streaming_eligible(prepared_forced) is False

    # Post-Admission unverified -> ineligible
    pa_unverified = ConversationEngine(
        fake_llm,
        security_policy=SecurityPolicy(
            require_identity_verification=True,
            protected_values=("Aarav Sharma",),
            never_disclose_values=("9876543210",),
        ),
        security_state=SecurityState(identity_verified=False),
    )
    assert pa_unverified.is_streaming_eligible(prepared_normal) is False

    # Post-Admission verified WITH active never_disclose_values -> eligible via streaming output gate
    pa_verified_with_never_disclose = ConversationEngine(
        fake_llm,
        security_policy=SecurityPolicy(
            require_identity_verification=True,
            protected_values=("Aarav Sharma",),
            never_disclose_values=("9876543210",),
        ),
        security_state=SecurityState(identity_verified=True),
    )
    assert pa_verified_with_never_disclose.is_streaming_eligible(prepared_normal) is True

    # Wrong-person or locked-down post-admission -> fail closed (ineligible) even if verified flag set
    pa_wrong_person = ConversationEngine(
        fake_llm,
        security_policy=SecurityPolicy(
            require_identity_verification=True,
            protected_values=("Aarav Sharma",),
            never_disclose_values=("9876543210",),
        ),
        security_state=SecurityState(identity_verified=True, wrong_person_detected=True),
    )
    assert pa_wrong_person.is_streaming_eligible(prepared_normal) is False

    pa_locked_down = ConversationEngine(
        fake_llm,
        security_policy=SecurityPolicy(
            require_identity_verification=True,
            protected_values=("Aarav Sharma",),
            never_disclose_values=("9876543210",),
        ),
        security_state=SecurityState(identity_verified=True, locked_down=True),
    )
    assert pa_locked_down.is_streaming_eligible(prepared_normal) is False

    # Pre-Counselling active -> eligible; terminal closure -> ineligible
    pc_adapter = PreCounsellingAdapter(base_runtime_context="Mode: PRE_COUNSELLING")
    pc_engine = ConversationEngine(fake_llm, role_adapter=pc_adapter)
    pc_active = pc_engine.prepare_turn("Yes, I am interested.")
    assert pc_engine.is_streaming_eligible(pc_active) is True
    pc_close = pc_engine.prepare_turn("Not interested.")
    assert pc_engine.is_streaming_eligible(pc_close) is False


def test_three_worker_ordered_playback_and_continuous_speaking_state() -> None:
    """Streams sentences in order, holds SPEAKING/playback_active continuously, and logs metrics."""
    fake_llm = _FakeStreamingLLM(
        [
            "Hello there, welcome to College Vidya! ",
            "Your counselling session is ready now. ",
            "Please let me know your preferred course.",
        ]
    )
    state = ConversationStateManager()
    state.transition(ConversationState.LISTENING, reason="init")
    playback_active = asyncio.Event()
    observed_speaking_states: list[tuple[ConversationState, bool]] = []

    def _on_play(_call_num: int) -> None:
        observed_speaking_states.append((state.state, playback_active.is_set()))

    tts = _FakeTTS()
    speaker = _FakeSpeaker(on_play=_on_play)
    display = _FakeDisplay()
    engine = ConversationEngine(fake_llm, is_generation_current=state.is_generation_current)
    prepared = engine.prepare_turn("Hi Sara")
    metrics = app_main.TurnLatencyMetrics(turn_id=1, streaming_used=True, t_stt_final=0.0)

    state.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
    gen_turn, ok, interrupted = asyncio.run(
        app_main._speak_tts_stream(  # noqa: SLF001
            engine,
            prepared,
            turn_id=1,
            gen_id=state.generation_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=display,  # type: ignore[arg-type]
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=state,
            logger=logging.getLogger("test_stream"),
            latency_metrics=metrics,
        )
    )

    assert ok is True
    assert interrupted is False
    assert gen_turn is not None
    assert speaker.played_tags == [1, 2, 3]
    assert observed_speaking_states == [
        (ConversationState.SPEAKING, True),
        (ConversationState.SPEAKING, True),
        (ConversationState.SPEAKING, True),
    ]
    assert playback_active.is_set() is False
    assert state.state == ConversationState.LISTENING
    assert display.stale_marks == 1
    assert metrics.queued_sentences == 3
    assert metrics.tts_failures == 0
    assert len(fake_llm.committed) == 1
    log_dict = metrics.to_log_dict()
    assert log_dict["streaming_used"] is True
    assert log_dict["queued_sentences"] == 3


def test_router_staged_history_transaction_and_pre_yield_fallback() -> None:
    """Commits once after validation; falls back only when primary fails before yielding."""
    class _FailingStreamPrimary:
        provider_name = "gemini"
        model_name = "gemini-4-hydrogen"

        async def generate(self, _req: LLMRequest) -> LLMResponse:
            raise AssertionError("not used")

        async def generate_stream(self, _req: LLMRequest, **_kw: Any) -> AsyncIterator[str]:
            raise GeminiServiceError("temporary 503", status_code=503)
            yield ""  # pragma: no cover

        async def close(self) -> None:
            pass

    class _FallbackProvider:
        provider_name = "fallback"
        model_name = "fb-1"

        async def generate(self, _req: LLMRequest) -> LLMResponse:
            return LLMResponse(
                text="Fallback reply.",
                provider="fallback",
                model="fb-1",
                latency_seconds=0.01,
            )

        async def close(self) -> None:
            pass

    router = FallbackLLMRouter(
        primary=_FailingStreamPrimary(),  # type: ignore[arg-type]
        fallback=_FallbackProvider(),  # type: ignore[arg-type]
        fallback_enabled=True,
        system_prompt="Be helpful.",
    )
    engine = ConversationEngine(router)

    async def exercise() -> None:
        prepared = engine.prepare_turn("Hello")
        chunks = [
            c
            async for c in engine.stream_llm_deltas(
                prepared, turn_id=1, generation_id=0
            )
        ]
        assert chunks == ["Fallback reply."]
        # Staged transaction: router history is still empty until finalize_streamed_turn!
        assert len(router.history) == 0
        await engine.finalize_streamed_turn(
            prepared, "".join(chunks), turn_id=1, generation_id=0
        )
        assert len(router.history) == 2

    asyncio.run(exercise())


def test_first_and_later_sentence_tts_failures_recover_safely() -> None:
    """First-sentence and later-sentence TTS failures recover to LISTENING without deadlock."""
    for fail_idx in (1, 2):
        fake_llm = _FakeStreamingLLM(
            [
                "First sentence is ready to play now. ",
                "Second sentence is also ready to play.",
            ]
        )
        state = ConversationStateManager()
        state.transition(ConversationState.LISTENING, reason="init")
        state.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
        playback_active = asyncio.Event()
        tts = _FakeTTS(fail_on_call=fail_idx, fail_exc=SarvamTTSAudioError("bad wav"))
        speaker = _FakeSpeaker()
        engine = ConversationEngine(fake_llm, is_generation_current=state.is_generation_current)
        prepared = engine.prepare_turn("Hello")
        metrics = app_main.TurnLatencyMetrics(turn_id=1, streaming_used=True, t_stt_final=0.0)

        _gen, ok, _interrupted = asyncio.run(
            app_main._speak_tts_stream(  # noqa: SLF001
                engine,
                prepared,
                turn_id=1,
                gen_id=state.generation_id,
                tts=tts,  # type: ignore[arg-type]
                speaker=speaker,  # type: ignore[arg-type]
                display=_FakeDisplay(),  # type: ignore[arg-type]
                playback_active=playback_active,
                post_playback_delay_s=0.0,
                agent_name="Sara",
                active_state=state,
                logger=logging.getLogger("test_tts_fail"),
                latency_metrics=metrics,
            )
        )
        assert ok is False
        assert metrics.tts_failures == 1
        assert playback_active.is_set() is False
        assert state.state == ConversationState.LISTENING
        if fail_idx == 1:
            assert speaker.played_tags == []
        else:
            assert speaker.played_tags == [1]


def test_barge_in_during_tts_discards_stale_audio_and_skips_history() -> None:
    """Bumping generation_id during TTS synthesis discards stale audio and skips history commit."""
    state = ConversationStateManager()
    state.transition(ConversationState.LISTENING, reason="init")
    state.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
    gen_id = state.generation_id

    def _interrupt_on_tts(_call_num: int, _text: str) -> None:
        state.interrupt(reason="user barge-in")

    fake_llm = _FakeStreamingLLM(
        [
            "First sentence to synthesize right now. ",
            "Second sentence that should not play.",
        ],
        delay_s=0.02,
    )
    tts = _FakeTTS(on_synthesize=_interrupt_on_tts)
    speaker = _FakeSpeaker()
    playback_active = asyncio.Event()
    engine = ConversationEngine(fake_llm, is_generation_current=state.is_generation_current)
    prepared = engine.prepare_turn("Hello")
    metrics = app_main.TurnLatencyMetrics(turn_id=1, streaming_used=True, t_stt_final=0.0)

    gen_turn, ok, interrupted = asyncio.run(
        app_main._speak_tts_stream(  # noqa: SLF001
            engine,
            prepared,
            turn_id=1,
            gen_id=gen_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=_FakeDisplay(),  # type: ignore[arg-type]
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=state,
            logger=logging.getLogger("test_barge_in"),
            latency_metrics=metrics,
        )
    )

    assert ok is False
    assert interrupted is True
    assert gen_turn is None
    assert speaker.played_tags == []
    assert fake_llm.committed == []
    assert playback_active.is_set() is False


def test_playback_error_recovers_to_listening() -> None:
    """SpeakerPlaybackError during streaming clears playback_active and restores LISTENING."""
    fake_llm = _FakeStreamingLLM(["Hello there, this is a complete sentence."])
    state = ConversationStateManager()
    state.transition(ConversationState.LISTENING, reason="init")
    state.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
    playback_active = asyncio.Event()
    engine = ConversationEngine(fake_llm, is_generation_current=state.is_generation_current)
    prepared = engine.prepare_turn("Hello")
    metrics = app_main.TurnLatencyMetrics(turn_id=1, streaming_used=True, t_stt_final=0.0)

    _gen, ok, _interrupted = asyncio.run(
        app_main._speak_tts_stream(  # noqa: SLF001
            engine,
            prepared,
            turn_id=1,
            gen_id=state.generation_id,
            tts=_FakeTTS(),  # type: ignore[arg-type]
            speaker=_FakeSpeaker(fail_on_call=1),  # type: ignore[arg-type]
            display=_FakeDisplay(),  # type: ignore[arg-type]
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=state,
            logger=logging.getLogger("test_play_err"),
            latency_metrics=metrics,
        )
    )
    assert ok is False
    assert playback_active.is_set() is False
    assert state.state == ConversationState.LISTENING
    assert json.loads(json.dumps(metrics.to_log_dict()))["turn_id"] == 1
