"""Offline regression tests for Phase 2.6.3 fragment handling & non-repetitive identity verification."""

from __future__ import annotations

import asyncio
from typing import Any

from conversation.filters import is_incomplete_speech_fragment
from conversation.state import ConversationStateManager
from engine import ConversationEngine, PostAdmissionContextAdapter
from llm import FallbackLLMRouter, LLMRequest, LLMResponse
from workflows import MentorInfo, PostAdmissionStage, StudentContext


class _RecordingProvider:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.requests: list[LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return "gemini-test"

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        outcome = self._outcomes.pop(0) if self._outcomes else "OK"
        return LLMResponse(
            text=outcome,
            provider=self.provider_name,
            model=self.model_name,
            latency_seconds=0.05,
        )


def _sample_student() -> StudentContext:
    return StudentContext(
        student_id="CV-9001",
        full_name="Aarav Sharma",
        university_name="Amity Online",
        program_name="Online MBA",
        counselor_name="Riya",
        mentor=MentorInfo(
            name="Ananya",
            contact="+919876543210",
            is_verified=True,
        ),
    )


def _build_engine(
    outcomes: list[Any],
) -> tuple[
    ConversationEngine,
    PostAdmissionContextAdapter,
    FallbackLLMRouter,
    _RecordingProvider,
    ConversationStateManager,
]:
    sm = ConversationStateManager()
    provider = _RecordingProvider(outcomes)
    router = FallbackLLMRouter(
        primary=provider,
        system_prompt="You are Sara.",
        is_generation_current=sm.is_generation_current,
    )
    adapter = PostAdmissionContextAdapter(_sample_student())
    engine = ConversationEngine(
        router,
        role_adapter=adapter,
        is_generation_current=sm.is_generation_current,
    )
    return engine, adapter, router, provider, sm


def test_fragment_filter_precision_and_valid_short_responses() -> None:
    """Fragments are caught conservatively while valid short answers and questions pass."""
    assert is_incomplete_speech_fragment("हम लोग", after_interruption=True) is True
    assert is_incomplete_speech_fragment("हम लोग...", after_interruption=False) is True
    assert is_incomplete_speech_fragment("I mean", after_interruption=True) is True
    assert is_incomplete_speech_fragment("I mean,", after_interruption=True) is True
    assert is_incomplete_speech_fragment("और फिर...", after_interruption=False) is True

    for valid in ("हाँ", "नहीं", "जी", "ठीक है", "हाँ जी", "Yes", "No", "Okay"):
        assert is_incomplete_speech_fragment(valid, after_interruption=True) is False
        assert is_incomplete_speech_fragment(valid, after_interruption=False) is False

    for question in (
        "मेरी classes कब से start होंगी?",
        "When do classes start?",
        "Can you repeat that?",
        "कब से शुरू होंगी",
    ):
        assert is_incomplete_speech_fragment(question, after_interruption=True) is False


def test_post_barge_in_fragment_does_not_call_gemini_advance_stage_or_commit_history() -> None:
    """'हम लोग' after barge-in returns short prompt, keeps stage, skips Gemini & history, and next turn works."""
    async def _run() -> None:
        engine, adapter, router, provider, sm = _build_engine(
            [
                "Congratulations Aarav!",
                "Your classes start next Monday.",
            ]
        )
        p_verify = engine.prepare_turn("Yes, I am Aarav Sharma.")
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS
        g_verify = await engine.generate_and_evaluate(
            p_verify, turn_id=1, generation_id=sm.generation_id, defer_history_commit=True
        )
        assert g_verify is not None
        # Simulate barge-in during CONGRATULATIONS playback.
        sm.interrupt(reason="barge-in")
        await engine.commit_deferred_history(
            interrupted=True, generation_id=0
        )
        engine.finalize_turn(interrupted=True)
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS
        assert len(router.history) == 0

        # User utters incomplete fragment "हम लोग".
        p_frag = engine.prepare_turn("हम लोग")
        assert p_frag.forced_reply is not None
        assert "पूरी कीजिए" in p_frag.forced_reply
        g_frag = await engine.generate_and_evaluate(
            p_frag, turn_id=2, generation_id=sm.generation_id, defer_history_commit=True
        )
        assert g_frag is not None and g_frag.used_forced_reply is True
        assert len(provider.requests) == 1  # Gemini NOT called for fragment
        await engine.commit_deferred_history(
            interrupted=False, generation_id=sm.generation_id
        )
        engine.finalize_turn(interrupted=False)
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS  # Stage NOT advanced
        assert len(router.history) == 0  # Fragment NOT committed to Gemini history

        # Next complete utterance is processed normally without fabricated text.
        p_next = engine.prepare_turn("हम लोग पूछ रहे थे कि classes कब से start होंगी?")
        assert p_next.forced_reply is None
        assert p_next.runtime_context is not None
        assert "Previous Interrupted Fragment" in p_next.runtime_context
        g_next = await engine.generate_and_evaluate(
            p_next, turn_id=3, generation_id=sm.generation_id, defer_history_commit=True
        )
        assert g_next is not None and g_next.used_forced_reply is False
        assert len(provider.requests) == 2
        assert provider.requests[1].user_text == "हम लोग पूछ रहे थे कि classes कब से start होंगी?"

    asyncio.run(_run())


def test_repeated_fragments_do_not_infinite_loop() -> None:
    """Consecutive incomplete fragments are bounded and reset cleanly without stage advancement."""
    _engine, adapter, _router, _provider, _sm = _build_engine([])
    adapter.prepare_turn("Yes, I am Aarav Sharma.")
    assert adapter.stage == PostAdmissionStage.CONGRATULATIONS

    replies: list[str] = []
    for frag in ("I mean...", "Actually...", "और फिर..."):
        adapter.finalize_turn(interrupted=True)
        p = adapter.prepare_turn(frag)
        assert p.forced_reply is not None
        replies.append(p.forced_reply)
        adapter.finalize_turn(interrupted=False)
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS

    # 3rd consecutive fragment switches to gentle check-in and resets loop counter.
    assert len(set(replies)) == 3


def test_identity_clarification_non_repetitive_bounded_and_wrong_person_safe() -> None:
    """Ambiguous identity turns make at most one clarification, then transition to callback fallback."""
    engine, adapter, router, provider, _sm = _build_engine([])

    p1 = engine.prepare_turn("Yes")
    assert adapter.stage == PostAdmissionStage.IDENTITY_VERIFICATION
    assert adapter.security_state.identity_verified is False
    assert p1.forced_reply is not None
    assert "Amity" not in p1.forced_reply
    assert "Online MBA" not in p1.forced_reply
    adapter.finalize_turn(interrupted=False)

    # 2nd ambiguous answer exceeds MAX_IDENTITY_CLARIFICATIONS (= 1) -> callback fallback (not repeated question).
    p_fallback = engine.prepare_turn("Haan")
    assert adapter.stage == PostAdmissionStage.BUSY_CALLBACK
    assert adapter.security_state.identity_verified is False
    assert p_fallback.forced_reply is not None
    assert p_fallback.forced_reply != p1.forced_reply
    assert "Aarav Sharma" in p_fallback.forced_reply
    assert "Amity" not in p_fallback.forced_reply
    assert "Online MBA" not in p_fallback.forced_reply
    assert len(provider.requests) == 0
    adapter.finalize_turn(interrupted=False)

    # Callback response closes politely without verifying identity or polluting history.
    p_close = engine.prepare_turn("Shaam ko 6 baje")
    assert adapter.stage == PostAdmissionStage.CALL_CLOSURE
    assert adapter.security_state.identity_verified is False
    assert p_close.forced_reply is not None
    assert "Amity" not in p_close.forced_reply
    engine.finalize_turn(interrupted=False)
    assert engine.is_call_closed() is True
    assert len(router.history) == 0

    # Wrong-person detection still locks down and closes immediately.
    engine2, adapter2, router2, _p2, _sm2 = _build_engine([])
    p_wrong = engine2.prepare_turn("Wrong number, I am not Aarav.")
    assert p_wrong.wrong_person_detected is True
    assert adapter2.stage == PostAdmissionStage.WRONG_PERSON
    assert p_wrong.forced_reply is not None
    assert len(router2.history) == 0
