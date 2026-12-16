"""Offline regression tests for Phase 2.6.2 deferred/transactional history commit."""

from __future__ import annotations

import asyncio
from typing import Any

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
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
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
    *,
    state_manager: ConversationStateManager | None = None,
) -> tuple[ConversationEngine, PostAdmissionContextAdapter, FallbackLLMRouter, _RecordingProvider, ConversationStateManager]:
    sm = state_manager or ConversationStateManager()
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


def test_normal_playback_commits_history_once_and_advances_stage() -> None:
    """Normal playback completion commits (user, assistant) exactly once and advances stage."""
    async def _run() -> None:
        engine, adapter, router, _provider, sm = _build_engine(
            ["Congratulations Aarav on your Online MBA at Amity Online!"]
        )
        p1 = engine.prepare_turn("Yes, I am Aarav Sharma speaking.")
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS

        gen_id = sm.generation_id
        generated = await engine.generate_and_evaluate(
            p1, turn_id=1, generation_id=gen_id, defer_history_commit=True
        )
        assert generated is not None
        # Not committed yet before playback finishes.
        assert len(router.history) == 0

        committed = await engine.commit_deferred_history(
            interrupted=False, generation_id=gen_id
        )
        engine.finalize_turn(interrupted=False)

        assert committed is True
        assert len(router.history) == 2
        assert router.history[0].role == "user"
        assert router.history[1].role == "assistant"
        assert "Congratulations Aarav" in router.history[1].text
        assert adapter.stage == PostAdmissionStage.RECORDING_DISCLOSURE

        # Repeated commit/finalize cannot duplicate history entries.
        committed_again = await engine.commit_deferred_history(
            interrupted=False, generation_id=gen_id
        )
        assert committed_again is False
        assert len(router.history) == 2

    asyncio.run(_run())


def test_interrupted_playback_does_not_commit_and_preserves_stage() -> None:
    """Barge-in after partial playback discards unheard monologue and keeps stage unchanged."""
    async def _run() -> None:
        engine, adapter, router, provider, sm = _build_engine(
            [
                "A very long 301-character congratulations monologue that the student never heard...",
                "Short follow-up congratulations!",
            ]
        )
        p1 = engine.prepare_turn("Ji main Aarav Sharma baat kar raha hoon.")
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS

        gen_id = sm.generation_id
        g1 = await engine.generate_and_evaluate(
            p1, turn_id=1, generation_id=gen_id, defer_history_commit=True
        )
        assert g1 is not None
        assert len(router.history) == 0

        # Simulate barge-in during playback.
        sm.interrupt(reason="user barge-in")
        committed = await engine.commit_deferred_history(
            interrupted=True, generation_id=gen_id
        )
        engine.finalize_turn(interrupted=True)

        assert committed is False
        assert len(router.history) == 0
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS

        # Next turn must NOT see the unheard monologue in Gemini history.
        p2 = engine.prepare_turn("Haan boliye.")
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS
        gen_id_2 = sm.generation_id
        g2 = await engine.generate_and_evaluate(
            p2, turn_id=2, generation_id=gen_id_2, defer_history_commit=True
        )
        assert g2 is not None
        assert len(provider.requests) == 2
        assert provider.requests[1].history == ()

        committed_2 = await engine.commit_deferred_history(
            interrupted=False, generation_id=gen_id_2
        )
        engine.finalize_turn(interrupted=False)
        assert committed_2 is True
        assert len(router.history) == 2
        assert adapter.stage == PostAdmissionStage.RECORDING_DISCLOSURE

    asyncio.run(_run())


def test_interruption_before_playback_and_cancellation_leave_no_orphan_history() -> None:
    """Stale generation before playback, discard_pending_history(), and TTS failure leave 0 history."""
    async def _run() -> None:
        engine, adapter, router, _provider, sm = _build_engine(
            ["Reply 1", "Reply 2"]
        )
        p1 = engine.prepare_turn("Yes, I am Aarav Sharma.")
        gen_id_1 = sm.generation_id
        g1 = await engine.generate_and_evaluate(
            p1, turn_id=1, generation_id=gen_id_1, defer_history_commit=True
        )
        assert g1 is not None

        # Interruption before playback starts (generation_id advances).
        sm.interrupt(reason="pre-playback barge-in")
        assert await engine.commit_deferred_history(
            interrupted=False, generation_id=gen_id_1
        ) is False
        assert len(router.history) == 0
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS

        # Cancellation / TTS failure path.
        p2 = engine.prepare_turn("Hello")
        gen_id_2 = sm.generation_id
        g2 = await engine.generate_and_evaluate(
            p2, turn_id=2, generation_id=gen_id_2, defer_history_commit=True
        )
        assert g2 is not None
        engine.discard_pending_history()
        assert await engine.commit_deferred_history(
            interrupted=False, generation_id=gen_id_2
        ) is False
        assert len(router.history) == 0

    asyncio.run(_run())


def test_identity_verification_wrong_person_and_privacy_remain_enforced() -> None:
    """Wrong-person closure and mentor-contact OutputSecurityGate remain intact with deferred commits."""
    async def _run() -> None:
        engine, adapter, router, _provider, sm = _build_engine(
            ["You can call your mentor on +919876543210."]
        )
        p1 = engine.prepare_turn("Yes, I am Aarav Sharma.")
        gen_id = sm.generation_id
        g1 = await engine.generate_and_evaluate(
            p1, turn_id=1, generation_id=gen_id, defer_history_commit=True
        )
        assert g1 is not None
        assert g1.privacy_blocked is True
        assert "+919876543210" not in g1.final_reply

        # Even if committed after uninterrupted playback, only sanitized text is committed.
        await engine.commit_deferred_history(interrupted=False, generation_id=gen_id)
        if router.history:
            assert "+919876543210" not in router.history[-1].text

        # Wrong-person detection locks down and clears history.
        p2 = engine.prepare_turn("Wrong number, I am not Aarav.")
        assert p2.wrong_person_detected is True
        assert p2.forced_reply is not None
        assert adapter.stage == PostAdmissionStage.WRONG_PERSON
        assert len(router.history) == 0

    asyncio.run(_run())
