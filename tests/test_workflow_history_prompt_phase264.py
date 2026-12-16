"""Offline regression tests for Phase 2.6.4 workflow sync, forced-reply history, and concise prompt."""

from __future__ import annotations

import asyncio
from pathlib import Path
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
            role="Academic Mentor",
            contact="+919876543210",
            availability="Mon-Sat 10 AM - 6 PM",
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


def test_early_topic_does_not_advance_stage_and_preserves_current_stage_context() -> None:
    """Off-stage early-topic question keeps current stage context and does not skip current stage."""
    async def _run() -> None:
        engine, adapter, _router, _provider, sm = _build_engine(
            [
                "Ananya is your mentor and her details will be shared via email and WhatsApp.",
                "Congratulations Aarav on your Online MBA at Amity Online!",
            ]
        )
        engine.prepare_turn("Yes, I am Aarav Sharma.")
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS

        # Student asks about mentor early while still in CONGRATULATIONS.
        p_early = engine.prepare_turn("Who is my mentor?")
        assert p_early.runtime_context is not None
        assert "Active Topic Focus: mentor" in p_early.runtime_context
        assert "Off-Stage Question Handling" in p_early.runtime_context
        assert "Amity Online" in p_early.runtime_context
        assert "Online MBA" in p_early.runtime_context

        g1 = await engine.generate_and_evaluate(
            p_early, turn_id=1, generation_id=sm.generation_id, defer_history_commit=True
        )
        assert g1 is not None
        await engine.commit_deferred_history(interrupted=False, generation_id=sm.generation_id)
        engine.finalize_turn(interrupted=False)
        # Must remain in CONGRATULATIONS!
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS

        # Next normal turn delivers CONGRATULATIONS and advances to RECORDING_DISCLOSURE.
        p_norm = engine.prepare_turn("Okay, thank you.")
        g2 = await engine.generate_and_evaluate(
            p_norm, turn_id=2, generation_id=sm.generation_id, defer_history_commit=True
        )
        assert g2 is not None
        await engine.commit_deferred_history(interrupted=False, generation_id=sm.generation_id)
        engine.finalize_turn(interrupted=False)
        assert adapter.stage == PostAdmissionStage.RECORDING_DISCLOSURE

    asyncio.run(_run())


def test_forced_reply_deferred_history_commit_exactly_once_and_interruption_safe() -> None:
    """Pre-verification clarifications stay isolated; post-verification forced replies commit once unless interrupted/cancelled."""
    async def _run() -> None:
        engine, adapter, router, provider, sm = _build_engine(
            [
                "Congratulations Aarav on your Online MBA!",
                "Sure, let me explain.",
            ]
        )

        # Turn 1: Pre-verification identity clarification -> MUST NOT pollute provider history even if uninterrupted.
        p1 = engine.prepare_turn("Yes")
        assert p1.forced_reply is not None
        assert p1.skip_history_commit is True
        g1 = await engine.generate_and_evaluate(
            p1, turn_id=1, generation_id=sm.generation_id, defer_history_commit=True
        )
        assert g1 is not None and g1.used_forced_reply is True
        assert (
            await engine.commit_deferred_history(interrupted=False, generation_id=0)
            is False
        )
        engine.finalize_turn(interrupted=False)
        assert len(router.history) == 0

        # Turn 2: Verified -> LLM response commits once after uninterrupted playback.
        p2 = engine.prepare_turn("Yes, I am Aarav Sharma.")
        gen_2 = sm.generation_id
        g2 = await engine.generate_and_evaluate(
            p2, turn_id=2, generation_id=gen_2, defer_history_commit=True
        )
        assert g2 is not None
        assert len(provider.requests) == 1
        assert provider.requests[0].history == ()
        assert (
            await engine.commit_deferred_history(interrupted=False, generation_id=gen_2)
            is True
        )
        engine.finalize_turn(interrupted=False)
        assert len(router.history) == 2

        # Turn 3: Post-verification forced reply (mentor privacy fallback), interrupted -> NOT committed.
        p3 = engine.prepare_turn("What is my mentor's phone number?")
        assert p3.forced_reply is not None
        assert p3.skip_history_commit is False
        assert "+919876543210" not in p3.forced_reply
        gen_3 = sm.generation_id
        await engine.generate_and_evaluate(
            p3, turn_id=3, generation_id=gen_3, defer_history_commit=True
        )
        sm.interrupt(reason="barge-in")
        assert (
            await engine.commit_deferred_history(interrupted=True, generation_id=gen_3)
            is False
        )
        engine.finalize_turn(interrupted=True)
        assert len(router.history) == 2

        # Turn 4: Post-verification forced reply completed uninterrupted -> committed exactly once.
        p4 = engine.prepare_turn("Please share my mentor's contact number.")
        assert p4.forced_reply is not None
        gen_4 = sm.generation_id
        g4 = await engine.generate_and_evaluate(
            p4, turn_id=4, generation_id=gen_4, defer_history_commit=True
        )
        assert g4 is not None and g4.used_forced_reply is True
        assert (
            await engine.commit_deferred_history(interrupted=False, generation_id=gen_4)
            is True
        )
        assert (
            await engine.commit_deferred_history(interrupted=False, generation_id=gen_4)
            is False
        )
        engine.finalize_turn(interrupted=False)
        assert len(router.history) == 4
        assert router.history[2].text == "Please share my mentor's contact number."
        assert router.history[3].text == g4.final_reply

        # Turn 5: Next LLM turn sees Turn 4's forced reply in history without duplicates.
        p5 = engine.prepare_turn("Okay, thank you.")
        gen_5 = sm.generation_id
        await engine.generate_and_evaluate(
            p5, turn_id=5, generation_id=gen_5, defer_history_commit=True
        )
        assert len(provider.requests) == 2
        assert len(provider.requests[1].history) == 4
        engine.discard_pending_history()
        assert (
            await engine.commit_deferred_history(interrupted=False, generation_id=gen_5)
            is False
        )
        assert len(router.history) == 4

        # Turn 6: Wrong-person resets/isolates history.
        p6 = engine.prepare_turn("Wrong number, I am not Aarav.")
        assert p6.wrong_person_detected is True
        await engine.generate_and_evaluate(
            p6, turn_id=6, generation_id=sm.generation_id, defer_history_commit=True
        )
        assert len(router.history) == 0

    asyncio.run(_run())


def test_complaint_escalation_preserved_in_counselor_feedback() -> None:
    """Negative counselor feedback records unresolved concern and advances cleanly."""
    _engine, adapter, _router, _provider, _sm = _build_engine([])
    adapter.prepare_turn("Yes, I am Aarav Sharma.")
    adapter.finalize_turn(interrupted=False)  # -> RECORDING_DISCLOSURE
    adapter.finalize_turn(interrupted=False)  # -> COUNSELOR_FEEDBACK
    assert adapter.stage == PostAdmissionStage.COUNSELOR_FEEDBACK

    adapter.prepare_turn("The counselor was very rude and did not share details properly.")
    summary = adapter.get_summary()
    assert summary["unresolved_concerns"]
    assert adapter.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT


def test_prompt_conciseness_and_all_stages_preserved() -> None:
    """Prompt enforces 1-2 short spoken sentences while preserving all 7 stages and privacy rules."""
    prompt_path = Path(__file__).resolve().parent.parent / "prompts" / "sara_system_prompt.txt"
    text = prompt_path.read_text(encoding="utf-8")

    assert "1–2 short, direct, natural spoken sentences per turn" in text
    assert "1–2 short spoken sentences" in text
    assert "Ask at most one clear question at a time" in text
    assert "IDENTITY AND PRIVACY BOUNDARIES (MANDATORY)" in text
    for stage_marker in (
        "Stage 1 (Step 1",
        "Stage 2 (Step 2",
        "Stage 3 — Experience Feedback",
        "Stage 4 (Step 3",
        "Stage 5 (Step 4",
        "Stage 6 (Step 6",
        "Stage 7 (Step 7",
    ):
        assert stage_marker in text
