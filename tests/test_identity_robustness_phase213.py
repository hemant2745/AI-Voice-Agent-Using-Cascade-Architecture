"""Offline unit tests for Phase 2.13 robust name recognition & graceful identity fallbacks."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from conversation.state import ConversationStateManager
from engine import ConversationEngine, PostAdmissionContextAdapter
from llm import FallbackLLMRouter, LLMRequest, LLMResponse
from security import InputGateAction, InputSecurityGate, SecurityPolicy, SecurityState
from workflows import DocumentItem, DocumentStatus, MentorInfo, PostAdmissionStage, StudentContext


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


def _sample_student(*, include_devanagari: bool = True) -> StudentContext:
    return StudentContext(
        student_id="CV-2130",
        full_name="Aarav Sharma",
        full_name_devanagari="आरव शर्मा" if include_devanagari else None,
        university_name="Amity University Online",
        program_name="Online MBA",
        counselor_name="Priya Verma",
        mentor=MentorInfo(
            name="Rohan Mehta",
            role="Senior Student Mentor",
            contact="+91-9800011223",
            availability="Mon-Sat 10 AM - 7 PM",
            is_verified=True,
        ),
        documents=(
            DocumentItem(name="10th Marksheet", status=DocumentStatus.VERIFIED),
            DocumentItem(name="12th Marksheet", status=DocumentStatus.PENDING),
        ),
        documents_known=True,
    )


def _build_engine(
    outcomes: list[Any],
    *,
    include_devanagari: bool = True,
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
    adapter = PostAdmissionContextAdapter(_sample_student(include_devanagari=include_devanagari))
    engine = ConversationEngine(
        router,
        role_adapter=adapter,
        is_generation_current=sm.is_generation_current,
    )
    return engine, adapter, router, provider, sm


def _assert_no_private_data_leaked(text: str) -> None:
    for secret in (
        "Amity University Online",
        "Online MBA",
        "Priya Verma",
        "Rohan Mehta",
        "+91-9800011223",
        "12th Marksheet",
        "10th Marksheet",
    ):
        assert secret not in text


# Scenarios 1, 2, 3: Exact match, minor English spelling mismatch, Devanagari/Latin cross-script
@pytest.mark.parametrize(
    "utterance",
    [
        "Yes, I am Aarav Sharma.",
        "Yes, I am Arav Sharma.",
        "Haan, main Aarav Sarma bol raha hoon.",
        "Arav Sarma speaking.",
        "जी मैं आरव शर्मा बोल रहा हूँ।",
        "हाँ, मैं आरव शरमा बोल रहा हूँ।",
        "हाँ, मैं आरव Sharma बोल रहा हूँ।",
        "Yes, main Aarav शर्मा bol raha hoon.",
    ],
)
def test_scenarios_1_2_3_authorized_stt_name_variations_verify(utterance: str) -> None:
    """Exact, minor English vowel/sibilant variations, and Hindi/Latin transliterations verify."""
    # Works even when StudentContext only supplies Latin `full_name` (full_name_devanagari=None).
    engine, adapter, _router, _provider, _sm = _build_engine([], include_devanagari=False)
    adapter.get_opening_greeting()

    prepared = engine.prepare_turn(utterance)
    assert adapter.security_state.identity_verified is True
    assert adapter.stage == PostAdmissionStage.CONGRATULATIONS
    assert prepared.wrong_person_detected is False
    assert prepared.forced_reply is None


# Scenarios 4 & 5: Phonetically similar but genuinely different name vs completely unrelated name
def test_scenarios_4_and_5_similar_and_unrelated_names_rejected() -> None:
    """Phonetically distinct similar names stay ambiguous; unrelated names trigger wrong_person."""
    policy = SecurityPolicy(
        require_identity_verification=True,
        target_names=("Aarav Sharma", "आरव शर्मा"),
    )
    gate = InputSecurityGate(policy)

    # Scenario 4: Similar consonant-shifted names (e.g., Arab/Aarab/Harav/आरब/आरफ़) must NOT verify
    # and must stay ambiguous (allowing clarification) rather than locking down even without surname.
    for similar in (
        "Yes, I am Arab Sharma.",
        "Yes, I am Aarab Sharma.",
        "Yes, I am Harav Sharma.",
        "हाँ, मैं आरब शर्मा हूँ।",
        "Ji main Arab baat kar raha hoon.",
        "जी मैं आरफ़ बात कर रहा हूँ।",
    ):
        state = SecurityState()
        res = gate.evaluate(similar, state, awaiting_identity=True)
        assert res.action == InputGateAction.AMBIGUOUS
        assert state.identity_verified is False

    # First-name confirmation ("Yes, I am Aarav.") verifies cleanly.
    s_first = SecurityState()
    r_first = gate.evaluate("Yes, I am Aarav.", s_first, awaiting_identity=True)
    assert r_first.action == InputGateAction.VERIFIED
    assert s_first.identity_verified is True

    # Scenario 5: Completely unrelated names trigger WRONG_PERSON immediately without leaking data.
    for unrelated in ("My name is Hemant Jha.", "I am Rohan Verma.", "मेरा नाम सुमित गुप्ता है।"):
        engine, adapter, router, provider, _sm = _build_engine([])
        adapter.get_opening_greeting()
        p = engine.prepare_turn(unrelated)
        assert p.wrong_person_detected is True
        assert adapter.security_state.identity_verified is False
        assert adapter.security_state.locked_down is True
        assert adapter.stage == PostAdmissionStage.WRONG_PERSON
        assert p.forced_reply is not None
        _assert_no_private_data_leaked(p.forced_reply)
        assert len(provider.requests) == 0
        assert len(router.history) == 0


# Scenarios 6 & 10: Student repeats name/unclear twice -> at most 1 clarification, then fallback
def test_scenarios_6_and_10_max_one_clarification_then_unverified_callback_fallback() -> None:
    """Only 1 clarification is asked; 2nd unclear response transitions to callback fallback without verifying."""
    engine, adapter, router, provider, _sm = _build_engine([])
    adapter.get_opening_greeting()

    # 1st unclear/mismatched response -> single short clarification
    p1 = engine.prepare_turn("Yes, I am Arab Sharma.")
    assert adapter.stage == PostAdmissionStage.IDENTITY_VERIFICATION
    assert adapter.security_state.identity_verified is False
    assert p1.forced_reply is not None
    assert "Aarav Sharma" in p1.forced_reply
    _assert_no_private_data_leaked(p1.forced_reply)
    adapter.finalize_turn(interrupted=False)

    # 2nd unclear/mismatched response -> stops repeating identity question, enters callback fallback
    p2 = engine.prepare_turn("Yes, Arab.")
    assert adapter.security_state.identity_verified is False
    assert adapter.stage == PostAdmissionStage.BUSY_CALLBACK
    assert p2.forced_reply is not None
    assert "Aarav Sharma" in p2.forced_reply
    assert "post-admission services" in p2.forced_reply
    _assert_no_private_data_leaked(p2.forced_reply)
    assert len(provider.requests) == 0
    adapter.finalize_turn(interrupted=False)

    # Providing callback timing closes politely without claiming a booking or verifying identity
    p3 = engine.prepare_turn("Shaam ko 6 baje call kar lena.")
    assert adapter.stage == PostAdmissionStage.CALL_CLOSURE
    assert adapter.security_state.identity_verified is False
    assert p3.forced_reply is not None
    assert "scheduled" not in p3.forced_reply.lower()
    assert "booked" not in p3.forced_reply.lower()
    _assert_no_private_data_leaked(p3.forced_reply)
    engine.finalize_turn(interrupted=False)
    assert engine.is_call_closed() is True
    assert len(router.history) == 0


# Scenarios 7, 8, 9: Third party / student unavailable -> polite callback question & clean close
@pytest.mark.parametrize(
    "unavailable_utterance",
    [
        "Aarav is unavailable right now.",
        "He is not available; I am his brother.",
        "Aarav ghar par nahi hai.",
        "Woh abhi baat nahi kar sakte.",
        "He cannot speak right now.",
    ],
)
def test_scenarios_7_8_9_student_unavailable_asks_callback_and_closes_politely(
    unavailable_utterance: str,
) -> None:
    """Unavailable student triggers privacy-safe callback question with student name and closes cleanly."""
    engine, adapter, router, provider, _sm = _build_engine([])
    adapter.get_opening_greeting()

    p1 = engine.prepare_turn(unavailable_utterance)
    assert adapter.security_state.identity_verified is False
    assert adapter.stage == PostAdmissionStage.BUSY_CALLBACK
    assert p1.forced_reply is not None
    assert "Aarav Sharma" in p1.forced_reply
    assert "post-admission services" in p1.forced_reply
    _assert_no_private_data_leaked(p1.forced_reply)
    assert len(provider.requests) == 0
    adapter.finalize_turn(interrupted=False)

    # Scenario 9: Person provides a suitable callback time -> polite closure, no booking claim
    p2 = engine.prepare_turn("Tomorrow at 5 PM.")
    assert adapter.security_state.identity_verified is False
    assert adapter.stage == PostAdmissionStage.CALL_CLOSURE
    assert p2.forced_reply is not None
    assert "scheduled" not in p2.forced_reply.lower()
    assert "booked" not in p2.forced_reply.lower()
    _assert_no_private_data_leaked(p2.forced_reply)
    engine.finalize_turn(interrupted=False)
    assert engine.is_call_closed() is True
    assert len(router.history) == 0


# Scenario 11: Student interrupts Sara during identity verification
def test_scenario_11_interruption_during_identity_verification_preserves_safety() -> None:
    """Interrupting during opening or clarification preserves unverified state and allows verification next."""
    engine, adapter, _router, _provider, _sm = _build_engine([])
    adapter.get_opening_greeting()
    adapter.confirm_opening_played(interrupted=True)
    assert adapter.security_state.identity_verified is False
    assert adapter.stage == PostAdmissionStage.IDENTITY_VERIFICATION

    p1 = engine.prepare_turn("Haan?")
    assert adapter.security_state.identity_verified is False
    assert adapter.stage == PostAdmissionStage.IDENTITY_VERIFICATION
    assert p1.forced_reply is not None
    adapter.finalize_turn(interrupted=True)

    # Next turn verifies with minor STT variation -> proceeds immediately to CONGRATULATIONS
    p2 = engine.prepare_turn("Ji, main Arav Sarma bol raha hoon.")
    assert adapter.security_state.identity_verified is True
    assert adapter.stage == PostAdmissionStage.CONGRATULATIONS
    assert p2.forced_reply is None


# Scenario 12: Verified student continues into existing onboarding flow (and post-verification contradiction stays enforced)
def test_scenario_12_verified_student_continues_onboarding_flow() -> None:
    """Verified student (via minor STT variation) advances smoothly through onboarding with privacy intact."""
    async def _run() -> None:
        engine, adapter, router, provider, sm = _build_engine(
            [
                "Aarav, आपके Online MBA admission at Amity University Online के लिए बहुत-बहुत congratulations!",
                "Thank you for sharing your feedback! Let me introduce your mentor Rohan Mehta.",
            ]
        )
        adapter.get_opening_greeting()
        p1 = engine.prepare_turn("Haan, main Arav Sharma bol raha hoon.")
        assert adapter.security_state.identity_verified is True
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS
        assert p1.runtime_context is not None
        assert "Amity University Online" in p1.runtime_context
        assert "+91-9800011223" not in p1.runtime_context

        g1 = await engine.generate_and_evaluate(
            p1, turn_id=1, generation_id=sm.generation_id, defer_history_commit=True
        )
        assert g1 is not None and g1.privacy_blocked is False
        await engine.commit_deferred_history(interrupted=False, generation_id=sm.generation_id)
        engine.finalize_turn(interrupted=False)
        assert adapter.stage == PostAdmissionStage.RECORDING_DISCLOSURE
        assert len(provider.requests) == 1
        assert len(router.history) == 2

    asyncio.run(_run())
