"""Offline regression tests for Phase 2.8 natural Hinglish style, script consistency, and safety."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from conversation.state import ConversationStateManager
from engine import ConversationEngine, LoadedPrompt, PostAdmissionContextAdapter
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
        full_name_devanagari="आरव शर्मा",
        university_name="Amity University Online",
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


def test_prompt_contains_hinglish_script_and_anti_formal_rules() -> None:
    """sara_system_prompt.txt defines Hinglish code-switching, script rules, and avoids formal Hindi."""
    prompt_path = (
        Path(__file__).resolve().parent.parent / "prompts" / "sara_system_prompt.txt"
    )
    text = prompt_path.read_text(encoding="utf-8")

    assert "Hindi-dominant Hinglish" in text
    assert "English-dominant Hinglish" in text
    assert "write Hindi words in Devanagari script and English words" in text
    assert "Never transliterate English terms into Devanagari" in text
    assert "आपके admission के लिए बहुत-बहुत congratulations!" in text
    assert "Academic या non-academic" in text
    assert "dedicated mentor से introduce" in text
    assert "अकादमिक और गैर-अकादमिक" in text  # listed as phrase to avoid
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


def test_hindi_and_english_dominant_hinglish_preserve_student_info_and_privacy() -> None:
    """Both Hindi-dominant and English-dominant turns preserve student/program/university names and privacy."""
    async def _run() -> None:
        prompt_path = (
            Path(__file__).resolve().parent.parent / "prompts" / "sara_system_prompt.txt"
        )
        loaded_prompt = LoadedPrompt(
            path=prompt_path,
            text=prompt_path.read_text(encoding="utf-8"),
            is_default=True,
        )
        # Scenario A (isolated): Unverified turn must be blocked by Python identity gate.
        unver_sm = ConversationStateManager()
        unver_provider = _RecordingProvider([])
        unver_router = FallbackLLMRouter(
            primary=unver_provider,
            system_prompt=loaded_prompt.text,
            is_generation_current=unver_sm.is_generation_current,
        )
        unver_adapter = PostAdmissionContextAdapter(_sample_student())
        unver_engine = ConversationEngine(
            unver_router,
            loaded_prompt=loaded_prompt,
            role_adapter=unver_adapter,
            is_generation_current=unver_sm.is_generation_current,
        )
        p_unver = unver_engine.prepare_turn("Yes")
        assert unver_adapter.stage == PostAdmissionStage.IDENTITY_VERIFICATION
        assert unver_adapter.security_state.identity_verified is False
        assert p_unver.forced_reply is not None
        assert "Amity University Online" not in p_unver.forced_reply
        assert "Online MBA" not in p_unver.forced_reply
        assert len(unver_provider.requests) == 0

        # Scenario B (fresh isolated adapter/engine): Hindi-dominant verification -> CONGRATULATIONS.
        sm = ConversationStateManager()
        provider = _RecordingProvider(
            [
                "Aarav, आपके Online MBA admission at Amity University Online के लिए बहुत-बहुत congratulations!",
                "Sure Aarav, your mentor Ananya will help you with all academic and non-academic queries.",
            ]
        )
        router = FallbackLLMRouter(
            primary=provider,
            system_prompt=loaded_prompt.text,
            is_generation_current=sm.is_generation_current,
        )
        adapter = PostAdmissionContextAdapter(_sample_student())
        engine = ConversationEngine(
            router,
            loaded_prompt=loaded_prompt,
            role_adapter=adapter,
            is_generation_current=sm.is_generation_current,
        )

        # Hindi-dominant verification -> CONGRATULATIONS with Hinglish prompt + student records.
        p_hi = engine.prepare_turn(
            "जी मैं आरव शर्मा बोल रहा हूँ।",
            detected_language="hi-IN",
            language_confidence=0.98,
        )
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS
        assert p_hi.active_language == "hi-IN"
        assert p_hi.system_instruction is not None
        assert "Hindi-dominant Hinglish" in p_hi.system_instruction
        assert "Amity University Online" in p_hi.system_instruction
        assert "Online MBA" in p_hi.system_instruction
        g_hi = await engine.generate_and_evaluate(
            p_hi, turn_id=1, generation_id=sm.generation_id, defer_history_commit=True
        )
        assert g_hi is not None and g_hi.privacy_blocked is False
        assert "Amity University Online" in g_hi.final_reply
        await engine.commit_deferred_history(
            interrupted=False, generation_id=sm.generation_id
        )
        engine.finalize_turn(interrupted=False)
        assert adapter.stage == PostAdmissionStage.RECORDING_DISCLOSURE

        # English-dominant turn -> active_language switches cleanly to en-IN.
        p_en = engine.prepare_turn(
            "Okay, please tell me about my mentor.",
            detected_language="en-IN",
            language_confidence=0.98,
        )
        assert p_en.active_language == "en-IN"
        assert p_en.system_instruction is not None
        assert "English-dominant Hinglish" in p_en.system_instruction
        assert "+919876543210" not in p_en.system_instruction
        g_en = await engine.generate_and_evaluate(
            p_en, turn_id=2, generation_id=sm.generation_id, defer_history_commit=True
        )
        assert g_en is not None and g_en.privacy_blocked is False
        assert "+919876543210" not in g_en.final_reply

    asyncio.run(_run())
