"""Offline regression tests for Fix A (summary consistency) and Fix B (interrupted-turn continuity)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from conversation.state import ConversationStateManager
from engine import ConversationEngine, PostAdmissionContextAdapter
from engine.post_call_summary import SummaryMessage, generate_post_call_summary
from llm import FallbackLLMRouter, LLMRequest, LLMResponse
from workflows import MentorInfo, PostAdmissionStage, StudentContext


def test_interrupted_post_admission_llm_and_fallback_summaries_enforce_follow_up() -> None:
    """Verified interrupted/incomplete/error summaries enforce follow_up_required, next_action, and stage progress."""
    async def _run() -> None:
        wf_progress = {
            "stage": "MENTOR_INTRO_AND_SUPPORT",
            "completed_topics": ["congratulations", "recording_disclosure", "counselor_feedback"],
            "call_closed": False,
        }
        messages = [
            SummaryMessage(speaker="student", text="Yes, Aarav Sharma speaking.", turn_number=1),
            SummaryMessage(speaker="sara", text="Introducing mentor...", turn_number=4, interrupted=True),
        ]

        # 1. LLM path where LLM erroneously returns follow_up_required=false, next_action=null, generic progress.
        async def _optimistic_llm(req: LLMRequest) -> str:
            payload = json.loads(req.user_text)
            assert payload["workflow_state"]["final_stage"] == "MENTOR_INTRO_AND_SUPPORT"
            assert payload["workflow_state"]["completed_topics"] == wf_progress["completed_topics"]
            return json.dumps(
                {
                    "conversation_summary": "Call was interrupted during mentor intro.",
                    "key_points": ["Identity verified."],
                    "follow_up_required": False,
                    "follow_up_details": None,
                    "post_admission": {
                        "identity_status": "verified",
                        "university_name": "Amity University Online",
                        "program_name": "Online MBA",
                        "onboarding_progress": "Admission process completed; welcome call initiated.",
                        "documents_discussed": [],
                        "documents_pending": [],
                        "mentor_details": "Rohan Mehta",
                        "student_feedback": "Neutral",
                        "issues_or_concerns": [],
                        "next_action": None,
                    },
                }
            )

        s_llm = await generate_post_call_summary(
            call_id="call-int-llm",
            agent_id="sara_post_admission",
            agent_name="Sara",
            call_started_at="2026-12-07T11:47:30Z",
            call_ended_at="2026-12-07T11:50:04Z",
            call_status="interrupted",
            call_duration_seconds=154.6,
            messages=messages,
            identity_verified=True,
            wrong_person_detected=False,
            authorized_context={"university_name": "Amity University Online", "program_name": "Online MBA"},
            llm_complete=_optimistic_llm,
            final_stage="MENTOR_INTRO_AND_SUPPORT",
            workflow_progress=wf_progress,
        )
        assert s_llm.summary_source == "llm"
        assert s_llm.follow_up_required is True
        assert s_llm.follow_up_details is not None
        assert s_llm.post_admission is not None
        assert s_llm.post_admission.next_action is not None
        assert "MENTOR_INTRO_AND_SUPPORT" in (s_llm.post_admission.onboarding_progress or "")
        assert "congratulations, recording_disclosure, counselor_feedback" in (
            s_llm.post_admission.onboarding_progress or ""
        )

        # 2. Deterministic fallback path (llm_complete=None) also enforces consistency.
        s_fb = await generate_post_call_summary(
            call_id="call-int-fb",
            agent_id="sara_post_admission",
            agent_name="Sara",
            call_started_at="2026-12-07T11:47:30Z",
            call_ended_at="2026-12-07T11:50:04Z",
            call_status="incomplete",
            call_duration_seconds=90.0,
            messages=messages,
            identity_verified=True,
            wrong_person_detected=False,
            llm_complete=None,
            final_stage="MENTOR_INTRO_AND_SUPPORT",
            workflow_progress=wf_progress,
        )
        assert s_fb.summary_source == "deterministic_fallback"
        assert s_fb.follow_up_required is True
        assert s_fb.follow_up_details is not None
        assert s_fb.post_admission is not None
        assert s_fb.post_admission.next_action is not None
        assert "MENTOR_INTRO_AND_SUPPORT" in (s_fb.post_admission.onboarding_progress or "")

        # 3. Wrong-person privacy behavior remains untouched.
        s_wp = await generate_post_call_summary(
            call_id="call-wp",
            agent_id="sara_post_admission",
            agent_name="Sara",
            call_started_at="2026-12-07T11:47:30Z",
            call_ended_at="2026-12-07T11:48:00Z",
            call_status="closed_wrong_person",
            call_duration_seconds=30.0,
            messages=messages,
            identity_verified=False,
            wrong_person_detected=True,
            final_stage="WRONG_PERSON",
        )
        assert s_wp.summary_source == "privacy_redacted"
        assert s_wp.follow_up_required is False

    asyncio.run(_run())


def test_interrupted_mentor_intro_retains_student_utterance_and_avoids_monologue_repeat() -> None:
    """Interrupted mentor intro passes interruption marker + student utterance without committing unheard assistant text."""
    class _RecordingProvider:
        def __init__(self, outcomes: list[str]) -> None:
            self._outcomes = list(outcomes)
            self.requests: list[LLMRequest] = []

        provider_name = "gemini"
        model_name = "gemini-test"

        async def generate(self, request: LLMRequest) -> LLMResponse:
            self.requests.append(request)
            return LLMResponse(
                text=self._outcomes.pop(0),
                provider=self.provider_name,
                model=self.model_name,
                latency_seconds=0.05,
            )

    async def _run() -> None:
        sm = ConversationStateManager()
        provider = _RecordingProvider(
            [
                "Long mentor introduction monologue that gets interrupted...",
                "Discount ke liye aapke mentor Rohan Mehta aapko guide karenge; aage badhein?",
            ]
        )
        router = FallbackLLMRouter(
            primary=provider,
            system_prompt="You are Sara.",
            is_generation_current=sm.is_generation_current,
        )
        student = StudentContext(
            student_id="CV-9001",
            full_name="Aarav Sharma",
            university_name="Amity Online",
            program_name="Online MBA",
            counselor_name="Riya",
            mentor=MentorInfo(name="Rohan Mehta", contact="+919876543210", is_verified=True),
        )
        adapter = PostAdmissionContextAdapter(student)
        engine = ConversationEngine(
            router,
            role_adapter=adapter,
            is_generation_current=sm.is_generation_current,
        )

        # Advance to MENTOR_INTRO_AND_SUPPORT
        adapter.prepare_turn("Yes, I am Aarav Sharma.")
        adapter.finalize_turn(interrupted=False)  # -> RECORDING_DISCLOSURE
        adapter.finalize_turn(interrupted=False)  # -> COUNSELOR_FEEDBACK
        adapter.prepare_turn("Counselor was okay.")  # -> MENTOR_INTRO_AND_SUPPORT
        assert adapter.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT

        # Turn 5: Student asks discount question during MENTOR_INTRO_AND_SUPPORT, then interrupts Sara.
        p1 = engine.prepare_turn("ये सब हो जाएगा discount में?")
        gen1 = sm.generation_id
        await engine.generate_and_evaluate(
            p1, turn_id=5, generation_id=gen1, defer_history_commit=True
        )
        sm.interrupt(reason="barge-in")
        await engine.commit_deferred_history(interrupted=True, generation_id=gen1)
        engine.finalize_turn(interrupted=True)

        # Unheard assistant monologue is NOT in router history, and stage remains MENTOR_INTRO_AND_SUPPORT.
        assert len(router.history) == 0
        assert adapter.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT

        # Turn 6: Student says "Yes." -> runtime context includes interruption marker, stage, and unresolved discount utterance.
        p2 = engine.prepare_turn("Yes.")
        assert p2.system_instruction is not None
        assert "Previous Turn Interrupted: Yes" in p2.system_instruction
        assert "MENTOR_INTRO_AND_SUPPORT" in p2.system_instruction
        assert "Interruption Recovery Rule" in p2.system_instruction
        assert "ये सब हो जाएगा discount में?" in p2.system_instruction
        assert "+919876543210" not in p2.system_instruction

        gen2 = sm.generation_id
        await engine.generate_and_evaluate(
            p2, turn_id=6, generation_id=gen2, defer_history_commit=True
        )
        assert provider.requests[1].history == ()
        await engine.commit_deferred_history(interrupted=False, generation_id=gen2)
        engine.finalize_turn(interrupted=False)
        assert adapter.stage == PostAdmissionStage.DOCUMENT_FOLLOWUP

    asyncio.run(_run())


def test_phase211x_mentor_document_and_early_discussion_context_gating() -> None:
    """Verified mentor/documents appear post-verification without phone exposure or counselor substitution."""
    from workflows.models import DocumentItem, DocumentStatus, MentorInfo, StudentContext

    student = StudentContext(
        student_id="CV-STU-1042",
        full_name="Aarav Sharma",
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
        documents_known=True,
        documents=(
            DocumentItem(name="Aadhaar", status=DocumentStatus.VERIFIED),
            DocumentItem(name="Photograph", status=DocumentStatus.VERIFIED),
            DocumentItem(name="10th Marksheet", status=DocumentStatus.VERIFIED),
            DocumentItem(name="12th Marksheet", status=DocumentStatus.PENDING),
            DocumentItem(name="Signature", status=DocumentStatus.UNDER_REVIEW),
        ),
    )
    adapter = PostAdmissionContextAdapter(student)

    # Pre-verification: no student, mentor, or document details leaked.
    p_unverified = adapter.prepare_turn("Hello")
    assert p_unverified.runtime_context is not None
    assert "Identity Verified: False" in p_unverified.runtime_context
    assert "Rohan Mehta" not in p_unverified.runtime_context
    assert "12th Marksheet" not in p_unverified.runtime_context
    assert "+91-9800011223" not in p_unverified.runtime_context

    # Verify identity -> CONGRATULATIONS stage already includes verified mentor + distinct doc statuses.
    p_verified = adapter.prepare_turn("Yes, I am Aarav Sharma.")
    ctx = p_verified.runtime_context or ""
    assert "Identity Verified: True" in ctx
    assert "Assigned Mentor (VERIFIED): Rohan Mehta (Senior Student Mentor)" in ctx
    assert "Mentor Support Hours (VERIFIED): Mon-Sat 10 AM - 7 PM" in ctx
    assert "+91-9800011223" not in ctx
    assert "Document Check Policy (STRICT): Do NOT list or mention which specific documents are verified, under review, or pending." in ctx
    assert "Pending Documents:" not in ctx
    assert "Under Review Documents:" not in ctx
    assert "Verified Documents:" not in ctx
    assert "12th Marksheet" not in ctx

    # Early mentor/document discussion updates discussed_topics without falsely completing stages.
    adapter.finalize_turn(interrupted=False)  # -> RECORDING_DISCLOSURE
    p_rec = adapter.prepare_turn("Tell me about my mentor and documents")
    assert "Admission Counselor (NOT Assigned Mentor): Priya Verma" in (p_rec.runtime_context or "")
    adapter.evaluate_output("आपके mentor Rohan Mehta हैं और क्या आपने अपने documents upload कर दिए हैं?")
    summary = adapter.get_summary()
    assert "mentor_intro" in summary["discussed_topics"]
    assert "document_followup" in summary["discussed_topics"]
    assert "mentor_intro" not in summary["completed_topics"]
    assert "document_followup" not in summary["completed_topics"]


def test_document_upload_yes_no_branches_and_referral_program() -> None:
    """Document stage checks upload yes/no without naming docs, handles No->mentor help, and delivers referral."""
    from pathlib import Path
    from workflows.models import StudentContext

    sample_path = Path(__file__).resolve().parent.parent / "student_sample.json"
    student = StudentContext.from_json_file(sample_path)

    # 1. YES branch -> advances to REFERRAL_PROGRAM with warm appreciation + ₹10,000 university-to-university referral.
    adapter_yes = PostAdmissionContextAdapter(student)
    adapter_yes.get_opening_greeting()
    adapter_yes.prepare_turn("Yes, Aarav speaking.")
    adapter_yes.finalize_turn(interrupted=False)  # -> RECORDING_DISCLOSURE
    adapter_yes.prepare_turn("Okay")
    adapter_yes.finalize_turn(interrupted=False)  # -> COUNSELOR_FEEDBACK
    adapter_yes.prepare_turn("Counselor was helpful")
    adapter_yes.finalize_turn(interrupted=False)  # -> DOCUMENT_FOLLOWUP

    p_yes = adapter_yes.prepare_turn("Yes, I have uploaded my documents.")
    yes_ctx = p_yes.runtime_context or ""
    assert p_yes.stage_label == "REFERRAL_PROGRAM"
    assert "Great!" in yes_ctx
    assert "up to ₹10,000" in yes_ctx
    assert "university to university" in yes_ctx
    assert "12th Marksheet" not in yes_ctx

    # 2. NO branch -> urges fast upload for LMS access + mentor help for uploading & choosing right docs, then advances.
    adapter_no = PostAdmissionContextAdapter(student)
    adapter_no.get_opening_greeting()
    adapter_no.prepare_turn("Yes, Aarav speaking.")
    adapter_no.finalize_turn(interrupted=False)  # -> RECORDING_DISCLOSURE
    adapter_no.prepare_turn("Okay")
    adapter_no.finalize_turn(interrupted=False)  # -> COUNSELOR_FEEDBACK
    adapter_no.prepare_turn("Counselor was helpful")
    adapter_no.finalize_turn(interrupted=False)  # -> DOCUMENT_FOLLOWUP

    p_no = adapter_no.prepare_turn("No, not yet.")
    no_ctx = p_no.runtime_context or ""
    assert p_no.stage_label == "DOCUMENT_FOLLOWUP"
    assert "NOT UPLOADED YET" in no_ctx
    assert "LMS access" in no_ctx
    assert "Rohan Mehta" in no_ctx
    assert "choosing the right documents" in no_ctx
    assert "12th Marksheet" not in no_ctx

    adapter_no.finalize_turn(interrupted=False)
    assert adapter_no.stage.value == "REFERRAL_PROGRAM"
    p_ref = adapter_no.prepare_turn("Okay, I will upload fast.")
    assert p_ref.stage_label == "REFERRAL_PROGRAM"
    assert "up to ₹10,000" in (p_ref.runtime_context or "")


def test_phase211x_unverified_mentor_does_not_substitute_counselor() -> None:
    """Missing or unverified mentor never substitutes counselor_name in context or summary."""
    from workflows.models import MentorInfo, StudentContext

    student = StudentContext(
        student_id="CV-STU-1043",
        full_name="Aarav Sharma",
        university_name="Amity University Online",
        program_name="Online MBA",
        counselor_name="Priya Verma",
        mentor=MentorInfo(name="Unverified Name", is_verified=False),
    )
    adapter = PostAdmissionContextAdapter(student)
    adapter.prepare_turn("Yes, I am Aarav Sharma.")
    adapter.finalize_turn(interrupted=False)  # -> RECORDING_DISCLOSURE
    p = adapter.prepare_turn("Okay")
    ctx = p.runtime_context or ""
    assert "Assigned Mentor: Unavailable in current record" in ctx
    assert "Unverified Name" not in ctx
    assert "Admission Counselor (NOT Assigned Mentor): Priya Verma" in ctx


def test_phase211x_summary_corrects_mentor_and_document_statuses() -> None:
    """Summary validation enforces verified mentor, separates under_review from pending, and preserves discussed topics."""
    async def _run() -> None:
        auth_ctx = {
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
            "counselor_name": "Priya Verma",
            "mentor": {
                "name": "Rohan Mehta",
                "role": "Senior Student Mentor",
                "availability": "Mon-Sat 10 AM - 7 PM",
                "is_verified": True,
            },
            "documents_known": True,
            "documents": [
                {"name": "Aadhaar", "status": "verified"},
                {"name": "Photograph", "status": "verified"},
                {"name": "10th Marksheet", "status": "verified"},
                {"name": "12th Marksheet", "status": "pending"},
                {"name": "Signature", "status": "under_review"},
            ],
        }
        wf_progress = {
            "stage": "COUNSELOR_FEEDBACK",
            "completed_topics": ["congratulations", "recording_disclosure"],
            "discussed_topics": ["congratulations", "recording_disclosure", "mentor_intro", "document_followup"],
            "call_closed": False,
        }

        async def _flawed_llm(_req: LLMRequest) -> str:
            return json.dumps(
                {
                    "conversation_summary": "Discussed onboarding.",
                    "key_points": ["Identity verified."],
                    "follow_up_required": False,
                    "follow_up_details": None,
                    "post_admission": {
                        "identity_status": "verified",
                        "university_name": "Amity University Online",
                        "program_name": "Online MBA",
                        "onboarding_progress": "Completed",
                        "documents_discussed": ["12th Marksheet (pending)", "Signature (pending)"],
                        "documents_pending": ["12th Marksheet", "Signature"],
                        "mentor_details": "Priya Verma",
                        "student_feedback": None,
                        "issues_or_concerns": [],
                        "next_action": None,
                    },
                }
            )

        s = await generate_post_call_summary(
            call_id="call-211x-1",
            agent_id="sara_post_admission",
            agent_name="Sara",
            call_started_at="2026-12-08T10:00:00Z",
            call_ended_at="2026-12-08T10:03:00Z",
            call_status="incomplete",
            call_duration_seconds=180.0,
            messages=[SummaryMessage(speaker="sara", text="Hello", turn_number=0)],
            identity_verified=True,
            wrong_person_detected=False,
            authorized_context=auth_ctx,
            llm_complete=_flawed_llm,
            final_stage="COUNSELOR_FEEDBACK",
            workflow_progress=wf_progress,
        )
        assert s.call_status == "incomplete"
        assert s.post_admission is not None
        assert s.post_admission.mentor_details == "Rohan Mehta (Senior Student Mentor)"
        assert s.post_admission.documents_pending == ("12th Marksheet",)
        assert "Signature (under_review)" in s.post_admission.documents_discussed
        assert "Signature (pending)" not in s.post_admission.documents_discussed
        assert "Topics discussed: mentor_intro, document_followup" in (
            s.post_admission.onboarding_progress or ""
        )

        # Unverified mentor in authorized_context clears counselor substitution.
        unverified_auth = dict(auth_ctx)
        unverified_auth["mentor"] = None
        s_unverified = await generate_post_call_summary(
            call_id="call-211x-2",
            agent_id="sara_post_admission",
            agent_name="Sara",
            call_started_at="2026-12-08T10:00:00Z",
            call_ended_at="2026-12-08T10:03:00Z",
            call_status="completed_verified",
            call_duration_seconds=180.0,
            messages=[SummaryMessage(speaker="sara", text="Hello", turn_number=0)],
            identity_verified=True,
            wrong_person_detected=False,
            authorized_context=unverified_auth,
            llm_complete=_flawed_llm,
            final_stage="CALL_CLOSURE",
            workflow_progress={"stage": "CALL_CLOSURE", "completed_topics": ["congratulations"], "call_closed": True},
        )
        assert s_unverified.call_status == "completed_verified"
        assert s_unverified.post_admission is not None
        assert s_unverified.post_admission.mentor_details is None

    asyncio.run(_run())
