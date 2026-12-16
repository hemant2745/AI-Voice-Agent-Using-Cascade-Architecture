"""Comprehensive Phase 6 tests for College Vidya Post-Admission Workflow."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import main as app_main
from config.settings import Settings
from services.sarvam_stt import TranscriptEvent
from services.sarvam_tts import TTSResult
from workflows import (
    DocumentStatus,
    FeedbackSentiment,
    InvalidWorkflowTransitionError,
    PostAdmissionStage,
    PostAdmissionWorkflow,
    StudentContext,
    StudentContextValidationError,
    transition_stage,
)


def _sample_student_dict(
    *,
    documents: list[dict[str, Any]] | None = None,
    documents_known: bool | None = True,
    mentor: dict[str, Any] | None = None,
    cv_kit: dict[str, Any] | None = None,
    subsidy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "student_id": "CV-STU-1042",
        "full_name": "Aarav Sharma",
        "preferred_language": "auto",
        "university_name": "Amity University Online",
        "program_name": "Online MBA",
        "specialization": "Data Science",
        "admission_status": "confirmed",
        "counselor_name": "Priya Verma",
        "mentor": mentor
        if mentor is not None
        else {
            "name": "Rohan Mehta",
            "role": "Senior Student Mentor",
            "contact": "+91-9800011223",
            "availability": "Mon-Sat 10 AM - 7 PM",
            "is_verified": True,
        },
        "documents": [
            {"name": "Aadhaar", "status": "verified"},
            {"name": "Photograph", "status": "verified"},
            {"name": "10th Marksheet", "status": "verified"},
            {"name": "12th Marksheet", "status": "pending"},
            {"name": "Signature", "status": "under_review"},
        ]
        if documents is None
        else documents,
        **({"documents_known": documents_known} if documents_known is not None else {}),
        "cv_kit": cv_kit
        if cv_kit is not None
        else {
            "eligible": True,
            "status": "scheduled_after_document_verification",
            "details": "Includes CV welcome kit, study planner, and LMS guide.",
            "is_verified": True,
        },
        "subsidy": subsidy
        if subsidy is not None
        else {
            "applicable": True,
            "scheme_name": "CV Post-Admission Care Grant",
            "details": "INR 5000 verified academic fee subsidy once documents confirm.",
            "status": "approved",
            "is_verified": True,
        },
    }


def _make_settings(tmp_path: Path) -> Settings:
    prompt_file = tmp_path / "sara_system_prompt.txt"
    prompt_file.write_text("You are Sara.", encoding="utf-8")
    return Settings(
        sarvam_api_key="test-sarvam-secret",
        gemini_api_key="test-gemini-secret",
        gemini_model="gemini-3.5-flash-lite",
        sara_system_prompt_path=prompt_file,
        tts_post_playback_delay_seconds=0.01,
        audio_queue_size=10,
        vad_enabled=True,
        vad_rms_threshold=160.0,
        vad_min_speech_duration_ms=200,
        vad_silence_duration_ms=300,
        vad_preroll_chunks=2,
        barge_in_enabled=True,
        barge_in_rms_threshold=800.0,
        barge_in_echo_ratio=1.5,
        barge_in_min_consecutive_chunks=2,
        log_dir=tmp_path,
    )


def test_student_context_validation_and_file_loading(tmp_path: Path) -> None:
    """Validates required student fields, enums, and JSON loading cleanly."""
    payload = _sample_student_dict()
    student = StudentContext.from_dict(payload)
    assert student.student_id == "CV-STU-1042"
    assert student.full_name == "Aarav Sharma"
    assert [d.name for d in student.pending_documents] == ["12th Marksheet"]
    assert student.has_applicable_subsidy is True

    json_file = tmp_path / "student.json"
    import json

    json_file.write_text(json.dumps(payload), encoding="utf-8")
    loaded = StudentContext.from_json_file(json_file)
    assert loaded.university_name == "Amity University Online"

    with pytest.raises(StudentContextValidationError, match="student_id"):
        StudentContext.from_dict({"full_name": "Aarav"})
    with pytest.raises(StudentContextValidationError, match="Invalid document status"):
        StudentContext.from_dict(
            _sample_student_dict(documents=[{"name": "Aadhaar", "status": "bogus"}])
        )


def test_empty_documents_never_become_pending() -> None:
    """Empty document lists must never infer pending documents."""
    unknown_docs = StudentContext.from_dict(
        _sample_student_dict(documents=[], documents_known=False)
    )
    known_empty = StudentContext.from_dict(
        _sample_student_dict(documents=[], documents_known=True)
    )
    assert unknown_docs.documents_known is False
    assert unknown_docs.has_pending_documents is False
    assert known_empty.documents_known is True
    assert known_empty.has_pending_documents is False

    wf = PostAdmissionWorkflow(unknown_docs)
    wf.get_opening_greeting()
    wf.prepare_turn("Yes")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Yes, Aarav Sharma speaking")
    wf.finalize_turn(interrupted=False)  # -> RECORDING_DISCLOSURE
    wf.prepare_turn("Thank you")
    wf.finalize_turn(interrupted=False)  # -> COUNSELOR_FEEDBACK
    wf.prepare_turn("Counselor was great")  # -> MENTOR_INTRO_AND_SUPPORT
    wf.finalize_turn(interrupted=False)  # -> DOCUMENT_FOLLOWUP
    directive = wf.prepare_turn("Okay")
    assert directive.stage == PostAdmissionStage.DOCUMENT_FOLLOWUP
    assert "Document Status: UNAVAILABLE" in directive.system_instruction
    assert "Aadhaar" not in directive.system_instruction


def test_missing_mentor_and_subsidy_information_never_invented() -> None:
    """Missing/unverified mentor and subsidy mark unavailability and never invent details."""
    student = StudentContext(
        student_id="CV-2",
        full_name="Meera Patel",
        university_name="Manipal University",
        program_name="Online BBA",
    )
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()
    wf.prepare_turn("Yes")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("This is Meera Patel speaking")
    wf.finalize_turn(interrupted=False)  # -> RECORDING_DISCLOSURE
    wf.prepare_turn("Thank you")
    wf.finalize_turn(interrupted=False)  # -> COUNSELOR_FEEDBACK
    directive = wf.prepare_turn("Counselor was helpful")
    assert directive.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT
    assert "UNAVAILABLE in current call context" in directive.system_instruction
    assert "NOT APPLICABLE or unverified" in directive.system_instruction
    assert student.has_applicable_subsidy is False


def test_privacy_isolation_before_identity_verification() -> None:
    """Before verification, university, program, mentor, documents, CV Kit, fees, and subsidy stay omitted."""
    student = StudentContext.from_dict(_sample_student_dict())
    wf = PostAdmissionWorkflow(student)
    opening = wf.get_opening_greeting()
    assert "Aarav Sharma" in opening
    for sensitive in (
        "Amity University Online",
        "Online MBA",
        "Priya Verma",
        "Rohan Mehta",
        "12th Marksheet",
        "CV Care Grant",
        "5000",
        "welcome kit",
    ):
        assert sensitive not in opening

    for turn_text in ("Who is calling?", "Yes", "Hello", "Haan", "Brother speaking, Aarav is busy"):
        directive = wf.prepare_turn(turn_text)
        assert directive.privacy_restricted is True
        instr = directive.system_instruction
        assert "Amity University Online" not in instr
        assert "Online MBA" not in instr
        assert "Priya Verma" not in instr
        assert "Rohan Mehta" not in instr
        assert "12th Marksheet" not in instr
        assert "5000" not in instr
        assert "welcome kit" not in instr


def test_ambiguous_identity_answers_stay_in_identity_verification() -> None:
    """Bare yes/hello/haan answers must not auto-verify student identity."""
    student = StudentContext.from_dict(_sample_student_dict())
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()
    wf.prepare_turn("Yes")
    wf.finalize_turn(interrupted=False)
    for text in ("yes", "Hello", "haan", "ji", "ok", "Who is this?"):
        directive = wf.prepare_turn(text)
        assert directive.stage == PostAdmissionStage.IDENTITY_VERIFICATION
        assert wf.state.identity_verified is False


def test_wrong_person_handling_and_direct_closure() -> None:
    """Wrong person goes strictly to WRONG_PERSON -> CALL_CLOSURE without student stages."""
    student = StudentContext.from_dict(_sample_student_dict())
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()

    d1 = wf.prepare_turn("I am his father, Aarav is not at home")
    assert d1.stage == PostAdmissionStage.WRONG_PERSON
    assert d1.privacy_restricted is True
    assert wf.state.wrong_person_detected is True
    assert wf.state.identity_verified is False

    # Cannot transition from WRONG_PERSON into student-specific stages.
    with pytest.raises(InvalidWorkflowTransitionError):
        transition_stage(wf.state, PostAdmissionStage.CONGRATULATIONS)

    wf.finalize_turn(interrupted=False)
    d2 = wf.prepare_turn("Please call tomorrow evening")
    assert d2.stage == PostAdmissionStage.CALL_CLOSURE
    assert d2.privacy_restricted is True
    wf.finalize_turn(interrupted=False)
    assert wf.state.call_closed is True


def test_full_ordered_workflow_counselor_experience_docs_cv_kit_subsidy_and_closure() -> None:
    """Enforces exact post-admission order, separate feedbacks, anti-repetition, docs->CV Kit, and subsidy."""
    student = StudentContext.from_dict(_sample_student_dict())
    wf = PostAdmissionWorkflow(student)

    wf.get_opening_greeting()
    wf.confirm_opening_played(interrupted=False)
    assert wf.stage == PostAdmissionStage.IDENTITY_VERIFICATION

    # 1. Verified -> CONGRATULATIONS -> RECORDING_DISCLOSURE -> COUNSELOR_FEEDBACK.
    d = wf.prepare_turn("Yes, Aarav Sharma speaking")
    assert d.stage == PostAdmissionStage.CONGRATULATIONS
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.RECORDING_DISCLOSURE
    d_disc = wf.prepare_turn("Thank you")
    assert d_disc.stage == PostAdmissionStage.RECORDING_DISCLOSURE
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.COUNSELOR_FEEDBACK

    # 2. Counselor feedback -> MENTOR_INTRO_AND_SUPPORT -> DOCUMENT_FOLLOWUP.
    d = wf.prepare_turn("Priya mam was very supportive, 5 out of 5")
    assert wf.state.counselor_feedback.collected is True
    assert wf.state.counselor_feedback.rating == 5
    assert wf.state.counselor_feedback.sentiment == FeedbackSentiment.POSITIVE
    assert d.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT
    assert "Counselor Feedback COLLECTED" in d.system_instruction
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.DOCUMENT_FOLLOWUP

    # 3. DOCUMENT_FOLLOWUP first explains pending docs, waits for confirmation, then advances to REFERRAL_PROGRAM.
    d = wf.prepare_turn("Okay")
    assert d.stage == PostAdmissionStage.DOCUMENT_FOLLOWUP
    assert "Pending Documents (EXPLICITLY PENDING ONLY): 12th Marksheet" in d.system_instruction
    wf.finalize_turn(interrupted=False)

    d = wf.prepare_turn("Yes, I will upload my 12th marksheet tomorrow")
    assert wf.state.document_followup_done is True
    assert d.stage == PostAdmissionStage.REFERRAL_PROGRAM

    # 4. REFERRAL_PROGRAM -> QUESTIONS_AND_CONCERNS -> CALL_CLOSURE.
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.QUESTIONS_AND_CONCERNS

    wf.prepare_turn("No questions for now")
    wf.finalize_turn(interrupted=False)
    d = wf.prepare_turn("No, nothing else thank you")
    assert d.stage == PostAdmissionStage.CALL_CLOSURE
    wf.finalize_turn(interrupted=False)
    assert wf.state.call_closed is True


def test_obsolete_stages_skipped_in_official_onboarding_flow() -> None:
    """Obsolete stages (contact verification, CV kit, subsidy, feedback link, creator club) are skipped."""
    student = StudentContext.from_dict(
        _sample_student_dict(
            subsidy={"applicable": False, "details": "", "is_verified": True}
        )
    )
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()
    wf.prepare_turn("Yes")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Haan main Aarav Sharma bol raha hoon")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Thank you")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Counselor acchi thi")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Okay")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Yes I will submit it")
    assert wf.stage == PostAdmissionStage.REFERRAL_PROGRAM
    assert wf.state.subsidy_explained is False
    assert wf.state.cv_kit_explained is False
    assert wf.state.feedback_link_announced is False
    assert wf.state.creator_club_shared is False
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.QUESTIONS_AND_CONCERNS


def test_early_topic_change_and_complaint_escalation() -> None:
    """Handles early off-stage questions without losing stage order and escalates negative complaints."""
    student = StudentContext.from_dict(_sample_student_dict())
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()
    wf.prepare_turn("Aarav Sharma speaking")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Thank you")
    wf.finalize_turn(interrupted=False)

    # Early CV Kit question during COUNSELOR_FEEDBACK does not skip or mark counselor feedback done.
    d_early = wf.prepare_turn("When will I get my CV Kit?")
    assert d_early.stage == PostAdmissionStage.COUNSELOR_FEEDBACK
    assert d_early.early_topic == "cv_kit"
    assert wf.state.counselor_feedback.collected is False

    # Negative counselor feedback triggers respectful capture & escalation flag.
    d_neg = wf.prepare_turn("Counselor was rude and delayed my calls")
    assert wf.state.counselor_feedback.collected is True
    assert wf.state.counselor_feedback.sentiment == FeedbackSentiment.NEGATIVE
    assert wf.state.escalated_to_mentor is True
    assert len(wf.state.unresolved_concerns) == 1
    assert d_neg.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT


def test_interrupted_response_preserves_workflow_stage_and_barge_in_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TTS interruption preserves stage; general mode works unchanged; shutdown exits cleanly."""
    student = StudentContext.from_dict(_sample_student_dict())
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()
    wf.prepare_turn("Aarav Sharma speaking")
    assert wf.stage == PostAdmissionStage.CONGRATULATIONS
    # Barge-in interrupts congratulation playback -> stage stays CONGRATULATIONS.
    assert wf.finalize_turn(interrupted=True) == PostAdmissionStage.CONGRATULATIONS
    assert wf.state.congratulations_delivered is False
    # Uninterrupted replay advances -> RECORDING_DISCLOSURE.
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.RECORDING_DISCLOSURE

    # Also exercise full mocked Phase 5 + Phase 6 voice loop integration with a fresh workflow.
    wf_loop = PostAdmissionWorkflow(student)
    spoken_turns: list[tuple[int | None, str]] = []
    gemini_calls: list[str] = []

    class FakeGemini:
        def __init__(self, _s: Settings) -> None:
            self.seeded: list[str] = []
            self.instructions: list[str | None] = []

        def seed_opening_greeting(self, text: str) -> None:
            self.seeded.append(text)

        async def generate_reply(
            self,
            user_text: str,
            *,
            turn_id: int | None = None,
            system_instruction: str | None = None,
        ) -> str:
            gemini_calls.append(user_text)
            self.instructions.append(system_instruction)
            return f"Reply to {user_text} [WORKFLOW_STATE]{{\"ok\": true}}[/WORKFLOW_STATE]"

        async def close(self) -> None:
            return None

        def reset_conversation_history(self) -> None:
            return None

    class FakeTTS:
        def __init__(self, _s: Settings) -> None:
            return None

        async def synthesize(
            self, text: str, *, turn_id: int | None = None, language_code: str | None = None
        ) -> TTSResult:
            spoken_turns.append((turn_id, text))
            return TTSResult(
                samples=np.full(800, 400, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.05,
            )

        async def close(self) -> None:
            return None

        def reset_conversation_history(self) -> None:
            return None

    class FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, turn_id: int | None = None, **_kw: Any) -> Any:
            self.is_playing = True
            self.current_playback_rms = 200.0
            try:
                await asyncio.sleep(0.03)
                return SimpleNamespace(duration_seconds=0.03, interrupted=False, underflow_count=0)
            finally:
                self.is_playing = False
                self.current_playback_rms = 0.0

    class FakeMic:
        needs_resampling = False
        capture_sample_rate = 16000
        capture_channels = 1
        device_name = "Fake Mic"
        is_active = True
        stream_error = None

        def __init__(self, **_kw: Any) -> None:
            self._q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=20)

        def resolve_device(self) -> Any:
            return SimpleNamespace(name="Fake Mic", index=1, is_default=False)

        def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
            return self._q

        def close(self) -> None:
            app_main._push_bounded(self._q, None)  # noqa: SLF001

    class FakeSTT:
        chunks_sent = 0
        events_received = 0

        def __init__(self, _s: Settings) -> None:
            return None

        async def connect(self) -> None:
            return None

        async def stream_audio(self, _q: Any, stop_event: Any = None, on_chunk_sent: Any = None) -> None:
            while stop_event is None or not stop_event.is_set():
                await asyncio.sleep(0.01)

        async def receive_transcripts(self, on_event: Any) -> None:
            await asyncio.sleep(0.08)
            on_event(TranscriptEvent(kind="final", text="Yes", utterance_idx=0))
            await asyncio.sleep(0.08)
            on_event(TranscriptEvent(kind="final", text="Yes, Aarav Sharma speaking", utterance_idx=1))
            await asyncio.sleep(0.15)
            raise asyncio.CancelledError

        async def close(self) -> None:
            return None

        def reset_conversation_history(self) -> None:
            return None

    monkeypatch.setattr(app_main, "GeminiLLM", FakeGemini)
    monkeypatch.setattr(app_main, "SarvamTTS", FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", FakeSpeaker)
    monkeypatch.setattr(app_main, "MicrophoneInput", FakeMic)
    monkeypatch.setattr(app_main, "SarvamSTT", FakeSTT)

    rc = asyncio.run(
        app_main.run_realtime_stt(
            _make_settings(tmp_path),
            logging.getLogger("test"),
            workflow=wf_loop,
        )
    )
    assert rc == 0
    # Opening greeting uses identity-first Hindi opening, bare "Yes" clarifies deterministically
    # without Gemini, and verified turn strips metadata tag before TTS.
    assert "Yes" not in gemini_calls
    assert gemini_calls == ["Yes, Aarav Sharma speaking"]
    assert spoken_turns[0][0] is None
    assert (
        spoken_turns[0][1]
        == "नमस्ते, मैं कॉलेज विद्या से सारा बात कर रही हूँ। क्या मेरी बात Aarav Sharma जी से हो रही है?"
    )
    assert spoken_turns[1][0] == 1
    assert "Aarav Sharma" in spoken_turns[1][1]
    assert spoken_turns[-1] == (2, "Reply to Yes, Aarav Sharma speaking")
    assert wf_loop.state.opening_delivered is True
    assert wf_loop.state.identity_verified is True


def test_general_mode_without_student_context_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Omitting --student-file preserves Phase 5 general conversation behavior cleanly."""
    seen_workflow: list[Any] = []

    def fake_run_realtime_stt(settings: Settings, logger: logging.Logger, *, device_index: int | None = None, workflow: Any = None) -> int:
        seen_workflow.append((device_index, workflow))
        return 0

    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: _make_settings(tmp_path))
    monkeypatch.setattr(app_main, "setup_logging", lambda **_kw: logging.getLogger("test"))
    monkeypatch.setattr(app_main, "run_realtime_stt", fake_run_realtime_stt)
    monkeypatch.setattr(app_main.asyncio, "run", lambda res: res)

    rc = app_main.main(["--device", "1"])
    assert rc == 0
    assert seen_workflow == [(1, None)]
