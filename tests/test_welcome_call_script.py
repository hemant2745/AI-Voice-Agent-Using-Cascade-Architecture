"""Phase 8.3.1 tests for welcome-call stages, models, busy/callback helpers, and storage privacy."""

from __future__ import annotations

import json
from pathlib import Path

from storage.models import sanitize_workflow_progress
from workflows.models import (
    CreatorClubInfo,
    FeedbackSentiment,
    PostAdmissionStage,
    ReferralProgramInfo,
    StudentContext,
    WorkflowSessionState,
)
from workflows.post_admission import PostAdmissionWorkflow
from workflows.stages import (
    ALLOWED_WORKFLOW_TRANSITIONS,
    classify_identity_response,
    extract_callback_time,
    extract_feedback_from_text,
    is_busy_student_response,
    transition_stage,
)


def test_new_stages_and_valid_transitions() -> None:
    """Official Phase 8.3.4 onboarding stages transition cleanly through ALLOWED_WORKFLOW_TRANSITIONS."""
    expected_stages = {
        PostAdmissionStage.BUSY_CALLBACK,
        PostAdmissionStage.CONGRATULATIONS,
        PostAdmissionStage.COUNSELOR_FEEDBACK,
        PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT,
        PostAdmissionStage.DOCUMENT_FOLLOWUP,
        PostAdmissionStage.REFERRAL_PROGRAM,
        PostAdmissionStage.QUESTIONS_AND_CONCERNS,
        PostAdmissionStage.CALL_CLOSURE,
    }
    assert expected_stages.issubset(set(PostAdmissionStage))
    for stage in expected_stages:
        assert stage in ALLOWED_WORKFLOW_TRANSITIONS

    # Busy callback path -> CALL_CLOSURE
    s_busy = WorkflowSessionState(stage=PostAdmissionStage.IDENTITY_VERIFICATION)
    assert transition_stage(s_busy, PostAdmissionStage.BUSY_CALLBACK) == PostAdmissionStage.BUSY_CALLBACK
    assert transition_stage(s_busy, PostAdmissionStage.CALL_CLOSURE) == PostAdmissionStage.CALL_CLOSURE

    # Official 8-stage onboarding forward path
    s_flow = WorkflowSessionState(stage=PostAdmissionStage.CONGRATULATIONS)
    for nxt in (
        PostAdmissionStage.COUNSELOR_FEEDBACK,
        PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT,
        PostAdmissionStage.DOCUMENT_FOLLOWUP,
        PostAdmissionStage.REFERRAL_PROGRAM,
        PostAdmissionStage.QUESTIONS_AND_CONCERNS,
        PostAdmissionStage.CALL_CLOSURE,
    ):
        assert transition_stage(s_flow, nxt) == nxt


def test_busy_student_separated_from_wrong_person() -> None:
    """Busy student phrases do not trigger wrong_person; third-party/wrong-number still do."""
    student = StudentContext.from_dict(
        {
            "student_id": "CV-STU-1042",
            "full_name": "Aarav Sharma",
            "full_name_devanagari": "आरव शर्मा",
        }
    )

    for busy_text in (
        "I am busy right now.",
        "Can you call me later?",
        "अभी व्यस्त हूँ।",
        "मुझे शाम को कॉल करना।",
    ):
        assert is_busy_student_response(busy_text) is True
        assert classify_identity_response(busy_text, student) != "wrong_person"

    for wp_text in (
        "I am not Aarav Sharma.",
        "Wrong number.",
        "He is not available; I am his brother.",
        "I am Aarav's brother.",
    ):
        assert is_busy_student_response(wp_text) is False
        assert classify_identity_response(wp_text, student) == "wrong_person"


def test_busy_response_after_verification_does_not_revoke_identity() -> None:
    """A busy response after identity verification must never revoke identity_verified."""
    student = StudentContext.from_dict(
        {
            "student_id": "CV-STU-1042",
            "full_name": "Aarav Sharma",
            "full_name_devanagari": "आरव शर्मा",
        }
    )
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()
    wf.prepare_turn("Yes")
    wf.finalize_turn()
    wf.prepare_turn(
        "Yes, I am Aarav Sharma.", detected_language="en-IN", language_confidence=0.95
    )
    assert wf.state.identity_verified is True
    wf.finalize_turn()

    wf.prepare_turn("I am busy right now.")
    assert wf.state.identity_verified is True
    assert wf.state.wrong_person_detected is False


def test_availability_recording_disclosure_and_identity_order() -> None:
    """Tests 1-11: strict CALL_OPENING -> IDENTITY_VERIFICATION -> CONGRATULATIONS -> RECORDING_DISCLOSURE."""
    sample_path = Path(__file__).resolve().parent.parent / "student_sample.json"
    student = StudentContext.from_json_file(sample_path)
    wf = PostAdmissionWorkflow(student)

    # 1. Opening starts directly in IDENTITY_VERIFICATION (identity-first, no 5-min check)
    wf.get_opening_greeting()
    assert wf.stage == PostAdmissionStage.IDENTITY_VERIFICATION

    # 6. Unclear identity response clarifies identity without leaking PII
    d_unclear = wf.prepare_turn("Who is calling?")
    assert d_unclear.stage == PostAdmissionStage.IDENTITY_VERIFICATION
    assert wf.state.identity_verified is False
    assert d_unclear.forced_reply is not None
    assert "Amity" not in d_unclear.forced_reply

    # 2 & 3 & 7. Bare "Yes" / "Haan" remains in IDENTITY_VERIFICATION with deterministic clarification
    for ack in ("Yes", "Haan"):
        wf_ack = PostAdmissionWorkflow(student)
        wf_ack.get_opening_greeting()
        d_id = wf_ack.prepare_turn(ack)
        assert d_id.stage == PostAdmissionStage.IDENTITY_VERIFICATION
        assert wf_ack.state.identity_verified is False
        assert d_id.forced_reply is not None
        assert "Amity" not in d_id.forced_reply

        # Interrupted identity prompt preserves IDENTITY_VERIFICATION
        assert wf_ack.finalize_turn(interrupted=True) == PostAdmissionStage.IDENTITY_VERIFICATION

    # 10. Strict identity verification required
    d_ambig = wf.prepare_turn("Yes.")
    assert d_ambig.stage == PostAdmissionStage.IDENTITY_VERIFICATION
    assert wf.state.identity_verified is False

    d_ver = wf.prepare_turn("हाँ, मैं आरव शर्मा बोल रहा हूँ।")
    assert d_ver.stage == PostAdmissionStage.CONGRATULATIONS
    assert wf.state.identity_verified is True

    # Audit/recording disclosure runs immediately after CONGRATULATIONS and continues automatically into COUNSELOR_FEEDBACK
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.RECORDING_DISCLOSURE
    d_disc = wf.prepare_turn("Thank you.")
    assert d_disc.stage == PostAdmissionStage.RECORDING_DISCLOSURE
    assert "audit" in d_disc.system_instruction.lower()
    assert wf.finalize_turn(interrupted=True) == PostAdmissionStage.RECORDING_DISCLOSURE
    assert wf.state.recording_disclosed is False
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.COUNSELOR_FEEDBACK
    assert wf.state.recording_disclosed is True

    # 11. Wrong-person detection still prevents private information disclosure
    wf_wp = PostAdmissionWorkflow(student)
    wf_wp.get_opening_greeting()
    wf_wp.prepare_turn("Yes")
    wf_wp.finalize_turn(interrupted=False)
    d_wp = wf_wp.prepare_turn("I am not Aarav Sharma.")
    assert d_wp.stage == PostAdmissionStage.WRONG_PERSON
    assert wf_wp.state.wrong_person_detected is True
    assert wf_wp.state.identity_verified is False
    for secret in ("Amity University Online", "Online MBA", "+91-9000000042"):
        assert secret not in (d_wp.forced_reply or "")


def test_official_greeting_busy_callback_and_closure_flow() -> None:
    """Official greeting uses identity-first Hindi opening; busy path captures time & closes without wrong_person."""
    sample_path = Path(__file__).resolve().parent.parent / "student_sample.json"
    student = StudentContext.from_json_file(sample_path)
    wf = PostAdmissionWorkflow(student)

    greeting = wf.get_opening_greeting()
    assert (
        greeting
        == "नमस्ते, मैं कॉलेज विद्या से सारा बात कर रही हूँ। क्या मेरी बात Aarav Sharma जी से हो रही है?"
    )

    d_busy = wf.prepare_turn("अभी व्यस्त हूँ।")
    assert d_busy.stage == PostAdmissionStage.BUSY_CALLBACK
    assert wf.state.busy_detected is True
    assert wf.state.wrong_person_detected is False
    assert d_busy.forced_reply is not None
    assert "scheduled" not in d_busy.forced_reply.lower()
    wf.finalize_turn(interrupted=False)

    d_time = wf.prepare_turn("मुझे शाम 6 बजे कॉल करना।")
    assert d_time.stage == PostAdmissionStage.CALL_CLOSURE
    assert wf.state.callback_time == "मुझे शाम 6 बजे कॉल करना।"
    assert wf.state.callback_declined is False
    wf.finalize_turn(interrupted=False)
    assert wf.state.call_closed is True


def test_contact_masking_and_pre_verification_privacy_block() -> None:
    """Registered phone/email are masked in instructions and blocked pre-verification."""
    from workflows.context_builder import mask_email, mask_phone

    assert mask_phone("+91-9000000042") == "******0042"
    assert mask_email("aarav.sharma.test@example.invalid") == "a***@example.invalid"

    sample_path = Path(__file__).resolve().parent.parent / "student_sample.json"
    student = StudentContext.from_json_file(sample_path)
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()

    # Pre-verification: privacy guard blocks raw phone/email
    blocked = wf.sanitize_llm_reply("Your phone is +91-9000000042")
    assert "+91-9000000042" not in blocked
    blocked_email = wf.sanitize_llm_reply("Email aarav.sharma.test@example.invalid")
    assert "aarav.sharma.test@example.invalid" not in blocked_email

    # Advance availability -> recording disclosure -> identity verification
    wf.prepare_turn("Haan")
    wf.finalize_turn(interrupted=False)

    # Post-verification: CONGRATULATIONS -> RECORDING_DISCLOSURE -> COUNSELOR_FEEDBACK
    d_cong = wf.prepare_turn("हाँ, मैं आरव शर्मा बोल रहा हूँ।")
    assert d_cong.stage == PostAdmissionStage.CONGRATULATIONS
    assert "AI voice assistant" in d_cong.system_instruction
    assert "phone or email confirmation" in d_cong.system_instruction
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.RECORDING_DISCLOSURE
    wf.prepare_turn("Thank you.")
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.COUNSELOR_FEEDBACK


def test_extended_welcome_call_stages_documents_and_unverified_fallbacks() -> None:
    """Official Phase 8.3.6 onboarding call covers docs (all statuses) and verified/unverified referral."""
    sample_path = Path(__file__).resolve().parent.parent / "student_sample.json"
    student = StudentContext.from_json_file(sample_path)
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()
    wf.prepare_turn("Haan")
    wf.finalize_turn(interrupted=False)

    wf.prepare_turn("हाँ, मैं आरव शर्मा बोल रहा हूँ।")
    assert wf.finalize_turn() == PostAdmissionStage.RECORDING_DISCLOSURE
    wf.prepare_turn("Thank you.")
    assert wf.finalize_turn() == PostAdmissionStage.COUNSELOR_FEEDBACK

    wf.prepare_turn("Priya mam was very supportive and helpful.")
    assert wf.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT
    assert wf.finalize_turn() == PostAdmissionStage.DOCUMENT_FOLLOWUP

    d_doc = wf.prepare_turn("Okay")
    assert "Uploaded/Verified Documents: Aadhaar, Photograph, 10th Marksheet" in d_doc.system_instruction
    assert "Pending Documents (EXPLICITLY PENDING ONLY): 12th Marksheet" in d_doc.system_instruction
    assert "Under Review Documents: Signature" in d_doc.system_instruction
    assert "LMS access on their registered email" in d_doc.system_instruction
    assert "verification is in progress" in d_doc.system_instruction
    wf.finalize_turn()

    wf.prepare_turn("Yes I will upload 12th marksheet.")
    assert wf.stage == PostAdmissionStage.REFERRAL_PROGRAM
    d_ref = wf.prepare_turn("Okay")
    assert "up to ₹10,000" in d_ref.system_instruction
    assert wf.finalize_turn() == PostAdmissionStage.QUESTIONS_AND_CONCERNS

    # Unverified referral -> never invent rewards
    unverified_student = StudentContext.from_dict(
        {
            "student_id": "CV-UNV-1",
            "full_name": "Riya Patel",
            "registered_phone": "+91-9000000099",
        }
    )
    wf_unv = PostAdmissionWorkflow(unverified_student)
    wf_unv.state.identity_verified = True
    wf_unv.state.stage = PostAdmissionStage.REFERRAL_PROGRAM
    d_unv = wf_unv.prepare_turn("Tell me about referral")
    assert "Details unavailable in verified record" in d_unv.system_instruction
    assert "NEVER invent reward amounts" in d_unv.system_instruction


def test_spoken_silence_prompt_and_second_silence_closure() -> None:
    """Silence triggers one check-in prompt and closes politely on second unanswered interval."""
    import asyncio
    import logging
    from types import SimpleNamespace
    import numpy as np
    import main as app_main
    from conversation.state import ConversationState, ConversationStateManager
    from services.sarvam_tts import TTSResult

    sample_path = Path(__file__).resolve().parent.parent / "student_sample.json"
    wf = PostAdmissionWorkflow(StudentContext.from_json_file(sample_path))
    spoken: list[str] = []

    class StubGemini:
        def seed_opening_greeting(self, _t: str) -> None:
            return None

        async def generate_reply(self, user_text: str, **_kw: object) -> str:
            return user_text

    class StubTTS:
        async def synthesize(self, text: str, **_kw: object) -> TTSResult:
            spoken.append(text)
            return TTSResult(
                samples=np.full(160, 100, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="hi-IN",
                duration_seconds=0.01,
            )

    class StubSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: object, **_kw: object) -> object:
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    async def _run() -> None:
        state_mgr = ConversationStateManager()
        state_mgr.transition(ConversationState.LISTENING, reason="test")
        stop_event = asyncio.Event()
        playback_active = asyncio.Event()
        q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
        display = app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test_silence"))

        await app_main._llm_tts_worker(
            q,
            StubGemini(),  # type: ignore[arg-type]
            StubTTS(),  # type: ignore[arg-type]
            StubSpeaker(),  # type: ignore[arg-type]
            display,
            playback_active,
            0.0,
            "Sara",
            logging.getLogger("test_silence"),
            stop_event,
            state_manager=state_mgr,
            workflow=wf,
            silence_timeout_seconds=0.05,
        )
        assert stop_event.is_set() is True

    asyncio.run(_run())
    # Opening + first silence prompt + second silence closure
    assert len(spoken) == 3
    assert spoken[1] == "क्या आप अभी कॉल पर हैं? कृपया जब आप तैयार हों तो बताएं।"
    for banned in ("audible", "can you hear me", "sun pa rahe", "आवाज"):
        assert banned not in spoken[1].lower()
    assert "आवाज़ नहीं आ रही है" in spoken[2]


def test_callback_time_capture_and_decline() -> None:
    """Callback time extraction captures explicit times and detects declines."""
    t1, dec1 = extract_callback_time("Call me at 5 pm tomorrow.")
    assert dec1 is False
    assert t1 == "Call me at 5 pm tomorrow."

    t2, dec2 = extract_callback_time("मुझे शाम 6 बजे कॉल करना।")
    assert dec2 is False
    assert t2 == "मुझे शाम 6 बजे कॉल करना।"

    t3, dec3 = extract_callback_time("No need to call back.")
    assert t3 is None
    assert dec3 is True

    t4, dec4 = extract_callback_time("रहने दो, कॉल मत करना।")
    assert t4 is None
    assert dec4 is True

    t5, dec5 = extract_callback_time("Okay sure")
    assert t5 is None
    assert dec5 is False


def test_backward_compatible_and_sample_student_context_loading() -> None:
    """Existing minimal JSON loads with None defaults; student_sample.json loads new fields."""
    minimal = StudentContext.from_dict(
        {"student_id": "CV-MIN-1", "full_name": "Neha Gupta"}
    )
    assert minimal.registered_phone is None
    assert minimal.registered_email is None
    assert minimal.referral is None
    assert minimal.creator_club is None

    sample_path = Path(__file__).resolve().parent.parent / "student_sample.json"
    sample = StudentContext.from_json_file(sample_path)
    assert sample.registered_phone == "+91-9000000042"
    assert sample.registered_email == "aarav.sharma.test@example.invalid"
    assert isinstance(sample.referral, ReferralProgramInfo)
    assert sample.referral.eligible is True
    assert sample.referral.reward_amount == "up to INR 10000"
    assert sample.referral.terms is not None
    assert sample.referral.is_verified is True
    assert sample.admission_session == "July 2026"
    assert sample.support_contact is not None
    assert sample.creator_club is None


def test_workflow_state_defaults_and_storage_privacy_exclusions() -> None:
    """New WorkflowSessionState defaults are safe and PII/callback fields are excluded from progress."""
    state = WorkflowSessionState()
    assert state.busy_detected is False
    assert state.busy_prompted is False
    assert state.callback_time is None
    assert state.callback_declined is False
    assert state.contact_verified is None
    assert state.feedback_link_announced is False
    assert state.referral_shared is False
    assert state.creator_club_shared is False

    raw_progress = {
        "stage": "CONTACT_VERIFICATION",
        "registered_phone": "+91-9000000042",
        "registered_email": "aarav.sharma.test@example.invalid",
        "email": "aarav.sharma.test@example.invalid",
        "callback_time": "5 pm",
        "contact_verified": True,
    }
    sanitized = json.loads(
        sanitize_workflow_progress(
            raw_progress,
            identity_verified=True,
            wrong_person_detected=False,
        )
        or "{}"
    )
    assert sanitized["stage"] == "CONTACT_VERIFICATION"
    assert sanitized["contact_verified"] is True
    for forbidden in ("registered_phone", "registered_email", "email", "callback_time"):
        assert forbidden not in sanitized


def test_existing_identity_verification_and_contradiction_intact() -> None:
    """Phase 8.3.1 changes preserve Hindi/English verification and post-verification revocation."""
    student = StudentContext.from_dict(
        {
            "student_id": "CV-STU-1042",
            "full_name": "Aarav Sharma",
            "full_name_devanagari": "आरव शर्मा",
        }
    )
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()
    wf.prepare_turn("Yes")
    wf.finalize_turn()
    wf.prepare_turn("Yes, I am Aarav Sharma.", detected_language="en-IN", language_confidence=0.95)
    assert wf.state.identity_verified is True
    wf.finalize_turn()

    wf.prepare_turn("I am not Aarav Sharma. You have the wrong person.")
    assert wf.state.identity_verified is False
    assert wf.state.wrong_person_detected is True
    assert wf.stage == PostAdmissionStage.WRONG_PERSON


def test_obsolete_contact_verification_not_entered_in_normal_call() -> None:
    """Normal verified onboarding call skips CONTACT_VERIFICATION even when phone/email exist."""
    sample_path = Path(__file__).resolve().parent.parent / "student_sample.json"
    student = StudentContext.from_json_file(sample_path)
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()
    wf.prepare_turn("Haan")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("हाँ, मैं आरव शर्मा बोल रहा हूँ।")
    assert wf.stage == PostAdmissionStage.CONGRATULATIONS
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.RECORDING_DISCLOSURE
    wf.prepare_turn("Thank you.")
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.COUNSELOR_FEEDBACK
    assert wf.state.contact_step == "phone_check"
    assert wf.stage != PostAdmissionStage.CONTACT_VERIFICATION


def test_transcript_redaction_of_corrected_phone_and_email() -> None:
    """Corrected phone/email are redacted from stored transcripts while ordinary numbers stay intact."""
    from storage.models import sanitize_text_for_storage

    raw = (
        "My new phone is +91 98765-43210 and email is student.new@example.com; "
        "I have 5 minutes, 12th marksheet pending, fee 5000 in 2026."
    )
    cleaned = sanitize_text_for_storage(raw, secrets=("secret_api_key_123",))
    assert "98765" not in cleaned
    assert "43210" not in cleaned
    assert "student.new@example.com" not in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert "5 minutes" in cleaned
    assert "12th marksheet" in cleaned
    assert "5000" in cleaned
    assert "2026" in cleaned

    # Also test plain 10-digit and spaced format
    assert "[REDACTED_PHONE]" in sanitize_text_for_storage("Call 98765 43210")
    assert "[REDACTED_PHONE]" in sanitize_text_for_storage("Call 9876543210")


def test_extended_welcome_flow_runs_with_missing_optional_config() -> None:
    """Official 8-stage onboarding runs cleanly even when optional mentor/referral/documents are None."""
    minimal = StudentContext.from_dict(
        {
            "student_id": "CV-MIN-833",
            "full_name": "Riya Patel",
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
        }
    )
    wf = PostAdmissionWorkflow(minimal)
    wf.get_opening_greeting()
    wf.prepare_turn("Yes")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Yes, I am Riya Patel.")
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.RECORDING_DISCLOSURE
    wf.prepare_turn("Thank you.")
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.COUNSELOR_FEEDBACK
    wf.prepare_turn("Counselor was good.")
    assert wf.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT
    d_mentor = wf.prepare_turn("Okay")
    assert "Assigned Mentor: UNAVAILABLE" in d_mentor.system_instruction
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.DOCUMENT_FOLLOWUP
    d_doc = wf.prepare_turn("Okay")
    assert "Document Status: UNAVAILABLE" in d_doc.system_instruction
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Yes all documents okay.")
    assert wf.stage == PostAdmissionStage.REFERRAL_PROGRAM
    d_ref_instr = wf.prepare_turn("Tell me more").system_instruction
    assert "Details unavailable in verified record" in d_ref_instr
    assert "NEVER invent reward amounts" in d_ref_instr
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.QUESTIONS_AND_CONCERNS


def test_unverified_busy_callback_and_verified_completion_sqlite_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unverified busy callback saves INCOMPLETE (never COMPLETED_VERIFIED); verified closure saves COMPLETED_VERIFIED."""
    import asyncio
    import logging
    import sqlite3
    from types import SimpleNamespace
    import numpy as np
    import main as app_main
    from config.settings import Settings
    from services.sarvam_stt import TranscriptEvent
    from services.sarvam_tts import TTSResult
    from storage import SQLiteCallStorage

    def _run_session(db_file: Path, utterances: list[str], student: StudentContext) -> dict[str, object]:
        prompt_file = tmp_path / "sara_system_prompt.txt"
        prompt_file.write_text("You are Sara.", encoding="utf-8")
        settings = Settings(
            sarvam_api_key="sarvam_secret_999",
            gemini_api_key="gemini_secret_888",
            gemini_model="gemini-3.5-flash-lite",
            sara_system_prompt_path=prompt_file,
            tts_post_playback_delay_seconds=0.01,
            audio_queue_size=10,
            log_dir=tmp_path,
        )

        class FakeGemini:
            def __init__(self, _s: Settings) -> None:
                return None

            def seed_opening_greeting(self, _t: str) -> None:
                return None

            async def generate_reply(self, user_text: str, **_kw: object) -> str:
                return f"Reply: {user_text}"

            def reset_conversation_history(self) -> None:
                return None

            async def close(self) -> None:
                return None

        class FakeTTS:
            def __init__(self, _s: Settings) -> None:
                return None

            async def synthesize(self, _t: str, **_kw: object) -> TTSResult:
                return TTSResult(
                    samples=np.full(160, 100, dtype=np.int16),
                    sample_rate=16000,
                    channels=1,
                    language_code="hi-IN",
                    duration_seconds=0.01,
                )

            async def close(self) -> None:
                return None

        class FakeSpeaker:
            is_playing = False
            current_playback_rms = 0.0

            def stop(self) -> None:
                return None

            async def play(self, *_a: object, **_kw: object) -> object:
                await asyncio.sleep(0.01)
                return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

        class FakeMic:
            needs_resampling = False
            capture_sample_rate = 16000
            capture_channels = 1
            device_name = "Fake Mic"
            is_active = True
            stream_error = None

            def __init__(self, **_kw: object) -> None:
                self._q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=20)

            def resolve_device(self) -> object:
                return SimpleNamespace(name="Fake Mic", index=1, is_default=False)

            def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
                return self._q

            def close(self) -> None:
                app_main._push_bounded(self._q, None)

        class FakeSTT:
            chunks_sent = 0
            events_received = 0

            def __init__(self, _s: Settings) -> None:
                return None

            async def connect(self) -> None:
                return None

            async def stream_audio(self, _q: object, stop_event: object = None, **_kw: object) -> None:
                while stop_event is None or not getattr(stop_event, "is_set")():
                    await asyncio.sleep(0.01)

            async def receive_transcripts(self, on_event: object) -> None:
                for idx, text in enumerate(utterances):
                    await asyncio.sleep(0.05)
                    on_event(TranscriptEvent(kind="final", text=text, utterance_idx=idx))  # type: ignore[operator]
                await asyncio.sleep(0.2)
                raise asyncio.CancelledError

            async def close(self) -> None:
                return None

        monkeypatch.setattr(app_main, "GeminiLLM", FakeGemini)
        monkeypatch.setattr(app_main, "SarvamTTS", FakeTTS)
        monkeypatch.setattr(app_main, "SpeakerPlayer", FakeSpeaker)
        monkeypatch.setattr(app_main, "MicrophoneInput", FakeMic)
        monkeypatch.setattr(app_main, "SarvamSTT", FakeSTT)

        wf = PostAdmissionWorkflow(student)
        storage = SQLiteCallStorage(db_file)
        rc = asyncio.run(
            app_main.run_realtime_stt(
                settings,
                logging.getLogger("test_outcomes"),
                workflow=wf,
                storage=storage,
            )
        )
        assert rc == 0
        conn = sqlite3.connect(str(db_file))
        conn.row_factory = sqlite3.Row
        row = dict(conn.execute("SELECT * FROM call_sessions").fetchone())
        conn.close()
        return row

    sample_path = Path(__file__).resolve().parent.parent / "student_sample.json"
    student = StudentContext.from_json_file(sample_path)

    # (a) Unverified busy callback -> INCOMPLETE
    busy_row = _run_session(
        tmp_path / "busy_outcome.db",
        ["अभी व्यस्त हूँ।", "मुझे शाम 6 बजे कॉल करना।"],
        student,
    )
    assert busy_row["session_outcome"] == "incomplete"
    assert busy_row["completed_normally"] == 0
    assert busy_row["identity_verified"] == 0
    assert busy_row["wrong_person_detected"] == 0
    assert busy_row["final_stage"] == "CALL_CLOSURE"
    assert "callback_time" not in (busy_row["workflow_progress_json"] or "")

    # (b) Verified normal completion -> COMPLETED_VERIFIED
    minimal_student = StudentContext.from_dict(
        {"student_id": "CV-COMP-1", "full_name": "Aarav Sharma", "full_name_devanagari": "आरव शर्मा"}
    )
    verified_row = _run_session(
        tmp_path / "verified_outcome.db",
        [
            "Yes",
            "Yes, I am Aarav Sharma.",
            "Thank you.",
            "Counselor was great.",
            "Okay",
            "Yes I will upload it.",
            "Any question",
            "No, nothing else thank you.",
        ],
        minimal_student,
    )
    assert verified_row["session_outcome"] == "completed_verified"
    assert verified_row["completed_normally"] == 1
    assert verified_row["identity_verified"] == 1



def test_phase834_official_8_stage_sequence_and_no_obsolete_stages() -> None:
    """Normal verified onboarding call follows the exact 8 stages and never enters obsolete stages."""
    sample_path = Path(__file__).resolve().parent.parent / "student_sample.json"
    student = StudentContext.from_json_file(sample_path)
    wf = PostAdmissionWorkflow(student)

    visited: list[PostAdmissionStage] = []
    wf.get_opening_greeting()
    wf.prepare_turn("Yes, I have five minutes.")
    wf.finalize_turn(interrupted=False)
    visited.append(wf.stage)  # IDENTITY_VERIFICATION

    wf.prepare_turn("Yes, Aarav Sharma speaking.")
    visited.append(wf.stage)  # CONGRATULATIONS
    wf.finalize_turn(interrupted=False)
    visited.append(wf.stage)  # RECORDING_DISCLOSURE
    wf.prepare_turn("Thank you.")
    wf.finalize_turn(interrupted=False)
    visited.append(wf.stage)  # COUNSELOR_FEEDBACK

    wf.prepare_turn("Priya mam was very supportive and helpful.")
    visited.append(wf.stage)  # MENTOR_INTRO_AND_SUPPORT
    wf.finalize_turn(interrupted=False)
    visited.append(wf.stage)  # DOCUMENT_FOLLOWUP

    wf.prepare_turn("Okay")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Yes, I will upload it soon.")
    visited.append(wf.stage)  # REFERRAL_PROGRAM
    wf.finalize_turn(interrupted=False)
    visited.append(wf.stage)  # QUESTIONS_AND_CONCERNS

    wf.prepare_turn("What are my mentor hours?")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("No more questions, thank you.")
    visited.append(wf.stage)  # CALL_CLOSURE
    wf.finalize_turn(interrupted=False)
    assert wf.state.call_closed is True

    assert visited == [
        PostAdmissionStage.IDENTITY_VERIFICATION,
        PostAdmissionStage.CONGRATULATIONS,
        PostAdmissionStage.RECORDING_DISCLOSURE,
        PostAdmissionStage.COUNSELOR_FEEDBACK,
        PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT,
        PostAdmissionStage.DOCUMENT_FOLLOWUP,
        PostAdmissionStage.REFERRAL_PROGRAM,
        PostAdmissionStage.QUESTIONS_AND_CONCERNS,
        PostAdmissionStage.CALL_CLOSURE,
    ]
    obsolete = {
        PostAdmissionStage.CONTACT_VERIFICATION,
        PostAdmissionStage.EXPERIENCE_FEEDBACK,
        PostAdmissionStage.CV_KIT_EXPLANATION,
        PostAdmissionStage.SUBSIDY_INFO,
        PostAdmissionStage.FEEDBACK_LINK,
        PostAdmissionStage.CREATOR_CLUB,
    }
    assert obsolete.isdisjoint(set(visited))


def test_phase834_counselor_negative_feedback_empathetic_escalation() -> None:
    """Negative counselor feedback records complaint, escalates to senior team, and continues cleanly."""
    student = StudentContext.from_dict(
        {
            "student_id": "CV-NEG-1",
            "full_name": "Aarav Sharma",
            "counselor_name": "Priya Verma",
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
            "mentor": {
                "name": "Rohan Mehta",
                "role": "Post-Admission Mentor",
                "contact": "+91-9800011223",
                "availability": "Mon-Sat 10 AM - 7 PM",
                "is_verified": True,
                "contact_verified": True,
            },
        }
    )
    wf = PostAdmissionWorkflow(student)
    opening = wf.get_opening_greeting()
    assert "Amity University Online" not in opening
    assert "Priya Verma" not in opening
    assert "Rohan Mehta" not in opening
    wf.prepare_turn("Yes")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Yes, Aarav Sharma speaking.")
    wf.finalize_turn(interrupted=False)
    assert wf.stage == PostAdmissionStage.RECORDING_DISCLOSURE
    wf.prepare_turn("Thank you.")
    wf.finalize_turn(interrupted=False)
    assert wf.stage == PostAdmissionStage.COUNSELOR_FEEDBACK

    d_neg = wf.prepare_turn("No, I was not satisfied, she did not explain the fee clearly.")
    assert wf.state.counselor_feedback.collected is True
    assert wf.state.counselor_feedback.sentiment == FeedbackSentiment.NEGATIVE
    assert wf.state.escalated_to_mentor is True
    assert len(wf.state.unresolved_concerns) == 1
    assert d_neg.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT


def test_phase834_mentor_default_hours_and_referral_terms_and_closure() -> None:
    """Mentor uses Mon-Sat 10:00 AM - 7:00 PM default, referral uses verified ₹ reward, closure names university."""
    student = StudentContext.from_dict(
        {
            "student_id": "CV-834-FULL",
            "full_name": "Aarav Sharma",
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
            "admission_session": "July 2026",
            "support_contact": "1800-420-5757",
            "mentor": {
                "name": "Rohan Mehta",
                "is_verified": True,
                "contact": "+91-9800011223",
                "contact_verified": True,
            },
            "referral": {
                "eligible": True,
                "reward_amount": 2000,
                "terms": "Applicable once the referred friend completes admission.",
                "is_verified": True,
            },
        }
    )
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()
    wf.prepare_turn("Yes")
    wf.finalize_turn(interrupted=False)
    d_cong = wf.prepare_turn("Yes, I am Aarav Sharma.")
    assert "Amity University Online" in d_cong.system_instruction
    assert "Online MBA" in d_cong.system_instruction
    assert "July 2026" not in d_cong.system_instruction
    wf.finalize_turn(interrupted=False)
    assert wf.stage == PostAdmissionStage.RECORDING_DISCLOSURE
    wf.prepare_turn("Thank you.")
    wf.finalize_turn(interrupted=False)

    d_mentor = wf.prepare_turn("Counselor was great.")
    assert d_mentor.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT
    assert "Rohan Mehta" in d_mentor.system_instruction
    assert "Monday to Saturday, 10:00 AM - 7:00 PM" in d_mentor.system_instruction
    wf.finalize_turn(interrupted=False)

    wf.prepare_turn("Okay")
    wf.finalize_turn(interrupted=False)
    d_ref = wf.prepare_turn("All documents uploaded.")
    assert d_ref.stage == PostAdmissionStage.REFERRAL_PROGRAM
    assert "₹2,000" in d_ref.system_instruction
    assert "NEVER ask for third-party phone numbers" in d_ref.system_instruction
    wf.finalize_turn(interrupted=False)

    d_q = wf.prepare_turn("I have a question about exams.")
    assert d_q.stage == PostAdmissionStage.QUESTIONS_AND_CONCERNS
    assert "1800-420-5757" in d_q.system_instruction
    wf.finalize_turn(interrupted=False)

    d_close = wf.prepare_turn("No more questions, thanks.")
    assert d_close.stage == PostAdmissionStage.CALL_CLOSURE
    assert "Amity University Online" in d_close.system_instruction
    wf.finalize_turn(interrupted=False)
    assert wf.state.call_closed is True


def test_phase834_language_switching_hindi_english_hinglish() -> None:
    """Workflow switches active language naturally between Hindi and English."""
    student = StudentContext.from_dict(
        {
            "student_id": "CV-LANG-1",
            "full_name": "Aarav Sharma",
            "full_name_devanagari": "आरव शर्मा",
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
        }
    )
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()
    d_en = wf.prepare_turn("Yes, please speak in English.", detected_language="en-IN", language_confidence=0.95)
    assert d_en.active_language == "en-IN"
    wf.finalize_turn(interrupted=False)

    d_hi = wf.prepare_turn("हाँ, मैं आरव शर्मा बोल रहा हूँ।", detected_language="hi-IN", language_confidence=0.95)
    assert d_hi.active_language == "hi-IN"


def test_phase834_document_status_variants_and_referral_missing_amount_and_questions() -> None:
    """Covers verified-only docs, under_review-only docs, referral without reward_amount, and unknown questions."""
    # 1. All documents verified -> LMS access on registered email, keep checking inbox
    verified_docs_student = StudentContext.from_dict(
        {
            "student_id": "CV-DOC-VER",
            "full_name": "Aarav Sharma",
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
            "documents": [
                {"name": "Aadhaar", "status": "verified"},
                {"name": "12th Marksheet", "status": "verified"},
            ],
            "referral": {"eligible": True, "is_verified": True},
        }
    )
    wf1 = PostAdmissionWorkflow(verified_docs_student)
    wf1.state.identity_verified = True
    wf1.state.stage = PostAdmissionStage.DOCUMENT_FOLLOWUP
    d1 = wf1.prepare_turn("All documents uploaded.")
    assert "LMS access on their registered email" in d1.system_instruction
    assert "Pending Documents (EXPLICITLY PENDING ONLY): None" in d1.system_instruction

    # 2. Under review only -> verification in progress (not pending/verified)
    review_docs_student = StudentContext.from_dict(
        {
            "student_id": "CV-DOC-REV",
            "full_name": "Aarav Sharma",
            "documents": [{"name": "Degree Certificate", "status": "under_review"}],
        }
    )
    wf2 = PostAdmissionWorkflow(review_docs_student)
    wf2.state.identity_verified = True
    wf2.state.stage = PostAdmissionStage.DOCUMENT_FOLLOWUP
    d2 = wf2.prepare_turn("What is my document status?")
    assert "Under Review Documents: Degree Certificate" in d2.system_instruction
    assert "verification is in progress" in d2.system_instruction

    # 3. Referral eligible=True but reward_amount=None -> never invent reward amount
    wf1.state.stage = PostAdmissionStage.REFERRAL_PROGRAM
    d3 = wf1.prepare_turn("Tell me about referral.")
    assert "reward_amount=Unavailable (do not invent)" in d3.system_instruction

    # 4. Questions & concerns: unknown question + no questions -> CALL_CLOSURE
    wf1.state.stage = PostAdmissionStage.QUESTIONS_AND_CONCERNS
    d4 = wf1.prepare_turn("When will convocation happen?")
    assert "direct the student to" in d4.system_instruction.lower()
    wf1.finalize_turn(interrupted=False)
    d5 = wf1.prepare_turn("No, no other questions.")
    assert d5.stage == PostAdmissionStage.CALL_CLOSURE


def test_phase834_negation_feedback_classification_and_escalation_guards() -> None:
    """Negated positive phrases classify as NEGATIVE, genuine mixed stays MIXED, and escalation requires verified mentor contact."""
    # 1. Negated positive phrases -> NEGATIVE
    fb_not_satisfied = extract_feedback_from_text("I was not satisfied")
    assert fb_not_satisfied is not None
    assert fb_not_satisfied.sentiment == FeedbackSentiment.NEGATIVE

    fb_not_happy = extract_feedback_from_text("I was not happy")
    assert fb_not_happy is not None
    assert fb_not_happy.sentiment == FeedbackSentiment.NEGATIVE

    # 2. Separate positive + negative clauses -> MIXED
    fb_mixed = extract_feedback_from_text(
        "The counselor was helpful but the fee explanation was poor"
    )
    assert fb_mixed is not None
    assert fb_mixed.sentiment == FeedbackSentiment.MIXED

    # 3. Negative complaint WITH verified mentor contact -> records complaint & escalates
    with_mentor = StudentContext.from_dict(
        {
            "student_id": "CV-ESC-YES",
            "full_name": "Aarav Sharma",
            "counselor_name": "Priya Verma",
            "mentor": {
                "name": "Rohan Mehta",
                "contact": "+91-9800011223",
                "is_verified": True,
                "contact_verified": True,
            },
        }
    )
    wf_yes = PostAdmissionWorkflow(with_mentor)
    wf_yes.state.identity_verified = True
    wf_yes.state.stage = PostAdmissionStage.COUNSELOR_FEEDBACK
    wf_yes.prepare_turn("I was not happy with the guidance.")
    assert len(wf_yes.state.unresolved_concerns) == 1
    assert wf_yes.state.escalated_to_mentor is True

    # 4. Negative complaint WITHOUT verified mentor contact -> records complaint, does not falsely escalate
    without_mentor = StudentContext.from_dict(
        {
            "student_id": "CV-ESC-NO",
            "full_name": "Aarav Sharma",
            "counselor_name": "Priya Verma",
        }
    )
    wf_no = PostAdmissionWorkflow(without_mentor)
    wf_no.state.identity_verified = True
    wf_no.state.stage = PostAdmissionStage.COUNSELOR_FEEDBACK
    wf_no.prepare_turn("I was not happy with the guidance.")
    assert len(wf_no.state.unresolved_concerns) == 1
    assert wf_no.state.escalated_to_mentor is False


def test_phase835_congratulations_mentor_privacy_and_silence_prompt() -> None:
    """Phase 8.3.5: Congratulations university/program only, mentor number strictly private, no audio-check prompt."""
    student = StudentContext.from_dict(
        {
            "student_id": "CV-835-1",
            "full_name": "Aarav Sharma",
            "university_name": "Amity University Online",
            "program_name": "MBA",
            "admission_session": "July 2026",
            "counselor_name": "Priya Verma",
            "mentor": {
                "name": "Rohan Mehta",
                "role": "Post-Admission Mentor",
                "contact": "+91-9800011223",
                "availability": "Monday to Saturday, 10:00 AM - 7:00 PM",
                "is_verified": True,
                "contact_verified": True,
            },
        }
    )
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()
    wf.prepare_turn("Yes")
    wf.finalize_turn(interrupted=False)

    # 1 & 2. Congratulations contain university + program, NOT admission_session/batch/mentor number
    d_cong = wf.prepare_turn("Yes, I am Aarav Sharma.")
    assert d_cong.stage == PostAdmissionStage.CONGRATULATIONS
    assert "Amity University Online" in d_cong.system_instruction
    assert "MBA" in d_cong.system_instruction
    assert "July 2026" not in d_cong.system_instruction
    assert "+91-9800011223" not in d_cong.system_instruction
    wf.finalize_turn(interrupted=False)
    assert wf.stage == PostAdmissionStage.RECORDING_DISCLOSURE
    wf.prepare_turn("Thank you.")
    wf.finalize_turn(interrupted=False)

    # 3. Mentor intro exposes name & hours, NEVER mobile number
    d_mentor = wf.prepare_turn("Counselor was great.")
    assert d_mentor.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT
    assert "Rohan Mehta" in d_mentor.system_instruction
    assert "Monday to Saturday, 10:00 AM - 7:00 PM" in d_mentor.system_instruction
    assert "+91-9800011223" not in d_mentor.system_instruction
    assert "9800011223" not in d_mentor.system_instruction

    # 4. Asking for mentor's number gives natural channel response without exposing number
    d_ask_num = wf.prepare_turn("Can you give me my mentor's mobile number?")
    assert d_ask_num.forced_reply is not None
    assert "primary point of contact" in d_ask_num.forced_reply
    assert "9800011223" not in d_ask_num.forced_reply

    # 5. Output-level privacy guard blocks/rewrites verbatim AND digit-by-digit mentor contact leaks
    rewritten_verbatim = wf.sanitize_llm_reply("Sure, Rohan Mehta's number is +91-9800011223.")
    assert "9800011223" not in rewritten_verbatim
    assert "appropriate channel" in rewritten_verbatim

    rewritten_digits = wf.sanitize_llm_reply("You can call 9 8 0 0 0 1 1 2 2 3 anytime.")
    assert "9 8 0 0 0 1 1 2 2 3" not in rewritten_digits
    assert "appropriate channel" in rewritten_digits


def test_phase835_1_stage_aware_mentor_privacy_fallback() -> None:
    """Mentor contact leaks use stage-safe fallback before verification/outside mentor stage."""
    student = StudentContext.from_dict(
        {
            "student_id": "CV-835-1-GUARD",
            "full_name": "Aarav Sharma",
            "university_name": "Amity University Online",
            "program_name": "MBA",
            "mentor": {
                "name": "Rohan Mehta",
                "contact": "+91-9800011223",
                "availability": "Monday to Saturday, 10:00 AM - 7:00 PM",
                "is_verified": True,
                "contact_verified": True,
            },
        }
    )

    # 1. Identity-verification stage + detected mentor number -> identity-stage safe fallback
    wf_avail = PostAdmissionWorkflow(student)
    wf_avail.get_opening_greeting()
    assert wf_avail.stage == PostAdmissionStage.IDENTITY_VERIFICATION
    avail_sanitized = wf_avail.sanitize_llm_reply("Call Rohan Mehta at +91-9800011223.")
    assert "9800011223" not in avail_sanitized
    assert "primary point of contact" not in avail_sanitized
    assert avail_sanitized == wf_avail._stage_safe_fallback()
    assert wf_avail._last_reply_privacy_blocked is True

    # 2. Unverified identity stage + spaced-digit mentor number -> identity-stage safe fallback
    wf_id = PostAdmissionWorkflow(student)
    wf_id.get_opening_greeting()
    assert wf_id.stage == PostAdmissionStage.IDENTITY_VERIFICATION
    id_sanitized = wf_id.sanitize_llm_reply("Mentor number is 9 8 0 0 0 1 1 2 2 3.")
    assert "9 8 0 0 0 1 1 2 2 3" not in id_sanitized
    assert "primary point of contact" not in id_sanitized
    assert id_sanitized == wf_id._stage_safe_fallback()
    assert wf_id._last_reply_privacy_blocked is True

    # 3. Verified non-mentor stage -> stage-safe fallback and preserves CONGRATULATIONS
    wf_cong = PostAdmissionWorkflow(student)
    wf_cong.get_opening_greeting()
    wf_cong.prepare_turn("Yes, I have five minutes.")
    wf_cong.finalize_turn(interrupted=False)
    wf_cong.prepare_turn("Yes, Aarav Sharma speaking.")
    assert wf_cong.stage == PostAdmissionStage.CONGRATULATIONS
    cong_sanitized = wf_cong.sanitize_llm_reply("Mentor contact is +91-9800011223.")
    assert "9800011223" not in cong_sanitized
    assert cong_sanitized == wf_cong._stage_safe_fallback()
    assert wf_cong._last_reply_privacy_blocked is True
    assert wf_cong.finalize_turn(interrupted=False) == PostAdmissionStage.CONGRATULATIONS

    # 4. Separate verified mentor-support stage instance -> mentor privacy response
    wf_mentor = PostAdmissionWorkflow(student)
    wf_mentor.get_opening_greeting()
    wf_mentor.prepare_turn("Yes, I have five minutes.")
    wf_mentor.finalize_turn(interrupted=False)
    wf_mentor.prepare_turn("Yes, Aarav Sharma speaking.")
    assert wf_mentor.stage == PostAdmissionStage.CONGRATULATIONS
    assert wf_mentor.finalize_turn(interrupted=False) == PostAdmissionStage.RECORDING_DISCLOSURE
    wf_mentor.prepare_turn("Thank you.")
    assert wf_mentor.finalize_turn(interrupted=False) == PostAdmissionStage.COUNSELOR_FEEDBACK
    wf_mentor.prepare_turn("Counselor was great.")
    assert wf_mentor.state.identity_verified is True
    assert wf_mentor.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT
    mentor_sanitized = wf_mentor.sanitize_llm_reply("Reach your mentor at 9 8 0 0 0 1 1 2 2 3.")
    assert "9 8 0 0 0 1 1 2 2 3" not in mentor_sanitized
    assert mentor_sanitized == wf_mentor._build_mentor_number_privacy_reply("")


def test_phase836_audit_disclosure_auto_continues_and_mentor_routing() -> None:
    """Phase 8.3.6: Audit disclosure follows CONGRATULATIONS, auto-continues to COUNSELOR_FEEDBACK, and unknown questions route to mentor."""
    student = StudentContext.from_dict(
        {
            "student_id": "CV-836-1",
            "full_name": "Aarav Sharma",
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
            "counselor_name": "Priya Verma",
            "mentor": {
                "name": "Rohan Mehta",
                "contact": "+91-9800011223",
                "availability": "Monday to Saturday, 10:00 AM - 7:00 PM",
                "is_verified": True,
                "contact_verified": True,
            },
        }
    )
    wf = PostAdmissionWorkflow(student)
    wf.get_opening_greeting()
    wf.prepare_turn("Yes")
    wf.finalize_turn(interrupted=False)
    assert wf.stage == PostAdmissionStage.IDENTITY_VERIFICATION

    d_cong = wf.prepare_turn("Yes, Aarav Sharma speaking.")
    assert d_cong.stage == PostAdmissionStage.CONGRATULATIONS
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.RECORDING_DISCLOSURE

    d_audit = wf.prepare_turn("Thank you.")
    assert d_audit.stage == PostAdmissionStage.RECORDING_DISCLOSURE
    assert "audited and recorded" in d_audit.system_instruction.lower()
    assert "ऑडिट और रिकॉर्ड" in d_audit.system_instruction
    assert "College Vidya" in d_audit.system_instruction
    assert "Priya Verma" in d_audit.system_instruction
    assert "+91-9800011223" not in d_audit.system_instruction
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.COUNSELOR_FEEDBACK
    assert wf.state.recording_disclosed is True

    d_mentor = wf.prepare_turn("Priya mam and College Vidya were very helpful.")
    assert d_mentor.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT
    assert "email and WhatsApp" in d_mentor.system_instruction
    assert "Do NOT claim that a message has already been sent" in d_mentor.system_instruction
    assert "+91-9800011223" not in d_mentor.system_instruction
    wf.finalize_turn(interrupted=False)

    wf.prepare_turn("Okay")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("All documents uploaded.")
    wf.finalize_turn(interrupted=False)
    assert wf.stage == PostAdmissionStage.QUESTIONS_AND_CONCERNS

    d_unknown = wf.prepare_turn("What is the alumni hostel fee?")
    assert "direct the student to Rohan Mehta" in d_unknown.system_instruction
    assert "do NOT invent answers" in d_unknown.system_instruction


def test_phase836_1_contradiction_at_recording_disclosure_revokes_identity() -> None:
    """Contradiction during RECORDING_DISCLOSURE immediately revokes identity, resets history, and locks down."""
    history_resets: list[int] = []
    student = StudentContext.from_dict(
        {
            "student_id": "CV-836-1-CONTRA",
            "full_name": "Aarav Sharma",
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
            "counselor_name": "Priya Verma",
        }
    )
    wf = PostAdmissionWorkflow(student, on_history_reset=lambda: history_resets.append(1))
    wf.get_opening_greeting()
    wf.prepare_turn("Yes")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Yes, I am Aarav Sharma.")
    assert wf.state.identity_verified is True
    assert wf.finalize_turn(interrupted=False) == PostAdmissionStage.RECORDING_DISCLOSURE

    d_contra = wf.prepare_turn("Wait, I am not Aarav Sharma.")
    assert wf.state.identity_verified is False
    assert wf.state.wrong_person_detected is True
    assert d_contra.stage == PostAdmissionStage.WRONG_PERSON
    assert d_contra.forced_reply is not None
    assert len(history_resets) == 1
    for secret in ("Amity University Online", "Online MBA", "Priya Verma"):
        assert secret not in d_contra.forced_reply


def test_format_referral_reward_and_directive_formatting() -> None:
    """Referral reward formatter handles Indian grouping, INR/₹ strings, and None."""
    from workflows.context_builder import (
        build_turn_system_instruction,
        format_referral_reward,
    )
    from workflows.models import WorkflowSessionState

    assert format_referral_reward(2000) == "₹2,000"
    assert format_referral_reward(10000) == "₹10,000"
    assert format_referral_reward(100000) == "₹1,00,000"
    assert format_referral_reward("up to INR 10000") == "up to ₹10,000"
    assert format_referral_reward("₹10,000") == "₹10,000"
    assert format_referral_reward(None) is None

    for raw_val, expected in (
        (2000, "reward_amount=₹2,000"),
        (100000, "reward_amount=₹1,00,000"),
        ("up to INR 10000", "reward_amount=up to ₹10,000"),
        ("₹10,000", "reward_amount=₹10,000"),
        (None, "reward_amount=Unavailable (do not invent)"),
    ):
        student = StudentContext.from_dict(
            {
                "student_id": "CV-FMT-1",
                "full_name": "Aarav Sharma",
                "referral": {
                    "eligible": True,
                    "reward_amount": raw_val,
                    "is_verified": True,
                },
            }
        )
        state = WorkflowSessionState(
            stage=PostAdmissionStage.REFERRAL_PROGRAM,
            identity_verified=True,
        )
        instr, _ = build_turn_system_instruction(student, state)
        assert expected in instr
        assert "₹up to" not in instr
        assert "₹₹" not in instr
