"""Phase 9.6b offline unit tests for post-call summary models, validation, and fallbacks."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from engine import (
    PostCallSummary,
    SummaryMessage,
    SummaryValidationError,
    build_empty_call_summary,
    build_wrong_person_summary,
    generate_post_call_summary,
    parse_llm_summary_json,
)
from llm import FallbackLLMRouter, LLMMessage, LLMRequest, LLMResponse, LLMTimeoutError


def _valid_pre_llm_json() -> str:
    return json.dumps(
        {
            "conversation_summary": "Student confirmed identity and expressed interest in MBA; preferred callback tomorrow at 11 AM.",
            "key_points": [
                "Confirmed speaking with Shubham.",
                "Interested in MBA program.",
                "Preferred callback tomorrow at 11 AM with Priya Verma.",
            ],
            "follow_up_required": True,
            "follow_up_details": "Share preferred callback time (tomorrow at 11 AM) with counselling team.",
            "pre_counselling": {
                "identity_status": "verified",
                "course_discussed": "MBA",
                "interest_status": "interested",
                "questions_or_info_requested": ["Course curriculum details"],
                "assigned_counsellor": "Priya Verma",
                "preferred_callback_time": "Tomorrow at 11 AM",
                "not_interested_reason": None,
                "call_outcome": "Interested; callback preference noted",
            },
        }
    )


def _valid_post_llm_json() -> str:
    return json.dumps(
        {
            "conversation_summary": "Verified student Aarav Sharma discussed onboarding, verified documents, and mentor details.",
            "key_points": [
                "Identity verified.",
                "Aadhaar and Photograph verified.",
                "Assigned mentor Rohan Mehta shared.",
            ],
            "follow_up_required": False,
            "follow_up_details": None,
            "post_admission": {
                "identity_status": "verified",
                "university_name": "Amity University Online",
                "program_name": "Online MBA",
                "onboarding_progress": "Welcome call completed",
                "documents_discussed": ["Aadhaar (verified)", "Photograph (verified)"],
                "documents_pending": [],
                "mentor_details": "Rohan Mehta (Senior Student Mentor)",
                "student_feedback": "Satisfied with counselling",
                "issues_or_concerns": [],
                "next_action": None,
            },
        }
    )


def test_valid_pre_counselling_and_post_admission_json_parsing_and_serialization() -> None:
    pre = parse_llm_summary_json(
        _valid_pre_llm_json(),
        call_id="call-pre-1",
        agent_id="sara_pre_counselling",
        agent_name="Sara",
        call_started_at="2026-12-02T06:00:00Z",
        call_ended_at="2026-12-02T06:02:00Z",
        call_status="completed_verified",
        call_duration_seconds=120.0,
        identity_verified=True,
    )
    assert isinstance(pre, PostCallSummary)
    assert pre.agent_mode == "Pre-Counselling"
    assert pre.summary_source == "llm"
    assert pre.pre_counselling is not None
    assert pre.post_admission is None
    assert pre.pre_counselling.interest_status == "interested"
    pre_dict = json.loads(pre.to_json())
    assert pre_dict["post_admission"] is None
    assert pre_dict["pre_counselling"]["preferred_callback_time"] == "Tomorrow at 11 AM"

    post = parse_llm_summary_json(
        _valid_post_llm_json(),
        call_id="call-post-1",
        agent_id="sara_post_admission",
        agent_name="Sara",
        call_started_at="2026-12-02T06:05:00Z",
        call_ended_at="2026-12-02T06:08:00Z",
        call_status="completed_verified",
        call_duration_seconds=180.0,
        identity_verified=True,
    )
    assert post.agent_mode == "Post-Admission"
    assert post.post_admission is not None
    assert post.pre_counselling is None
    assert post.post_admission.university_name == "Amity University Online"


def test_validation_rejects_wrong_mode_missing_fields_bad_enums_types_and_malformed_json() -> None:
    kwargs: dict[str, Any] = {
        "call_id": "call-val",
        "agent_id": "sara_pre_counselling",
        "agent_name": "Sara",
        "call_started_at": "2026-12-02T06:00:00Z",
        "call_ended_at": "2026-12-02T06:01:00Z",
        "call_status": "completed_verified",
        "call_duration_seconds": 60.0,
        "identity_verified": True,
    }

    # 1. Wrong mode/section combination rejected
    with pytest.raises(SummaryValidationError):
        parse_llm_summary_json(_valid_post_llm_json(), **kwargs)

    with pytest.raises(SummaryValidationError):
        parse_llm_summary_json(
            _valid_pre_llm_json(),
            **{**kwargs, "agent_id": "sara_post_admission"},
        )

    # 2. Missing required fields rejected
    missing_payload = json.loads(_valid_pre_llm_json())
    del missing_payload["pre_counselling"]["call_outcome"]
    with pytest.raises(SummaryValidationError, match="Missing required keys"):
        parse_llm_summary_json(json.dumps(missing_payload), **kwargs)

    # 3. Unexpected fields rejected
    extra_payload = json.loads(_valid_pre_llm_json())
    extra_payload["unexpected_field"] = "bad"
    with pytest.raises(SummaryValidationError, match="Unexpected keys"):
        parse_llm_summary_json(json.dumps(extra_payload), **kwargs)

    # 4. Invalid enum values rejected
    bad_enum = json.loads(_valid_pre_llm_json())
    bad_enum["pre_counselling"]["interest_status"] = "maybe_later"
    with pytest.raises(SummaryValidationError, match="interest_status"):
        parse_llm_summary_json(json.dumps(bad_enum), **kwargs)

    # 5. Wrong field types rejected
    bad_type = json.loads(_valid_pre_llm_json())
    bad_type["follow_up_required"] = "yes"
    with pytest.raises(SummaryValidationError, match="follow_up_required"):
        parse_llm_summary_json(json.dumps(bad_type), **kwargs)

    # 6. Malformed JSON / markdown-fenced JSON rejected
    with pytest.raises(SummaryValidationError, match="Malformed"):
        parse_llm_summary_json("{not valid json", **kwargs)
    with pytest.raises(SummaryValidationError, match="Malformed"):
        parse_llm_summary_json(f"```json\n{_valid_pre_llm_json()}\n```", **kwargs)


def test_deterministic_empty_wrong_person_and_unknown_representations() -> None:
    empty = build_empty_call_summary(
        call_id="call-empty",
        agent_id="sara_pre_counselling",
        agent_name="Sara",
        call_started_at="2026-12-02T06:00:00Z",
        call_ended_at="2026-12-02T06:00:05Z",
        call_status="incomplete",
        call_duration_seconds=5.0,
    )
    assert empty.summary_source == "deterministic_fallback"
    assert empty.pre_counselling is not None
    assert empty.pre_counselling.identity_status == "unknown"
    assert empty.pre_counselling.interest_status == "unknown"
    assert empty.pre_counselling.course_discussed is None
    assert empty.pre_counselling.questions_or_info_requested == ()
    assert empty.pre_counselling.call_outcome == "No conversation occurred"

    wrong = build_wrong_person_summary(
        call_id="call-wrong",
        agent_id="sara_post_admission",
        agent_name="Sara",
        call_started_at="2026-12-02T06:00:00Z",
        call_ended_at="2026-12-02T06:00:30Z",
        call_status="closed_wrong_person",
        call_duration_seconds=30.0,
    )
    assert wrong.summary_source == "privacy_redacted"
    assert wrong.post_admission is not None
    assert wrong.post_admission.identity_status == "wrong_person"
    assert wrong.post_admission.university_name is None
    assert wrong.post_admission.program_name is None
    assert wrong.post_admission.mentor_details is None
    assert wrong.post_admission.documents_discussed == ()


def test_generate_post_call_summary_privacy_fallback_and_no_history_mutation() -> None:
    # 1. Wrong-person call never invokes LLM and strips student context
    llm_calls: list[LLMRequest] = []

    async def _fail_if_called(req: LLMRequest) -> LLMResponse:
        llm_calls.append(req)
        raise AssertionError("LLM must not be called for wrong-person or empty calls")

    wrong_res = asyncio.run(
        generate_post_call_summary(
            call_id="call-wp",
            agent_id="sara_post_admission",
            agent_name="Sara",
            call_started_at="2026-12-02T06:00:00Z",
            call_ended_at="2026-12-02T06:00:20Z",
            call_status="closed_wrong_person",
            call_duration_seconds=20.0,
            messages=[SummaryMessage(speaker="student", text="Wrong number", turn_number=1)],
            identity_verified=False,
            wrong_person_detected=True,
            authorized_context={"university_name": "Amity University Online"},
            llm_complete=_fail_if_called,
        )
    )
    assert llm_calls == []
    assert wrong_res.summary_source == "privacy_redacted"
    assert "Amity University Online" not in wrong_res.to_json()

    # 2. Empty conversation never invokes LLM
    empty_res = asyncio.run(
        generate_post_call_summary(
            call_id="call-emp",
            agent_id="sara_pre_counselling",
            agent_name="Sara",
            call_started_at="2026-12-02T06:00:00Z",
            call_ended_at="2026-12-02T06:00:02Z",
            call_status="incomplete",
            call_duration_seconds=2.0,
            messages=[],
            llm_complete=_fail_if_called,
        )
    )
    assert llm_calls == []
    assert empty_res.summary_source == "deterministic_fallback"

    # 3. LLM failure falls back cleanly without mutating live router history or caller messages
    class _DummyProvider:
        provider_name = "gemini"
        model_name = "gemini-base"

        async def generate(self, _req: LLMRequest) -> LLMResponse:
            raise AssertionError("Live router must not be invoked")

        async def close(self) -> None:
            return None

    live_router = FallbackLLMRouter(primary=_DummyProvider(), system_prompt="Live prompt")
    live_router.seed_opening_greeting("नमस्ते, क्या मेरी बात शुभम जी से हो रही है?")
    history_before = live_router.history

    input_msgs = [
        SummaryMessage(speaker="sara", text="नमस्ते, क्या मेरी बात शुभम जी से हो रही है?", turn_number=0),
        SummaryMessage(speaker="student", text="जी हाँ।", turn_number=1),
    ]
    snapshot = list(input_msgs)

    async def _timeout_llm(req: LLMRequest) -> LLMResponse:
        llm_calls.append(req)
        raise LLMTimeoutError("Summary timed out", provider="gemini")

    fb_res = asyncio.run(
        generate_post_call_summary(
            call_id="call-fb",
            agent_id="sara_pre_counselling",
            agent_name="Sara",
            call_started_at="2026-12-02T06:00:00Z",
            call_ended_at="2026-12-02T06:01:00Z",
            call_status="interrupted",
            call_duration_seconds=60.0,
            messages=input_msgs,
            identity_verified=True,
            llm_complete=_timeout_llm,
        )
    )
    assert len(llm_calls) == 1
    assert llm_calls[0].history == ()
    assert fb_res.summary_source == "deterministic_fallback"
    assert fb_res.pre_counselling is not None
    assert fb_res.pre_counselling.identity_status == "verified"
    assert input_msgs == snapshot
    assert live_router.history == history_before
    assert live_router.history[-1] == LLMMessage(
        role="assistant",
        text="नमस्ते, क्या मेरी बात शुभम जी से हो रही है?",
    )


def test_runtime_summary_both_modes_identity_privacy_sqlite_and_non_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging
    from types import SimpleNamespace

    import main as app_main
    from config.settings import BASE_DIR, Settings
    from engine import (
        export_post_call_summary_json,
        load_agent_profile,
        load_agent_profile_from_file,
    )
    from storage import CallMode, Speaker, SQLiteCallStorage
    from workflows import StudentContext

    base = Settings(
        sarvam_api_key="secret-sarvam-key",
        gemini_api_key="secret-gemini-key",
        gemini_model="gemini-base",
        primary_llm_model="gemini-base",
        agent_name="Sara",
        log_dir=tmp_path / "logs",
    )
    sara_pa_loaded = load_agent_profile(None, base_settings=base)
    temp_pre_prompt = tmp_path / "temp_pre_prompt.txt"
    temp_pre_prompt.write_text("You are Sara pre-counselling.", encoding="utf-8")
    temp_pre_summary = tmp_path / "temp_pre_summary.txt"
    temp_pre_summary.write_text("Return JSON for pre_counselling.", encoding="utf-8")
    temp_pre_profile = tmp_path / "temp_pre_profile.json"
    temp_pre_profile.write_text(
        json.dumps(
            {
                "agent_id": "sara_pre_counselling",
                "agent_name": "Sara",
                "mode_label": "Pre-Counselling",
                "prompt_path": str(temp_pre_prompt),
                "summary_prompt": str(temp_pre_summary),
                "summary_schema": "pre_counselling",
                "role_adapter": "pre_counselling",
            }
        ),
        encoding="utf-8",
    )
    pre_loaded = load_agent_profile_from_file(
        temp_pre_profile,
        base_settings=base,
        base_dir=tmp_path,
    )
    # Neutral Settings() defaults to GENERAL (None), while explicit profiles resolve Sara modes
    assert app_main._resolve_runtime_agent_id(base) is None
    assert app_main._resolve_runtime_agent_id(pre_loaded.settings) == "sara_pre_counselling"
    assert app_main._resolve_runtime_agent_id(sara_pa_loaded.settings) == "sara_post_admission"

    class _StubProvider:
        def __init__(self, responses: list[Any]) -> None:
            self._responses = list(responses)
            self.requests: list[LLMRequest] = []
            self.closed = False

        @property
        def provider_name(self) -> str:
            return "gemini"

        @property
        def model_name(self) -> str:
            return "gemini-base"

        async def generate(self, req: LLMRequest) -> LLMResponse:
            self.requests.append(req)
            out = self._responses.pop(0)
            if isinstance(out, BaseException):
                raise out
            return out

        async def close(self) -> None:
            self.closed = True

    async def _run_all() -> None:
        export_dir = tmp_path / "exports"
        db_path = tmp_path / "runtime_summary.db"
        storage = SQLiteCallStorage(db_path=db_path)
        await storage.initialize()

        # 1 & 2. Pre-Counselling uses isolated summary provider (not live router),
        #        always remains unverified, excludes privacy_blocked & authorized_context, closes provider
        await storage.start_session(session_id="sess-pre", mode=CallMode.GENERAL)
        await storage.add_message(
            session_id="sess-pre",
            turn_number=0,
            speaker=Speaker.SARA,
            message_text="नमस्ते, क्या मेरी बात शुभम जी से हो रही है?",
        )
        await storage.add_message(
            session_id="sess-pre",
            turn_number=1,
            speaker=Speaker.STUDENT,
            message_text="हाँ, मैं MBA में interested हूँ।",
        )
        await storage.add_message(
            session_id="sess-pre",
            turn_number=2,
            speaker=Speaker.SARA,
            message_text="Blocked secret",
            privacy_blocked=True,
        )
        live_router_provider = _StubProvider([])
        live_router = FallbackLLMRouter(primary=live_router_provider, system_prompt="live")
        live_router.seed_opening_greeting("live-only-entry")

        isolated_pre = _StubProvider(
            [
                LLMResponse(
                    text=_valid_pre_llm_json(),
                    provider="gemini",
                    model="gemini-base",
                    latency_seconds=0.01,
                )
            ]
        )
        monkeypatch.setattr(app_main, "_create_isolated_summary_provider", lambda _s: isolated_pre)

        out_pre = await app_main._finalize_and_export_post_call_summary(
            session_id="sess-pre",
            settings=pre_loaded.settings,
            call_started_at="2026-12-02T06:00:00Z",
            call_ended_at="2026-12-02T06:01:00Z",
            call_status="completed_verified",
            duration_seconds=60.0,
            storage=storage,
            storage_ready=True,
            gemini=live_router,
            identity_verified=True,  # Pre-Counselling must force False -> unverified
            wrong_person_detected=False,
            student_obj=StudentContext(
                student_id="CV-IGNORE",
                full_name="Should Not Appear",
                university_name="Hidden Univ",
                program_name="Hidden Prog",
            ),
            secrets_to_redact=("secret-sarvam-key", "secret-gemini-key"),
            logger=logging.getLogger("test_rt_sum"),
            export_dir=export_dir,
        )
        assert out_pre is not None and out_pre.exists()
        assert isolated_pre.closed is True
        assert live_router_provider.requests == []
        pre_payload = json.loads(out_pre.read_text(encoding="utf-8"))
        assert pre_payload["agent_id"] == "sara_pre_counselling"
        assert pre_payload["agent_mode"] == "Pre-Counselling"
        assert pre_payload["summary_source"] == "llm"
        assert pre_payload["pre_counselling"]["identity_status"] == "unverified"
        assert pre_payload["post_admission"] is None
        assert "Blocked secret" not in isolated_pre.requests[0].user_text
        assert "Hidden Univ" not in isolated_pre.requests[0].user_text
        assert "live-only-entry" not in isolated_pre.requests[0].user_text
        assert len(live_router.history) == 2

        # 3. Post-Admission verified uses isolated summary provider & closes it safely
        await storage.start_session(session_id="sess-post-ok", mode=CallMode.POST_ADMISSION)
        await storage.add_message(
            session_id="sess-post-ok",
            turn_number=1,
            speaker=Speaker.STUDENT,
            message_text="Yes, I am Aarav Sharma",
        )
        isolated_post = _StubProvider(
            [
                LLMResponse(
                    text=_valid_post_llm_json(),
                    provider="gemini",
                    model="gemini-base",
                    latency_seconds=0.01,
                )
            ]
        )
        monkeypatch.setattr(app_main, "_create_isolated_summary_provider", lambda _s: isolated_post)
        out_post = await app_main._finalize_and_export_post_call_summary(
            session_id="sess-post-ok",
            settings=sara_pa_loaded.settings,
            call_started_at="2026-12-02T06:00:00Z",
            call_ended_at="2026-12-02T06:02:00Z",
            call_status="completed_verified",
            duration_seconds=120.0,
            storage=storage,
            storage_ready=True,
            gemini=live_router,
            identity_verified=True,
            wrong_person_detected=False,
            student_obj=StudentContext(
                student_id="CV-1",
                full_name="Aarav Sharma",
                university_name="Amity University Online",
                program_name="Online MBA",
            ),
            secrets_to_redact=(),
            logger=logging.getLogger("test_rt_sum"),
            export_dir=export_dir,
        )
        assert out_post is not None and out_post.exists()
        assert isolated_post.closed is True
        assert live_router_provider.requests == []
        post_payload = json.loads(out_post.read_text(encoding="utf-8"))
        assert post_payload["agent_id"] == "sara_post_admission"
        assert post_payload["agent_mode"] == "Post-Admission"
        assert post_payload["summary_source"] == "llm"
        assert "Amity University Online" in isolated_post.requests[0].user_text

        # 4. Unverified Post-Admission NEVER instantiates or invokes summary LLM
        def _fail_if_provider_created(_s: Settings) -> Any:
            raise AssertionError("Summary provider must not be created for unverified/wrong-person")

        monkeypatch.setattr(app_main, "_create_isolated_summary_provider", _fail_if_provider_created)
        out_unverified = await app_main._finalize_and_export_post_call_summary(
            session_id="sess-post-ok",
            settings=sara_pa_loaded.settings,
            call_started_at="2026-12-02T06:00:00Z",
            call_ended_at="2026-12-02T06:01:00Z",
            call_status="incomplete",
            duration_seconds=60.0,
            storage=storage,
            storage_ready=True,
            identity_verified=False,
            wrong_person_detected=False,
            student_obj=StudentContext(
                student_id="CV-1",
                full_name="Aarav Sharma",
                university_name="Amity University Online",
                program_name="Online MBA",
            ),
            secrets_to_redact=(),
            logger=logging.getLogger("test_rt_sum"),
            export_dir=export_dir,
        )
        assert out_unverified is not None
        unver_payload = json.loads(out_unverified.read_text(encoding="utf-8"))
        assert unver_payload["summary_source"] == "deterministic_fallback"
        assert unver_payload["post_admission"]["identity_status"] == "unverified"
        assert unver_payload["post_admission"]["university_name"] is None

        # 5. Wrong-person overrides verified state and never instantiates/calls summary LLM
        out_wp = await app_main._finalize_and_export_post_call_summary(
            session_id="sess-post-ok",
            settings=sara_pa_loaded.settings,
            call_started_at="2026-12-02T06:00:00Z",
            call_ended_at="2026-12-02T06:00:30Z",
            call_status="closed_wrong_person",
            duration_seconds=30.0,
            storage=storage,
            storage_ready=True,
            identity_verified=True,
            wrong_person_detected=True,
            student_obj=StudentContext(
                student_id="CV-1",
                full_name="Aarav Sharma",
                university_name="Amity University Online",
                program_name="Online MBA",
            ),
            secrets_to_redact=(),
            logger=logging.getLogger("test_rt_sum"),
            export_dir=export_dir,
        )
        assert out_wp is not None
        assert out_wp.name != out_post.name
        wp_payload = json.loads(out_wp.read_text(encoding="utf-8"))
        assert wp_payload["summary_source"] == "privacy_redacted"
        assert wp_payload["post_admission"]["identity_status"] == "wrong_person"

        # 6. Ordinary GENERAL mode and unrelated custom role adapters do NOT generate Sara summaries
        out_general = await app_main._finalize_and_export_post_call_summary(
            session_id="sess-general",
            settings=base,
            call_started_at="2026-12-02T06:00:00Z",
            call_ended_at="2026-12-02T06:00:10Z",
            call_status="incomplete",
            duration_seconds=10.0,
            storage=storage,
            storage_ready=True,
            identity_verified=False,
            wrong_person_detected=False,
            student_obj=None,
            secrets_to_redact=(),
            logger=logging.getLogger("test_rt_sum"),
            export_dir=export_dir,
        )
        assert out_general is None

        class _CustomAdapter:
            pass

        out_custom = await app_main._finalize_and_export_post_call_summary(
            session_id="sess-custom",
            settings=base,
            call_started_at="2026-12-02T06:00:00Z",
            call_ended_at="2026-12-02T06:00:10Z",
            call_status="incomplete",
            duration_seconds=10.0,
            storage=storage,
            storage_ready=True,
            identity_verified=False,
            wrong_person_detected=False,
            student_obj=None,
            secrets_to_redact=(),
            logger=logging.getLogger("test_rt_sum"),
            active_role_adapter=_CustomAdapter(),
            export_dir=export_dir,
        )
        assert out_custom is None

        # 7. SQLite unavailable never uses router history and emits deterministic fallback
        out_nodb = await app_main._finalize_and_export_post_call_summary(
            session_id="sess-no-db",
            settings=pre_loaded.settings,
            call_started_at="2026-12-02T06:00:00Z",
            call_ended_at="2026-12-02T06:00:10Z",
            call_status="interrupted",
            duration_seconds=10.0,
            storage=storage,
            storage_ready=False,
            gemini=live_router,
            identity_verified=False,
            wrong_person_detected=False,
            student_obj=None,
            secrets_to_redact=(),
            logger=logging.getLogger("test_rt_sum"),
            export_dir=export_dir,
        )
        assert out_nodb is not None
        nodb_payload = json.loads(out_nodb.read_text(encoding="utf-8"))
        assert nodb_payload["summary_source"] == "deterministic_fallback"
        assert live_router_provider.requests == []

        # 13. Direct non-overwrite check on export_post_call_summary_json
        empty_sum = build_empty_call_summary(
            call_id="dup-id",
            agent_id="sara_pre_counselling",
            agent_name="Sara",
            call_started_at="2026-12-02T06:00:00Z",
            call_ended_at="2026-12-02T06:00:01Z",
            call_status="incomplete",
            call_duration_seconds=1.0,
        )
        p1 = export_post_call_summary_json(empty_sum, export_dir=export_dir)
        p2 = export_post_call_summary_json(empty_sum, export_dir=export_dir)
        assert p1.name == "summary_dup-id.json"
        assert p2.name == "summary_dup-id_1.json"

        # 12. Export failure (monkeypatched) is isolated and returns None cleanly
        monkeypatch.setattr(
            app_main,
            "export_post_call_summary_json",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")),
        )
        out_fail = await app_main._finalize_and_export_post_call_summary(
            session_id="sess-export-err",
            settings=pre_loaded.settings,
            call_started_at="2026-12-02T06:00:00Z",
            call_ended_at="2026-12-02T06:00:05Z",
            call_status="incomplete",
            duration_seconds=5.0,
            storage=storage,
            storage_ready=False,
            gemini=live_router,
            identity_verified=False,
            wrong_person_detected=False,
            student_obj=None,
            secrets_to_redact=(),
            logger=logging.getLogger("test_rt_sum"),
            export_dir=export_dir,
        )
        assert out_fail is None

        await storage.close()

    asyncio.run(_run_all())


def test_run_realtime_stt_summary_llm_timeout_does_not_interrupt_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging
    from types import SimpleNamespace

    import main as app_main
    from config.settings import BASE_DIR, Settings
    from engine import load_agent_profile_from_file
    from storage import SQLiteCallStorage

    base = Settings(
        sarvam_api_key="dummy-sarvam",
        gemini_api_key="dummy-gemini",
        gemini_model="gemini-base",
        primary_llm_model="gemini-base",
        agent_name="Sara",
        tts_post_playback_delay_seconds=0.0,
        log_dir=tmp_path / "logs",
    )
    pre_loaded = load_agent_profile_from_file(
        "agents/pre_admission_profile.json",
        base_settings=base,
        base_dir=BASE_DIR,
    )
    export_dir = tmp_path / "exports"
    monkeypatch.setattr(app_main, "DEFAULT_EXPORT_DIR", export_dir)

    class _FakeMic:
        capture_sample_rate = 16000
        capture_channels = 1
        needs_resampling = False

        def __init__(self, **_kw: Any) -> None:
            pass

        def resolve_device(self) -> Any:
            return SimpleNamespace(index=0, name="DummyMic", is_default=False)

        def close(self) -> None:
            return None

    class _FakeTTS:
        def __init__(self, _s: Settings) -> None:
            pass

        async def close(self) -> None:
            return None

    class _FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

    class _TimeoutProvider:
        provider_name = "gemini"
        model_name = "gemini-base"

        def __init__(self) -> None:
            self.calls = 0
            self.closed = False

        async def generate(self, _req: LLMRequest) -> LLMResponse:
            self.calls += 1
            raise LLMTimeoutError("Summary timed out", provider="gemini")

        async def close(self) -> None:
            self.closed = True

    live_provider = _TimeoutProvider()
    isolated_provider = _TimeoutProvider()

    async def _fake_stream(*_a: Any, **_kw: Any) -> None:
        await asyncio.sleep(0)

    async def _noop_worker(*args: Any, **kwargs: Any) -> None:
        kwargs["stop_event"].set()
        await args[0].put(None)

    monkeypatch.setattr(app_main, "MicrophoneInput", _FakeMic)
    monkeypatch.setattr(app_main, "SarvamTTS", _FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)
    monkeypatch.setattr(app_main, "_run_streaming_session", _fake_stream)
    monkeypatch.setattr(app_main, "_llm_tts_worker", _noop_worker)
    monkeypatch.setattr(app_main, "_create_isolated_summary_provider", lambda _s: isolated_provider)

    router = FallbackLLMRouter(
        primary=live_provider,
        system_prompt=pre_loaded.loaded_prompt.text,
    )
    rc = asyncio.run(
        app_main.run_realtime_stt(
            pre_loaded.settings,
            logging.getLogger("test_rt_cleanup"),
            storage=SQLiteCallStorage(tmp_path / "cleanup.db"),
            llm_router=router,
        )
    )
    assert rc == 0
    assert live_provider.calls == 0  # injected conversation router receives zero summary calls
    exported_files = list(export_dir.glob("summary_*.json"))
    assert len(exported_files) == 1
    payload = json.loads(exported_files[0].read_text(encoding="utf-8"))
    assert payload["agent_id"] == "pre_admission"
    assert payload["agent_mode"] == "Pre-Admission"
    assert payload["summary_source"] == "deterministic_fallback"


def test_call_status_mapping_for_pre_counselling_and_post_admission_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging

    import main as app_main
    from config.settings import BASE_DIR, Settings
    from engine import load_agent_profile, load_agent_profile_from_file
    from storage import CallMode, Speaker, SQLiteCallStorage
    from workflows import StudentContext

    base = Settings(
        sarvam_api_key="dummy-sarvam",
        gemini_api_key="dummy-gemini",
        gemini_model="gemini-base",
        primary_llm_model="gemini-base",
        agent_name="Sara",
        log_dir=tmp_path / "logs",
    )
    temp_pre_prompt = tmp_path / "status_pre_prompt.txt"
    temp_pre_prompt.write_text("You are Sara pre-counselling.", encoding="utf-8")
    temp_pre_summary = tmp_path / "status_pre_summary.txt"
    temp_pre_summary.write_text("Return JSON for pre_counselling.", encoding="utf-8")
    temp_pre_profile = tmp_path / "status_pre_profile.json"
    temp_pre_profile.write_text(
        json.dumps(
            {
                "agent_id": "sara_pre_counselling",
                "agent_name": "Sara",
                "mode_label": "Pre-Counselling",
                "prompt_path": str(temp_pre_prompt),
                "summary_prompt": str(temp_pre_summary),
                "summary_schema": "pre_counselling",
                "role_adapter": "pre_counselling",
            }
        ),
        encoding="utf-8",
    )
    pre_loaded = load_agent_profile_from_file(
        temp_pre_profile,
        base_settings=base,
        base_dir=tmp_path,
    )
    pa_loaded = load_agent_profile(None, base_settings=base)

    async def _run() -> None:
        export_dir = tmp_path / "exports_status"
        storage = SQLiteCallStorage(db_path=tmp_path / "status.db")
        await storage.initialize()
        await storage.start_session(session_id="sess-status", mode=CallMode.GENERAL)
        await storage.add_message(
            session_id="sess-status",
            turn_number=1,
            speaker=Speaker.STUDENT,
            message_text="मैं interested नहीं हूँ।",
        )

        # Keep summary provider disabled/None for deterministic status checks
        monkeypatch.setattr(app_main, "_create_isolated_summary_provider", lambda _s: None)

        # 1. Pre-Counselling negative-interest / normal completed closure -> completed_unverified
        for call_status_in in ("completed_verified", "completed_unverified"):
            out_pre = await app_main._finalize_and_export_post_call_summary(
                session_id="sess-status",
                settings=pre_loaded.settings,
                call_started_at="2026-12-02T07:00:00Z",
                call_ended_at="2026-12-02T07:01:00Z",
                call_status=call_status_in,
                duration_seconds=60.0,
                storage=storage,
                storage_ready=True,
                identity_verified=True,
                wrong_person_detected=False,
                student_obj=None,
                secrets_to_redact=(),
                logger=logging.getLogger("test_status"),
                export_dir=export_dir,
            )
            assert out_pre is not None
            data = json.loads(out_pre.read_text(encoding="utf-8"))
            assert data["call_status"] == "completed_unverified"
            assert data["pre_counselling"]["identity_status"] == "unverified"

        # 2. Post-Admission verified completion -> completed_verified
        out_pa = await app_main._finalize_and_export_post_call_summary(
            session_id="sess-status",
            settings=pa_loaded.settings,
            call_started_at="2026-12-02T07:00:00Z",
            call_ended_at="2026-12-02T07:02:00Z",
            call_status="completed_verified",
            duration_seconds=120.0,
            storage=storage,
            storage_ready=True,
            identity_verified=True,
            wrong_person_detected=False,
            student_obj=StudentContext(
                student_id="CV-1",
                full_name="Aarav Sharma",
                university_name="Example University",
                program_name="Online MBA",
            ),
            secrets_to_redact=(),
            logger=logging.getLogger("test_status"),
            export_dir=export_dir,
        )
        assert out_pa is not None
        assert json.loads(out_pa.read_text(encoding="utf-8"))["call_status"] == "completed_verified"

        # 3. Wrong-person, interrupted, error, and incomplete outcomes preserved
        for raw_status, wrong_flag, expected in (
            ("completed_verified", True, "closed_wrong_person"),
            ("interrupted", False, "interrupted"),
            ("error", False, "error"),
            ("incomplete", False, "incomplete"),
        ):
            out = await app_main._finalize_and_export_post_call_summary(
                session_id="sess-status",
                settings=pre_loaded.settings,
                call_started_at="2026-12-02T07:00:00Z",
                call_ended_at="2026-12-02T07:00:20Z",
                call_status=raw_status,
                duration_seconds=20.0,
                storage=storage,
                storage_ready=True,
                identity_verified=False,
                wrong_person_detected=wrong_flag,
                student_obj=None,
                secrets_to_redact=(),
                logger=logging.getLogger("test_status"),
                export_dir=export_dir,
            )
            assert out is not None
            assert json.loads(out.read_text(encoding="utf-8"))["call_status"] == expected

        await storage.close()

    asyncio.run(_run())


def test_unicode_devanagari_and_hinglish_export_round_trip(tmp_path: Path) -> None:
    from engine import PreCounsellingSummary, export_post_call_summary_json

    summary = PostCallSummary(
        call_id="unicode-call-1",
        agent_id="sara_pre_counselling",
        agent_name="Sara",
        agent_mode="Pre-Counselling",
        call_started_at="2026-12-02T07:00:00Z",
        call_ended_at="2026-12-02T07:01:30Z",
        call_status="completed_unverified",
        call_duration_seconds=90.0,
        conversation_summary="नमस्ते, आपने MBA course के बारे में जानकारी मांगी।",
        key_points=("Student ne callback ke liye शाम 5 बजे preference di.",),
        follow_up_required=True,
        follow_up_details="शाम 5 बजे callback preference noted.",
        summary_generated_at="2026-12-02T07:01:31Z",
        summary_source="llm",
        pre_counselling=PreCounsellingSummary(
            identity_status="unverified",
            course_discussed="MBA",
            interest_status="interested",
            questions_or_info_requested=("MBA course के बारे में जानकारी",),
            assigned_counsellor="Priya Verma",
            preferred_callback_time="शाम 5 बजे",
            not_interested_reason=None,
            call_outcome="Interested; callback preference noted",
        ),
        post_admission=None,
    )

    export_dir = tmp_path / "unicode_exports"
    out_1 = export_post_call_summary_json(summary, export_dir=export_dir)
    out_2 = export_post_call_summary_json(summary, export_dir=export_dir)

    assert out_1.name == "summary_unicode-call-1.json"
    assert out_2.name == "summary_unicode-call-1_1.json"

    loaded = json.loads(out_1.read_text(encoding="utf-8"))
    assert loaded["conversation_summary"] == "नमस्ते, आपने MBA course के बारे में जानकारी मांगी।"
    assert loaded["key_points"] == ["Student ne callback ke liye शाम 5 बजे preference di."]
    assert loaded["pre_counselling"]["preferred_callback_time"] == "शाम 5 बजे"


def test_pre_counselling_identity_remains_unverified_and_prompt_enforces_neutral_wording() -> None:
    from engine.post_call_summary import _DEFAULT_PRE_COUNSELLING_SUMMARY_PROMPT

    lowered_prompt = _DEFAULT_PRE_COUNSELLING_SUMMARY_PROMPT.lower()
    assert "identity_verified is false" in lowered_prompt
    assert "unverified" in lowered_prompt
    assert "confirmed his identity" in lowered_prompt
    assert "confirmed her identity" in lowered_prompt
    assert "identity was verified" in lowered_prompt
    assert "verified student" in lowered_prompt
    assert "successfully verified the caller" in lowered_prompt
    assert "wrong_person" in lowered_prompt
    assert "confirmed interest in mba" in lowered_prompt

    async def _llm(req: LLMRequest) -> str:
        assert json.loads(req.user_text)["identity_verified"] is False
        return _valid_pre_llm_json()

    result = asyncio.run(
        generate_post_call_summary(
            call_id="pre-unverified-1",
            agent_id="sara_pre_counselling",
            agent_name="Sara",
            call_started_at="2026-12-02T10:00:00Z",
            call_ended_at="2026-12-02T10:01:00Z",
            call_status="completed_unverified",
            call_duration_seconds=60.0,
            messages=[
                SummaryMessage(speaker="sara", text="नमस्ते, क्या मेरी बात शुभम जी से हो रही है?", turn_number=0),
                SummaryMessage(speaker="student", text="हाँ जी, मैं Shubham बात कर रहा हूँ।", turn_number=1),
            ],
            identity_verified=False,
            wrong_person_detected=False,
            llm_complete=_llm,
        )
    )
    assert result.summary_source == "llm"
    assert result.pre_counselling is not None
    assert result.pre_counselling.identity_status == "unverified"


def test_pre_counselling_narrative_allows_neutral_self_id_without_verified_identity_claims() -> None:
    neutral_payload = json.dumps(
        {
            "conversation_summary": (
                "The caller introduced himself as Shubham and confirmed interest in MBA. "
                "The caller confirmed availability for a callback tomorrow at 11 AM."
            ),
            "key_points": [
                "The caller verbally identified himself as Shubham.",
                "The caller confirmed interest in MBA.",
                "Preferred callback tomorrow at 11 AM.",
            ],
            "follow_up_required": True,
            "follow_up_details": "Share preferred callback time (tomorrow at 11 AM) with counselling team.",
            "pre_counselling": {
                "identity_status": "unverified",
                "course_discussed": "MBA",
                "interest_status": "interested",
                "questions_or_info_requested": [],
                "assigned_counsellor": "Priya Verma",
                "preferred_callback_time": "tomorrow at 11 AM",
                "not_interested_reason": None,
                "call_outcome": "The caller provided the name Shubham and confirmed interest in MBA.",
            },
        }
    )

    async def _llm(_req: LLMRequest) -> str:
        return neutral_payload

    result = asyncio.run(
        generate_post_call_summary(
            call_id="pre-neutral-1",
            agent_id="sara_pre_counselling",
            agent_name="Sara",
            call_started_at="2026-12-02T10:00:00Z",
            call_ended_at="2026-12-02T10:01:00Z",
            call_status="interrupted",
            call_duration_seconds=60.0,
            messages=[
                SummaryMessage(speaker="sara", text="नमस्ते, क्या मेरी बात शुभम जी से हो रही है?", turn_number=0),
                SummaryMessage(speaker="student", text="हाँ जी, मैं Shubham बात कर रहा हूँ।", turn_number=1),
            ],
            identity_verified=False,
            wrong_person_detected=False,
            llm_complete=_llm,
        )
    )
    assert result.pre_counselling is not None
    assert result.pre_counselling.identity_status == "unverified"
    assert "caller introduced himself as shubham" in result.conversation_summary.lower()
    assert "confirmed interest in mba" in result.conversation_summary.lower()

    banned_phrases = (
        "confirmed his identity",
        "confirmed her identity",
        "identity was verified",
        "verified student",
        "successfully verified the caller",
    )
    narrative_texts = [
        result.conversation_summary,
        *result.key_points,
        result.pre_counselling.call_outcome,
    ]
    for text in narrative_texts:
        lowered = text.lower()
        for phrase in banned_phrases:
            assert phrase not in lowered


def test_pre_counselling_wrong_person_behavior_unchanged() -> None:
    llm_calls: list[LLMRequest] = []

    async def _llm(req: LLMRequest) -> str:
        llm_calls.append(req)
        return _valid_pre_llm_json()

    result = asyncio.run(
        generate_post_call_summary(
            call_id="pre-wrong-1",
            agent_id="sara_pre_counselling",
            agent_name="Sara",
            call_started_at="2026-12-02T10:00:00Z",
            call_ended_at="2026-12-02T10:00:20Z",
            call_status="closed_wrong_person",
            call_duration_seconds=20.0,
            messages=[
                SummaryMessage(speaker="sara", text="नमस्ते, क्या मेरी बात शुभम जी से हो रही है?", turn_number=0),
                SummaryMessage(speaker="student", text="नहीं, गलत नंबर है।", turn_number=1),
            ],
            identity_verified=False,
            wrong_person_detected=True,
            llm_complete=_llm,
        )
    )
    assert llm_calls == []
    assert result.summary_source == "privacy_redacted"
    assert result.pre_counselling is not None
    assert result.pre_counselling.identity_status == "wrong_person"
    assert result.pre_counselling.course_discussed is None
    assert result.pre_counselling.assigned_counsellor is None
    assert "shubham" not in result.conversation_summary.lower()
    assert "priya verma" not in result.conversation_summary.lower()


def test_post_admission_authoritative_verification_unchanged() -> None:
    captured_prompts: list[dict[str, Any]] = []

    async def _llm(req: LLMRequest) -> str:
        captured_prompts.append(json.loads(req.user_text))
        return _valid_post_llm_json()

    result = asyncio.run(
        generate_post_call_summary(
            call_id="pa-verified-1",
            agent_id="sara_post_admission",
            agent_name="Sara",
            call_started_at="2026-12-02T10:00:00Z",
            call_ended_at="2026-12-02T10:02:00Z",
            call_status="completed_verified",
            call_duration_seconds=120.0,
            messages=[
                SummaryMessage(speaker="student", text="Yes, I am Aarav Sharma.", turn_number=1),
            ],
            identity_verified=True,
            wrong_person_detected=False,
            authorized_context={
                "university_name": "Amity University Online",
                "program_name": "Online MBA",
            },
            llm_complete=_llm,
        )
    )
    assert len(captured_prompts) == 1
    assert captured_prompts[0]["identity_verified"] is True
    assert captured_prompts[0]["authorized_context"] == {
        "university_name": "Amity University Online",
        "program_name": "Online MBA",
    }
    assert result.summary_source == "llm"
    assert result.post_admission is not None
    assert result.post_admission.identity_status == "verified"
    assert result.pre_counselling is None
