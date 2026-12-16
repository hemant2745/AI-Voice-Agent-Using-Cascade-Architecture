"""Phase 9.3.5d integration tests for production `PostAdmissionContextAdapter` wiring in `main.py`."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

import main as app_main
from config.settings import Settings
from conversation.state import ConversationStateManager
from engine import (
    ConversationEngine,
    LoadedPrompt,
    PostAdmissionContextAdapter,
    PreparedTurn,
    load_agent_prompt,
)
from llm import FallbackLLMRouter, LLMMessage, LLMRequest, LLMResponse, LLMTimeoutError
from security import OutputGateResult, SecurityState
from services.sarvam_stt import SarvamConnectionError
from services.sarvam_tts import TTSResult
from storage import CallMode, SQLiteCallStorage
from workflows import PostAdmissionStage, PostAdmissionWorkflow, StudentContext
from workflows.models import (
    CVKitInfo,
    CreatorClubInfo,
    DocumentItem,
    DocumentStatus,
    MentorInfo,
    ReferralProgramInfo,
    SubsidyInfo,
)


class _RecordingProvider:
    def __init__(self, provider_name: str, model_name: str, outcomes: list[Any]) -> None:
        self._provider_name = provider_name
        self._model_name = model_name
        self._outcomes = list(outcomes)
        self.requests: list[LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def close(self) -> None:
        return None


class _FakeTTS:
    def __init__(self, spoken: list[str]) -> None:
        self._spoken = spoken

    async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
        self._spoken.append(text)
        return TTSResult(
            samples=np.full(400, 250, dtype=np.int16),
            sample_rate=16000,
            channels=1,
            language_code="en-IN",
            duration_seconds=0.02,
        )

    async def close(self) -> None:
        return None


class _FakeSpeaker:
    is_playing = False
    current_playback_rms = 0.0

    def stop(self) -> None:
        return None

    async def play(self, *_a: Any, **_kw: Any) -> Any:
        return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)


class _DummyDisplay:
    def print_line(self, _line: str) -> None:
        return None

    def reset_for_reconnect(self) -> None:
        return None

    def _clear_meter_line(self) -> None:
        return None


def _make_student() -> StudentContext:
    return StudentContext(
        student_id="CV-935D",
        full_name="Aarav Sharma",
        university_name="Amity University Online",
        program_name="Online MBA",
        preferred_language="en-IN",
        counselor_name="Riya Verma",
        support_contact="support@collegevidya.com",
        mentor=MentorInfo(
            name="Karan Mehta",
            role="Post-Admission Mentor",
            contact="+919998887776",
            availability="Mon-Fri 10 AM - 6 PM",
            is_verified=True,
        ),
        documents=(
            DocumentItem(name="10th Marksheet", status=DocumentStatus.VERIFIED),
            DocumentItem(name="Graduation Degree", status=DocumentStatus.PENDING),
        ),
        documents_known=True,
        cv_kit=CVKitInfo(eligible=True, status="Ready", details="Welcome kit", is_verified=True),
        subsidy=SubsidyInfo(
            applicable=True,
            scheme_name="Merit Grant",
            details="Verified grant",
            status="Approved",
            is_verified=True,
        ),
        referral=ReferralProgramInfo(
            eligible=True,
            reward_amount=2000,
            terms="On friend admission",
            details="Referral benefit",
            is_verified=True,
        ),
        creator_club=CreatorClubInfo(
            eligible=True,
            details="Creator community",
            is_verified=True,
        ),
    )


def _dummy_settings(tmp_path: Path) -> Settings:
    return Settings(
        sarvam_api_key="dummy-sarvam-key",
        gemini_api_key="dummy-gemini-key",
        gemini_model="gemini-test",
        agent_prompt_path=Path("prompts/sara_system_prompt.txt"),
        sara_system_prompt_path=Path("prompts/sara_system_prompt.txt"),
        tts_post_playback_delay_seconds=0.0,
        log_dir=tmp_path / "logs",
    )


def test_run_cli_wires_post_admission_adapter_and_general_mode(
    tmp_path: Path, monkeypatch: Any
) -> None:
    student_file = tmp_path / "student.json"
    student_file.write_text(
        json.dumps(
            {
                "student_id": "CV-935D",
                "full_name": "Aarav Sharma",
                "university_name": "Amity University Online",
                "program_name": "Online MBA",
                "preferred_language": "en-IN",
            }
        ),
        encoding="utf-8",
    )
    calls: list[dict[str, Any]] = []

    async def _fake_run_realtime_stt(
        settings: Settings,
        logger: logging.Logger,
        *,
        device_index: int | None = None,
        workflow: PostAdmissionWorkflow | None = None,
        student: StudentContext | None = None,
        role_adapter: Any | None = None,
        storage: Any | None = None,
        llm_router: Any | None = None,
    ) -> int:
        calls.append(
            {
                "workflow": workflow,
                "student": student,
                "role_adapter": role_adapter,
            }
        )
        return 0

    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: _dummy_settings(tmp_path))
    monkeypatch.setattr(app_main, "setup_logging", lambda **_kw: logging.getLogger("test_cli"))
    monkeypatch.setattr(app_main, "run_realtime_stt", _fake_run_realtime_stt)

    assert app_main.run(["--student-file", str(student_file)]) == 0
    assert len(calls) == 1
    assert isinstance(calls[0]["student"], StudentContext)
    assert calls[0]["workflow"] is None

    assert app_main.run([]) == 0
    assert len(calls) == 2
    assert calls[1]["student"] is None
    assert calls[1]["workflow"] is None


def test_run_realtime_stt_invokes_post_admission_adapter_and_isolates_general(
    tmp_path: Path, monkeypatch: Any
) -> None:
    captured_engines: list[ConversationEngine] = []
    orig_worker = app_main._llm_tts_worker

    async def _spy_worker(*args: Any, **kwargs: Any) -> None:
        captured_engines.append(kwargs["engine"])
        # Exit immediately cleanly
        kwargs["stop_event"].set()
        await args[0].put(None)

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

    async def _fake_stream(*_a: Any, **_kw: Any) -> None:
        await asyncio.sleep(0)
        return None

    monkeypatch.setattr(app_main, "MicrophoneInput", _FakeMic)
    monkeypatch.setattr(app_main, "SarvamTTS", lambda _s: _FakeTTS([]))
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)
    monkeypatch.setattr(app_main, "_run_streaming_session", _fake_stream)
    monkeypatch.setattr(app_main, "_llm_tts_worker", _spy_worker)

    settings = _dummy_settings(tmp_path)
    student = _make_student()

    async def _run() -> None:
        # 1. Post-Admission path
        router_pa = FallbackLLMRouter(
            primary=_RecordingProvider("gemini", "gemini-test", []),
            system_prompt=load_agent_prompt().text,
        )
        storage_pa = SQLiteCallStorage(tmp_path / "pa.db")
        rc_pa = await app_main.run_realtime_stt(
            settings,
            logging.getLogger("test_pa"),
            student=student,
            storage=storage_pa,
            llm_router=router_pa,
        )
        assert rc_pa == 0
        assert isinstance(captured_engines[0].role_adapter, PostAdmissionContextAdapter)

        # 2. General path
        router_gen = FallbackLLMRouter(
            primary=_RecordingProvider("gemini", "gemini-test", []),
            system_prompt=load_agent_prompt().text,
        )
        storage_gen = SQLiteCallStorage(tmp_path / "gen.db")
        rc_gen = await app_main.run_realtime_stt(
            settings,
            logging.getLogger("test_gen"),
            storage=storage_gen,
            llm_router=router_gen,
        )
        assert rc_gen == 0
        assert captured_engines[1].role_adapter is None

    asyncio.run(_run())
    assert app_main._llm_tts_worker is not None and orig_worker is not None


def test_worker_with_post_admission_adapter_prompt_composition_and_fallback_consistency() -> None:
    loaded = load_agent_prompt()
    student = _make_student()
    adapter = PostAdmissionContextAdapter(student)

    primary = _RecordingProvider(
        "gemini",
        "primary-model",
        [LLMTimeoutError("Primary timeout", provider="gemini")],
    )
    fallback = _RecordingProvider(
        "openai",
        "fallback-model",
        [
            LLMResponse(
                text="Congratulations Aarav on your Online MBA at Amity University Online!",
                provider="openai",
                model="fallback-model",
                latency_seconds=0.01,
            )
        ],
    )
    router = FallbackLLMRouter(
        primary=primary,
        fallback=fallback,
        fallback_enabled=True,
        system_prompt=loaded.text,
    )
    engine = ConversationEngine(
        router,
        loaded_prompt=loaded,
        role_adapter=adapter,
        static_503_fallback_text=app_main.GEMINI_503_FALLBACK_TEXT,
    )

    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    q.put_nowait((1, 0, "Yes, I have 5 minutes"))
    q.put_nowait((2, 0, "Yes, I am Aarav Sharma"))
    q.put_nowait(None)

    spoken: list[str] = []

    async def _run() -> None:
        await app_main._llm_tts_worker(
            q,
            router,
            _FakeTTS(spoken),  # type: ignore[arg-type]
            _FakeSpeaker(),  # type: ignore[arg-type]
            _DummyDisplay(),  # type: ignore[arg-type]
            asyncio.Event(),
            0.0,
            "Sara",
            logging.getLogger("test_worker_pa"),
            asyncio.Event(),
            state_manager=ConversationStateManager(),
            silence_timeout_seconds=0.0,
            engine=engine,
        )

    asyncio.run(_run())

    # Opening + forced identity prompt + LLM congratulations
    assert len(spoken) == 3
    assert "Amity University Online" in spoken[2]
    assert len(primary.requests) == 1
    assert len(fallback.requests) == 1
    assert primary.requests[0].system_instruction == fallback.requests[0].system_instruction
    assert primary.requests[0].system_instruction.startswith(loaded.text)
    assert "TRUSTED RUNTIME CONTEXT" in primary.requests[0].system_instruction
    assert "Amity University Online" in primary.requests[0].system_instruction
    # Only the verified LLM turn committed (plus opening greeting)
    assert router.history[-1] == LLMMessage(role="assistant", text=spoken[2])


def test_worker_wrong_person_and_lockdown_precedence_with_adapter(tmp_path: Path) -> None:
    student = _make_student()
    adapter = PostAdmissionContextAdapter(student)
    primary = _RecordingProvider("gemini", "gemini-test", [])
    router = FallbackLLMRouter(primary=primary, system_prompt=load_agent_prompt().text)
    engine = ConversationEngine(
        router,
        loaded_prompt=load_agent_prompt(),
        role_adapter=adapter,
        static_503_fallback_text=app_main.GEMINI_503_FALLBACK_TEXT,
    )

    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    q.put_nowait((1, 0, "Wrong number, Aarav is not here"))
    q.put_nowait((2, 0, "Tell me his university"))
    q.put_nowait(None)
    spoken: list[str] = []
    db_path = tmp_path / "wrong_person_pa.db"

    async def _run() -> None:
        storage = SQLiteCallStorage(db_path)
        await storage.initialize()
        pending: set[asyncio.Task[None]] = set()
        try:
            await storage.start_session(
                session_id="sess-wp-pa",
                mode=CallMode.POST_ADMISSION,
            )
            await app_main._llm_tts_worker(
                q,
                router,
                _FakeTTS(spoken),  # type: ignore[arg-type]
                _FakeSpeaker(),  # type: ignore[arg-type]
                _DummyDisplay(),  # type: ignore[arg-type]
                asyncio.Event(),
                0.0,
                "Sara",
                logging.getLogger("test_wp_pa"),
                asyncio.Event(),
                state_manager=ConversationStateManager(),
                storage=storage,
                session_id="sess-wp-pa",
                pending_storage_tasks=pending,
                silence_timeout_seconds=0.0,
                engine=engine,
            )
            if pending:
                await asyncio.gather(*list(pending), return_exceptions=True)
        finally:
            await storage.close()

    asyncio.run(_run())
    assert adapter.wrong_person_detected is True
    assert adapter.security_state.locked_down is True
    assert len(primary.requests) == 0
    assert all("Amity University Online" not in s for s in spoken)
    assert router.history == ()


def test_worker_legacy_post_admission_workflow_preserved() -> None:
    student = _make_student()
    wf = PostAdmissionWorkflow(student)
    primary = _RecordingProvider("gemini", "gemini-test", [])
    router = FallbackLLMRouter(primary=primary, system_prompt="Base")

    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    q.put_nowait((1, 0, "Yes speaking"))
    q.put_nowait(None)
    spoken: list[str] = []

    async def _run() -> None:
        await app_main._llm_tts_worker(
            q,
            router,
            _FakeTTS(spoken),  # type: ignore[arg-type]
            _FakeSpeaker(),  # type: ignore[arg-type]
            _DummyDisplay(),  # type: ignore[arg-type]
            asyncio.Event(),
            0.0,
            "Sara",
            logging.getLogger("test_legacy_wf"),
            asyncio.Event(),
            state_manager=ConversationStateManager(),
            workflow=wf,
            silence_timeout_seconds=0.0,
        )

    asyncio.run(_run())
    assert wf.stage == PostAdmissionStage.IDENTITY_VERIFICATION
    assert len(spoken) == 2


def test_adapter_preserves_all_post_admission_stages_compatibility() -> None:
    expected_stages = {
        PostAdmissionStage.IDENTITY_VERIFICATION,
        PostAdmissionStage.CONGRATULATIONS,
        PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT,
        PostAdmissionStage.DOCUMENT_FOLLOWUP,
        PostAdmissionStage.CV_KIT_EXPLANATION,
        PostAdmissionStage.SUBSIDY_INFO,
        PostAdmissionStage.REFERRAL_PROGRAM,
        PostAdmissionStage.CREATOR_CLUB,
        PostAdmissionStage.COUNSELOR_FEEDBACK,
        PostAdmissionStage.QUESTIONS_AND_CONCERNS,
        PostAdmissionStage.RECORDING_DISCLOSURE,
        PostAdmissionStage.CALL_CLOSURE,
    }
    student = _make_student()
    adapter = PostAdmissionContextAdapter(student, security_state=SecurityState(identity_verified=True))
    for st in expected_stages:
        adapter._stage = st
        p = adapter.prepare_turn("Which documents?")
        assert p.stage_label == st.value
        assert p.runtime_context is not None

    adapter._stage = PostAdmissionStage.DOCUMENT_FOLLOWUP
    p_ack = adapter.prepare_turn("Okay")
    assert p_ack.stage_label == PostAdmissionStage.REFERRAL_PROGRAM.value


def test_run_realtime_stt_rejects_conflicting_role_inputs(tmp_path: Path, monkeypatch: Any) -> None:
    mic_called = False

    class _FailIfCalledMic:
        def __init__(self, **_kw: Any) -> None:
            nonlocal mic_called
            mic_called = True

    monkeypatch.setattr(app_main, "MicrophoneInput", _FailIfCalledMic)
    settings = _dummy_settings(tmp_path)
    student = _make_student()
    wf = PostAdmissionWorkflow(student)

    class _MinimalAdapter:
        is_call_closed = False
        wrong_person_detected = False
        active_language = "en-IN"
        stage_label = "CUSTOM"
        last_reply_privacy_blocked = False

        def get_opening_greeting(self) -> str | None:
            return None

        def confirm_opening_played(self, *, interrupted: bool) -> None:
            return None

        def prepare_turn(self, user_text: str, **_kw: Any) -> Any:
            raise NotImplementedError

        def evaluate_output(self, raw_reply: str, **_kw: Any) -> OutputGateResult:
            raise NotImplementedError

        def finalize_turn(self, *, interrupted: bool = False) -> None:
            return None

        def bind_history_reset(self, callback: Any) -> None:
            return None

    custom = _MinimalAdapter()
    logger = logging.getLogger("test_conflicts")

    async def _expect_conflict(**kwargs: Any) -> None:
        try:
            await app_main.run_realtime_stt(settings, logger, **kwargs)
        except ValueError:
            return
        raise AssertionError("Expected ValueError for conflicting runtime inputs")

    asyncio.run(_expect_conflict(student=student, workflow=wf))
    asyncio.run(_expect_conflict(student=student, role_adapter=custom))
    asyncio.run(_expect_conflict(workflow=wf, role_adapter=custom))
    assert mic_called is False


def test_custom_adapter_sqlite_finalization_with_and_without_summary(
    tmp_path: Path, monkeypatch: Any
) -> None:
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

    async def _fake_stream(*_a: Any, **kwargs: Any) -> None:
        kwargs["stream_ready_event"].set()
        await asyncio.sleep(0)

    monkeypatch.setattr(app_main, "MicrophoneInput", _FakeMic)
    monkeypatch.setattr(app_main, "SarvamTTS", lambda _s: _FakeTTS([]))
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)
    monkeypatch.setattr(app_main, "_run_streaming_session", _fake_stream)

    class _CustomAdapterNoSummary:
        is_call_closed = True
        wrong_person_detected = False
        active_language = "en-IN"
        stage_label = "CUSTOM_DONE"
        last_reply_privacy_blocked = False

        def get_opening_greeting(self) -> str | None:
            return None

        def confirm_opening_played(self, *, interrupted: bool) -> None:
            return None

        def prepare_turn(self, user_text: str, **_kw: Any) -> Any:
            raise NotImplementedError

        def evaluate_output(self, raw_reply: str, **_kw: Any) -> OutputGateResult:
            raise NotImplementedError

        def finalize_turn(self, *, interrupted: bool = False) -> None:
            return None

        def bind_history_reset(self, callback: Any) -> None:
            return None

    class _CustomAdapterWithSummary(_CustomAdapterNoSummary):
        def get_summary(self) -> dict[str, Any]:
            return {"custom_key": "custom_value", "call_closed": True}

    settings = _dummy_settings(tmp_path)

    def _read_session(db_path: Path) -> tuple[Any, ...]:
        conn = sqlite3.connect(str(db_path))
        try:
            return conn.execute(
                "SELECT session_outcome, completed_normally, final_stage, "
                "identity_verified, student_id, workflow_progress_json "
                "FROM call_sessions"
            ).fetchone()
        finally:
            conn.close()

    async def _run_case(db_path: Path, adapter: Any) -> None:
        router = FallbackLLMRouter(
            primary=_RecordingProvider("gemini", "gemini-test", []),
            system_prompt="Base",
        )
        storage = SQLiteCallStorage(db_path)
        rc = await app_main.run_realtime_stt(
            settings,
            logging.getLogger("test_custom_fin"),
            role_adapter=adapter,
            storage=storage,
            llm_router=router,
        )
        assert rc == 0

    db1 = tmp_path / "custom_no_sum.db"
    asyncio.run(_run_case(db1, _CustomAdapterNoSummary()))
    row1 = _read_session(db1)
    assert row1 == ("completed_verified", 1, "CUSTOM_DONE", 0, None, None)

    db2 = tmp_path / "custom_with_sum.db"
    asyncio.run(_run_case(db2, _CustomAdapterWithSummary()))
    row2 = _read_session(db2)
    assert row2[:5] == ("completed_verified", 1, "CUSTOM_DONE", 0, None)
    assert json.loads(row2[5]) == {
        "stage": None,
        "identity_verified": False,
        "wrong_person_detected": False,
        "call_closed": True,
    }


def test_pre_verification_privacy_gate_persists_blocked_flag_and_resets_history(
    tmp_path: Path,
) -> None:
    loaded = load_agent_prompt()
    student = _make_student()
    adapter = PostAdmissionContextAdapter(student)
    # Force a pre-verification stage that calls the LLM rather than deterministic reply
    adapter._stage = PostAdmissionStage.CONGRATULATIONS

    primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [
            LLMResponse(
                text="Congratulations on your Online MBA at Amity University Online!",
                provider="gemini",
                model="gemini-test",
                latency_seconds=0.01,
            )
        ],
    )
    router = FallbackLLMRouter(primary=primary, system_prompt=loaded.text)
    engine = ConversationEngine(
        router,
        loaded_prompt=loaded,
        role_adapter=adapter,
        static_503_fallback_text=app_main.GEMINI_503_FALLBACK_TEXT,
    )

    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    q.put_nowait((1, 0, "Tell me my university"))
    q.put_nowait(None)
    spoken: list[str] = []
    db_path = tmp_path / "pre_verif_block.db"

    async def _run() -> None:
        storage = SQLiteCallStorage(db_path)
        await storage.initialize()
        pending: set[asyncio.Task[None]] = set()
        try:
            await storage.start_session(
                session_id="sess-preverif",
                mode=CallMode.POST_ADMISSION,
            )
            await app_main._llm_tts_worker(
                q,
                router,
                _FakeTTS(spoken),  # type: ignore[arg-type]
                _FakeSpeaker(),  # type: ignore[arg-type]
                _DummyDisplay(),  # type: ignore[arg-type]
                asyncio.Event(),
                0.0,
                "Sara",
                logging.getLogger("test_preverif_sqlite"),
                asyncio.Event(),
                state_manager=ConversationStateManager(),
                storage=storage,
                session_id="sess-preverif",
                pending_storage_tasks=pending,
                silence_timeout_seconds=0.0,
                engine=engine,
            )
            if pending:
                await asyncio.gather(*list(pending), return_exceptions=True)
        finally:
            await storage.close()

    asyncio.run(_run())
    assert len(spoken) == 2
    assert "Amity University Online" not in spoken[1]
    assert router.history == ()

    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT speaker, response_source, privacy_blocked FROM transcript_messages "
            "WHERE session_id = ? ORDER BY turn_number, rowid",
            ("sess-preverif",),
        ).fetchall()
    finally:
        conn.close()
    assert rows[-1] == ("sara", "privacy_fallback", 1)


def test_normal_post_admission_closure_finalizes_sqlite_verified(
    tmp_path: Path, monkeypatch: Any
) -> None:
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

    async def _fake_stream(
        _settings: Any,
        _mic: Any,
        _logger: Any,
        stop_event: asyncio.Event,
        *,
        display: Any,
        stream_ready_event: asyncio.Event,
        **_kw: Any,
    ) -> None:
        stream_ready_event.set()
        turns = [
            "Yes, I have 5 minutes",
            "Yes, I am Aarav Sharma",
            "Thank you",
            "Great",
            "Counselor was very helpful",
            "No other questions",
        ]
        for idx, text in enumerate(turns, start=1):
            if stop_event.is_set():
                break
            display._on_final_transcript(idx, text)
            await asyncio.sleep(0.01)
        await asyncio.wait_for(stop_event.wait(), timeout=2.0)

    monkeypatch.setattr(app_main, "MicrophoneInput", _FakeMic)
    monkeypatch.setattr(app_main, "SarvamTTS", lambda _s: _FakeTTS([]))
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)
    monkeypatch.setattr(app_main, "_run_streaming_session", _fake_stream)

    loaded = load_agent_prompt()
    student = _make_student()
    outcomes = [
        LLMResponse(text=f"Reply {i}", provider="gemini", model="gemini-test", latency_seconds=0.01)
        for i in range(1, 12)
    ]
    router = FallbackLLMRouter(
        primary=_RecordingProvider("gemini", "gemini-test", outcomes),
        system_prompt=loaded.text,
    )
    db_path = tmp_path / "normal_closure.db"

    async def _run() -> None:
        rc = await app_main.run_realtime_stt(
            _dummy_settings(tmp_path),
            logging.getLogger("test_normal_closure"),
            student=student,
            storage=SQLiteCallStorage(db_path),
            llm_router=router,
        )
        assert rc == 0

    asyncio.run(_run())

    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT session_outcome, completed_normally, final_stage, "
            "identity_verified, student_id, workflow_progress_json "
            "FROM call_sessions"
        ).fetchone()
    finally:
        conn.close()

    assert row[:5] == ("completed_verified", 1, "CALL_CLOSURE", 1, "CV-935D")
    progress = json.loads(row[5])
    assert progress["call_closed"] is True
    assert progress["identity_verified"] is True


def test_streaming_exception_finalizes_sqlite_with_error_once(
    tmp_path: Path, monkeypatch: Any
) -> None:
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

    async def _failing_stream(*_a: Any, **_kw: Any) -> None:
        raise SarvamConnectionError("Simulated stream drop")

    monkeypatch.setattr(app_main, "MicrophoneInput", _FakeMic)
    monkeypatch.setattr(app_main, "SarvamTTS", lambda _s: _FakeTTS([]))
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)
    monkeypatch.setattr(app_main, "_run_streaming_session", _failing_stream)

    db_path = tmp_path / "stream_error.db"
    router = FallbackLLMRouter(
        primary=_RecordingProvider("gemini", "gemini-test", []),
        system_prompt="Base",
    )

    async def _run() -> None:
        rc = await app_main.run_realtime_stt(
            _dummy_settings(tmp_path),
            logging.getLogger("test_stream_err"),
            student=_make_student(),
            storage=SQLiteCallStorage(db_path),
            llm_router=router,
        )
        assert rc == 1

    asyncio.run(_run())

    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT session_outcome, completed_normally, error_message FROM call_sessions"
        ).fetchall()
    finally:
        conn.close()

    assert len(rows) == 1
    assert rows[0][0] == "error"
    assert rows[0][1] == 0
    assert "Simulated stream drop" in (rows[0][2] or "")


def test_trailing_queued_transcripts_discarded_after_call_closure() -> None:
    loaded = load_agent_prompt()
    student = _make_student()
    adapter = PostAdmissionContextAdapter(
        student,
        security_state=SecurityState(identity_verified=True),
    )
    adapter._stage = PostAdmissionStage.QUESTIONS_AND_CONCERNS

    primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [
            LLMResponse(
                text="Thank you for your time, Aarav. Have a great day!",
                provider="gemini",
                model="gemini-test",
                latency_seconds=0.01,
            ),
            LLMResponse(
                text="Should never be called",
                provider="gemini",
                model="gemini-test",
                latency_seconds=0.01,
            ),
        ],
    )
    router = FallbackLLMRouter(primary=primary, system_prompt=loaded.text)
    engine = ConversationEngine(router, loaded_prompt=loaded, role_adapter=adapter)

    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    q.put_nowait((1, 0, "No other questions"))
    q.put_nowait((2, 0, "Wait one more question"))
    q.put_nowait(None)

    spoken: list[str] = []
    stop_event = asyncio.Event()

    async def _run() -> None:
        await app_main._llm_tts_worker(
            q,
            router,
            _FakeTTS(spoken),  # type: ignore[arg-type]
            _FakeSpeaker(),  # type: ignore[arg-type]
            _DummyDisplay(),  # type: ignore[arg-type]
            asyncio.Event(),
            0.0,
            "Sara",
            logging.getLogger("test_trailing"),
            stop_event,
            state_manager=ConversationStateManager(),
            silence_timeout_seconds=0.0,
            engine=engine,
        )

    asyncio.run(_run())
    assert adapter.is_call_closed is True
    assert stop_event.is_set() is True
    assert len(primary.requests) == 1
    # Opening greeting + Turn 1 closure only; Turn 2 was discarded
    assert len(spoken) == 2


def test_custom_non_post_admission_adapter_uses_generic_mode_and_silence_closing(
    tmp_path: Path, monkeypatch: Any
) -> None:
    class _SupportAdapter:
        is_call_closed = False
        wrong_person_detected = False
        active_language = "en-IN"
        stage_label = "SUPPORT_OPEN"
        last_reply_privacy_blocked = False

        def get_opening_greeting(self) -> str | None:
            return None

        def confirm_opening_played(self, *, interrupted: bool) -> None:
            return None

        def prepare_turn(self, user_text: str, **_kw: Any) -> PreparedTurn:
            return PreparedTurn(
                user_text=user_text,
                system_instruction=None,
                runtime_context="Ticket ID: T-100\nPriority: Normal",
                active_language="en-IN",
                stage_label="SUPPORT_OPEN",
            )

        def evaluate_output(self, raw_reply: str, **_kw: Any) -> OutputGateResult:
            from security import OutputGateAction

            return OutputGateResult(
                text=raw_reply,
                action=OutputGateAction.ACCEPTED,
                blocked=False,
                reset_history_required=False,
            )

        def finalize_turn(self, *, interrupted: bool = False) -> None:
            self.is_call_closed = True

        def bind_history_reset(self, callback: Any) -> None:
            return None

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

    async def _fake_stream(
        _settings: Any,
        _mic: Any,
        _logger: Any,
        stop_event: asyncio.Event,
        *,
        display: Any,
        stream_ready_event: asyncio.Event,
        **_kw: Any,
    ) -> None:
        stream_ready_event.set()
        display._on_final_transcript(1, "Where is my ticket?")
        await asyncio.wait_for(stop_event.wait(), timeout=2.0)

    monkeypatch.setattr(app_main, "MicrophoneInput", _FakeMic)
    monkeypatch.setattr(app_main, "SarvamTTS", lambda _s: _FakeTTS([]))
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)
    monkeypatch.setattr(app_main, "_run_streaming_session", _fake_stream)

    prompt_file = tmp_path / "support_prompt.txt"
    prompt_file.write_text("You are a generic customer support assistant.", encoding="utf-8")
    custom_settings = Settings(
        sarvam_api_key="dummy-sarvam-key",
        gemini_api_key="dummy-gemini-key",
        gemini_model="gemini-test",
        agent_prompt_path=prompt_file,
        sara_system_prompt_path=prompt_file,
        tts_post_playback_delay_seconds=0.0,
        log_dir=tmp_path / "logs",
    )
    primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [LLMResponse(text="Your ticket T-100 is open.", provider="gemini", model="gemini-test", latency_seconds=0.01)],
    )
    router = FallbackLLMRouter(
        primary=primary,
        system_prompt="You are a generic customer support assistant.",
    )
    db_path = tmp_path / "support_session.db"

    async def _run_session() -> None:
        rc = await app_main.run_realtime_stt(
            custom_settings,
            logging.getLogger("test_support_adapter"),
            role_adapter=_SupportAdapter(),
            storage=SQLiteCallStorage(db_path),
            llm_router=router,
        )
        assert rc == 0

    asyncio.run(_run_session())
    assert len(primary.requests) == 1
    assert primary.requests[0].system_instruction.startswith("You are a generic customer support assistant.")
    assert "Ticket ID: T-100" in primary.requests[0].system_instruction
    assert "College Vidya" not in primary.requests[0].system_instruction

    conn = sqlite3.connect(str(db_path))
    try:
        mode_row = conn.execute(
            "SELECT mode, session_outcome, completed_normally, final_stage FROM call_sessions"
        ).fetchone()
    finally:
        conn.close()
    assert mode_row == ("general", "completed_verified", 1, "SUPPORT_OPEN")

    # Verify brand-free silence closure for generic TurnRoleAdapter
    spoken_silence: list[str] = []
    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    engine = ConversationEngine(
        FallbackLLMRouter(primary=_RecordingProvider("gemini", "gemini-test", []), system_prompt="Support"),
        role_adapter=_SupportAdapter(),
    )

    async def _run_silence() -> None:
        await app_main._llm_tts_worker(
            q,
            router,
            _FakeTTS(spoken_silence),  # type: ignore[arg-type]
            _FakeSpeaker(),  # type: ignore[arg-type]
            _DummyDisplay(),  # type: ignore[arg-type]
            asyncio.Event(),
            0.0,
            "SupportBot",
            logging.getLogger("test_silence_generic"),
            asyncio.Event(),
            state_manager=ConversationStateManager(),
            silence_timeout_seconds=0.01,
            engine=engine,
        )

    asyncio.run(_run_silence())
    assert len(spoken_silence) == 2
    assert "College Vidya" not in spoken_silence[1]


def test_general_mode_receives_explicit_no_student_record_context() -> None:
    loaded = load_agent_prompt()
    primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [
            LLMResponse(
                text="No student record is connected to this session.",
                provider="gemini",
                model="gemini-test",
                latency_seconds=0.01,
            )
        ],
    )
    router = FallbackLLMRouter(primary=primary, system_prompt=loaded.text)
    engine = ConversationEngine(router, loaded_prompt=loaded)
    assert engine.role_adapter is None

    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    q.put_nowait((1, 0, "Tell me my pending documents"))
    q.put_nowait(None)
    spoken: list[str] = []

    async def _run() -> None:
        await app_main._llm_tts_worker(
            q,
            router,
            _FakeTTS(spoken),  # type: ignore[arg-type]
            _FakeSpeaker(),  # type: ignore[arg-type]
            _DummyDisplay(),  # type: ignore[arg-type]
            asyncio.Event(),
            0.0,
            "Sara",
            logging.getLogger("test_general_ctx"),
            asyncio.Event(),
            state_manager=ConversationStateManager(),
            silence_timeout_seconds=0.0,
            engine=engine,
        )

    asyncio.run(_run())
    assert len(primary.requests) == 1
    sys_instr = primary.requests[0].system_instruction
    assert sys_instr.startswith(loaded.text)
    assert "TRUSTED RUNTIME CONTEXT" in sys_instr
    assert "Mode: GENERAL" in sys_instr
    assert "Student Record: NONE" in sys_instr
    assert "No student-specific information is available in this session." in sys_instr
    assert "Aarav Sharma" not in sys_instr
    assert "Amity University Online" not in sys_instr


def test_general_mode_isolated_from_prior_post_admission_sqlite_session(
    tmp_path: Path, monkeypatch: Any
) -> None:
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

    async def _stream_turns(turns: list[str], stop_event: asyncio.Event, display: Any, stream_ready_event: asyncio.Event) -> None:
        stream_ready_event.set()
        for idx, text in enumerate(turns, start=1):
            if stop_event.is_set():
                break
            display._on_final_transcript(idx, text)
            await asyncio.sleep(0.01)
        if not turns or len(turns) == 1:
            await asyncio.sleep(0.05)
            stop_event.set()
        else:
            await asyncio.wait_for(stop_event.wait(), timeout=2.0)

    monkeypatch.setattr(app_main, "MicrophoneInput", _FakeMic)
    monkeypatch.setattr(app_main, "SarvamTTS", lambda _s: _FakeTTS([]))
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)

    loaded = load_agent_prompt()
    db_path = tmp_path / "shared_sessions.db"

    # 1. Run a verified POST_ADMISSION session that writes student data to SQLite
    pa_primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [LLMResponse(text=f"PA Reply {i}", provider="gemini", model="gemini-test", latency_seconds=0.01) for i in range(1, 8)],
    )
    pa_router = FallbackLLMRouter(primary=pa_primary, system_prompt=loaded.text)

    async def _pa_stream(_s: Any, _m: Any, _l: Any, stop_event: asyncio.Event, *, display: Any, stream_ready_event: asyncio.Event, **_kw: Any) -> None:
        await _stream_turns(
            [
                "Yes, I have 5 minutes",
                "Yes, I am Aarav Sharma",
                "Thank you",
                "Great",
                "Counselor was very helpful",
                "No other questions",
            ],
            stop_event,
            display,
            stream_ready_event,
        )

    monkeypatch.setattr(app_main, "_run_streaming_session", _pa_stream)
    rc_pa = asyncio.run(
        app_main.run_realtime_stt(
            _dummy_settings(tmp_path),
            logging.getLogger("test_pa_first"),
            student=_make_student(),
            storage=SQLiteCallStorage(db_path),
            llm_router=pa_router,
        )
    )
    assert rc_pa == 0
    assert any("Amity University Online" in r.system_instruction for r in pa_primary.requests)
    assert all("Mode: GENERAL" not in r.system_instruction for r in pa_primary.requests)
    assert all("Student Record: NONE" not in r.system_instruction for r in pa_primary.requests)

    # 2. Run a GENERAL session against the same SQLite DB; verify zero cross-session contamination
    gen_primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [LLMResponse(text="I have no student record connected.", provider="gemini", model="gemini-test", latency_seconds=0.01)],
    )
    gen_router = FallbackLLMRouter(primary=gen_primary, system_prompt=loaded.text)

    async def _gen_stream(_s: Any, _m: Any, _l: Any, stop_event: asyncio.Event, *, display: Any, stream_ready_event: asyncio.Event, **_kw: Any) -> None:
        await _stream_turns(["What is Aarav's admission status?"], stop_event, display, stream_ready_event)

    monkeypatch.setattr(app_main, "_run_streaming_session", _gen_stream)
    rc_gen = asyncio.run(
        app_main.run_realtime_stt(
            _dummy_settings(tmp_path),
            logging.getLogger("test_gen_second"),
            storage=SQLiteCallStorage(db_path),
            llm_router=gen_router,
        )
    )
    assert rc_gen == 0
    assert len(gen_primary.requests) == 1
    gen_sys = gen_primary.requests[0].system_instruction
    assert "Mode: GENERAL" in gen_sys
    assert "Student Record: NONE" in gen_sys
    assert "Aarav Sharma" not in gen_sys
    assert "Amity University Online" not in gen_sys
    assert "Karan Mehta" not in gen_sys
    assert "CV-935D" not in gen_sys
