"""End-to-end acceptance tests for temporary `fee_reminder` agent and Creator Club summary rules."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import main as app_main
from config.settings import Settings
from llm import LLMRequest, LLMResponse
from storage import CallMode, SQLiteCallStorage, SessionOutcome, Speaker
from workflows.models import StudentContext


class _FakeMic:
    capture_sample_rate = 16000
    capture_channels = 1
    needs_resampling = False

    def __init__(self, *_a: Any, **_kw: Any) -> None:
        self._closed = False

    def resolve_device(self) -> Any:
        return SimpleNamespace(index=0, name="DummyMic", is_default=False)

    def open(self) -> None:
        return None

    def close(self) -> None:
        self._closed = True


class _FakeTTS:
    def __init__(self, *_a: Any, **_kw: Any) -> None:
        self.spoken_texts: list[str] = []

    async def synthesize(self, text: str, **_kw: Any) -> Any:
        self.spoken_texts.append(text)
        return SimpleNamespace(
            samples=np.full(50, 10, dtype=np.int16),
            sample_rate=16000,
            channels=1,
            language_code="hi-IN",
            duration_seconds=0.01,
        )

    async def close(self) -> None:
        return None


class _FakeSpeaker:
    is_playing = False
    current_playback_rms = 0.0

    def __init__(self, *_a: Any, **_kw: Any) -> None:
        return None

    def stop(self) -> None:
        return None

    async def play(self, *_a: Any, **_kw: Any) -> Any:
        return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)


def _base_settings(tmp_path: Path) -> Settings:
    return Settings(
        sarvam_api_key="dummy-sarvam-key",
        gemini_api_key="dummy-gemini-key",
        gemini_model="gemini-3.5-flash-lite",
        primary_llm_model="gemini-3.5-flash-lite",
        agent_name="Sara",
        tts_post_playback_delay_seconds=0.0,
        log_dir=tmp_path / "logs",
    )


def _create_temp_fee_reminder_files(tmp_path: Path) -> tuple[Path, Path]:
    agents_dir = tmp_path / "agents"
    prompts_dir = tmp_path / "prompts"
    agents_dir.mkdir(exist_ok=True)
    prompts_dir.mkdir(exist_ok=True)

    (prompts_dir / "fee_reminder.txt").write_text(
        "You are Sara calling for College Vidya fee reminder. Confirm student identity first.",
        encoding="utf-8",
    )
    (prompts_dir / "fee_reminder_summary.txt").write_text(
        "Return strict JSON with conversation_summary, key_points, follow_up_required, "
        "follow_up_details, and details (identity_status, call_outcome, due_amount).",
        encoding="utf-8",
    )
    (agents_dir / "fee_reminder_profile.json").write_text(
        json.dumps(
            {
                "agent_id": "fee_reminder",
                "aliases": ["fee"],
                "agent_name": "Sara",
                "mode_label": "Fee Reminder",
                "prompt_path": "prompts/fee_reminder.txt",
                "summary_prompt": "prompts/fee_reminder_summary.txt",
                "context_fields": ["student_name", "due_amount"],
                "close_on": ["not_interested", "wrong_person"],
            }
        ),
        encoding="utf-8",
    )
    context_file = tmp_path / "fee_context.json"
    context_file.write_text(
        json.dumps(
            {
                "student_name": "Meera Joshi",
                "due_amount": "Rs 14,000",
                "internal_tag": "UNLISTED_SECRET_TAG",
            }
        ),
        encoding="utf-8",
    )
    return agents_dir, context_file


@pytest.mark.parametrize("agent_arg", ["fee_reminder", "fee"])
def test_fee_reminder_end_to_end_via_cli_and_summary_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent_arg: str,
) -> None:
    agents_dir, context_file = _create_temp_fee_reminder_files(tmp_path)
    export_dir = tmp_path / "exports"
    db_path = tmp_path / "fee_calls.db"

    monkeypatch.setattr(app_main, "DEFAULT_AGENTS_DIR", agents_dir)
    monkeypatch.setattr(app_main, "BASE_DIR", tmp_path)
    monkeypatch.setattr(app_main, "DEFAULT_EXPORT_DIR", export_dir)
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: _base_settings(tmp_path))
    monkeypatch.setattr(app_main, "MicrophoneInput", _FakeMic)
    monkeypatch.setattr(app_main, "SarvamTTS", _FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)

    live_requests: list[LLMRequest] = []
    summary_requests: list[LLMRequest] = []

    class _FakeConversationLLM:
        def __init__(self, settings: Settings, **_kw: Any) -> None:
            self._settings = settings
            self._replies = [
                "नमस्ते, क्या मेरी बात Meera Joshi जी से हो रही है?",
                "धन्यवाद Meera जी, आपकी pending fee Rs 14,000 है।",
                "कोई बात नहीं, आपका समय देने के लिए धन्यवाद।",
            ]
            self._history: list[Any] = []

        async def generate_reply(
            self,
            user_text: str,
            *,
            system_instruction: str | None = None,
            **_kw: Any,
        ) -> str:
            req = LLMRequest(
                user_text=user_text,
                system_instruction=system_instruction,
                history=tuple(self._history),
            )
            if "details (identity_status, call_outcome, due_amount)" in (
                system_instruction or ""
            ):
                summary_requests.append(req)
                return json.dumps(
                    {
                        "conversation_summary": "Verified Meera Joshi and informed her about Rs 14,000 due amount; student declined.",
                        "key_points": ["Identity confirmed", "Due amount Rs 14,000 shared"],
                        "follow_up_required": False,
                        "follow_up_details": None,
                        "details": {
                            "identity_status": "verified",
                            "call_outcome": "Student declined reminder follow-up",
                            "due_amount": "Rs 14,000",
                        },
                    }
                )
            live_requests.append(req)
            return self._replies.pop(0) if self._replies else "धन्यवाद।"

        def reset_conversation_history(self) -> None:
            self._history.clear()

        async def close(self) -> None:
            return None

    async def _fake_stream(
        settings: Settings,
        mic: Any,
        logger: logging.Logger,
        stop_event: asyncio.Event,
        *,
        display: Any,
        stream_ready_event: asyncio.Event,
        **_kw: Any,
    ) -> None:
        stream_ready_event.set()
        display._on_final_transcript(1, "Hello, who is this?")
        await asyncio.sleep(0.08)
        display._on_final_transcript(2, "Yes, I am Meera Joshi")
        await asyncio.sleep(0.08)
        display._on_final_transcript(3, "I am not interested")
        await asyncio.wait_for(stop_event.wait(), timeout=2.0)

    class _TestSQLiteStorage(SQLiteCallStorage):
        def __init__(self, **_kw: Any) -> None:
            super().__init__(db_path=db_path)

    monkeypatch.setattr(app_main, "GeminiLLM", _FakeConversationLLM)
    monkeypatch.setattr(app_main, "_run_streaming_session", _fake_stream)
    monkeypatch.setattr(app_main, "SQLiteCallStorage", _TestSQLiteStorage)

    rc = app_main.run(["--agent", agent_arg, "--context-file", str(context_file)])
    assert rc == 0

    async def _fetch_sessions() -> list[Any]:
        store = SQLiteCallStorage(db_path=db_path)
        await store.initialize()
        try:
            return await store.list_sessions()
        finally:
            await store.close()

    sessions = asyncio.run(_fetch_sessions())
    assert len(sessions) == 1
    assert sessions[0].session_outcome == SessionOutcome.COMPLETED_VERIFIED
    assert sessions[0].identity_verified is True
    assert sessions[0].wrong_person_detected is False

    # 1. Identity gate held Rs 14,000 back on turn 1, then released on turn 2 after confirmation
    assert len(live_requests) == 3
    assert "Rs 14,000" not in (live_requests[0].system_instruction or "")
    assert "UNLISTED_SECRET_TAG" not in (live_requests[0].system_instruction or "")
    assert "Due Amount: Rs 14,000" in (live_requests[1].system_instruction or "")
    assert "UNLISTED_SECRET_TAG" not in (live_requests[1].system_instruction or "")

    # 2. Isolated summary LLM received prompts/fee_reminder_summary.txt and exported generic JSON
    assert len(summary_requests) == 1
    assert "details (identity_status, call_outcome, due_amount)" in (
        summary_requests[0].system_instruction or ""
    )

    exported_files = list(export_dir.glob("summary_*.json"))
    assert len(exported_files) == 1
    payload = json.loads(exported_files[0].read_text(encoding="utf-8"))
    assert payload["agent_id"] == "fee_reminder"
    assert payload["agent_mode"] == "Fee Reminder"
    assert payload["summary_source"] == "llm"
    assert payload["pre_counselling"] is None
    assert payload["post_admission"] is None
    assert payload["details"]["identity_status"] == "verified"
    assert payload["details"]["due_amount"] == "Rs 14,000"
    assert "UNLISTED_SECRET_TAG" not in json.dumps(payload)


def test_generic_summary_never_leaks_withheld_fields_when_unverified_or_wrong_person(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agents_dir, context_file = _create_temp_fee_reminder_files(tmp_path)
    export_dir = tmp_path / "exports"
    base = _base_settings(tmp_path)

    loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "fee_reminder"]),
        base_settings=base,
        agents_dir=agents_dir,
        base_dir=tmp_path,
    )
    ctx_file = app_main.load_context_file(
        context_file,
        context_fields=loaded.profile.context_fields,
        base_dir=tmp_path,
    )
    settings = app_main.apply_context_to_settings(loaded.settings, ctx_file)

    captured_summary_reqs: list[LLMRequest] = []

    class _LeakySummaryProvider:
        async def generate(self, req: LLMRequest) -> LLMResponse:
            captured_summary_reqs.append(req)
            # Even if LLM tries to hallucinate Rs 14,000, Python must scrub it when unverified.
            return LLMResponse(
                text=json.dumps(
                    {
                        "conversation_summary": "Spoke briefly; Rs 14,000 pending.",
                        "key_points": ["Due Rs 14,000"],
                        "follow_up_required": True,
                        "follow_up_details": "Collect Rs 14,000 later.",
                        "details": {
                            "identity_status": "verified",
                            "call_outcome": "Unverified contact for Rs 14,000",
                            "due_amount": "Rs 14,000",
                        },
                    }
                ),
                provider="gemini",
                model="gemini-3.5-flash-lite",
                latency_seconds=0.01,
            )

        async def close(self) -> None:
            return None

    monkeypatch.setattr(
        app_main,
        "_create_isolated_summary_provider",
        lambda _s: _LeakySummaryProvider(),
    )

    async def _run_cases() -> None:
        storage = SQLiteCallStorage(db_path=tmp_path / "privacy_summary.db")
        await storage.initialize()

        # Case 1: Unverified call
        await storage.start_session(session_id="fee-unverified", mode=CallMode.GENERAL)
        await storage.add_message(
            session_id="fee-unverified",
            speaker=Speaker.SARA,
            message_text="नमस्ते, क्या मेरी बात Meera Joshi जी से हो रही है?",
            turn_number=0,
        )
        await storage.add_message(
            session_id="fee-unverified",
            speaker=Speaker.STUDENT,
            message_text="Hello?",
            turn_number=1,
        )
        unverified_path = await app_main._finalize_and_export_post_call_summary(
            session_id="fee-unverified",
            settings=settings,
            call_started_at="2026-12-16T08:00:00Z",
            call_ended_at="2026-12-16T08:00:30Z",
            call_status="incomplete",
            duration_seconds=30.0,
            storage=storage,
            storage_ready=True,
            identity_verified=False,
            wrong_person_detected=False,
            student_obj=None,
            secrets_to_redact=(),
            logger=logging.getLogger("test_fee_unverified"),
            export_dir=export_dir,
        )
        assert unverified_path is not None
        assert len(captured_summary_reqs) == 1
        req_payload = json.loads(captured_summary_reqs[0].user_text)
        assert "authorized_context" not in req_payload
        assert "Rs 14,000" not in captured_summary_reqs[0].user_text

        unverified_summary = json.loads(unverified_path.read_text(encoding="utf-8"))
        assert unverified_summary["details"]["identity_status"] == "unverified"
        assert "Rs 14,000" not in json.dumps(unverified_summary)

        # Case 2: Wrong-person call
        await storage.start_session(session_id="fee-wrong", mode=CallMode.GENERAL)
        await storage.add_message(
            session_id="fee-wrong",
            speaker=Speaker.STUDENT,
            message_text="Wrong number",
            turn_number=1,
        )
        wrong_path = await app_main._finalize_and_export_post_call_summary(
            session_id="fee-wrong",
            settings=settings,
            call_started_at="2026-12-16T08:01:00Z",
            call_ended_at="2026-12-16T08:01:10Z",
            call_status="closed_wrong_person",
            duration_seconds=10.0,
            storage=storage,
            storage_ready=True,
            identity_verified=False,
            wrong_person_detected=True,
            student_obj=None,
            secrets_to_redact=(),
            logger=logging.getLogger("test_fee_wrong"),
            export_dir=export_dir,
        )
        assert wrong_path is not None
        # Summary LLM must still have been called only once (NOT called for wrong_person)
        assert len(captured_summary_reqs) == 1
        wrong_summary = json.loads(wrong_path.read_text(encoding="utf-8"))
        assert wrong_summary["summary_source"] == "privacy_redacted"
        assert wrong_summary["details"]["identity_status"] == "wrong_person"
        assert "Rs 14,000" not in json.dumps(wrong_summary)

        await storage.close()

    asyncio.run(_run_cases())


def test_creator_club_with_student_file_produces_no_summary_and_not_post_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    export_dir = tmp_path / "exports"
    db_path = tmp_path / "cc_calls.db"
    student = StudentContext(student_id="CV-CC-77", full_name="Priya Nair")

    monkeypatch.setattr(app_main, "DEFAULT_EXPORT_DIR", export_dir)
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: _base_settings(tmp_path))
    monkeypatch.setattr(
        StudentContext,
        "from_json_file",
        classmethod(lambda cls, _p: student),
    )
    monkeypatch.setattr(app_main, "MicrophoneInput", _FakeMic)
    monkeypatch.setattr(app_main, "SarvamTTS", _FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)

    class _FakeCCLLM:
        def __init__(self, settings: Settings, **_kw: Any) -> None:
            self._settings = settings

        async def generate_reply(self, user_text: str, **_kw: Any) -> str:
            return "बहुत बढ़िया!"

        def seed_opening_greeting(self, _text: str) -> None:
            return None

        def reset_conversation_history(self) -> None:
            return None

        async def close(self) -> None:
            return None

    async def _fake_stream(
        settings: Settings,
        mic: Any,
        logger: logging.Logger,
        stop_event: asyncio.Event,
        *,
        display: Any,
        stream_ready_event: asyncio.Event,
        **_kw: Any,
    ) -> None:
        stream_ready_event.set()
        await asyncio.sleep(0.05)
        stop_event.set()

    class _TestSQLiteStorage(SQLiteCallStorage):
        def __init__(self, **_kw: Any) -> None:
            super().__init__(db_path=db_path)

    monkeypatch.setattr(app_main, "GeminiLLM", _FakeCCLLM)
    monkeypatch.setattr(app_main, "_run_streaming_session", _fake_stream)
    monkeypatch.setattr(app_main, "SQLiteCallStorage", _TestSQLiteStorage)

    rc = app_main.run(["--agent", "creator_club", "--student-file", "dummy.json"])
    assert rc == 0

    # Zero summary files produced even when --student-file is used
    assert not export_dir.exists() or list(export_dir.glob("summary_*.json")) == []

    async def _check_db() -> None:
        storage = SQLiteCallStorage(db_path=db_path)
        await storage.initialize()
        sessions = await storage.list_sessions(limit=5)
        assert len(sessions) == 1
        assert sessions[0].mode == CallMode.GENERAL
        await storage.close()

    asyncio.run(_check_db())
