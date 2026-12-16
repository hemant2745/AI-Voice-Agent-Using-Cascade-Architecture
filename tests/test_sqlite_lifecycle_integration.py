"""Phase 7.3 integration tests for SQLite lifecycle persistence in main.py."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import main as app_main
from config.settings import Settings
from services.sarvam_stt import SarvamConnectionError, TranscriptEvent
from services.sarvam_tts import TTSResult
from storage import SQLiteCallStorage
from workflows.models import StudentContext
from workflows.post_admission import PostAdmissionWorkflow


def _make_settings(tmp_path: Path) -> Settings:
    prompt_file = tmp_path / "sara_system_prompt.txt"
    prompt_file.write_text("You are Sara.", encoding="utf-8")
    return Settings(
        sarvam_api_key="sarvam_secret_key_999",
        gemini_api_key="gemini_secret_key_888",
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


def _make_student() -> StudentContext:
    return StudentContext.from_dict(
        {
            "student_id": "CV-STU-1042",
            "full_name": "Aarav Sharma",
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
            "counselor_name": "Priya Verma",
            "mentor": {
                "name": "Rohan Mehta",
                "contact": "+91-9800011223",
                "is_verified": True,
            },
        }
    )


def _install_voice_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    utterances: list[str],
    gemini_reply_fn: Any = None,
    stt_error: Exception | None = None,
) -> dict[str, Any]:
    spoken: list[tuple[int | None, str]] = []

    class FakeGemini:
        def __init__(self, _s: Settings) -> None:
            self._history: list[str] = []

        def seed_opening_greeting(self, text: str) -> None:
            self._history.append(text)

        async def generate_reply(self, user_text: str, **_kw: Any) -> str:
            if gemini_reply_fn is not None:
                return gemini_reply_fn(user_text)
            return f"Reply to {user_text} [WORKFLOW_STATE]{{\"stage\": \"ok\"}}[/WORKFLOW_STATE]"

        def reset_conversation_history(self) -> None:
            self._history.clear()

        async def close(self) -> None:
            return None

    class FakeTTS:
        def __init__(self, _s: Settings) -> None:
            return None

        async def synthesize(self, text: str, *, turn_id: int | None = None, **_kw: Any) -> TTSResult:
            spoken.append((turn_id, text))
            return TTSResult(
                samples=np.full(400, 300, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.025,
            )

        async def close(self) -> None:
            return None

    class FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            await asyncio.sleep(0.01)
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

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
            app_main._push_bounded(self._q, None)

    class FakeSTT:
        chunks_sent = 0
        events_received = 0

        def __init__(self, _s: Settings) -> None:
            return None

        async def connect(self) -> None:
            if stt_error is not None:
                raise stt_error

        async def stream_audio(self, _q: Any, stop_event: Any = None, **_kw: Any) -> None:
            while stop_event is None or not stop_event.is_set():
                await asyncio.sleep(0.01)

        async def receive_transcripts(self, on_event: Any) -> None:
            for idx, text in enumerate(utterances):
                await asyncio.sleep(0.04)
                on_event(TranscriptEvent(kind="final", text=text, utterance_idx=idx))
            await asyncio.sleep(0.15)
            raise asyncio.CancelledError

        async def close(self) -> None:
            return None

    monkeypatch.setattr(app_main, "GeminiLLM", FakeGemini)
    monkeypatch.setattr(app_main, "SarvamTTS", FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", FakeSpeaker)
    monkeypatch.setattr(app_main, "MicrophoneInput", FakeMic)
    monkeypatch.setattr(app_main, "SarvamSTT", FakeSTT)
    return {"spoken": spoken}


def _fetch_all(db_path: Path) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    sessions = [dict(r) for r in conn.execute("SELECT * FROM call_sessions").fetchall()]
    messages = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM transcript_messages ORDER BY turn_number ASC, rowid ASC"
        ).fetchall()
    ]
    conn.close()
    return sessions, messages


def test_verified_session_persists_transcripts_sanitized_replies_and_finalizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests 1, 2, 3, 9: session start/finalize, student & sanitized Sara transcripts, flush on close."""
    db_file = tmp_path / "verified.db"
    storage = SQLiteCallStorage(db_file)
    wf = PostAdmissionWorkflow(_make_student())
    _install_voice_mocks(
        monkeypatch,
        utterances=["Yes", "Yes, I am Aarav Sharma."],
    )

    rc = asyncio.run(
        app_main.run_realtime_stt(
            _make_settings(tmp_path),
            logging.getLogger("test_p73"),
            workflow=wf,
            storage=storage,
        )
    )
    assert rc == 0
    assert storage._closed is True

    sessions, messages = _fetch_all(db_file)
    assert len(sessions) == 1
    sess = sessions[0]
    assert sess["mode"] == "post_admission"
    assert sess["identity_verified"] == 1
    assert sess["student_id"] == "CV-STU-1042"
    assert sess["student_name"] == "Aarav Sharma"
    assert sess["ended_at"] is not None
    assert sess["duration_seconds"] >= 0.0

    # Opening (turn 0) + availability/disclosure (turn 1) + student (turn 2) + sanitized Sara (turn 2)
    assert len(messages) == 5
    assert messages[0]["speaker"] == "sara" and messages[0]["turn_number"] == 0
    assert messages[3]["speaker"] == "student" and messages[3]["message_text"] == "Yes, I am Aarav Sharma."
    assert messages[4]["speaker"] == "sara"
    assert "[WORKFLOW_STATE]" not in messages[4]["message_text"]
    assert messages[4]["response_source"] == "gemini"


def test_unverified_and_wrong_person_sessions_keep_identity_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests 4, 5: unverified/wrong-person sessions never associate student_id or student_name."""
    db_file = tmp_path / "wrong_person.db"
    storage = SQLiteCallStorage(db_file)
    wf = PostAdmissionWorkflow(_make_student())
    _install_voice_mocks(
        monkeypatch,
        utterances=["Yes", "My name is Hemant Jha.", "Okay, bye."],
    )

    rc = asyncio.run(
        app_main.run_realtime_stt(
            _make_settings(tmp_path),
            logging.getLogger("test_p73_wp"),
            workflow=wf,
            storage=storage,
        )
    )
    assert rc == 0

    sessions, messages = _fetch_all(db_file)
    assert len(sessions) == 1
    sess = sessions[0]
    assert sess["identity_verified"] == 0
    assert sess["wrong_person_detected"] == 1
    assert sess["student_id"] is None
    assert sess["student_name"] is None
    assert sess["session_outcome"] == "closed_wrong_person"
    assert sess["completed_normally"] == 1
    # Transcripts preserved safely.
    assert len(messages) >= 3


def test_post_verification_contradiction_triggers_identity_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 6: identity contradiction revokes student_id and student_name while keeping transcripts."""
    db_file = tmp_path / "contradiction.db"
    storage = SQLiteCallStorage(db_file)
    wf = PostAdmissionWorkflow(_make_student())
    _install_voice_mocks(
        monkeypatch,
        utterances=["Yes", "Yes, I am Aarav Sharma.", "Wait, I am not Aarav Sharma."],
    )

    rc = asyncio.run(
        app_main.run_realtime_stt(
            _make_settings(tmp_path),
            logging.getLogger("test_p73_contra"),
            workflow=wf,
            storage=storage,
        )
    )
    assert rc == 0

    sessions, messages = _fetch_all(db_file)
    assert len(sessions) == 1
    sess = sessions[0]
    assert sess["identity_verified"] == 0
    assert sess["wrong_person_detected"] == 1
    assert sess["student_id"] is None
    assert sess["student_name"] is None
    assert len(messages) >= 4


def test_unexpected_session_error_recorded_safely_with_secret_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 7: unexpected STT/network error is recorded cleanly with secrets redacted."""
    db_file = tmp_path / "error.db"
    storage = SQLiteCallStorage(
        db_file, secrets_to_redact=("sarvam_secret_key_999", "gemini_secret_key_888")
    )
    wf = PostAdmissionWorkflow(_make_student())
    _install_voice_mocks(
        monkeypatch,
        utterances=[],
        stt_error=SarvamConnectionError("WS failed with sarvam_secret_key_999"),
    )

    rc = asyncio.run(
        app_main.run_realtime_stt(
            _make_settings(tmp_path),
            logging.getLogger("test_p73_err"),
            workflow=wf,
            storage=storage,
        )
    )
    assert rc == 1

    sessions, _ = _fetch_all(db_file)
    assert len(sessions) == 1
    sess = sessions[0]
    assert sess["session_outcome"] == "error"
    assert sess["completed_normally"] == 0
    assert sess["error_message"] is not None
    assert "sarvam_secret_key_999" not in sess["error_message"]
    assert "[REDACTED]" in sess["error_message"]


def test_storage_failure_does_not_crash_voice_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 8: failing SQLite initialization does not crash or block voice conversation."""
    bad_dir = tmp_path / "db_is_a_dir"
    bad_dir.mkdir()
    bad_storage = SQLiteCallStorage(bad_dir)
    wf = PostAdmissionWorkflow(_make_student())
    mocks = _install_voice_mocks(
        monkeypatch,
        utterances=["Yes."],
    )

    rc = asyncio.run(
        app_main.run_realtime_stt(
            _make_settings(tmp_path),
            logging.getLogger("test_p73_fail"),
            workflow=wf,
            storage=bad_storage,
        )
    )
    assert rc == 0
    # Agent still spoke opening greeting and deterministic clarification.
    assert len(mocks["spoken"]) == 2


def test_general_mode_without_student_context_persists_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 10: general mode (workflow=None) persists session and transcripts cleanly."""
    db_file = tmp_path / "general.db"
    storage = SQLiteCallStorage(db_file)
    _install_voice_mocks(
        monkeypatch,
        utterances=["Hello Sara, tell me about online MBA."],
    )

    rc = asyncio.run(
        app_main.run_realtime_stt(
            _make_settings(tmp_path),
            logging.getLogger("test_p73_gen"),
            workflow=None,
            storage=storage,
        )
    )
    assert rc == 0

    sessions, messages = _fetch_all(db_file)
    assert len(sessions) == 1
    sess = sessions[0]
    assert sess["mode"] == "general"
    assert sess["student_id"] is None
    assert sess["student_name"] is None
    assert len(messages) == 2
    assert messages[0]["speaker"] == "student"
    assert messages[1]["speaker"] == "sara"
