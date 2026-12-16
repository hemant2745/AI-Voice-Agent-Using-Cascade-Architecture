"""Phase 7.4 tests for SQLite retrieval, aggregate reporting, JSON/CSV export, and CLI."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
from typing import Any

import pytest

import main as app_main
from storage import (
    CallMode,
    SessionOutcome,
    Speaker,
    SQLiteCallStorage,
    export_calls_csv,
    export_session_json,
    export_sessions_json,
    export_transcripts_csv,
)
from storage.reporting import resolve_export_path, sanitize_export_filename


async def _seed_sample_db(db_path: Path) -> dict[str, str]:
    """Populate a deterministic SQLite DB with verified, wrong-person, failed, and incomplete calls."""
    storage = SQLiteCallStorage(
        db_path, secrets_to_redact=("sarvam_secret_999", "gemini_secret_888")
    )
    res = await storage.initialize()
    assert res.ok

    # 1. Verified completed call on 2026-11-28
    s1 = "11111111-1111-1111-1111-111111111111"
    await storage.start_session(
        session_id=s1,
        mode=CallMode.POST_ADMISSION,
        started_at="2026-11-28T10:00:00Z",
    )
    await storage.add_message(
        session_id=s1,
        turn_number=0,
        speaker=Speaker.SARA,
        message_text="Hello, am I speaking with Aarav Sharma?",
        workflow_stage="IDENTITY_VERIFICATION",
        response_source="opening",
        created_at="2026-11-28T10:00:01Z",
    )
    await storage.add_message(
        session_id=s1,
        turn_number=1,
        speaker=Speaker.STUDENT,
        message_text='Yes, I am Aarav, my card 4111-2222-3333-4444 and "quotes"\nline2',
        workflow_stage="COUNSELOR_FEEDBACK",
        response_source="stt_final",
        created_at="2026-11-28T10:00:05Z",
    )
    await storage.add_message(
        session_id=s1,
        turn_number=1,
        speaker=Speaker.SARA,
        message_text="Thank you! How was your counselor experience?",
        workflow_stage="COUNSELOR_FEEDBACK",
        response_source="gemini",
        created_at="2026-11-28T10:00:08Z",
    )
    await storage.finalize_session(
        session_id=s1,
        ended_at="2026-11-28T10:02:00Z",
        duration_seconds=120.0,
        student_id="CV-STU-101",
        student_name="Aarav Sharma",
        identity_verified=True,
        wrong_person_detected=False,
        final_stage="CALL_CLOSURE",
        session_outcome=SessionOutcome.COMPLETED_VERIFIED,
        completed_normally=True,
        workflow_progress={"stage": "CALL_CLOSURE", "student_id": "CV-STU-101"},
    )

    # 2. Wrong-person call on 2026-11-29 (must never retain student identity)
    s2 = "22222222-2222-2222-2222-222222222222"
    await storage.start_session(
        session_id=s2,
        mode=CallMode.POST_ADMISSION,
        started_at="2026-11-29T09:00:00Z",
    )
    await storage.add_message(
        session_id=s2,
        turn_number=1,
        speaker=Speaker.STUDENT,
        message_text="Wrong number, I am someone else.",
        workflow_stage="WRONG_PERSON_CLOSURE",
        response_source="stt_final",
        created_at="2026-11-29T09:00:04Z",
    )
    await storage.finalize_session(
        session_id=s2,
        ended_at="2026-11-29T09:00:30Z",
        duration_seconds=30.0,
        student_id="CV-STU-101",
        student_name="Aarav Sharma",
        identity_verified=False,
        wrong_person_detected=True,
        final_stage="WRONG_PERSON_CLOSURE",
        session_outcome=SessionOutcome.CLOSED_WRONG_PERSON,
        completed_normally=True,
        workflow_progress={"stage": "WRONG_PERSON_CLOSURE", "student_id": "CV-STU-101"},
    )

    # 3. Failed (error) unverified call on 2026-11-29 with secret in error_message
    s3 = "33333333-3333-3333-3333-333333333333"
    await storage.start_session(
        session_id=s3,
        mode=CallMode.POST_ADMISSION,
        started_at="2026-11-29T11:00:00Z",
    )
    await storage.finalize_session(
        session_id=s3,
        ended_at="2026-11-29T11:00:10Z",
        duration_seconds=10.0,
        student_id="CV-STU-999",
        student_name="Hidden Name",
        identity_verified=False,
        wrong_person_detected=False,
        final_stage="IDENTITY_VERIFICATION",
        session_outcome=SessionOutcome.ERROR,
        completed_normally=False,
        error_message="Connection failed with sarvam_secret_999 and Bearer tok123",
    )

    # 4. Incomplete call on 2026-11-29
    s4 = "44444444-4444-4444-4444-444444444444"
    await storage.start_session(
        session_id=s4,
        mode=CallMode.GENERAL,
        started_at="2026-11-29T12:00:00Z",
    )
    await storage.finalize_session(
        session_id=s4,
        ended_at="2026-11-29T12:00:20Z",
        duration_seconds=20.0,
        identity_verified=False,
        wrong_person_detected=False,
        final_stage=None,
        session_outcome=SessionOutcome.INCOMPLETE,
        completed_normally=False,
    )

    await storage.close()
    return {"s1": s1, "s2": s2, "s3": s3, "s4": s4}


def test_retrieval_filters_and_chronological_transcripts(tmp_path: Path) -> None:
    """Tests 1-6: recent calls, session lookup, chronological transcript, date/outcome/verified filters."""
    db_path = tmp_path / "calls.db"
    ids = asyncio.run(_seed_sample_db(db_path))

    async def _verify() -> None:
        storage = SQLiteCallStorage(db_path)
        await storage.initialize()
        try:
            # 1. List recent calls with pagination limit
            recent = await storage.list_sessions(limit=2)
            assert [s.session_id for s in recent] == [ids["s4"], ids["s3"]]
            page2 = await storage.list_sessions(limit=2, offset=2)
            assert [s.session_id for s in page2] == [ids["s2"], ids["s1"]]

            # 2. Retrieve specific session
            sess1 = await storage.get_session(ids["s1"])
            assert sess1 is not None
            assert sess1.student_id == "CV-STU-101"

            # 3. Chronological transcript ordering
            msgs = await storage.get_messages(ids["s1"])
            assert [(m.turn_number, m.speaker) for m in msgs] == [
                (0, "sara"),
                (1, "student"),
                (1, "sara"),
            ]

            # 4. Date range filtering (inclusive end date)
            nov29 = await storage.list_sessions(
                started_after="2026-11-29", started_before="2026-11-29"
            )
            assert {s.session_id for s in nov29} == {ids["s2"], ids["s3"], ids["s4"]}

            # 5. Outcome filtering
            errors = await storage.list_sessions(session_outcome=SessionOutcome.ERROR)
            assert [s.session_id for s in errors] == [ids["s3"]]

            # 6. Identity verification & student_id filtering
            verified = await storage.list_sessions(identity_verified=True)
            assert [s.session_id for s in verified] == [ids["s1"]]
            unverified = await storage.list_sessions(identity_verified=False)
            assert {s.session_id for s in unverified} == {ids["s2"], ids["s3"], ids["s4"]}
            by_student = await storage.list_sessions(student_id="CV-STU-101")
            assert [s.session_id for s in by_student] == [ids["s1"]]
        finally:
            await storage.close()

    asyncio.run(_verify())


def test_aggregate_report_and_empty_db(tmp_path: Path) -> None:
    """Tests 7-8: aggregate report calculations and safe empty database reporting."""
    empty_db = tmp_path / "empty.db"
    pop_db = tmp_path / "populated.db"
    asyncio.run(_seed_sample_db(pop_db))

    async def _verify() -> None:
        empty_storage = SQLiteCallStorage(empty_db)
        await empty_storage.initialize()
        empty_rep = await empty_storage.get_aggregate_report()
        await empty_storage.close()
        assert empty_rep.total_calls == 0
        assert empty_rep.average_duration_seconds is None
        assert empty_rep.calls_by_outcome == {}

        storage = SQLiteCallStorage(pop_db)
        await storage.initialize()
        rep = await storage.get_aggregate_report()
        await storage.close()

        assert rep.total_calls == 4
        assert rep.completed_calls == 2
        assert rep.incomplete_calls == 1
        assert rep.failed_calls == 1
        assert rep.interrupted_calls == 0
        assert rep.average_duration_seconds == pytest.approx(45.0)
        assert rep.identity_verified_calls == 1
        assert rep.wrong_person_calls == 1
        assert rep.calls_by_outcome["completed_verified"] == 1
        assert rep.calls_by_outcome["closed_wrong_person"] == 1
        assert rep.calls_by_outcome["error"] == 1
        assert rep.calls_by_outcome["incomplete"] == 1
        assert rep.calls_by_date == {"2026-11-28": 1, "2026-11-29": 3}
        assert rep.calls_by_stage["CALL_CLOSURE"] == 1
        assert rep.calls_by_stage["none"] == 1

    asyncio.run(_verify())


def test_json_csv_exports_privacy_redaction_and_safe_filenames(tmp_path: Path) -> None:
    """Tests 9-14: JSON/CSV correctness, unverified/wrong-person privacy, secret redaction, safe filenames."""
    db_path = tmp_path / "export_test.db"
    ids = asyncio.run(_seed_sample_db(db_path))
    export_dir = tmp_path / "exports"

    async def _load() -> tuple[list[Any], dict[str, list[Any]]]:
        storage = SQLiteCallStorage(db_path)
        await storage.initialize()
        sessions = await storage.list_sessions(limit=10)
        msgs = {s.session_id: await storage.get_messages(s.session_id) for s in sessions}
        await storage.close()
        return sessions, msgs

    sessions, msgs_map = asyncio.run(_load())
    by_id = {s.session_id: s for s in sessions}
    secrets = ("sarvam_secret_999", "gemini_secret_888")

    # 9 & 13: Single JSON export with card/secret redaction
    p_json = export_session_json(
        by_id[ids["s1"]],
        msgs_map[ids["s1"]],
        export_dir=export_dir,
        secrets_to_redact=secrets,
    )
    data = json.loads(p_json.read_text(encoding="utf-8"))
    assert data["session"]["student_id"] == "CV-STU-101"
    assert len(data["transcript"]) == 3
    assert "4111-2222-3333-4444" not in data["transcript"][1]["message_text"]
    assert "[REDACTED_CARD]" in data["transcript"][1]["message_text"]

    # 11 & 12: Multi-session JSON export keeps unverified/wrong-person identities redacted
    p_multi = export_sessions_json(
        [(by_id[sid], msgs_map[sid]) for sid in (ids["s2"], ids["s3"])],
        export_dir=export_dir,
        secrets_to_redact=secrets,
    )
    multi = json.loads(p_multi.read_text(encoding="utf-8"))
    for entry in multi["sessions"]:
        assert entry["session"]["student_id"] is None
        assert entry["session"]["student_name"] is None
        if entry["session"]["error_message"]:
            assert "sarvam_secret_999" not in entry["session"]["error_message"]
            assert "tok123" not in entry["session"]["error_message"]

    # 10: CSV export (call-level & transcript-level with quotes/newlines/commas)
    p_calls_csv = export_calls_csv(
        sessions, export_dir=export_dir, secrets_to_redact=secrets
    )
    with p_calls_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    s3_row = next(r for r in rows if r["session_id"] == ids["s3"])
    assert s3_row["student_id"] == ""
    assert "sarvam_secret_999" not in s3_row["error_message"]

    p_tx_csv = export_transcripts_csv(
        [(by_id[ids["s1"]], msgs_map[ids["s1"]])],
        export_dir=export_dir,
        secrets_to_redact=secrets,
    )
    with p_tx_csv.open("r", encoding="utf-8", newline="") as fh:
        tx_rows = list(csv.DictReader(fh))
    assert len(tx_rows) == 3
    assert '"quotes"\nline2' in tx_rows[1]["message_text"]

    # 14: Safe filenames & non-overwriting behavior
    assert sanitize_export_filename("../../evil:name?.json") == "evil_name_.json"
    p_dup = export_session_json(
        by_id[ids["s1"]], msgs_map[ids["s1"]], export_dir=export_dir
    )
    assert p_dup != p_json
    assert p_dup.name.endswith("_1.json")
    assert resolve_export_path(export_dir, p_json.name, overwrite=False) != p_json


def test_cli_reporting_without_audio_or_llm_and_voice_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Tests 15-16: CLI reporting/export skips audio/LLM setup; voice CLI remains compatible."""
    db_path = tmp_path / "cli_calls.db"
    ids = asyncio.run(_seed_sample_db(db_path))
    export_dir = tmp_path / "cli_exports"
    monkeypatch.setattr(app_main, "DEFAULT_EXPORT_DIR", export_dir)

    # Guard: fail immediately if voice/API initialization is attempted during reporting.
    def _fail(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Audio/LLM initialization must not run for DB CLI commands")

    monkeypatch.setattr(app_main, "load_settings", _fail)
    monkeypatch.setattr(app_main, "MicrophoneInput", _fail)
    monkeypatch.setattr(app_main, "SarvamSTT", _fail)
    monkeypatch.setattr(app_main, "GeminiLLM", _fail)
    monkeypatch.setattr(app_main, "SarvamTTS", _fail)

    assert app_main.main(["--list-calls", "--db-path", str(db_path), "--limit", "2"]) == 0
    assert "Call Sessions (2 shown):" in capsys.readouterr().out

    assert app_main.main(["--show-call", ids["s1"], "--db-path", str(db_path)]) == 0
    detail_out = capsys.readouterr().out
    assert "Aarav Sharma" in detail_out
    assert "[Turn 001]" in detail_out

    assert app_main.main(["--call-report", "--db-path", str(db_path)]) == 0
    assert "Total Calls             : 4" in capsys.readouterr().out

    assert (
        app_main.main(
            ["--export-call", ids["s1"], "--format", "csv", "--db-path", str(db_path)]
        )
        == 0
    )
    assert "Exported call session to:" in capsys.readouterr().out

    assert (
        app_main.main(
            ["--export-report", "--format", "json", "--db-path", str(db_path)]
        )
        == 0
    )
    assert "Exported call report to:" in capsys.readouterr().out

    # 16. Existing voice-agent CLI args still parse and route cleanly.
    parsed = app_main._parse_args(["--device", "1", "--student-file", "student_sample.json"])
    assert parsed.device == 1
    assert parsed.student_file == "student_sample.json"
    assert app_main._has_storage_cli_command(parsed) is False
