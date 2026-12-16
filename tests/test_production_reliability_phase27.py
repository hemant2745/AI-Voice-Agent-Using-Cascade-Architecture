"""Offline regression tests for Phase 2.7 production reliability."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest

import main as app_main
from engine.post_call_summary import (
    PostCallSummary,
    SummaryMessage,
    export_post_call_summary_json,
    generate_post_call_summary,
)
from storage import SQLiteCallStorage
from workflows import StudentContext


def test_atomic_export_preserves_utf8_no_overwrite_and_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Atomic JSON export preserves Hindi UTF-8, refuses overwrite, and leaves no partial file on error."""
    async def _run() -> None:
        summary = await generate_post_call_summary(
            call_id="call-rel-001",
            agent_id="sara_post_admission",
            agent_name="Sara",
            call_started_at="2026-12-07T10:00:00Z",
            call_ended_at="2026-12-07T10:02:00Z",
            call_status="completed_verified",
            call_duration_seconds=120.0,
            messages=[
                SummaryMessage(speaker="student", text="जी मैं आरव शर्मा बोल रहा हूँ।", turn_number=1),
                SummaryMessage(speaker="sara", text="बधाई हो!", turn_number=1),
            ],
            identity_verified=True,
            wrong_person_detected=False,
            llm_complete=None,
        )
        out_path = export_post_call_summary_json(summary, export_dir=tmp_path)
        assert out_path.exists()
        original_content = out_path.read_text(encoding="utf-8")
        assert "call-rel-001" in original_content
        assert not list(tmp_path.glob(".*.tmp"))

        # Second export for same call_id uses non-clobbering path and never overwrites first file.
        out_path2 = export_post_call_summary_json(summary, export_dir=tmp_path)
        assert out_path2 != out_path
        assert out_path2.exists()
        assert out_path.read_text(encoding="utf-8") == original_content

        # Concurrent race where destination already exists raises FileExistsError without overwriting.
        with monkeypatch.context() as mp:
            mp.setattr(
                "engine.post_call_summary.resolve_export_path",
                lambda *_a, **_kw: out_path,
            )
            with pytest.raises(FileExistsError):
                export_post_call_summary_json(summary, export_dir=tmp_path)
        assert out_path.read_text(encoding="utf-8") == original_content
        assert not list(tmp_path.glob(".*.tmp"))

        # Simulated serialization error leaves no partial .json or .tmp file.
        summary2 = await generate_post_call_summary(
            call_id="call-rel-002",
            agent_id="sara_post_admission",
            agent_name="Sara",
            call_started_at="2026-12-07T10:00:00Z",
            call_ended_at="2026-12-07T10:02:00Z",
            call_status="completed_verified",
            call_duration_seconds=120.0,
            messages=[],
            identity_verified=False,
        )
        with monkeypatch.context() as mp:
            mp.setattr(
                PostCallSummary,
                "to_json",
                lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
            )
            with pytest.raises(RuntimeError):
                export_post_call_summary_json(summary2, export_dir=tmp_path)
        assert not (tmp_path / "summary_call-rel-002.json").exists()
        assert not list(tmp_path.glob(".*.tmp"))

        # Simulated atomic commit failure after .tmp creation also leaves no partial .json or .tmp file.
        with monkeypatch.context() as mp:
            mp.setattr(
                "engine.post_call_summary.os.link",
                lambda *_a, **_kw: (_ for _ in ()).throw(OSError("commit failed")),
            )
            with pytest.raises(OSError):
                export_post_call_summary_json(summary2, export_dir=tmp_path)
        assert not (tmp_path / "summary_call-rel-002.json").exists()
        assert not list(tmp_path.glob(".*.tmp"))

    asyncio.run(_run())


def test_summary_fallback_on_timeout_and_malformed_llm_output() -> None:
    """Timeout or malformed summary LLM output falls back cleanly without failing."""
    async def _run() -> None:
        async def _timeout_llm(_req: Any) -> str:
            raise asyncio.TimeoutError("summary timeout")

        s1 = await generate_post_call_summary(
            call_id="call-timeout",
            agent_id="sara_post_admission",
            agent_name="Sara",
            call_started_at="2026-12-07T10:00:00Z",
            call_ended_at="2026-12-07T10:01:00Z",
            call_status="completed_verified",
            call_duration_seconds=60.0,
            messages=[SummaryMessage(speaker="student", text="Hello", turn_number=1)],
            identity_verified=True,
            llm_complete=_timeout_llm,
        )
        assert s1.summary_source == "deterministic_fallback"

        async def _malformed_llm(_req: Any) -> str:
            return "{not valid json"

        s2 = await generate_post_call_summary(
            call_id="call-malformed",
            agent_id="sara_post_admission",
            agent_name="Sara",
            call_started_at="2026-12-07T10:00:00Z",
            call_ended_at="2026-12-07T10:01:00Z",
            call_status="completed_verified",
            call_duration_seconds=60.0,
            messages=[SummaryMessage(speaker="student", text="Hello", turn_number=1)],
            identity_verified=True,
            llm_complete=_malformed_llm,
        )
        assert s2.summary_source == "deterministic_fallback"

    asyncio.run(_run())


def test_finalize_and_export_idempotent_and_safe_when_storage_unavailable(
    tmp_path: Path,
) -> None:
    """Repeated finalization exports once, and storage_ready=False still exports safely."""
    async def _run() -> None:
        from config.settings import Settings

        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("You are Sara.", encoding="utf-8")
        settings = Settings(
            sarvam_api_key="sarvam-secret-xyz",
            gemini_api_key="gemini-secret-xyz",
            sara_system_prompt_path=prompt_file,
            log_dir=tmp_path,
        )
        storage = SQLiteCallStorage(db_path=tmp_path / "unused.db")
        student = StudentContext(
            student_id="CV-100",
            full_name="Aarav Sharma",
            university_name="Amity Online",
            program_name="Online MBA",
        )
        exported_ids: set[str] = set()
        logger = logging.getLogger("test_phase27_export")

        p1 = await app_main._finalize_and_export_post_call_summary(  # noqa: SLF001
            session_id="sess-idemp-1",
            settings=settings,
            call_started_at="2026-12-07T10:00:00Z",
            call_ended_at="2026-12-07T10:01:00Z",
            call_status="completed_verified",
            duration_seconds=60.0,
            storage=storage,
            storage_ready=False,
            identity_verified=True,
            wrong_person_detected=False,
            student_obj=student,
            secrets_to_redact=("sarvam-secret-xyz", "gemini-secret-xyz"),
            logger=logger,
            export_dir=tmp_path,
            exported_session_ids=exported_ids,
        )
        assert p1 is not None and p1.exists()

        # Second call for same session_id is skipped cleanly (no duplicate export/error).
        p2 = await app_main._finalize_and_export_post_call_summary(  # noqa: SLF001
            session_id="sess-idemp-1",
            settings=settings,
            call_started_at="2026-12-07T10:00:00Z",
            call_ended_at="2026-12-07T10:01:00Z",
            call_status="completed_verified",
            duration_seconds=60.0,
            storage=storage,
            storage_ready=False,
            identity_verified=True,
            wrong_person_detected=False,
            student_obj=student,
            secrets_to_redact=("sarvam-secret-xyz", "gemini-secret-xyz"),
            logger=logger,
            export_dir=tmp_path,
            exported_session_ids=exported_ids,
        )
        assert p2 is None

    asyncio.run(_run())


def test_startup_validation_fails_closed_for_invalid_inputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Invalid --device, missing --student-file, or unsupported --agent fail closed without secrets."""
    assert app_main.run(["--device", "-1"]) == 1
    assert "Invalid --device ID" in capsys.readouterr().out

    missing_file = tmp_path / "missing_student.json"
    assert app_main.run(["--student-file", str(missing_file)]) == 1
    assert "Invalid student context file" in capsys.readouterr().out

    assert app_main.run(["--agent", "unknown_agent_xyz"]) == 1
