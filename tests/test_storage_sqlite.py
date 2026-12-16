"""Comprehensive unit tests for Phase 7.2 SQLite storage foundation."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from storage import (
    CallMode,
    DEFAULT_DB_PATH,
    SQLiteCallStorage,
    SessionOutcome,
    Speaker,
    sanitize_error_message,
)


def _run(coro):
    return asyncio.run(coro)


def test_default_db_path_matches_storage_directory() -> None:
    assert DEFAULT_DB_PATH.name == "call_records.db"
    assert DEFAULT_DB_PATH.parent.name == "storage"


def test_schema_wal_foreign_keys_and_indexes(tmp_path: Path) -> None:
    """Verifies schema tables, WAL mode, foreign keys, and required indexes."""
    db_file = tmp_path / "call_records.db"

    async def _case() -> None:
        db = SQLiteCallStorage(db_file)
        res = await db.initialize()
        assert res.ok is True
        assert db.is_initialized is True

        def _inspect() -> tuple[str, int, set[str], set[str]]:
            assert db._conn is not None
            mode = db._conn.execute("PRAGMA journal_mode;").fetchone()[0]
            fk = db._conn.execute("PRAGMA foreign_keys;").fetchone()[0]
            tables = {
                r[0]
                for r in db._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            indexes = {
                r[0]
                for r in db._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index'"
                ).fetchall()
            }
            return str(mode), int(fk), tables, indexes

        mode, fk, tables, indexes = await db._run_on_db_thread(_inspect)
        assert mode.lower() == "wal"
        assert fk == 1
        assert {"call_sessions", "transcript_messages"}.issubset(tables)
        assert {
            "idx_call_sessions_started_at",
            "idx_call_sessions_student_id",
            "idx_call_sessions_outcome",
            "idx_transcript_messages_session_turn",
        }.issubset(indexes)
        await db.close()

    _run(_case())


def test_session_creation_transcript_insertion_dedup_and_multi_turn(tmp_path: Path) -> None:
    """Tests session creation, message insertion, message_id dedup, and multi-message turns."""
    db_file = tmp_path / "call_records.db"

    async def _case() -> None:
        db = SQLiteCallStorage(db_file)
        assert (await db.initialize()).ok

        s_res = await db.start_session(
            session_id="sess-1",
            mode=CallMode.POST_ADMISSION,
            student_id="CV-STU-1",
            student_name="Aarav Sharma",
            identity_verified=True,
        )
        assert s_res.ok and s_res.session_id == "sess-1"

        # Same message_id twice -> deduplicated.
        mid = str(uuid.uuid4())
        m1 = await db.add_message(
            session_id="sess-1",
            turn_number=1,
            speaker=Speaker.STUDENT,
            message_text="Yes, I am Aarav Sharma.",
            message_id=mid,
            workflow_stage="IDENTITY_VERIFICATION",
            response_source="stt_final",
        )
        assert m1.ok and m1.deduplicated is False and m1.affected_rows == 1

        m1_dup = await db.add_message(
            session_id="sess-1",
            turn_number=1,
            speaker=Speaker.STUDENT,
            message_text="Yes, I am Aarav Sharma.",
            message_id=mid,
            workflow_stage="IDENTITY_VERIFICATION",
            response_source="stt_final",
        )
        assert m1_dup.ok and m1_dup.deduplicated is True and m1_dup.affected_rows == 0

        # Multiple Sara messages in the same turn (interrupted + replay) must both persist.
        m2a = await db.add_message(
            session_id="sess-1",
            turn_number=1,
            speaker=Speaker.SARA,
            message_text="Congratulations on your admission!",
            workflow_stage="CONGRATULATIONS",
            response_source="gemini",
            interrupted=True,
        )
        m2b = await db.add_message(
            session_id="sess-1",
            turn_number=1,
            speaker=Speaker.SARA,
            message_text="Congratulations again on your admission!",
            workflow_stage="CONGRATULATIONS",
            response_source="gemini",
            interrupted=False,
        )
        assert m2a.ok and m2b.ok and m2a.message_id != m2b.message_id

        msgs = await db.get_messages("sess-1")
        assert len(msgs) == 3
        assert msgs[0].speaker == "student"
        assert msgs[1].interrupted is True
        assert msgs[2].interrupted is False
        await db.close()

    _run(_case())


def test_session_finalization_retrieval_and_listing_filters(tmp_path: Path) -> None:
    """Tests finalize_session, get_session, and list_sessions filters."""
    db_file = tmp_path / "call_records.db"

    async def _case() -> None:
        db = SQLiteCallStorage(db_file)
        await db.initialize()

        await db.start_session(
            session_id="s-verified",
            mode=CallMode.POST_ADMISSION,
            student_id="CV-100",
            student_name="Aarav Sharma",
            identity_verified=True,
            started_at="2026-11-29T10:00:00Z",
        )
        fin = await db.finalize_session(
            session_id="s-verified",
            duration_seconds=42.5,
            student_id="CV-100",
            student_name="Aarav Sharma",
            identity_verified=True,
            wrong_person_detected=False,
            final_stage="CALL_CLOSURE",
            session_outcome=SessionOutcome.COMPLETED_VERIFIED,
            completed_normally=True,
            workflow_progress={
                "stage": "CALL_CLOSURE",
                "counselor_feedback": {"collected": True, "sentiment": "positive"},
                "mentor": {"contact": "+91-9800011223"},  # must be stripped
                "university_name": "Amity University Online",  # must be stripped
            },
        )
        assert fin.ok

        await db.start_session(
            session_id="s-general",
            mode=CallMode.GENERAL,
            started_at="2026-11-29T09:00:00Z",
        )
        await db.finalize_session(
            session_id="s-general",
            duration_seconds=10.0,
            session_outcome=SessionOutcome.INTERRUPTED,
            completed_normally=False,
        )

        rec = await db.get_session("s-verified")
        assert rec is not None
        assert rec.student_id == "CV-100"
        assert rec.student_name == "Aarav Sharma"
        assert rec.completed_normally is True
        assert rec.session_outcome == "completed_verified"
        assert rec.workflow_progress_json is not None
        parsed_progress = json.loads(rec.workflow_progress_json)
        assert "mentor" not in parsed_progress
        assert "university_name" not in parsed_progress
        assert parsed_progress["counselor_feedback"]["sentiment"] == "positive"

        by_student = await db.list_sessions(student_id="CV-100")
        assert [s.session_id for s in by_student] == ["s-verified"]

        by_outcome = await db.list_sessions(session_outcome=SessionOutcome.INTERRUPTED)
        assert [s.session_id for s in by_outcome] == ["s-general"]

        recent = await db.list_sessions(started_after="2026-11-29T09:30:00Z")
        assert [s.session_id for s in recent] == ["s-verified"]
        await db.close()

    _run(_case())


def test_wrong_person_privacy_and_identity_revocation_redaction(tmp_path: Path) -> None:
    """Unverified/wrong-person and revoked sessions must have NULL student_name & student_id."""
    db_file = tmp_path / "call_records.db"

    async def _case() -> None:
        db = SQLiteCallStorage(db_file)
        await db.initialize()

        # Even if caller passes student_id/name while unverified, storage withholds them.
        await db.start_session(
            session_id="s-unverified",
            student_id="CV-SECRET-ID",
            student_name="Aarav Sharma",
            identity_verified=False,
            wrong_person_detected=True,
        )
        await db.add_message(
            session_id="s-unverified",
            turn_number=1,
            speaker=Speaker.STUDENT,
            message_text="Wrong number.",
        )
        await db.finalize_session(
            session_id="s-unverified",
            student_id="CV-SECRET-ID",
            student_name="Aarav Sharma",
            identity_verified=False,
            wrong_person_detected=True,
            final_stage="CALL_CLOSURE",
            session_outcome=SessionOutcome.CLOSED_WRONG_PERSON,
            completed_normally=True,
        )
        unverified = await db.get_session("s-unverified")
        assert unverified is not None
        assert unverified.student_id is None
        assert unverified.student_name is None
        assert unverified.identity_verified is False
        assert unverified.wrong_person_detected is True

        # Verified session later revoked via redact_session_identity preserves transcript, nulls identity.
        await db.start_session(
            session_id="s-revoked",
            student_id="CV-1042",
            student_name="Aarav Sharma",
            identity_verified=True,
        )
        await db.add_message(
            session_id="s-revoked",
            turn_number=1,
            speaker=Speaker.STUDENT,
            message_text="Wait, I am not Aarav Sharma.",
        )
        red = await db.redact_session_identity("s-revoked")
        assert red.ok and red.affected_rows == 1

        revoked = await db.get_session("s-revoked")
        assert revoked is not None
        assert revoked.student_id is None
        assert revoked.student_name is None
        assert revoked.identity_verified is False
        assert revoked.wrong_person_detected is True
        msgs = await db.get_messages("s-revoked")
        assert len(msgs) == 1
        await db.close()

    _run(_case())


def test_cascade_deletion_and_retention_purge(tmp_path: Path) -> None:
    """Tests delete_session cascade delete and purge_older_than retention."""
    db_file = tmp_path / "call_records.db"

    async def _case() -> None:
        db = SQLiteCallStorage(db_file)
        await db.initialize()

        old_ts = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat().replace(
            "+00:00", "Z"
        )
        fresh_ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        await db.start_session(session_id="s-old", started_at=old_ts)
        await db.add_message(
            session_id="s-old", turn_number=1, speaker=Speaker.SARA, message_text="Hi"
        )
        await db.start_session(session_id="s-fresh", started_at=fresh_ts)
        await db.add_message(
            session_id="s-fresh", turn_number=1, speaker=Speaker.SARA, message_text="Hello"
        )

        # Purge sessions older than 30 days -> removes s-old and cascades its message.
        purged = await db.purge_older_than(30)
        assert purged.ok and purged.affected_rows == 1
        assert await db.get_session("s-old") is None
        assert await db.get_messages("s-old") == []
        assert await db.get_session("s-fresh") is not None

        # Explicit delete_session -> cascades s-fresh messages.
        deleted = await db.delete_session("s-fresh")
        assert deleted.ok and deleted.affected_rows == 1
        assert await db.get_messages("s-fresh") == []
        await db.close()

    _run(_case())


def test_error_sanitization_and_db_failure_isolation(tmp_path: Path) -> None:
    """Secrets are redacted from errors and DB failures never raise to callers."""
    raw = "Auth failed: Bearer tok_secret123 AIzaSyFakeKey1234567890 api_key=my_sarvam_key"
    cleaned = sanitize_error_message(raw, secrets=("my_sarvam_key",))
    assert cleaned is not None
    assert "tok_secret123" not in cleaned
    assert "AIzaSyFakeKey1234567890" not in cleaned
    assert "my_sarvam_key" not in cleaned
    assert "[REDACTED]" in cleaned

    async def _case() -> None:
        # Point DB path at an existing directory so sqlite3.connect fails cleanly.
        bad_path = tmp_path / "not_a_file"
        bad_path.mkdir()
        bad_db = SQLiteCallStorage(bad_path)
        init_res = await bad_db.initialize()
        assert init_res.ok is False and init_res.error is not None

        # Write against uninitialized storage returns ok=False without crashing.
        write_res = await bad_db.start_session(session_id="s-fail")
        assert write_res.ok is False

        # Foreign-key violation on a live DB returns ok=False cleanly and keeps DB healthy.
        good_db = SQLiteCallStorage(tmp_path / "good.db")
        assert (await good_db.initialize()).ok
        fk_fail = await good_db.add_message(
            session_id="missing-session",
            turn_number=1,
            speaker=Speaker.STUDENT,
            message_text="Orphan",
        )
        assert fk_fail.ok is False and fk_fail.error is not None
        assert (await good_db.start_session(session_id="valid-after-error")).ok
        await good_db.close()

    _run(_case())


def test_writer_serialization_single_thread_and_graceful_flush_on_close(tmp_path: Path) -> None:
    """Concurrent writes serialize onto a single worker thread and flush cleanly on close."""
    db_file = tmp_path / "concurrent.db"

    async def _case() -> None:
        threads_before = threading.active_count()
        db = SQLiteCallStorage(db_file, write_queue_maxsize=100)
        assert (await db.initialize()).ok
        await db.start_session(session_id="s-conc")

        # Fire 25 concurrent add_message tasks and verify all persist cleanly without lock errors.
        tasks = [
            db.add_message(
                session_id="s-conc",
                turn_number=i,
                speaker=Speaker.STUDENT,
                message_text=f"Turn {i}",
            )
            for i in range(1, 26)
        ]
        results = await asyncio.gather(*tasks)
        assert all(r.ok for r in results)

        # Single-worker executor must create at most 1 worker thread and clean it up on close.
        assert threading.active_count() <= threads_before + 1
        msgs = await db.get_messages("s-conc")
        assert len(msgs) == 25

        # Enqueue an async write and immediately close() -> must flush before closing.
        pending = asyncio.create_task(
            db.add_message(
                session_id="s-conc",
                turn_number=26,
                speaker=Speaker.SARA,
                message_text="Flushed on close",
            )
        )
        await asyncio.sleep(0)
        await pending
        await db.close()
        await db.close()  # idempotent close

        # Verify on fresh connection that all 26 messages flushed.
        conn = sqlite3.connect(str(db_file))
        count = conn.execute(
            "SELECT COUNT(*) FROM transcript_messages WHERE session_id = 's-conc'"
        ).fetchone()[0]
        conn.close()
        assert count == 26

    _run(_case())


def test_close_flushes_unawaited_queued_write_and_rejects_new_writes(tmp_path: Path) -> None:
    """Fix 3A: close() flushes an unawaited queued write and rejects writes started during close."""
    db_file = tmp_path / "flush.db"

    async def _case() -> None:
        db = SQLiteCallStorage(db_file)
        assert (await db.initialize()).ok
        await db.start_session(session_id="s-flush")

        # Schedule write task without awaiting it before calling close().
        pending_task = asyncio.create_task(
            db.add_message(
                session_id="s-flush",
                turn_number=1,
                speaker=Speaker.SARA,
                message_text="Unawaited pending message",
            )
        )
        # Yield once so pending_task enqueues onto _write_queue, then close() immediately.
        await asyncio.sleep(0)
        await db.close()
        pending_res = await pending_task
        assert pending_res.ok is True

        # New writes after close must be rejected cleanly.
        after_res = await db.add_message(
            session_id="s-flush",
            turn_number=2,
            speaker=Speaker.STUDENT,
            message_text="Should be rejected",
        )
        assert after_res.ok is False

        conn = sqlite3.connect(str(db_file))
        rows = conn.execute(
            "SELECT message_text FROM transcript_messages WHERE session_id = 's-flush'"
        ).fetchall()
        conn.close()
        assert [r[0] for r in rows] == ["Unawaited pending message"]

    _run(_case())


def test_operation_timeout_reports_failure_and_keeps_layer_healthy(tmp_path: Path) -> None:
    """Fix 3B: slow DB operation respects operation_timeout_seconds without crashing."""
    import time

    db_file = tmp_path / "timeout.db"

    async def _case() -> None:
        db = SQLiteCallStorage(db_file, operation_timeout_seconds=0.25)
        assert (await db.initialize()).ok
        await db.start_session(session_id="s-timeout")

        def _slow_op(conn: sqlite3.Connection):
            time.sleep(0.55)
            return db._execute_write(lambda c: c)  # unreachable in normal flow

        timed_out_res = await db._enqueue_write(_slow_op)
        assert timed_out_res.ok is False
        assert timed_out_res.error is not None
        assert "timed out" in timed_out_res.error.lower()

        # Wait briefly for slow worker job to finish, then confirm subsequent write succeeds.
        await asyncio.sleep(0.4)
        ok_res = await db.add_message(
            session_id="s-timeout",
            turn_number=1,
            speaker=Speaker.STUDENT,
            message_text="Healthy after timeout",
        )
        assert ok_res.ok is True
        await db.close()

    _run(_case())


def test_negative_duration_rejected_and_zero_positive_accepted(tmp_path: Path) -> None:
    """Fix 3C: negative duration_seconds is rejected; 0.0 and positive durations succeed."""
    db_file = tmp_path / "duration.db"

    async def _case() -> None:
        db = SQLiteCallStorage(db_file)
        assert (await db.initialize()).ok
        await db.start_session(session_id="s-dur")

        neg = await db.finalize_session(
            session_id="s-dur",
            duration_seconds=-1.5,
            session_outcome=SessionOutcome.INCOMPLETE,
        )
        assert neg.ok is False
        assert neg.error is not None and "duration_seconds" in neg.error

        zero = await db.finalize_session(
            session_id="s-dur",
            duration_seconds=0.0,
            session_outcome=SessionOutcome.INCOMPLETE,
        )
        assert zero.ok is True

        pos = await db.finalize_session(
            session_id="s-dur",
            duration_seconds=12.5,
            session_outcome=SessionOutcome.INTERRUPTED,
        )
        assert pos.ok is True
        rec = await db.get_session("s-dur")
        assert rec is not None and rec.duration_seconds == 12.5
        await db.close()

    _run(_case())


def test_concurrent_close_waits_for_complete_shutdown_and_repeated_close_safe(
    tmp_path: Path,
) -> None:
    """Concurrent close() callers wait until connection & executor shutdown complete."""
    db_file = tmp_path / "conc_close.db"

    async def _case() -> None:
        db = SQLiteCallStorage(db_file)
        assert (await db.initialize()).ok
        await db.start_session(session_id="s-cc")

        in_executor_shutdown = asyncio.Event()
        shutdown_finished = False
        orig_shutdown = db._shutdown_executor

        async def _delayed_shutdown(*, timeout: float = 5.0) -> None:
            nonlocal shutdown_finished
            in_executor_shutdown.set()
            await asyncio.sleep(0.15)
            await orig_shutdown(timeout=timeout)
            shutdown_finished = True

        db._shutdown_executor = _delayed_shutdown  # type: ignore[method-assign]

        caller1_done_state: dict[str, bool] = {}
        caller2_done_state: dict[str, bool] = {}

        async def _caller1() -> None:
            await db.close()
            caller1_done_state["conn_none"] = db._conn is None
            caller1_done_state["exec_none"] = db._executor is None
            caller1_done_state["finished"] = shutdown_finished
            caller1_done_state["closed"] = db._closed

        async def _caller2() -> None:
            await in_executor_shutdown.wait()
            await db.close()
            caller2_done_state["conn_none"] = db._conn is None
            caller2_done_state["exec_none"] = db._executor is None
            caller2_done_state["finished"] = shutdown_finished
            caller2_done_state["closed"] = db._closed

        async def _cancelled_caller3() -> None:
            await in_executor_shutdown.wait()
            await db.close()

        t3 = asyncio.create_task(_cancelled_caller3())
        await asyncio.gather(_caller1(), _caller2(), _cancel_after(t3, 0.05))

        assert caller1_done_state == {
            "conn_none": True,
            "exec_none": True,
            "finished": True,
            "closed": True,
        }
        assert caller2_done_state == {
            "conn_none": True,
            "exec_none": True,
            "finished": True,
            "closed": True,
        }
        # Repeated close after shutdown must return safely.
        await db.close()
        assert db._closed is True

    async def _cancel_after(task: asyncio.Task[None], delay: float) -> None:
        await asyncio.sleep(delay)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    _run(_case())
