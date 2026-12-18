"""Async, serialized SQLite storage foundation for Sara call transcripts and reporting."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from storage.models import (
    CallMode,
    CallReport,
    CallSessionRecord,
    SessionOutcome,
    Speaker,
    StorageResult,
    TranscriptMessageRecord,
    sanitize_error_message,
    sanitize_text_for_storage,
    sanitize_workflow_progress,
    utc_now_iso,
)

logger = logging.getLogger("college_vidya_agent.storage")

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "call_records.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS call_sessions (
    session_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT NULL,
    duration_seconds REAL NULL CHECK (duration_seconds IS NULL OR duration_seconds >= 0),
    mode TEXT NOT NULL CHECK (mode IN ('post_admission', 'general')),
    student_id TEXT NULL,
    student_name TEXT NULL,
    identity_verified INTEGER NOT NULL DEFAULT 0 CHECK (identity_verified IN (0, 1)),
    wrong_person_detected INTEGER NOT NULL DEFAULT 0 CHECK (wrong_person_detected IN (0, 1)),
    final_stage TEXT NULL,
    session_outcome TEXT NOT NULL DEFAULT 'in_progress'
        CHECK (session_outcome IN ('in_progress', 'completed_verified', 'closed_wrong_person', 'interrupted', 'error', 'incomplete')),
    completed_normally INTEGER NOT NULL DEFAULT 0 CHECK (completed_normally IN (0, 1)),
    workflow_progress_json TEXT NULL,
    conversation_summary TEXT NULL,
    error_message TEXT NULL
);

CREATE TABLE IF NOT EXISTS transcript_messages (
    message_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES call_sessions(session_id) ON DELETE CASCADE,
    turn_number INTEGER NOT NULL,
    speaker TEXT NOT NULL CHECK (speaker IN ('student', 'sara')),
    message_text TEXT NOT NULL,
    workflow_stage TEXT NULL,
    response_source TEXT NULL,
    interrupted INTEGER NOT NULL DEFAULT 0 CHECK (interrupted IN (0, 1)),
    privacy_blocked INTEGER NOT NULL DEFAULT 0 CHECK (privacy_blocked IN (0, 1)),
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_call_sessions_started_at
    ON call_sessions(started_at);

CREATE INDEX IF NOT EXISTS idx_call_sessions_student_id
    ON call_sessions(student_id);

CREATE INDEX IF NOT EXISTS idx_call_sessions_outcome
    ON call_sessions(session_outcome);

CREATE INDEX IF NOT EXISTS idx_transcript_messages_session_turn
    ON transcript_messages(session_id, turn_number);
"""


@dataclass
class _WriteJob:
    fn: Callable[[sqlite3.Connection], StorageResult]
    future: asyncio.Future[StorageResult]


class SQLiteCallStorage:
    """Thread-safe, serialized async SQLite repository using a single dedicated worker."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        *,
        secrets_to_redact: tuple[str, ...] = (),
        write_queue_maxsize: int = 256,
        operation_timeout_seconds: float = 5.0,
    ) -> None:
        self._db_path = Path(db_path)
        self._secrets_to_redact = secrets_to_redact
        self._write_queue_maxsize = max(1, write_queue_maxsize)
        self._operation_timeout_seconds = max(0.2, operation_timeout_seconds)

        self._executor: ThreadPoolExecutor | None = None
        self._conn: sqlite3.Connection | None = None
        self._write_queue: asyncio.Queue[_WriteJob | None] | None = None
        self._writer_task: asyncio.Task[None] | None = None
        self._close_event: asyncio.Event | None = None
        self._initialized = False
        self._closing = False
        self._closed = False
        self._close_event = asyncio.Event()

    @property
    def db_path(self) -> Path:
        """Configured SQLite database file path."""
        return self._db_path

    @property
    def is_initialized(self) -> bool:
        """Return True when the database connection and writer task are active."""
        return self._initialized and not self._closed

    async def initialize(self) -> StorageResult:
        """Open the single SQLite connection, enable WAL & foreign keys, and create schema."""
        if self._initialized and not self._closed and not self._closing:
            return StorageResult(ok=True)

        self._closing = False
        self._closed = False
        self._close_event = asyncio.Event()
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="sara-sqlite",
        )
        self._write_queue = asyncio.Queue(maxsize=self._write_queue_maxsize)

        def _init_sync() -> StorageResult:
            try:
                self._db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(
                    str(self._db_path),
                    timeout=self._operation_timeout_seconds,
                )
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA synchronous = NORMAL;")
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.executescript(_SCHEMA_SQL)
                conn.commit()
                self._conn = conn
                return StorageResult(ok=True)
            except (sqlite3.Error, OSError) as exc:
                msg = sanitize_error_message(str(exc), secrets=self._secrets_to_redact)
                logger.error("Failed to initialize SQLite storage: %s", msg)
                return StorageResult(ok=False, error=msg)

        result = await self._run_on_db_thread(_init_sync)
        if not result.ok:
            await self._shutdown_executor()
            return result

        self._initialized = True
        self._writer_task = asyncio.create_task(
            self._writer_loop(),
            name="sqlite-storage-writer",
        )
        return StorageResult(ok=True)

    async def _run_on_db_thread(
        self, fn: Callable[[], Any]
    ) -> Any:
        """Execute a synchronous callable on the single dedicated SQLite worker thread."""
        if self._executor is None:
            return StorageResult(ok=False, error="Storage executor is not initialized.")
        loop = asyncio.get_running_loop()
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(self._executor, fn),
                timeout=self._operation_timeout_seconds,
            )
        except asyncio.TimeoutError:
            msg = "SQLite operation timed out."
            logger.error(msg)
            return StorageResult(ok=False, error=msg)
        except Exception as exc:  # noqa: BLE001
            msg = sanitize_error_message(str(exc), secrets=self._secrets_to_redact)
            logger.error("SQLite worker execution error: %s", msg)
            return StorageResult(ok=False, error=msg)

    async def _writer_loop(self) -> None:
        """Drain write jobs sequentially in FIFO order until sentinel None is received."""
        assert self._write_queue is not None
        while True:
            job = await self._write_queue.get()
            try:
                if job is None:
                    break
                result = await self._run_on_db_thread(lambda j=job: self._execute_write(j.fn))
                if not job.future.done():
                    job.future.set_result(result)
            except Exception as exc:  # noqa: BLE001
                msg = sanitize_error_message(str(exc), secrets=self._secrets_to_redact)
                if job is not None and not job.future.done():
                    job.future.set_result(StorageResult(ok=False, error=msg))
            finally:
                self._write_queue.task_done()

    def _execute_write(
        self, fn: Callable[[sqlite3.Connection], StorageResult]
    ) -> StorageResult:
        """Run one transactional write inside the single DB connection."""
        if self._conn is None:
            return StorageResult(ok=False, error="SQLite connection is closed.")
        try:
            res = fn(self._conn)
            self._conn.commit()
            return res
        except sqlite3.Error as exc:
            try:
                self._conn.rollback()
            except sqlite3.Error:
                pass
            msg = sanitize_error_message(str(exc), secrets=self._secrets_to_redact)
            logger.error("SQLite write error: %s", msg)
            return StorageResult(ok=False, error=msg)

    async def _enqueue_write(
        self, fn: Callable[[sqlite3.Connection], StorageResult]
    ) -> StorageResult:
        """Submit a write job to the serialized writer queue with bounded timeout."""
        if not self._initialized or self._closed or self._closing or self._write_queue is None:
            return StorageResult(ok=False, error="SQLite storage is closing or not initialized.")

        loop = asyncio.get_running_loop()
        future: asyncio.Future[StorageResult] = loop.create_future()
        job = _WriteJob(fn=fn, future=future)
        try:
            await asyncio.wait_for(
                self._write_queue.put(job),
                timeout=self._operation_timeout_seconds,
            )
            return await asyncio.wait_for(
                future,
                timeout=self._operation_timeout_seconds,
            )
        except asyncio.TimeoutError:
            msg = "SQLite write timed out."
            logger.error(msg)
            return StorageResult(ok=False, error=msg)
        except Exception as exc:  # noqa: BLE001
            msg = sanitize_error_message(str(exc), secrets=self._secrets_to_redact)
            logger.error("Failed to enqueue SQLite write: %s", msg)
            return StorageResult(ok=False, error=msg)

    async def start_session(
        self,
        *,
        session_id: str | None = None,
        mode: CallMode | str = CallMode.POST_ADMISSION,
        student_id: str | None = None,
        student_name: str | None = None,
        identity_verified: bool = False,
        wrong_person_detected: bool = False,
        started_at: str | None = None,
    ) -> StorageResult:
        """Create a new `call_sessions` row, withholding student identity unless verified."""
        sid = session_id or str(uuid.uuid4())
        mode_val = mode.value if isinstance(mode, CallMode) else str(mode)
        ts = started_at or utc_now_iso()

        # Privacy rule: unverified or wrong-person sessions must NEVER store student_id or student_name.
        allow_identity = bool(identity_verified) and not bool(wrong_person_detected)
        stored_student_id = student_id if allow_identity else None
        stored_student_name = student_name if allow_identity else None

        def _op(conn: sqlite3.Connection) -> StorageResult:
            conn.execute(
                """
                INSERT INTO call_sessions (
                    session_id, started_at, mode, student_id, student_name,
                    identity_verified, wrong_person_detected, session_outcome, completed_normally
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    sid,
                    ts,
                    mode_val,
                    stored_student_id,
                    stored_student_name,
                    1 if identity_verified else 0,
                    1 if wrong_person_detected else 0,
                    SessionOutcome.IN_PROGRESS.value,
                ),
            )
            return StorageResult(ok=True, session_id=sid, affected_rows=1)

        return await self._enqueue_write(_op)

    async def add_message(
        self,
        *,
        session_id: str,
        turn_number: int,
        speaker: Speaker | str,
        message_text: str,
        message_id: str | None = None,
        workflow_stage: str | None = None,
        response_source: str | None = None,
        interrupted: bool = False,
        privacy_blocked: bool = False,
        created_at: str | None = None,
    ) -> StorageResult:
        """Insert a transcript message using `message_id` as the idempotency key."""
        mid = message_id or str(uuid.uuid4())
        speaker_val = speaker.value if isinstance(speaker, Speaker) else str(speaker)
        ts = created_at or utc_now_iso()

        def _op(conn: sqlite3.Connection) -> StorageResult:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO transcript_messages (
                    message_id, session_id, turn_number, speaker, message_text,
                    workflow_stage, response_source, interrupted, privacy_blocked, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    session_id,
                    int(turn_number),
                    speaker_val,
                    message_text,
                    workflow_stage,
                    response_source,
                    1 if interrupted else 0,
                    1 if privacy_blocked else 0,
                    ts,
                ),
            )
            dedup = cur.rowcount == 0
            return StorageResult(
                ok=True,
                session_id=session_id,
                message_id=mid,
                deduplicated=dedup,
                affected_rows=cur.rowcount,
            )

        return await self._enqueue_write(_op)

    async def finalize_session(
        self,
        *,
        session_id: str,
        ended_at: str | None = None,
        duration_seconds: float | None = None,
        student_id: str | None = None,
        student_name: str | None = None,
        identity_verified: bool = False,
        wrong_person_detected: bool = False,
        final_stage: str | None = None,
        session_outcome: SessionOutcome | str = SessionOutcome.INCOMPLETE,
        completed_normally: bool = False,
        workflow_progress: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> StorageResult:
        """Finalize session outcome and redact student identity if unverified or wrong-person."""
        if duration_seconds is not None and duration_seconds < 0:
            return StorageResult(
                ok=False,
                session_id=session_id,
                error="duration_seconds must be >= 0.",
            )

        ts = ended_at or utc_now_iso()
        outcome_val = (
            session_outcome.value
            if isinstance(session_outcome, SessionOutcome)
            else str(session_outcome)
        )
        allow_identity = bool(identity_verified) and not bool(wrong_person_detected)
        stored_student_id = student_id if allow_identity else None
        stored_student_name = student_name if allow_identity else None
        progress_json = sanitize_workflow_progress(
            workflow_progress,
            identity_verified=identity_verified,
            wrong_person_detected=wrong_person_detected,
        )
        safe_error = sanitize_error_message(
            error_message, secrets=self._secrets_to_redact
        )

        def _op(conn: sqlite3.Connection) -> StorageResult:
            cur = conn.execute(
                """
                UPDATE call_sessions
                SET ended_at = ?,
                    duration_seconds = ?,
                    student_id = ?,
                    student_name = ?,
                    identity_verified = ?,
                    wrong_person_detected = ?,
                    final_stage = ?,
                    session_outcome = ?,
                    completed_normally = ?,
                    workflow_progress_json = ?,
                    error_message = ?
                WHERE session_id = ?
                """,
                (
                    ts,
                    duration_seconds,
                    stored_student_id,
                    stored_student_name,
                    1 if identity_verified else 0,
                    1 if wrong_person_detected else 0,
                    final_stage,
                    outcome_val,
                    1 if completed_normally else 0,
                    progress_json,
                    safe_error,
                    session_id,
                ),
            )
            return StorageResult(
                ok=cur.rowcount > 0,
                session_id=session_id,
                affected_rows=cur.rowcount,
                error=None if cur.rowcount > 0 else f"Session '{session_id}' not found.",
            )

        return await self._enqueue_write(_op)

    async def redact_session_identity(self, session_id: str) -> StorageResult:
        """Revoke student association on a session without deleting its transcript."""

        def _op(conn: sqlite3.Connection) -> StorageResult:
            cur = conn.execute(
                """
                UPDATE call_sessions
                SET student_name = NULL,
                    student_id = NULL,
                    identity_verified = 0,
                    wrong_person_detected = 1
                WHERE session_id = ?
                """,
                (session_id,),
            )
            return StorageResult(
                ok=cur.rowcount > 0,
                session_id=session_id,
                affected_rows=cur.rowcount,
                error=None if cur.rowcount > 0 else f"Session '{session_id}' not found.",
            )

        return await self._enqueue_write(_op)

    async def update_conversation_summary(
        self,
        session_id: str,
        conversation_summary: str | None,
    ) -> StorageResult:
        """Persist redacted post-call summary text onto `call_sessions.conversation_summary`."""
        cleaned = (
            sanitize_text_for_storage(
                conversation_summary,
                secrets=self._secrets_to_redact,
                max_length=2000,
            ).strip()
            if conversation_summary
            else ""
        )
        stored_value = cleaned or None

        def _op(conn: sqlite3.Connection) -> StorageResult:
            cur = conn.execute(
                """
                UPDATE call_sessions
                SET conversation_summary = ?
                WHERE session_id = ?
                """,
                (stored_value, session_id),
            )
            return StorageResult(
                ok=cur.rowcount > 0,
                session_id=session_id,
                affected_rows=cur.rowcount,
                error=None if cur.rowcount > 0 else f"Session '{session_id}' not found.",
            )

        return await self._enqueue_write(_op)

    async def get_session(self, session_id: str) -> CallSessionRecord | None:
        """Fetch a single session record by `session_id`, returning None on missing or error."""
        if not self._initialized or self._closed:
            return None

        def _read() -> CallSessionRecord | None:
            if self._conn is None:
                return None
            try:
                row = self._conn.execute(
                    "SELECT * FROM call_sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                return _row_to_session(row) if row is not None else None
            except sqlite3.Error as exc:
                logger.error("SQLite get_session error: %s", exc)
                return None

        res = await self._run_on_db_thread(_read)
        return res if isinstance(res, CallSessionRecord) else None

    async def get_messages(self, session_id: str) -> list[TranscriptMessageRecord]:
        """Fetch all transcript messages for `session_id` ordered by turn and creation time."""
        if not self._initialized or self._closed:
            return []

        def _read() -> list[TranscriptMessageRecord]:
            if self._conn is None:
                return []
            try:
                rows = self._conn.execute(
                    """
                    SELECT * FROM transcript_messages
                    WHERE session_id = ?
                    ORDER BY turn_number ASC, created_at ASC, rowid ASC
                    """,
                    (session_id,),
                ).fetchall()
                return [_row_to_message(r) for r in rows]
            except sqlite3.Error as exc:
                logger.error("SQLite get_messages error: %s", exc)
                return []

        res = await self._run_on_db_thread(_read)
        return res if isinstance(res, list) else []

    async def list_sessions(
        self,
        *,
        student_id: str | None = None,
        session_outcome: SessionOutcome | str | None = None,
        started_after: str | None = None,
        started_before: str | None = None,
        identity_verified: bool | None = None,
        wrong_person_detected: bool | None = None,
        mode: CallMode | str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[CallSessionRecord]:
        """List stored sessions with optional filtering and pagination, ordered newest first."""
        if not self._initialized or self._closed:
            return []

        where_sql, params = _build_session_where_clause(
            student_id=student_id,
            session_outcome=session_outcome,
            started_after=started_after,
            started_before=started_before,
            identity_verified=identity_verified,
            wrong_person_detected=wrong_person_detected,
            mode=mode,
        )
        bounded_limit = max(1, min(int(limit), 1000))
        bounded_offset = max(0, int(offset))
        sql = f"SELECT * FROM call_sessions {where_sql} ORDER BY started_at DESC, rowid DESC LIMIT ? OFFSET ?"
        params.extend([bounded_limit, bounded_offset])

        def _read() -> list[CallSessionRecord]:
            if self._conn is None:
                return []
            try:
                rows = self._conn.execute(sql, tuple(params)).fetchall()
                return [_row_to_session(r) for r in rows]
            except sqlite3.Error as exc:
                logger.error("SQLite list_sessions error: %s", exc)
                return []

        res = await self._run_on_db_thread(_read)
        return res if isinstance(res, list) else []

    async def get_aggregate_report(
        self,
        *,
        started_after: str | None = None,
        started_before: str | None = None,
        session_outcome: SessionOutcome | str | None = None,
        identity_verified: bool | None = None,
        mode: CallMode | str | None = None,
    ) -> CallReport:
        """Compute aggregate call analytics directly via parameterized SQL queries."""
        empty_report = CallReport(
            total_calls=0,
            completed_calls=0,
            incomplete_calls=0,
            failed_calls=0,
            interrupted_calls=0,
            average_duration_seconds=None,
            identity_verified_calls=0,
            wrong_person_calls=0,
            calls_by_stage={},
            calls_by_outcome={},
            calls_by_date={},
        )
        if not self._initialized or self._closed:
            return empty_report

        where_sql, params = _build_session_where_clause(
            session_outcome=session_outcome,
            started_after=started_after,
            started_before=started_before,
            identity_verified=identity_verified,
            mode=mode,
        )
        param_tuple = tuple(params)

        def _read() -> CallReport:
            if self._conn is None:
                return empty_report
            try:
                summary_row = self._conn.execute(
                    f"""
                    SELECT
                        COUNT(*) AS total_calls,
                        COALESCE(SUM(CASE WHEN completed_normally = 1 THEN 1 ELSE 0 END), 0) AS completed_calls,
                        COALESCE(SUM(CASE WHEN session_outcome = 'incomplete' THEN 1 ELSE 0 END), 0) AS incomplete_calls,
                        COALESCE(SUM(CASE WHEN session_outcome = 'error' THEN 1 ELSE 0 END), 0) AS failed_calls,
                        COALESCE(SUM(CASE WHEN session_outcome = 'interrupted' THEN 1 ELSE 0 END), 0) AS interrupted_calls,
                        AVG(duration_seconds) AS avg_duration,
                        COALESCE(SUM(CASE WHEN identity_verified = 1 AND wrong_person_detected = 0 THEN 1 ELSE 0 END), 0) AS verified_calls,
                        COALESCE(SUM(CASE WHEN wrong_person_detected = 1 THEN 1 ELSE 0 END), 0) AS wrong_person_calls
                    FROM call_sessions
                    {where_sql}
                    """,
                    param_tuple,
                ).fetchone()

                stage_rows = self._conn.execute(
                    f"""
                    SELECT COALESCE(final_stage, 'none') AS stage_key, COUNT(*) AS cnt
                    FROM call_sessions
                    {where_sql}
                    GROUP BY stage_key
                    ORDER BY stage_key ASC
                    """,
                    param_tuple,
                ).fetchall()

                outcome_rows = self._conn.execute(
                    f"""
                    SELECT session_outcome AS outcome_key, COUNT(*) AS cnt
                    FROM call_sessions
                    {where_sql}
                    GROUP BY outcome_key
                    ORDER BY outcome_key ASC
                    """,
                    param_tuple,
                ).fetchall()

                date_rows = self._conn.execute(
                    f"""
                    SELECT substr(started_at, 1, 10) AS date_key, COUNT(*) AS cnt
                    FROM call_sessions
                    {where_sql}
                    GROUP BY date_key
                    ORDER BY date_key ASC
                    """,
                    param_tuple,
                ).fetchall()

                avg_dur = summary_row["avg_duration"] if summary_row is not None else None
                return CallReport(
                    total_calls=int(summary_row["total_calls"]) if summary_row else 0,
                    completed_calls=int(summary_row["completed_calls"]) if summary_row else 0,
                    incomplete_calls=int(summary_row["incomplete_calls"]) if summary_row else 0,
                    failed_calls=int(summary_row["failed_calls"]) if summary_row else 0,
                    interrupted_calls=int(summary_row["interrupted_calls"]) if summary_row else 0,
                    average_duration_seconds=(float(avg_dur) if avg_dur is not None else None),
                    identity_verified_calls=int(summary_row["verified_calls"]) if summary_row else 0,
                    wrong_person_calls=int(summary_row["wrong_person_calls"]) if summary_row else 0,
                    calls_by_stage={str(r["stage_key"]): int(r["cnt"]) for r in stage_rows},
                    calls_by_outcome={str(r["outcome_key"]): int(r["cnt"]) for r in outcome_rows},
                    calls_by_date={str(r["date_key"]): int(r["cnt"]) for r in date_rows},
                )
            except sqlite3.Error as exc:
                logger.error("SQLite get_aggregate_report error: %s", exc)
                return empty_report

        res = await self._run_on_db_thread(_read)
        return res if isinstance(res, CallReport) else empty_report

    async def delete_session(self, session_id: str) -> StorageResult:
        """Delete a session and cascade-delete its transcript messages."""

        def _op(conn: sqlite3.Connection) -> StorageResult:
            cur = conn.execute(
                "DELETE FROM call_sessions WHERE session_id = ?",
                (session_id,),
            )
            return StorageResult(
                ok=cur.rowcount > 0,
                session_id=session_id,
                affected_rows=cur.rowcount,
                error=None if cur.rowcount > 0 else f"Session '{session_id}' not found.",
            )

        return await self._enqueue_write(_op)

    async def purge_older_than(self, days: int) -> StorageResult:
        """Delete sessions (and cascaded messages) started strictly older than `days` days."""
        if days < 0:
            return StorageResult(ok=False, error="Retention days must be >= 0.")
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat().replace(
            "+00:00", "Z"
        )

        def _op(conn: sqlite3.Connection) -> StorageResult:
            cur = conn.execute(
                "DELETE FROM call_sessions WHERE started_at < ?",
                (cutoff,),
            )
            return StorageResult(ok=True, affected_rows=cur.rowcount)

        return await self._enqueue_write(_op)

    async def close(self, *, timeout: float | None = None) -> None:
        """Flush pending queued writes cleanly and close the single SQLite connection."""
        if self._closed:
            return

        wait_s = self._operation_timeout_seconds if timeout is None else max(0.2, timeout)
        if self._closing:
            if self._close_event is not None:
                try:
                    await asyncio.wait_for(self._close_event.wait(), timeout=wait_s)
                except asyncio.TimeoutError:
                    logger.warning("Timed out waiting for concurrent SQLite close() to finish.")
            return

        # Reject new writes immediately while preserving FIFO flush for already-queued jobs.
        self._closing = True
        if self._close_event is None:
            self._close_event = asyncio.Event()
        else:
            self._close_event.clear()

        try:
            if self._write_queue is not None and self._writer_task is not None:
                try:
                    await asyncio.wait_for(self._write_queue.put(None), timeout=wait_s)
                    await asyncio.wait_for(self._writer_task, timeout=wait_s)
                except asyncio.TimeoutError:
                    logger.warning("Timed out flushing SQLite write queue during close.")
                    self._writer_task.cancel()
                    await asyncio.gather(self._writer_task, return_exceptions=True)

            if self._executor is not None and self._conn is not None:
                def _close_conn() -> None:
                    if self._conn is not None:
                        try:
                            self._conn.close()
                        except sqlite3.Error:
                            pass
                        self._conn = None

                await self._run_on_db_thread(_close_conn)

            await self._shutdown_executor(timeout=wait_s)
        finally:
            self._closed = True
            self._initialized = False
            self._closing = False
            if self._close_event is not None:
                self._close_event.set()

    async def _shutdown_executor(self, *, timeout: float = 5.0) -> None:
        if self._executor is not None:
            executor = self._executor
            self._executor = None
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=False),
                    timeout=max(0.2, timeout),
                )
            except asyncio.TimeoutError:
                logger.warning("Timed out shutting down SQLite executor; forcing non-blocking shutdown.")
                executor.shutdown(wait=False, cancel_futures=True)


def _normalize_end_bound(date_or_iso: str) -> str:
    """Expand YYYY-MM-DD end dates to inclusive end-of-day UTC timestamp."""
    cleaned = date_or_iso.strip()
    if len(cleaned) == 10 and cleaned[4] == "-" and cleaned[7] == "-":
        return f"{cleaned}T23:59:59.999999Z"
    return cleaned


def _build_session_where_clause(
    *,
    student_id: str | None = None,
    session_outcome: SessionOutcome | str | None = None,
    started_after: str | None = None,
    started_before: str | None = None,
    identity_verified: bool | None = None,
    wrong_person_detected: bool | None = None,
    mode: CallMode | str | None = None,
) -> tuple[str, list[Any]]:
    """Build parameterized WHERE clause and bind values for session queries."""
    clauses: list[str] = []
    params: list[Any] = []
    if student_id is not None:
        # Privacy rule: student_id queries only match verified, non-wrong-person sessions.
        clauses.append("student_id = ? AND identity_verified = 1 AND wrong_person_detected = 0")
        params.append(student_id)
    if session_outcome is not None:
        outcome_val = (
            session_outcome.value
            if isinstance(session_outcome, SessionOutcome)
            else str(session_outcome)
        )
        clauses.append("session_outcome = ?")
        params.append(outcome_val)
    if started_after is not None:
        clauses.append("started_at >= ?")
        params.append(started_after.strip())
    if started_before is not None:
        clauses.append("started_at <= ?")
        params.append(_normalize_end_bound(started_before))
    if identity_verified is True:
        clauses.append("identity_verified = 1 AND wrong_person_detected = 0")
    elif identity_verified is False:
        clauses.append("(identity_verified = 0 OR wrong_person_detected = 1)")
    if wrong_person_detected is not None:
        clauses.append("wrong_person_detected = ?")
        params.append(1 if wrong_person_detected else 0)
    if mode is not None:
        mode_val = mode.value if isinstance(mode, CallMode) else str(mode)
        clauses.append("mode = ?")
        params.append(mode_val)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def _row_to_session(row: sqlite3.Row) -> CallSessionRecord:
    return CallSessionRecord(
        session_id=str(row["session_id"]),
        started_at=str(row["started_at"]),
        ended_at=row["ended_at"],
        duration_seconds=row["duration_seconds"],
        mode=str(row["mode"]),
        student_id=row["student_id"],
        student_name=row["student_name"],
        identity_verified=bool(row["identity_verified"]),
        wrong_person_detected=bool(row["wrong_person_detected"]),
        final_stage=row["final_stage"],
        session_outcome=str(row["session_outcome"]),
        completed_normally=bool(row["completed_normally"]),
        workflow_progress_json=row["workflow_progress_json"],
        conversation_summary=row["conversation_summary"],
        error_message=row["error_message"],
    )


def _row_to_message(row: sqlite3.Row) -> TranscriptMessageRecord:
    return TranscriptMessageRecord(
        message_id=str(row["message_id"]),
        session_id=str(row["session_id"]),
        turn_number=int(row["turn_number"]),
        speaker=str(row["speaker"]),
        message_text=str(row["message_text"]),
        workflow_stage=row["workflow_stage"],
        response_source=row["response_source"],
        interrupted=bool(row["interrupted"]),
        privacy_blocked=bool(row["privacy_blocked"]),
        created_at=str(row["created_at"]),
    )
