"""Privacy-safe call reporting, terminal formatting, and JSON/CSV export helpers."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from storage.models import (
    CallReport,
    CallSessionRecord,
    TranscriptMessageRecord,
    sanitize_error_message,
    sanitize_text_for_storage,
    sanitize_workflow_progress,
    utc_now_iso,
)

DEFAULT_EXPORT_DIR = Path(__file__).resolve().parent.parent / "exports"

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_export_filename(name: str, *, default_stem: str = "export") -> str:
    """Sanitize a filename stem/name to prevent path traversal and invalid characters."""
    base = Path(name).name.strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        return default_stem
    return cleaned


def resolve_export_path(
    export_dir: Path | str,
    filename: str,
    *,
    overwrite: bool = False,
) -> Path:
    """Return a safe, non-clobbering path inside `export_dir` unless `overwrite=True`."""
    target_dir = Path(export_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_export_filename(filename)
    candidate = target_dir / safe_name
    if overwrite or not candidate.exists():
        return candidate

    stem = candidate.stem
    suffix = candidate.suffix
    counter = 1
    while True:
        numbered = target_dir / f"{stem}_{counter}{suffix}"
        if not numbered.exists():
            return numbered
        counter += 1


def _safe_parse_progress(
    session: CallSessionRecord,
) -> dict[str, Any] | None:
    if not session.workflow_progress_json:
        return None
    try:
        parsed = json.loads(session.workflow_progress_json)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    sanitized_json = sanitize_workflow_progress(
        parsed,
        identity_verified=session.identity_verified,
        wrong_person_detected=session.wrong_person_detected,
    )
    if not sanitized_json:
        return None
    try:
        res = json.loads(sanitized_json)
        return res if isinstance(res, dict) else None
    except json.JSONDecodeError:
        return None


def session_to_export_dict(
    session: CallSessionRecord,
    *,
    secrets_to_redact: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Convert a CallSessionRecord to a privacy-filtered dictionary."""
    allow_identity = bool(session.identity_verified) and not bool(
        session.wrong_person_detected
    )
    return {
        "session_id": session.session_id,
        "started_at": session.started_at,
        "ended_at": session.ended_at,
        "duration_seconds": session.duration_seconds,
        "mode": session.mode,
        "student_id": session.student_id if allow_identity else None,
        "student_name": session.student_name if allow_identity else None,
        "identity_verified": bool(session.identity_verified)
        and not bool(session.wrong_person_detected),
        "wrong_person_detected": bool(session.wrong_person_detected),
        "final_stage": session.final_stage,
        "session_outcome": session.session_outcome,
        "completed_normally": bool(session.completed_normally),
        "workflow_progress": _safe_parse_progress(session),
        "conversation_summary": (
            sanitize_text_for_storage(
                session.conversation_summary, secrets=secrets_to_redact
            )
            if session.conversation_summary
            else None
        ),
        "error_message": sanitize_error_message(
            session.error_message, secrets=secrets_to_redact
        ),
    }


def message_to_export_dict(
    msg: TranscriptMessageRecord,
    *,
    secrets_to_redact: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Convert a TranscriptMessageRecord to a sanitized dictionary."""
    return {
        "message_id": msg.message_id,
        "session_id": msg.session_id,
        "turn_number": msg.turn_number,
        "speaker": msg.speaker,
        "message_text": sanitize_text_for_storage(
            msg.message_text, secrets=secrets_to_redact
        ),
        "workflow_stage": msg.workflow_stage,
        "response_source": msg.response_source,
        "interrupted": bool(msg.interrupted),
        "privacy_blocked": bool(msg.privacy_blocked),
        "created_at": msg.created_at,
    }


def export_session_json(
    session: CallSessionRecord,
    messages: Sequence[TranscriptMessageRecord],
    *,
    export_dir: Path | str = DEFAULT_EXPORT_DIR,
    filename: str | None = None,
    secrets_to_redact: tuple[str, ...] = (),
    overwrite: bool = False,
) -> Path:
    """Export one call session and its chronological transcript as UTF-8 JSON."""
    safe_sid = sanitize_export_filename(session.session_id, default_stem="session")
    target_name = filename or f"call_{safe_sid}.json"
    out_path = resolve_export_path(export_dir, target_name, overwrite=overwrite)
    payload = {
        "exported_at": utc_now_iso(),
        "session": session_to_export_dict(
            session, secrets_to_redact=secrets_to_redact
        ),
        "transcript": [
            message_to_export_dict(m, secrets_to_redact=secrets_to_redact)
            for m in messages
        ],
    }
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path


def export_sessions_json(
    sessions_with_messages: Sequence[
        tuple[CallSessionRecord, Sequence[TranscriptMessageRecord]]
    ],
    *,
    export_dir: Path | str = DEFAULT_EXPORT_DIR,
    filename: str | None = None,
    secrets_to_redact: tuple[str, ...] = (),
    overwrite: bool = False,
) -> Path:
    """Export multiple call sessions with their transcripts as UTF-8 JSON."""
    target_name = filename or "calls_export.json"
    out_path = resolve_export_path(export_dir, target_name, overwrite=overwrite)
    payload = {
        "exported_at": utc_now_iso(),
        "total_sessions": len(sessions_with_messages),
        "sessions": [
            {
                "session": session_to_export_dict(
                    sess, secrets_to_redact=secrets_to_redact
                ),
                "transcript": [
                    message_to_export_dict(m, secrets_to_redact=secrets_to_redact)
                    for m in msgs
                ],
            }
            for sess, msgs in sessions_with_messages
        ],
    }
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path


def export_report_json(
    report: CallReport,
    sessions: Sequence[CallSessionRecord] = (),
    *,
    export_dir: Path | str = DEFAULT_EXPORT_DIR,
    filename: str | None = None,
    secrets_to_redact: tuple[str, ...] = (),
    overwrite: bool = False,
) -> Path:
    """Export an aggregate call report (plus matching session summaries) as UTF-8 JSON."""
    target_name = filename or "call_report.json"
    out_path = resolve_export_path(export_dir, target_name, overwrite=overwrite)
    payload = {
        "exported_at": utc_now_iso(),
        "report": {
            "total_calls": report.total_calls,
            "completed_calls": report.completed_calls,
            "incomplete_calls": report.incomplete_calls,
            "failed_calls": report.failed_calls,
            "interrupted_calls": report.interrupted_calls,
            "average_duration_seconds": (
                round(report.average_duration_seconds, 2)
                if report.average_duration_seconds is not None
                else None
            ),
            "identity_verified_calls": report.identity_verified_calls,
            "wrong_person_calls": report.wrong_person_calls,
            "calls_by_stage": dict(report.calls_by_stage),
            "calls_by_outcome": dict(report.calls_by_outcome),
            "calls_by_date": dict(report.calls_by_date),
        },
        "sessions": [
            session_to_export_dict(s, secrets_to_redact=secrets_to_redact)
            for s in sessions
        ],
    }
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path


_CALL_CSV_FIELDS = [
    "session_id",
    "started_at",
    "ended_at",
    "duration_seconds",
    "mode",
    "student_id",
    "student_name",
    "identity_verified",
    "wrong_person_detected",
    "final_stage",
    "session_outcome",
    "completed_normally",
    "error_message",
]

_TRANSCRIPT_CSV_FIELDS = [
    "session_id",
    "turn_number",
    "speaker",
    "message_text",
    "workflow_stage",
    "response_source",
    "interrupted",
    "privacy_blocked",
    "created_at",
    "message_id",
]


def export_calls_csv(
    sessions: Sequence[CallSessionRecord],
    *,
    export_dir: Path | str = DEFAULT_EXPORT_DIR,
    filename: str | None = None,
    secrets_to_redact: tuple[str, ...] = (),
    overwrite: bool = False,
) -> Path:
    """Export call-level session records as UTF-8 CSV with privacy filtering."""
    target_name = filename or "call_report.csv"
    out_path = resolve_export_path(export_dir, target_name, overwrite=overwrite)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CALL_CSV_FIELDS)
        writer.writeheader()
        for sess in sessions:
            safe = session_to_export_dict(sess, secrets_to_redact=secrets_to_redact)
            writer.writerow({k: safe.get(k) for k in _CALL_CSV_FIELDS})
    return out_path


def export_transcripts_csv(
    sessions_with_messages: Sequence[
        tuple[CallSessionRecord, Sequence[TranscriptMessageRecord]]
    ],
    *,
    export_dir: Path | str = DEFAULT_EXPORT_DIR,
    filename: str | None = None,
    secrets_to_redact: tuple[str, ...] = (),
    overwrite: bool = False,
) -> Path:
    """Export transcript-level messages as UTF-8 CSV with proper escaping and redaction."""
    target_name = filename or "transcript_export.csv"
    out_path = resolve_export_path(export_dir, target_name, overwrite=overwrite)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_TRANSCRIPT_CSV_FIELDS)
        writer.writeheader()
        for _sess, msgs in sessions_with_messages:
            for msg in msgs:
                safe = message_to_export_dict(msg, secrets_to_redact=secrets_to_redact)
                writer.writerow({k: safe.get(k) for k in _TRANSCRIPT_CSV_FIELDS})
    return out_path


def format_calls_table(sessions: Sequence[CallSessionRecord]) -> str:
    """Format call sessions into a readable terminal summary."""
    if not sessions:
        return "No call sessions found."

    lines = [
        f"Call Sessions ({len(sessions)} shown):",
        "-" * 96,
        f"{'SESSION_ID':<36}  {'STARTED_AT':<20}  {'MODE':<14}  {'OUTCOME':<20}  {'VERIFIED':<8}  {'DUR(s)':>6}",
        "-" * 96,
    ]
    for s in sessions:
        verified = "yes" if (s.identity_verified and not s.wrong_person_detected) else "no"
        dur = f"{s.duration_seconds:.1f}" if s.duration_seconds is not None else "-"
        started = s.started_at[:19].replace("T", " ")
        lines.append(
            f"{s.session_id:<36}  {started:<20}  {s.mode:<14}  {s.session_outcome:<20}  {verified:<8}  {dur:>6}"
        )
    return "\n".join(lines)


def format_call_detail(
    session: CallSessionRecord,
    messages: Sequence[TranscriptMessageRecord],
    *,
    secrets_to_redact: tuple[str, ...] = (),
) -> str:
    """Format a single call session and its chronological transcript for terminal display."""
    safe = session_to_export_dict(session, secrets_to_redact=secrets_to_redact)
    dur = (
        f"{safe['duration_seconds']:.2f}s"
        if safe["duration_seconds"] is not None
        else "N/A"
    )
    lines = [
        f"Session ID       : {safe['session_id']}",
        f"Started At       : {safe['started_at']}",
        f"Ended At         : {safe['ended_at'] or 'N/A'}",
        f"Duration         : {dur}",
        f"Mode             : {safe['mode']}",
        f"Outcome          : {safe['session_outcome']} (completed_normally={safe['completed_normally']})",
        f"Final Stage      : {safe['final_stage'] or 'N/A'}",
        f"Identity Verified: {safe['identity_verified']} (wrong_person={safe['wrong_person_detected']})",
        f"Student ID       : {safe['student_id'] or '[REDACTED/UNVERIFIED]'}",
        f"Student Name     : {safe['student_name'] or '[REDACTED/UNVERIFIED]'}",
    ]
    if safe["conversation_summary"]:
        lines.append(f"Summary          : {safe['conversation_summary']}")
    if safe["error_message"]:
        lines.append(f"Error            : {safe['error_message']}")
    lines.append("")
    lines.append(f"Transcript ({len(messages)} message(s)):")
    lines.append("-" * 72)
    if not messages:
        lines.append("(No transcript messages recorded)")
    else:
        for msg in messages:
            safe_msg = message_to_export_dict(msg, secrets_to_redact=secrets_to_redact)
            flags: list[str] = []
            if safe_msg["response_source"]:
                flags.append(str(safe_msg["response_source"]))
            if safe_msg["workflow_stage"]:
                flags.append(str(safe_msg["workflow_stage"]))
            if safe_msg["interrupted"]:
                flags.append("INTERRUPTED")
            if safe_msg["privacy_blocked"]:
                flags.append("PRIVACY_BLOCKED")
            tag = f" [{' | '.join(flags)}]" if flags else ""
            lines.append(
                f"[Turn {safe_msg['turn_number']:03d}] {safe_msg['speaker'].upper()}{tag}: {safe_msg['message_text']}"
            )
    return "\n".join(lines)


def format_call_report(report: CallReport) -> str:
    """Format an aggregate CallReport for terminal display."""
    avg_str = (
        f"{report.average_duration_seconds:.2f}s"
        if report.average_duration_seconds is not None
        else "N/A"
    )
    lines = [
        "===============================================",
        "         SARA CALL ANALYTICS REPORT",
        "===============================================",
        f"Total Calls             : {report.total_calls}",
        f"Completed Calls         : {report.completed_calls}",
        f"Incomplete Calls        : {report.incomplete_calls}",
        f"Failed Calls (Error)    : {report.failed_calls}",
        f"Interrupted Calls       : {report.interrupted_calls}",
        f"Average Duration        : {avg_str}",
        f"Identity-Verified Calls : {report.identity_verified_calls}",
        f"Wrong-Person Calls      : {report.wrong_person_calls}",
        "",
        "Calls by Outcome:",
    ]
    if report.calls_by_outcome:
        for k, v in report.calls_by_outcome.items():
            lines.append(f"  - {k}: {v}")
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append("Calls by Workflow Stage:")
    if report.calls_by_stage:
        for k, v in report.calls_by_stage.items():
            lines.append(f"  - {k}: {v}")
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append("Calls by Date (UTC):")
    if report.calls_by_date:
        for k, v in report.calls_by_date.items():
            lines.append(f"  - {k}: {v}")
    else:
        lines.append("  (none)")

    return "\n".join(lines)
