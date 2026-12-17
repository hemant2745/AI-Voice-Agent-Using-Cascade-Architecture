"""Typed models and privacy-safe sanitization helpers for Phase 7 SQLite storage."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class CallMode(str, Enum):
    """Supported call execution modes."""

    POST_ADMISSION = "post_admission"
    GENERAL = "general"


class SessionOutcome(str, Enum):
    """Lifecycle outcome values for a persisted call session."""

    IN_PROGRESS = "in_progress"
    COMPLETED_VERIFIED = "completed_verified"
    CLOSED_WRONG_PERSON = "closed_wrong_person"
    INTERRUPTED = "interrupted"
    ERROR = "error"
    INCOMPLETE = "incomplete"


class Speaker(str, Enum):
    """Allowed speaker identifiers for transcript messages."""

    STUDENT = "student"
    SARA = "sara"


_CREDENTIAL_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{12,}\b"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{10,}\b"),
    re.compile(
        r"(?i)\b(?:api[-_]?key|authorization|auth[-_]?token|password|passwd|otp|cvv|pin)\s*[:=]\s*['\"]?[^\s'\";,]+['\"]?"
    ),
)

_CARD_NUMBER_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_AADHAAR_RE = re.compile(
    r"(?<![0-9a-fA-F-])\d{4}(?:[\s-]\d{4}){2}(?![0-9a-fA-F-])|(?<![0-9a-fA-F-])\d{12}(?![0-9a-fA-F-])"
)
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_SPOKEN_OTP_RE = re.compile(
    r"(?i)\b(?:otp|pin|passcode|password|cvv)\s+(?:is|hai|h|number|no\.?)?\s*[:=-]?\s*[A-Za-z0-9]{4,12}\b"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]*|0[\s-]*)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")

_DISALLOWED_PROGRESS_KEYS = frozenset(
    {
        "student_id",
        "student_name",
        "full_name",
        "university_name",
        "program_name",
        "specialization",
        "counselor_name",
        "mentor",
        "documents",
        "cv_kit",
        "subsidy",
        "contact",
        "phone",
        "email",
        "registered_phone",
        "registered_email",
        "pending_phone_correction",
        "pending_email_correction",
        "callback_time",
        "api_key",
        "token",
        "password",
    }
)


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sanitize_error_message(
    raw_error: str | None,
    *,
    secrets: tuple[str, ...] = (),
    max_length: int = 500,
) -> str | None:
    """Redact credentials, API keys, and sensitive tokens from persisted error text."""
    if raw_error is None:
        return None
    cleaned = str(raw_error).strip()
    if not cleaned:
        return None

    for secret in secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "[REDACTED]")

    for pattern in _CREDENTIAL_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)

    if len(cleaned) > max_length:
        cleaned = cleaned[: max_length - 3].rstrip() + "..."
    return cleaned


def sanitize_text_for_storage(
    text: str | None,
    *,
    secrets: tuple[str, ...] = (),
    max_length: int = 2000,
) -> str:
    """Redact credentials, OTPs, passwords, card numbers, Aadhaar, PAN, emails, and phones."""
    if text is None:
        return ""
    cleaned = sanitize_error_message(text, secrets=secrets, max_length=max_length) or ""
    cleaned = _CARD_NUMBER_RE.sub("[REDACTED_CARD]", cleaned)
    cleaned = _AADHAAR_RE.sub("[REDACTED_AADHAAR]", cleaned)
    cleaned = _PAN_RE.sub("[REDACTED_PAN]", cleaned)
    cleaned = _SPOKEN_OTP_RE.sub("[REDACTED_OTP]", cleaned)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    return _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)


def sanitize_transcript_for_log(
    text: str | None,
    *,
    secrets: tuple[str, ...] = (),
    sensitive_values: tuple[str, ...] = (),
    max_length: int = 2000,
) -> str:
    """Mask PII, known caller/student identifiers, and secrets before writing transcript logs."""
    cleaned = sanitize_text_for_storage(text, secrets=secrets, max_length=max_length)
    if not cleaned or not sensitive_values:
        return cleaned
    # Replace longest values first so full names mask before first-name fragments.
    ordered = sorted(
        {v.strip() for v in sensitive_values if isinstance(v, str) and len(v.strip()) > 2},
        key=len,
        reverse=True,
    )
    for val in ordered:
        pattern = (
            rf"(?<!\w){re.escape(val)}(?!\w)"
            if val[0].isalnum() and val[-1].isalnum()
            else re.escape(val)
        )
        cleaned = re.sub(pattern, "[REDACTED_PII]", cleaned, flags=re.IGNORECASE)
    return cleaned


def sanitize_workflow_progress(
    progress: dict[str, Any] | None,
    *,
    identity_verified: bool,
    wrong_person_detected: bool,
) -> str | None:
    """Serialize privacy-safe workflow progress metadata to JSON."""
    if progress is None:
        return None

    if not identity_verified or wrong_person_detected:
        minimal = {
            "stage": progress.get("stage"),
            "identity_verified": False,
            "wrong_person_detected": bool(wrong_person_detected),
            "call_closed": bool(progress.get("call_closed", False)),
        }
        return json.dumps(minimal, ensure_ascii=False)

    filtered: dict[str, Any] = {}
    for key, val in progress.items():
        if key.lower() in _DISALLOWED_PROGRESS_KEYS:
            continue
        filtered[key] = val
    return json.dumps(filtered, ensure_ascii=False)


@dataclass(frozen=True)
class CallSessionRecord:
    """Persisted call session metadata row."""

    session_id: str
    started_at: str
    ended_at: str | None
    duration_seconds: float | None
    mode: str
    student_id: str | None
    student_name: str | None
    identity_verified: bool
    wrong_person_detected: bool
    final_stage: str | None
    session_outcome: str
    completed_normally: bool
    workflow_progress_json: str | None
    conversation_summary: str | None
    error_message: str | None


@dataclass(frozen=True)
class TranscriptMessageRecord:
    """Persisted single transcript message row."""

    message_id: str
    session_id: str
    turn_number: int
    speaker: str
    message_text: str
    workflow_stage: str | None
    response_source: str | None
    interrupted: bool
    privacy_blocked: bool
    created_at: str


@dataclass(frozen=True)
class StorageResult:
    """Explicit outcome of an asynchronous storage operation."""

    ok: bool
    session_id: str | None = None
    message_id: str | None = None
    deduplicated: bool = False
    affected_rows: int = 0
    error: str | None = None


@dataclass(frozen=True)
class CallReport:
    """Aggregate call analytics computed from persisted call_sessions."""

    total_calls: int
    completed_calls: int
    incomplete_calls: int
    failed_calls: int
    interrupted_calls: int
    average_duration_seconds: float | None
    identity_verified_calls: int
    wrong_person_calls: int
    calls_by_stage: dict[str, int]
    calls_by_outcome: dict[str, int]
    calls_by_date: dict[str, int]
