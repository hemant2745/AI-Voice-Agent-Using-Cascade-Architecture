"""Reusable post-call summary models, strict JSON validation, and deterministic fallbacks."""

from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from config.settings import BASE_DIR
from engine.prompt_loader import load_agent_prompt
from llm.models import LLMRequest, LLMResponse
from storage.models import sanitize_text_for_storage, utc_now_iso
from storage.reporting import (
    DEFAULT_EXPORT_DIR,
    resolve_export_path,
    sanitize_export_filename,
)

PRE_COUNSELLING_AGENT_ID = "sara_pre_counselling"
POST_ADMISSION_AGENT_IDS = frozenset({"sara_post_admission", "sara"})

PRE_COUNSELLING_SUMMARY_PROMPT_PATH = Path("prompts/pre_counselling_summary_prompt.txt")
POST_ADMISSION_SUMMARY_PROMPT_PATH = Path("prompts/post_admission_summary_prompt.txt")
_DEFAULT_PRE_COUNSELLING_SUMMARY_PROMPT = (
    "You are generating a concise, factual, structured post-call JSON summary for a "
    "College Vidya Pre-Counselling voice call handled by Sara.\n\n"
    "RULES:\n"
    "1. Return valid JSON ONLY.\n"
    "2. Use ONLY information explicitly present in the authorized conversation transcript.\n"
    "3. When identity_verified is false, identity_status MUST remain \"unverified\" unless "
    "wrong_person applies; never use phrases like \"confirmed his identity\", "
    "\"confirmed her identity\", \"identity was verified\", \"verified student\", or "
    "\"successfully verified the caller\" (e.g., use neutral self-identification wording; "
    "non-identity phrases like \"The caller confirmed interest in MBA.\" are allowed).\n"
    "4. Required JSON keys: conversation_summary, key_points, follow_up_required, "
    "follow_up_details, pre_counselling (identity_status, course_discussed, interest_status, "
    "questions_or_info_requested, assigned_counsellor, preferred_callback_time, "
    "not_interested_reason, call_outcome)."
)

VALID_IDENTITY_STATUSES = frozenset({"verified", "wrong_person", "unverified", "unknown"})
VALID_INTEREST_STATUSES = frozenset({"interested", "not_interested", "unsure", "unknown"})
VALID_SUMMARY_SOURCES = frozenset({"llm", "deterministic_fallback", "privacy_redacted"})
VALID_SUMMARY_SCHEMAS = frozenset({"generic", "post_admission", "pre_counselling"})

_ENVELOPE_LLM_REQUIRED_KEYS = frozenset(
    {
        "conversation_summary",
        "key_points",
        "follow_up_required",
        "follow_up_details",
    }
)
_PRE_COUNSELLING_KEYS = frozenset(
    {
        "identity_status",
        "course_discussed",
        "interest_status",
        "questions_or_info_requested",
        "assigned_counsellor",
        "preferred_callback_time",
        "not_interested_reason",
        "call_outcome",
    }
)
_POST_ADMISSION_KEYS = frozenset(
    {
        "identity_status",
        "university_name",
        "program_name",
        "onboarding_progress",
        "documents_discussed",
        "documents_pending",
        "mentor_details",
        "student_feedback",
        "issues_or_concerns",
        "next_action",
    }
)


class SummaryValidationError(ValueError):
    """Raised when an LLM-produced or serialized post-call summary is invalid."""


@dataclass(frozen=True)
class SummaryMessage:
    """Authorized transcript message passed to the summary generator."""

    speaker: str
    text: str
    turn_number: int = 0
    workflow_stage: str | None = None
    interrupted: bool = False
    privacy_blocked: bool = False


@dataclass(frozen=True)
class GenericSummary:
    """Structured summary section for generic profile-driven agents."""

    identity_status: str
    call_outcome: str
    extracted_fields: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        frozen = MappingProxyType(dict(self.extracted_fields))
        object.__setattr__(self, "extracted_fields", frozen)

    def to_dict(self, *, secrets_to_redact: tuple[str, ...] = ()) -> dict[str, Any]:
        """Serialize generic summary section to a JSON-compatible dictionary."""
        result: dict[str, Any] = {
            "identity_status": self.identity_status,
            "call_outcome": sanitize_text_for_storage(
                self.call_outcome, secrets=secrets_to_redact
            ),
        }
        for key, value in self.extracted_fields.items():
            result[key] = _sanitize_generic_value(value, secrets_to_redact)
        return result


def _sanitize_generic_value(value: Any, secrets: tuple[str, ...]) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return sanitize_text_for_storage(value, secrets=secrets)
    if isinstance(value, (list, tuple)):
        return [_sanitize_generic_value(item, secrets) for item in value]
    if isinstance(value, Mapping):
        return {
            str(k): _sanitize_generic_value(v, secrets)
            for k, v in value.items()
        }
    return sanitize_text_for_storage(str(value), secrets=secrets)


def _scrub_withheld_from_value(value: Any, withheld_values: Sequence[str]) -> Any:
    """Recursively scrub unverified/wrong-person withheld context values from output fields."""
    if not withheld_values:
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        cleaned = value
        for raw_secret in withheld_values:
            needle = raw_secret.strip() if isinstance(raw_secret, str) else ""
            if len(needle) > 3:
                cleaned = re.sub(re.escape(needle), "[REDACTED]", cleaned, flags=re.IGNORECASE)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_scrub_withheld_from_value(item, withheld_values) for item in value]
    if isinstance(value, Mapping):
        return {
            str(k): _scrub_withheld_from_value(v, withheld_values)
            for k, v in value.items()
        }
    return value


@dataclass(frozen=True)
class PreCounsellingSummary:
    """Structured summary fields for `sara_pre_counselling` calls."""

    identity_status: str
    course_discussed: str | None
    interest_status: str
    questions_or_info_requested: tuple[str, ...]
    assigned_counsellor: str | None
    preferred_callback_time: str | None
    not_interested_reason: str | None
    call_outcome: str

    def to_dict(self, *, secrets_to_redact: tuple[str, ...] = ()) -> dict[str, Any]:
        """Serialize Pre-Counselling summary section to a JSON-compatible dict."""
        return {
            "identity_status": self.identity_status,
            "course_discussed": _redact_optional(self.course_discussed, secrets_to_redact),
            "interest_status": self.interest_status,
            "questions_or_info_requested": [
                sanitize_text_for_storage(item, secrets=secrets_to_redact)
                for item in self.questions_or_info_requested
            ],
            "assigned_counsellor": _redact_optional(self.assigned_counsellor, secrets_to_redact),
            "preferred_callback_time": _redact_optional(
                self.preferred_callback_time, secrets_to_redact
            ),
            "not_interested_reason": _redact_optional(
                self.not_interested_reason, secrets_to_redact
            ),
            "call_outcome": sanitize_text_for_storage(
                self.call_outcome, secrets=secrets_to_redact
            ),
        }


@dataclass(frozen=True)
class PostAdmissionSummary:
    """Structured summary fields for `sara_post_admission` calls."""

    identity_status: str
    university_name: str | None
    program_name: str | None
    onboarding_progress: str | None
    documents_discussed: tuple[str, ...]
    documents_pending: tuple[str, ...]
    mentor_details: str | None
    student_feedback: str | None
    issues_or_concerns: tuple[str, ...]
    next_action: str | None

    def to_dict(self, *, secrets_to_redact: tuple[str, ...] = ()) -> dict[str, Any]:
        """Serialize Post-Admission summary section to a JSON-compatible dict."""
        return {
            "identity_status": self.identity_status,
            "university_name": _redact_optional(self.university_name, secrets_to_redact),
            "program_name": _redact_optional(self.program_name, secrets_to_redact),
            "onboarding_progress": _redact_optional(self.onboarding_progress, secrets_to_redact),
            "documents_discussed": [
                sanitize_text_for_storage(item, secrets=secrets_to_redact)
                for item in self.documents_discussed
            ],
            "documents_pending": [
                sanitize_text_for_storage(item, secrets=secrets_to_redact)
                for item in self.documents_pending
            ],
            "mentor_details": _redact_optional(self.mentor_details, secrets_to_redact),
            "student_feedback": _redact_optional(self.student_feedback, secrets_to_redact),
            "issues_or_concerns": [
                sanitize_text_for_storage(item, secrets=secrets_to_redact)
                for item in self.issues_or_concerns
            ],
            "next_action": _redact_optional(self.next_action, secrets_to_redact),
        }


@dataclass(frozen=True)
class PostCallSummary:
    """Shared JSON envelope for all Sara post-call summaries."""

    call_id: str
    agent_id: str
    agent_name: str
    agent_mode: str
    call_started_at: str
    call_ended_at: str
    call_status: str
    call_duration_seconds: float
    conversation_summary: str
    key_points: tuple[str, ...]
    follow_up_required: bool
    follow_up_details: str | None
    summary_generated_at: str
    summary_source: str
    pre_counselling: PreCounsellingSummary | None = None
    post_admission: PostAdmissionSummary | None = None
    details: GenericSummary | None = None
    summary_schema: str | None = None

    def __post_init__(self) -> None:
        if self.summary_source not in VALID_SUMMARY_SOURCES:
            raise SummaryValidationError(f"Invalid summary_source: {self.summary_source!r}")
        schema = resolve_summary_schema(self.agent_id, summary_schema=self.summary_schema)
        object.__setattr__(self, "summary_schema", schema)
        if schema == "pre_counselling":
            if (
                self.pre_counselling is None
                or self.post_admission is not None
                or self.details is not None
            ):
                raise SummaryValidationError(
                    "Pre-Counselling summary must populate only 'pre_counselling'."
                )
        elif schema == "post_admission":
            if (
                self.post_admission is None
                or self.pre_counselling is not None
                or self.details is not None
            ):
                raise SummaryValidationError(
                    "Post-Admission summary must populate only 'post_admission'."
                )
        else:
            if (
                self.details is None
                or self.pre_counselling is not None
                or self.post_admission is not None
            ):
                raise SummaryValidationError(
                    "Generic summary must populate only 'details'."
                )

    def to_dict(self, *, secrets_to_redact: tuple[str, ...] = ()) -> dict[str, Any]:
        """Convert envelope and active mode section into a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "call_id": self.call_id,
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "agent_mode": self.agent_mode,
            "call_started_at": self.call_started_at,
            "call_ended_at": self.call_ended_at,
            "call_status": self.call_status,
            "call_duration_seconds": round(max(0.0, float(self.call_duration_seconds)), 3),
            "conversation_summary": sanitize_text_for_storage(
                self.conversation_summary, secrets=secrets_to_redact
            ),
            "key_points": [
                sanitize_text_for_storage(item, secrets=secrets_to_redact)
                for item in self.key_points
            ],
            "follow_up_required": self.follow_up_required,
            "follow_up_details": _redact_optional(self.follow_up_details, secrets_to_redact),
            "summary_generated_at": self.summary_generated_at,
            "summary_source": self.summary_source,
            "pre_counselling": (
                self.pre_counselling.to_dict(secrets_to_redact=secrets_to_redact)
                if self.pre_counselling is not None
                else None
            ),
            "post_admission": (
                self.post_admission.to_dict(secrets_to_redact=secrets_to_redact)
                if self.post_admission is not None
                else None
            ),
        }
        if self.details is not None:
            payload["details"] = self.details.to_dict(secrets_to_redact=secrets_to_redact)
        return payload

    def to_json(self, *, secrets_to_redact: tuple[str, ...] = ()) -> str:
        """Serialize summary to formatted UTF-8 JSON."""
        return json.dumps(
            self.to_dict(secrets_to_redact=secrets_to_redact),
            indent=2,
            ensure_ascii=False,
        )


def resolve_summary_schema(
    agent_id: str,
    *,
    summary_schema: str | None = None,
) -> str:
    """Resolve summary schema ('pre_counselling' | 'post_admission' | 'generic')."""
    if isinstance(summary_schema, str) and summary_schema.strip():
        cleaned = summary_schema.strip().lower()
        if cleaned not in VALID_SUMMARY_SCHEMAS:
            raise SummaryValidationError(
                f"Unsupported summary_schema: {summary_schema!r}"
            )
        return cleaned
    normalized = (agent_id or "").strip().lower()
    if normalized == PRE_COUNSELLING_AGENT_ID:
        return "pre_counselling"
    if normalized in POST_ADMISSION_AGENT_IDS:
        return "post_admission"
    return "generic"


def resolve_agent_mode_key(agent_id: str) -> str:
    """Map supported agent IDs to canonical mode keys ('pre_counselling' | 'post_admission' | 'generic')."""
    return resolve_summary_schema(agent_id)


def resolve_agent_mode_label(
    agent_id: str,
    *,
    summary_schema: str | None = None,
    mode_label: str | None = None,
) -> str:
    """Return human-readable mode label for a configured agent."""
    if isinstance(mode_label, str) and mode_label.strip():
        return mode_label.strip()
    schema = resolve_summary_schema(agent_id, summary_schema=summary_schema)
    if schema == "pre_counselling":
        return "Pre-Counselling"
    if schema == "post_admission":
        return "Post-Admission"
    cleaned_id = (agent_id or "").strip()
    if cleaned_id:
        return " ".join(part.capitalize() for part in cleaned_id.split("_") if part)
    return "Voice Agent"


def _redact_optional(value: str | None, secrets: tuple[str, ...]) -> str | None:
    if value is None:
        return None
    cleaned = sanitize_text_for_storage(value, secrets=secrets).strip()
    return cleaned if cleaned else None


def _require_str(payload: Mapping[str, Any], key: str) -> str:
    val = payload.get(key)
    if not isinstance(val, str) or not val.strip():
        raise SummaryValidationError(f"Field '{key}' must be a non-empty string.")
    return val.strip()


def _optional_str(payload: Mapping[str, Any], key: str) -> str | None:
    val = payload.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise SummaryValidationError(f"Field '{key}' must be a string or null.")
    cleaned = val.strip()
    return cleaned if cleaned else None


def _require_bool(payload: Mapping[str, Any], key: str) -> bool:
    val = payload.get(key)
    if not isinstance(val, bool):
        raise SummaryValidationError(f"Field '{key}' must be a boolean.")
    return val


def _require_str_list(payload: Mapping[str, Any], key: str) -> tuple[str, ...]:
    val = payload.get(key)
    if not isinstance(val, list):
        raise SummaryValidationError(f"Field '{key}' must be a JSON array of strings.")
    cleaned: list[str] = []
    for item in val:
        if not isinstance(item, str) or not item.strip():
            raise SummaryValidationError(f"All entries in '{key}' must be non-empty strings.")
        cleaned.append(item.strip())
    return tuple(cleaned)


def _require_enum(payload: Mapping[str, Any], key: str, allowed: frozenset[str]) -> str:
    val = _require_str(payload, key)
    if val not in allowed:
        raise SummaryValidationError(
            f"Field '{key}' has invalid value {val!r}; expected one of {sorted(allowed)}."
        )
    return val


def _validate_exact_keys(
    payload: Mapping[str, Any],
    *,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
    context: str,
) -> None:
    keys = set(payload.keys())
    missing = required - keys
    if missing:
        raise SummaryValidationError(
            f"Missing required keys in {context}: {sorted(missing)}"
        )
    extra = keys - (required | optional)
    if extra:
        raise SummaryValidationError(
            f"Unexpected keys in {context}: {sorted(extra)}"
        )


def parse_llm_summary_json(
    raw_json: str,
    *,
    call_id: str,
    agent_id: str,
    agent_name: str,
    call_started_at: str,
    call_ended_at: str,
    call_status: str,
    call_duration_seconds: float,
    identity_verified: bool = False,
    summary_generated_at: str | None = None,
    secrets_to_redact: tuple[str, ...] = (),
    summary_schema: str | None = None,
    agent_mode_label: str | None = None,
    withheld_values: Sequence[str] = (),
) -> PostCallSummary:
    """Strictly parse and validate LLM-generated summary JSON into `PostCallSummary`."""
    if not isinstance(raw_json, str) or not raw_json.strip():
        raise SummaryValidationError("LLM summary output must be a non-empty JSON string.")
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise SummaryValidationError(f"Malformed LLM summary JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise SummaryValidationError("LLM summary JSON root must be an object.")

    schema = resolve_summary_schema(agent_id, summary_schema=summary_schema)
    agent_mode = resolve_agent_mode_label(
        agent_id,
        summary_schema=schema,
        mode_label=agent_mode_label,
    )

    pre_section: PreCounsellingSummary | None = None
    post_section: PostAdmissionSummary | None = None
    details_section: GenericSummary | None = None

    if schema == "pre_counselling":
        if "post_admission" in parsed and parsed["post_admission"] is not None:
            raise SummaryValidationError(
                "Pre-Counselling summary must not include a populated 'post_admission' section."
            )
        _validate_exact_keys(
            parsed,
            required=_ENVELOPE_LLM_REQUIRED_KEYS | {"pre_counselling"},
            optional={"post_admission"},
            context="pre_counselling envelope",
        )
        section_raw = parsed["pre_counselling"]
        if not isinstance(section_raw, dict):
            raise SummaryValidationError("'pre_counselling' must be a JSON object.")
        _validate_exact_keys(
            section_raw,
            required=_PRE_COUNSELLING_KEYS,
            context="pre_counselling",
        )
        identity_status = _require_enum(section_raw, "identity_status", VALID_IDENTITY_STATUSES)
        if not identity_verified and identity_status == "verified":
            identity_status = "unverified"
        pre_section = PreCounsellingSummary(
            identity_status=identity_status,
            course_discussed=_optional_str(section_raw, "course_discussed"),
            interest_status=_require_enum(section_raw, "interest_status", VALID_INTEREST_STATUSES),
            questions_or_info_requested=_require_str_list(
                section_raw, "questions_or_info_requested"
            ),
            assigned_counsellor=_optional_str(section_raw, "assigned_counsellor"),
            preferred_callback_time=_optional_str(section_raw, "preferred_callback_time"),
            not_interested_reason=_optional_str(section_raw, "not_interested_reason"),
            call_outcome=_require_str(section_raw, "call_outcome"),
        )
    elif schema == "post_admission":
        if "pre_counselling" in parsed and parsed["pre_counselling"] is not None:
            raise SummaryValidationError(
                "Post-Admission summary must not include a populated 'pre_counselling' section."
            )
        _validate_exact_keys(
            parsed,
            required=_ENVELOPE_LLM_REQUIRED_KEYS | {"post_admission"},
            optional={"pre_counselling"},
            context="post_admission envelope",
        )
        section_raw = parsed["post_admission"]
        if not isinstance(section_raw, dict):
            raise SummaryValidationError("'post_admission' must be a JSON object.")
        _validate_exact_keys(
            section_raw,
            required=_POST_ADMISSION_KEYS,
            context="post_admission",
        )
        identity_status = _require_enum(section_raw, "identity_status", VALID_IDENTITY_STATUSES)
        if not identity_verified and identity_status == "verified":
            identity_status = "unverified"
        if identity_status != "verified":
            post_section = PostAdmissionSummary(
                identity_status=identity_status,
                university_name=None,
                program_name=None,
                onboarding_progress=None,
                documents_discussed=(),
                documents_pending=(),
                mentor_details=None,
                student_feedback=None,
                issues_or_concerns=(),
                next_action=_optional_str(section_raw, "next_action"),
            )
        else:
            post_section = PostAdmissionSummary(
                identity_status=identity_status,
                university_name=_optional_str(section_raw, "university_name"),
                program_name=_optional_str(section_raw, "program_name"),
                onboarding_progress=_optional_str(section_raw, "onboarding_progress"),
                documents_discussed=_require_str_list(section_raw, "documents_discussed"),
                documents_pending=_require_str_list(section_raw, "documents_pending"),
                mentor_details=_optional_str(section_raw, "mentor_details"),
                student_feedback=_optional_str(section_raw, "student_feedback"),
                issues_or_concerns=_require_str_list(section_raw, "issues_or_concerns"),
                next_action=_optional_str(section_raw, "next_action"),
            )
    else:
        missing_env = sorted(_ENVELOPE_LLM_REQUIRED_KEYS - set(parsed.keys()))
        if missing_env:
            raise SummaryValidationError(
                f"Missing required keys in generic summary envelope: {missing_env}"
            )
        raw_details = parsed.get("details")
        if raw_details is not None and not isinstance(raw_details, dict):
            raise SummaryValidationError("'details' must be a JSON object when provided.")
        extra_root = {
            k: v
            for k, v in parsed.items()
            if k not in _ENVELOPE_LLM_REQUIRED_KEYS
            and k not in {"details", "pre_counselling", "post_admission"}
        }
        detail_source: dict[str, Any] = dict(raw_details) if isinstance(raw_details, dict) else {}
        for k, v in extra_root.items():
            detail_source.setdefault(k, v)

        raw_id_status = detail_source.get("identity_status")
        if isinstance(raw_id_status, str) and raw_id_status.strip().lower() in VALID_IDENTITY_STATUSES:
            identity_status = raw_id_status.strip().lower()
        else:
            identity_status = "verified" if identity_verified else "unverified"
        if not identity_verified and identity_status == "verified":
            identity_status = "unverified"

        raw_outcome = detail_source.get("call_outcome")
        call_outcome = (
            raw_outcome.strip()
            if isinstance(raw_outcome, str) and raw_outcome.strip()
            else f"Call ended with status: {call_status}"
        )
        extracted = {
            k: _scrub_withheld_from_value(v, withheld_values) if not identity_verified else v
            for k, v in detail_source.items()
            if k not in {"identity_status", "call_outcome"}
        }
        details_section = GenericSummary(
            identity_status=identity_status,
            call_outcome=(
                str(_scrub_withheld_from_value(call_outcome, withheld_values))
                if not identity_verified
                else call_outcome
            ),
            extracted_fields=extracted,
        )

    conv_summary = _require_str(parsed, "conversation_summary")
    key_points = _require_str_list(parsed, "key_points")
    follow_up_details = _optional_str(parsed, "follow_up_details")
    if withheld_values and not identity_verified:
        conv_summary = str(_scrub_withheld_from_value(conv_summary, withheld_values))
        key_points = tuple(_scrub_withheld_from_value(list(key_points), withheld_values))
        follow_up_details = (
            str(_scrub_withheld_from_value(follow_up_details, withheld_values))
            if follow_up_details is not None
            else None
        )

    summary = PostCallSummary(
        call_id=call_id,
        agent_id=agent_id,
        agent_name=agent_name,
        agent_mode=agent_mode,
        call_started_at=call_started_at,
        call_ended_at=call_ended_at,
        call_status=call_status,
        call_duration_seconds=max(0.0, float(call_duration_seconds)),
        conversation_summary=conv_summary,
        key_points=key_points,
        follow_up_required=_require_bool(parsed, "follow_up_required"),
        follow_up_details=follow_up_details,
        summary_generated_at=summary_generated_at or utc_now_iso(),
        summary_source="llm",
        pre_counselling=pre_section,
        post_admission=post_section,
        details=details_section,
        summary_schema=schema,
    )
    # Round-trip through secret redaction to ensure no secrets survive in fields.
    if secrets_to_redact:
        redacted = summary.to_dict(secrets_to_redact=secrets_to_redact)
        return PostCallSummary(
            call_id=summary.call_id,
            agent_id=summary.agent_id,
            agent_name=summary.agent_name,
            agent_mode=summary.agent_mode,
            call_started_at=summary.call_started_at,
            call_ended_at=summary.call_ended_at,
            call_status=summary.call_status,
            call_duration_seconds=summary.call_duration_seconds,
            conversation_summary=redacted["conversation_summary"],
            key_points=tuple(redacted["key_points"]),
            follow_up_required=summary.follow_up_required,
            follow_up_details=redacted["follow_up_details"],
            summary_generated_at=summary.summary_generated_at,
            summary_source=summary.summary_source,
            pre_counselling=(
                PreCounsellingSummary(
                    identity_status=pre_section.identity_status,
                    course_discussed=redacted["pre_counselling"]["course_discussed"],
                    interest_status=pre_section.interest_status,
                    questions_or_info_requested=tuple(
                        redacted["pre_counselling"]["questions_or_info_requested"]
                    ),
                    assigned_counsellor=redacted["pre_counselling"]["assigned_counsellor"],
                    preferred_callback_time=redacted["pre_counselling"][
                        "preferred_callback_time"
                    ],
                    not_interested_reason=redacted["pre_counselling"]["not_interested_reason"],
                    call_outcome=redacted["pre_counselling"]["call_outcome"],
                )
                if pre_section is not None
                else None
            ),
            post_admission=(
                PostAdmissionSummary(
                    identity_status=post_section.identity_status,
                    university_name=redacted["post_admission"]["university_name"],
                    program_name=redacted["post_admission"]["program_name"],
                    onboarding_progress=redacted["post_admission"]["onboarding_progress"],
                    documents_discussed=tuple(redacted["post_admission"]["documents_discussed"]),
                    documents_pending=tuple(redacted["post_admission"]["documents_pending"]),
                    mentor_details=redacted["post_admission"]["mentor_details"],
                    student_feedback=redacted["post_admission"]["student_feedback"],
                    issues_or_concerns=tuple(redacted["post_admission"]["issues_or_concerns"]),
                    next_action=redacted["post_admission"]["next_action"],
                )
                if post_section is not None
                else None
            ),
            details=(
                GenericSummary(
                    identity_status=details_section.identity_status,
                    call_outcome=redacted["details"]["call_outcome"],
                    extracted_fields={
                        k: v
                        for k, v in redacted["details"].items()
                        if k not in {"identity_status", "call_outcome"}
                    },
                )
                if details_section is not None
                else None
            ),
            summary_schema=schema,
        )
    return summary


def _build_section_stub(
    *,
    schema: str,
    identity_status: str,
    call_outcome: str,
) -> tuple[PreCounsellingSummary | None, PostAdmissionSummary | None, GenericSummary | None]:
    if schema == "pre_counselling":
        return (
            PreCounsellingSummary(
                identity_status=identity_status,
                course_discussed=None,
                interest_status="unknown",
                questions_or_info_requested=(),
                assigned_counsellor=None,
                preferred_callback_time=None,
                not_interested_reason=None,
                call_outcome=call_outcome,
            ),
            None,
            None,
        )
    if schema == "post_admission":
        return (
            None,
            PostAdmissionSummary(
                identity_status=identity_status,
                university_name=None,
                program_name=None,
                onboarding_progress=None,
                documents_discussed=(),
                documents_pending=(),
                mentor_details=None,
                student_feedback=None,
                issues_or_concerns=(),
                next_action=None,
            ),
            None,
        )
    return (
        None,
        None,
        GenericSummary(
            identity_status=identity_status,
            call_outcome=call_outcome,
        ),
    )


def build_empty_call_summary(
    *,
    call_id: str,
    agent_id: str,
    agent_name: str,
    call_started_at: str,
    call_ended_at: str,
    call_status: str,
    call_duration_seconds: float,
    summary_generated_at: str | None = None,
    summary_schema: str | None = None,
    agent_mode_label: str | None = None,
) -> PostCallSummary:
    """Build deterministic summary when no meaningful conversation occurred."""
    schema = resolve_summary_schema(agent_id, summary_schema=summary_schema)
    agent_mode = resolve_agent_mode_label(
        agent_id,
        summary_schema=schema,
        mode_label=agent_mode_label,
    )
    ts = summary_generated_at or utc_now_iso()
    pre, post, details = _build_section_stub(
        schema=schema,
        identity_status="unknown",
        call_outcome="No conversation occurred",
    )

    return PostCallSummary(
        call_id=call_id,
        agent_id=agent_id,
        agent_name=agent_name,
        agent_mode=agent_mode,
        call_started_at=call_started_at,
        call_ended_at=call_ended_at,
        call_status=call_status,
        call_duration_seconds=max(0.0, float(call_duration_seconds)),
        conversation_summary="No conversation occurred during this session.",
        key_points=(),
        follow_up_required=False,
        follow_up_details=None,
        summary_generated_at=ts,
        summary_source="deterministic_fallback",
        pre_counselling=pre,
        post_admission=post,
        details=details,
        summary_schema=schema,
    )


def build_wrong_person_summary(
    *,
    call_id: str,
    agent_id: str,
    agent_name: str,
    call_started_at: str,
    call_ended_at: str,
    call_status: str,
    call_duration_seconds: float,
    summary_generated_at: str | None = None,
    summary_schema: str | None = None,
    agent_mode_label: str | None = None,
) -> PostCallSummary:
    """Build privacy-redacted deterministic summary when wrong person was reached."""
    schema = resolve_summary_schema(agent_id, summary_schema=summary_schema)
    agent_mode = resolve_agent_mode_label(
        agent_id,
        summary_schema=schema,
        mode_label=agent_mode_label,
    )
    ts = summary_generated_at or utc_now_iso()
    pre, post, details = _build_section_stub(
        schema=schema,
        identity_status="wrong_person",
        call_outcome="Closed after wrong-person detection",
    )

    return PostCallSummary(
        call_id=call_id,
        agent_id=agent_id,
        agent_name=agent_name,
        agent_mode=agent_mode,
        call_started_at=call_started_at,
        call_ended_at=call_ended_at,
        call_status=call_status,
        call_duration_seconds=max(0.0, float(call_duration_seconds)),
        conversation_summary=(
            "Call ended after wrong-person detection; no student-specific details were disclosed."
        ),
        key_points=("Call closed without disclosing student or enquiry details.",),
        follow_up_required=False,
        follow_up_details=None,
        summary_generated_at=ts,
        summary_source="privacy_redacted",
        pre_counselling=pre,
        post_admission=post,
        details=details,
        summary_schema=schema,
    )


def build_fallback_summary(
    *,
    call_id: str,
    agent_id: str,
    agent_name: str,
    call_started_at: str,
    call_ended_at: str,
    call_status: str,
    call_duration_seconds: float,
    identity_verified: bool = False,
    summary_generated_at: str | None = None,
    summary_schema: str | None = None,
    agent_mode_label: str | None = None,
) -> PostCallSummary:
    """Build conservative deterministic fallback when LLM summary generation fails."""
    schema = resolve_summary_schema(agent_id, summary_schema=summary_schema)
    agent_mode = resolve_agent_mode_label(
        agent_id,
        summary_schema=schema,
        mode_label=agent_mode_label,
    )
    ts = summary_generated_at or utc_now_iso()
    identity_status = "verified" if identity_verified else "unverified"
    pre, post, details = _build_section_stub(
        schema=schema,
        identity_status=identity_status,
        call_outcome=f"Call ended with status: {call_status}",
    )

    return PostCallSummary(
        call_id=call_id,
        agent_id=agent_id,
        agent_name=agent_name,
        agent_mode=agent_mode,
        call_started_at=call_started_at,
        call_ended_at=call_ended_at,
        call_status=call_status,
        call_duration_seconds=max(0.0, float(call_duration_seconds)),
        conversation_summary=(
            f"{agent_mode} call ended with status '{call_status}'; automated LLM summary was unavailable."
        ),
        key_points=(f"Call status: {call_status}",),
        follow_up_required=False,
        follow_up_details=None,
        summary_generated_at=ts,
        summary_source="deterministic_fallback",
        pre_counselling=pre,
        post_admission=post,
        details=details,
        summary_schema=schema,
    )


def _normalize_messages(
    messages: Sequence[SummaryMessage | Mapping[str, Any]],
    *,
    secrets_to_redact: tuple[str, ...],
) -> list[SummaryMessage]:
    normalized: list[SummaryMessage] = []
    for msg in messages:
        if isinstance(msg, SummaryMessage):
            if msg.privacy_blocked:
                continue
            cleaned = sanitize_text_for_storage(msg.text, secrets=secrets_to_redact).strip()
            if not cleaned:
                continue
            normalized.append(
                SummaryMessage(
                    speaker=msg.speaker,
                    text=cleaned,
                    turn_number=msg.turn_number,
                    workflow_stage=msg.workflow_stage,
                    interrupted=msg.interrupted,
                    privacy_blocked=False,
                )
            )
        elif isinstance(msg, Mapping):
            if bool(msg.get("privacy_blocked", False)):
                continue
            raw_text = str(msg.get("text") or msg.get("message_text") or "").strip()
            cleaned = sanitize_text_for_storage(raw_text, secrets=secrets_to_redact).strip()
            if not cleaned:
                continue
            normalized.append(
                SummaryMessage(
                    speaker=str(msg.get("speaker") or "unknown"),
                    text=cleaned,
                    turn_number=int(msg.get("turn_number") or 0),
                    workflow_stage=msg.get("workflow_stage"),
                    interrupted=bool(msg.get("interrupted", False)),
                    privacy_blocked=False,
                )
            )
    return normalized


def _build_summary_prompt_input(
    *,
    call_id: str,
    agent_id: str,
    agent_mode: str,
    call_status: str,
    identity_verified: bool,
    messages: Sequence[SummaryMessage],
    authorized_context: Mapping[str, Any] | None,
    secrets_to_redact: tuple[str, ...],
    final_stage: str | None = None,
    workflow_progress: Mapping[str, Any] | None = None,
    summary_schema: str | None = None,
) -> str:
    schema = resolve_summary_schema(agent_id, summary_schema=summary_schema)
    payload: dict[str, Any] = {
        "call_id": call_id,
        "agent_id": agent_id,
        "agent_mode": agent_mode,
        "call_status": call_status,
        "identity_verified": identity_verified,
        "transcript": [
            {
                "turn": m.turn_number,
                "speaker": m.speaker,
                "text": m.text,
                "interrupted": m.interrupted,
            }
            for m in messages
        ],
    }
    if identity_verified and authorized_context:
        payload["authorized_context"] = {
            str(k): sanitize_text_for_storage(str(v), secrets=secrets_to_redact)
            if isinstance(v, str)
            else v
            for k, v in authorized_context.items()
            if v is not None
        }
    if (
        schema == "post_admission"
        and identity_verified
        and (final_stage or workflow_progress)
    ):
        wf_state: dict[str, Any] = {}
        stage_val = final_stage or (
            workflow_progress.get("stage")
            if isinstance(workflow_progress, Mapping)
            else None
        )
        if stage_val:
            wf_state["final_stage"] = str(stage_val)
        if isinstance(workflow_progress, Mapping):
            completed = workflow_progress.get("completed_topics")
            if isinstance(completed, (list, tuple)):
                wf_state["completed_topics"] = [str(t) for t in completed]
            discussed = workflow_progress.get("discussed_topics")
            if isinstance(discussed, (list, tuple)):
                wf_state["discussed_topics"] = [str(t) for t in discussed]
            if "call_closed" in workflow_progress:
                wf_state["call_closed"] = bool(workflow_progress["call_closed"])
        if wf_state:
            payload["workflow_state"] = wf_state
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _enforce_post_admission_summary_consistency(
    summary: PostCallSummary,
    *,
    identity_verified: bool,
    wrong_person_detected: bool,
    call_status: str,
    final_stage: str | None,
    workflow_progress: Mapping[str, Any] | None,
    authorized_context: Mapping[str, Any] | None = None,
) -> PostCallSummary:
    """Enforce Python-authoritative Post-Admission mentor, document, and progress rules."""
    if (
        wrong_person_detected
        or not identity_verified
        or summary.post_admission is None
    ):
        return summary

    stage_val = final_stage or (
        str(workflow_progress.get("stage"))
        if isinstance(workflow_progress, Mapping) and workflow_progress.get("stage")
        else None
    )
    completed_topics: tuple[str, ...] = ()
    discussed_topics: tuple[str, ...] = ()
    if isinstance(workflow_progress, Mapping):
        raw_completed = workflow_progress.get("completed_topics")
        if isinstance(raw_completed, (list, tuple)):
            completed_topics = tuple(str(t) for t in raw_completed if str(t).strip())
        raw_discussed = workflow_progress.get("discussed_topics")
        if isinstance(raw_discussed, (list, tuple)):
            discussed_topics = tuple(str(t) for t in raw_discussed if str(t).strip())

    post = summary.post_admission
    updated_post = post
    updated_follow_up = summary.follow_up_required
    updated_follow_up_details = summary.follow_up_details

    if isinstance(authorized_context, Mapping):
        counselor_name = str(authorized_context.get("counselor_name") or "").strip()
        if "mentor" in authorized_context:
            raw_mentor = authorized_context.get("mentor")
            if isinstance(raw_mentor, Mapping):
                m_name = str(raw_mentor.get("name") or "").strip()
                m_role = str(raw_mentor.get("role") or "").strip()
                m_verified = bool(raw_mentor.get("is_verified", False))
            else:
                m_name = ""
                m_role = ""
                m_verified = False

            if m_verified and m_name:
                expected_mentor = f"{m_name} ({m_role})" if m_role else m_name
                cur_mentor = (updated_post.mentor_details or "").strip()
                if (
                    not cur_mentor
                    or m_name.lower() not in cur_mentor.lower()
                    or (
                        counselor_name
                        and counselor_name.lower() != m_name.lower()
                        and counselor_name.lower() in cur_mentor.lower()
                    )
                ):
                    updated_post = replace(updated_post, mentor_details=expected_mentor)
            else:
                # Missing or unverified mentor: never allow counselor substitution or invented mentor.
                updated_post = replace(updated_post, mentor_details=None)

        if authorized_context.get("documents_known") and isinstance(
            authorized_context.get("documents"), (list, tuple)
        ):
            auth_docs = [
                d
                for d in authorized_context["documents"]
                if isinstance(d, Mapping) and str(d.get("name") or "").strip()
            ]
            auth_pending = tuple(
                str(d["name"]).strip()
                for d in auth_docs
                if str(d.get("status") or "").strip().lower() == "pending"
            )
            status_by_name = {
                str(d["name"]).strip().lower(): str(d.get("status") or "").strip().lower()
                for d in auth_docs
            }
            updated_post = replace(updated_post, documents_pending=auth_pending)
            if updated_post.documents_discussed:
                corrected_discussed: list[str] = []
                for entry in updated_post.documents_discussed:
                    entry_l = entry.lower()
                    matched = False
                    for doc_obj in auth_docs:
                        d_name = str(doc_obj["name"]).strip()
                        d_status = status_by_name[d_name.lower()]
                        if d_name.lower() in entry_l:
                            corrected_discussed.append(f"{d_name} ({d_status})")
                            matched = True
                            break
                    if not matched:
                        corrected_discussed.append(entry)
                updated_post = replace(
                    updated_post,
                    documents_discussed=tuple(corrected_discussed),
                )

    if stage_val or completed_topics or discussed_topics:
        completed_str = ", ".join(completed_topics) if completed_topics else "none"
        extra_discussed = [t for t in discussed_topics if t not in completed_topics]
        discussed_suffix = (
            f" Topics discussed: {', '.join(extra_discussed)}."
            if extra_discussed
            else ""
        )
        if call_status in ("interrupted", "incomplete", "error"):
            progress_text = (
                f"Call {call_status} at stage {stage_val or 'unknown'}; "
                f"completed stages: {completed_str}.{discussed_suffix}"
            )
        else:
            progress_text = (
                f"Reached stage {stage_val or 'unknown'}; "
                f"completed stages: {completed_str}.{discussed_suffix}"
            )
        updated_post = replace(updated_post, onboarding_progress=progress_text)

    if call_status in ("interrupted", "incomplete", "error"):
        updated_follow_up = True
        if not (updated_follow_up_details and updated_follow_up_details.strip()):
            updated_follow_up_details = (
                f"Resume Post-Admission onboarding from stage {stage_val} "
                "and address any unanswered student questions."
                if stage_val
                else "Resume Post-Admission onboarding and address any unanswered student questions."
            )
        if not (updated_post.next_action and updated_post.next_action.strip()):
            updated_post = replace(
                updated_post,
                next_action=(
                    f"Follow up with student to complete onboarding from stage {stage_val}."
                    if stage_val
                    else "Follow up with student to complete Post-Admission onboarding."
                ),
            )

    return replace(
        summary,
        follow_up_required=updated_follow_up,
        follow_up_details=updated_follow_up_details,
        post_admission=updated_post,
    )


async def generate_post_call_summary(
    *,
    call_id: str,
    agent_id: str,
    agent_name: str,
    call_started_at: str,
    call_ended_at: str,
    call_status: str,
    call_duration_seconds: float,
    messages: Sequence[SummaryMessage | Mapping[str, Any]],
    identity_verified: bool = False,
    wrong_person_detected: bool = False,
    authorized_context: Mapping[str, Any] | None = None,
    llm_complete: Callable[[LLMRequest], Awaitable[str | LLMResponse]] | None = None,
    secrets_to_redact: tuple[str, ...] = (),
    summary_generated_at: str | None = None,
    base_dir: Path = BASE_DIR,
    final_stage: str | None = None,
    workflow_progress: Mapping[str, Any] | None = None,
    summary_schema: str | None = None,
    agent_mode_label: str | None = None,
    summary_prompt_path: Path | str | None = None,
    withheld_values: Sequence[str] = (),
) -> PostCallSummary:
    """Generate a validated post-call summary without mutating live conversation history."""
    schema = resolve_summary_schema(agent_id, summary_schema=summary_schema)
    agent_mode = resolve_agent_mode_label(
        agent_id,
        summary_schema=schema,
        mode_label=agent_mode_label,
    )
    ts = summary_generated_at or utc_now_iso()

    if wrong_person_detected:
        return build_wrong_person_summary(
            call_id=call_id,
            agent_id=agent_id,
            agent_name=agent_name,
            call_started_at=call_started_at,
            call_ended_at=call_ended_at,
            call_status=call_status,
            call_duration_seconds=call_duration_seconds,
            summary_generated_at=ts,
            summary_schema=schema,
            agent_mode_label=agent_mode,
        )

    effective_secrets = tuple(secrets_to_redact)
    active_withheld = tuple(withheld_values) if not identity_verified else ()
    raw_messages = _normalize_messages(messages, secrets_to_redact=effective_secrets)
    safe_messages = [
        SummaryMessage(
            speaker=m.speaker,
            text=str(_scrub_withheld_from_value(m.text, active_withheld)),
            turn_number=m.turn_number,
            workflow_stage=m.workflow_stage,
            interrupted=m.interrupted,
            privacy_blocked=m.privacy_blocked,
        )
        for m in raw_messages
    ]
    if not safe_messages:
        return build_empty_call_summary(
            call_id=call_id,
            agent_id=agent_id,
            agent_name=agent_name,
            call_started_at=call_started_at,
            call_ended_at=call_ended_at,
            call_status=call_status,
            call_duration_seconds=call_duration_seconds,
            summary_generated_at=ts,
            summary_schema=schema,
            agent_mode_label=agent_mode,
        )

    if llm_complete is None:
        summary = build_fallback_summary(
            call_id=call_id,
            agent_id=agent_id,
            agent_name=agent_name,
            call_started_at=call_started_at,
            call_ended_at=call_ended_at,
            call_status=call_status,
            call_duration_seconds=call_duration_seconds,
            identity_verified=identity_verified,
            summary_generated_at=ts,
            summary_schema=schema,
            agent_mode_label=agent_mode,
        )
        return _enforce_post_admission_summary_consistency(
            summary,
            identity_verified=identity_verified,
            wrong_person_detected=wrong_person_detected,
            call_status=call_status,
            final_stage=final_stage,
            workflow_progress=workflow_progress,
            authorized_context=authorized_context if identity_verified else None,
        )

    prompt_instruction_text: str | None = None
    if summary_prompt_path is not None:
        prompt_path = summary_prompt_path
    elif schema == "pre_counselling":
        candidate = (
            PRE_COUNSELLING_SUMMARY_PROMPT_PATH
            if PRE_COUNSELLING_SUMMARY_PROMPT_PATH.is_absolute()
            else (base_dir / PRE_COUNSELLING_SUMMARY_PROMPT_PATH).resolve()
        )
        if candidate.is_file():
            prompt_path = PRE_COUNSELLING_SUMMARY_PROMPT_PATH
        else:
            prompt_path = None
            prompt_instruction_text = _DEFAULT_PRE_COUNSELLING_SUMMARY_PROMPT
    elif schema == "post_admission":
        prompt_path = POST_ADMISSION_SUMMARY_PROMPT_PATH
    else:
        raise SummaryValidationError(
            f"Summary prompt path is required for generic summary generation (agent_id={agent_id!r})."
        )

    if prompt_instruction_text is None:
        assert prompt_path is not None
        prompt_instruction_text = load_agent_prompt(prompt_path, base_dir=base_dir).text
    request = LLMRequest(
        user_text=_build_summary_prompt_input(
            call_id=call_id,
            agent_id=agent_id,
            agent_mode=agent_mode,
            call_status=call_status,
            identity_verified=identity_verified,
            messages=safe_messages,
            authorized_context=authorized_context if identity_verified else None,
            secrets_to_redact=effective_secrets,
            final_stage=final_stage,
            workflow_progress=workflow_progress,
            summary_schema=schema,
        ),
        system_instruction=prompt_instruction_text,
        history=(),
    )

    try:
        raw_result = await llm_complete(request)
        raw_text = raw_result.text if isinstance(raw_result, LLMResponse) else str(raw_result)
        summary = parse_llm_summary_json(
            raw_text,
            call_id=call_id,
            agent_id=agent_id,
            agent_name=agent_name,
            call_started_at=call_started_at,
            call_ended_at=call_ended_at,
            call_status=call_status,
            call_duration_seconds=call_duration_seconds,
            identity_verified=identity_verified,
            summary_generated_at=ts,
            secrets_to_redact=effective_secrets,
            summary_schema=schema,
            agent_mode_label=agent_mode,
            withheld_values=active_withheld,
        )
        return _enforce_post_admission_summary_consistency(
            summary,
            identity_verified=identity_verified,
            wrong_person_detected=wrong_person_detected,
            call_status=call_status,
            final_stage=final_stage,
            workflow_progress=workflow_progress,
            authorized_context=authorized_context if identity_verified else None,
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        summary = build_fallback_summary(
            call_id=call_id,
            agent_id=agent_id,
            agent_name=agent_name,
            call_started_at=call_started_at,
            call_ended_at=call_ended_at,
            call_status=call_status,
            call_duration_seconds=call_duration_seconds,
            identity_verified=identity_verified,
            summary_generated_at=ts,
            summary_schema=schema,
            agent_mode_label=agent_mode,
        )
        return _enforce_post_admission_summary_consistency(
            summary,
            identity_verified=identity_verified,
            wrong_person_detected=wrong_person_detected,
            call_status=call_status,
            final_stage=final_stage,
            workflow_progress=workflow_progress,
            authorized_context=authorized_context if identity_verified else None,
        )


def export_post_call_summary_json(
    summary: PostCallSummary,
    *,
    export_dir: Path | str = DEFAULT_EXPORT_DIR,
    secrets_to_redact: tuple[str, ...] = (),
) -> Path:
    """Write `summary` to `exports/summary_<call_id>.json` atomically without overwriting existing files."""
    safe_id = sanitize_export_filename(summary.call_id, default_stem="session")
    out_path = resolve_export_path(
        export_dir,
        f"summary_{safe_id}.json",
        overwrite=False,
    )
    payload = summary.to_json(secrets_to_redact=secrets_to_redact)
    tmp_path = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        os.link(tmp_path, out_path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
    return out_path
