"""Agent profile discovery, CLI selection, and runtime context loading helpers."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from config.settings import BASE_DIR, ConfigurationError, Settings
from engine import (
    DEFAULT_AGENTS_DIR,
    LoadedAgentProfile,
    PostAdmissionContextAdapter,
    apply_default_env_overrides,
    discover_agent_profiles,
    load_agent_profile,
    load_agent_profile_from_file,
)
from runtime._compat import resolve_main_attr
from workflows.models import StudentContext

_GENERAL_MODE_RUNTIME_CONTEXT = (
    "Mode: GENERAL\n"
    "Student Record: NONE\n"
    "- No student-specific information is available in this session.\n"
    "- Never invent or assume student names, universities, programs, document statuses, "
    "LMS credentials/status, or mentor details.\n"
    "- If asked about a student's record, explain that no student record is connected "
    "to this session.\n"
    "- Continue normal general conversation naturally."
)


def _build_general_mode_runtime_context(
    runtime_metadata: Mapping[str, Any] | None = None,
    *,
    context_fields: Sequence[str] = (),
) -> str:
    """Build GENERAL-mode runtime context, optionally enriched with trusted profile metadata."""
    if not runtime_metadata:
        return _GENERAL_MODE_RUNTIME_CONTEXT

    allowed = set(context_fields) if context_fields else None
    raw_role = runtime_metadata.get("role")
    role = raw_role.strip() if isinstance(raw_role, str) and raw_role.strip() else None
    if role == "post_admission" and not any(
        runtime_metadata.get(k)
        for k in ("student_name", "full_name", "course_name", "course", "program_name")
    ):
        return _GENERAL_MODE_RUNTIME_CONTEXT

    def _allowed_get(*keys: str) -> Any:
        for key in keys:
            if allowed is not None and key not in allowed:
                continue
            val = runtime_metadata.get(key)
            if isinstance(val, str) and val.strip():
                return val
        return None

    lines = [_GENERAL_MODE_RUNTIME_CONTEXT]
    if role is not None:
        lines.append(f"Agent Role: {role}")

    raw_student_name = _allowed_get("student_name", "full_name")
    student_name = raw_student_name.strip() if isinstance(raw_student_name, str) else None

    raw_course = _allowed_get("course_name", "course", "program_name")
    course_name = raw_course.strip() if isinstance(raw_course, str) else None

    raw_counselor = _allowed_get(
        "assigned_counselor_name",
        "assigned_counsellor_name",
        "counselor_name",
        "counsellor_name",
    )
    counselor_name = raw_counselor.strip() if isinstance(raw_counselor, str) else None

    if any(val is not None for val in (student_name, course_name, counselor_name)):
        lines.append(
            "- Trusted profile metadata below (Student Name, Enquired Course, Assigned Counsellor) "
            "is authoritative for this session; do not invent any unconfigured fields."
        )

    if student_name is not None:
        lines.append(f"Student Name: {student_name}")
        lines.append(
            "- Confirm you are speaking with this Student Name before disclosing course or enquiry details."
        )
    elif role == "pre_counselling":
        lines.append("Student Name: NONE")
        lines.append("- No student name is configured; never invent or assume a student name.")

    if course_name is not None:
        lines.append(f"Enquired Course: {course_name}")
        lines.append(
            "- Only mention this Enquired Course after confirming you are speaking with "
            "the person who made the enquiry."
        )
    elif role == "pre_counselling":
        lines.append("Enquired Course: NONE")
        lines.append(
            "- No specific course name is available; never invent or assume a course name."
        )
        lines.append(
            "- After confirming the person, ask a general course-enquiry question."
        )

    if counselor_name is not None:
        lines.append(f"Assigned Counsellor: {counselor_name}")
    elif role == "pre_counselling":
        lines.append("Assigned Counsellor: NONE")
        lines.append(
            "- No assigned counsellor name is configured; never invent a counsellor name."
        )

    return "\n".join(lines)


def _build_post_admission_adapter(
    student: StudentContext,
    *,
    secrets_to_redact: tuple[str, ...] = (),
) -> PostAdmissionContextAdapter:
    """Create the production prompt-driven `PostAdmissionContextAdapter` for a student."""
    return PostAdmissionContextAdapter(
        student,
        secrets_to_redact=secrets_to_redact,
    )


def _discover_agent_choices(
    *,
    agents_dir: Path | str | None = None,
    base_dir: Path | None = None,
) -> tuple[str, ...]:
    """Return discovered agent IDs and aliases for CLI help, failing safe on broken configs."""
    resolved_agents_dir = (
        resolve_main_attr("DEFAULT_AGENTS_DIR", DEFAULT_AGENTS_DIR)
        if agents_dir is None
        else agents_dir
    )
    resolved_base_dir = (
        resolve_main_attr("BASE_DIR", BASE_DIR)
        if base_dir is None
        else base_dir
    )
    try:
        return discover_agent_profiles(
            agents_dir=resolved_agents_dir,
            base_dir=resolved_base_dir,
        ).choices
    except ConfigurationError:
        return ()


def _resolve_cli_agent_profile(
    args: argparse.Namespace,
    *,
    base_settings: Settings,
    agents_dir: Path | str | None = None,
    base_dir: Path | None = None,
) -> LoadedAgentProfile:
    """Resolve the selected CLI agent profile (`--agent` or `--agent-profile`)."""
    resolved_agents_dir = (
        resolve_main_attr("DEFAULT_AGENTS_DIR", DEFAULT_AGENTS_DIR)
        if agents_dir is None
        else agents_dir
    )
    resolved_base_dir = (
        resolve_main_attr("BASE_DIR", BASE_DIR)
        if base_dir is None
        else base_dir
    )
    if args.agent_profile is not None:
        return load_agent_profile_from_file(
            args.agent_profile,
            base_settings=base_settings,
            base_dir=resolved_base_dir,
        )

    registry = discover_agent_profiles(
        agents_dir=resolved_agents_dir,
        base_dir=resolved_base_dir,
    )
    discovered = registry.resolve(args.agent)
    effective_profile = apply_default_env_overrides(
        discovered.profile,
        base_settings,
        base_dir=resolved_base_dir,
    )
    return load_agent_profile(
        effective_profile,
        base_settings=base_settings,
        base_dir=resolved_base_dir,
    )
