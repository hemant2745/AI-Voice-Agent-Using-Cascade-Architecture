"""Authoritative Stage 4E agent-specific student field schemas, normalization, and validation."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.services.student_import import mask_phone_number, normalize_indian_phone

SCHEMA_VERSION = "4e.1"

UNIVERSITY_CATALOG: tuple[str, ...] = (
    "Amity University Online",
    "Manipal University Jaipur Online",
    "Jain University Online",
    "NMIMS Global Access (NCDOE)",
    "Lovely Professional University (LPU) Online",
    "Chandigarh University Online",
    "Dr. D.Y. Patil Vidyapeeth Pune Online",
    "D.Y. Patil University Online",
    "Uttaranchal University Online",
    "Shoolini University Online",
    "Sikkim Manipal University Online",
    "Symbiosis Centre for Distance Learning",
    "Suresh Gyan Vihar University",
    "Vignan's Foundation (Vignan Online)",
    "Kurukshetra University Online",
    "Mizoram University Online",
    "Mangalayatan University Online",
)

COURSE_CATALOG: tuple[str, ...] = (
    "Online MBA",
    "Online BBA",
    "Online MCA",
    "Online BCA",
    "Online B.Tech (Working Professionals)",
    "Online M.Tech",
    "Online B.Com",
    "Online M.Com",
    "Online BA",
    "Online MA",
    "Online B.Sc",
    "Executive MBA",
    "PGDM",
    "Diploma to Degree B.Tech",
)

_PENDING_DOCUMENTS_OPTIONS: tuple[str, ...] = (
    "10th Marksheet",
    "12th Marksheet",
    "Graduation Marksheet / Degree",
    "Diploma Marksheet / Certificate",
    "Aadhaar Card / Government ID",
    "Passport Size Photograph",
    "Migration Certificate",
    "Transfer Certificate",
    "DEB ID / ABC ID",
    "Work Experience Certificate",
)

_ELIGIBILITY_RULE_OPTIONS: tuple[str, ...] = (
    "Minimum 1 year experience required after diploma",
    "Eligible (>= 1 year experience)",
    "Not yet eligible (< 1 year experience)",
    "Pending verification",
)

_TIMELINE_OPTIONS: tuple[str, ...] = (
    "Immediate / This Intake",
    "Within 1 Month",
    "1 to 3 Months",
    "Next Admission Cycle",
    "Exploring Options",
)

_QUALIFICATION_OPTIONS: tuple[str, ...] = (
    "12th Pass",
    "Diploma",
    "Graduation (BA / B.Sc / B.Com / BBA / BCA / B.Tech)",
    "Post-Graduation",
    "Working Professional",
)

_LAST_STAGE_OPTIONS: tuple[str, ...] = (
    "stage_1_identity",
    "stage_2_mentorship_pitch",
    "stage_3_diploma_specialization",
    "stage_4_working_experience",
    "stage_5_btech_interest_callback",
)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_URL_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

SENSITIVE_PII_FIELDS: frozenset[str] = frozenset(
    {
        "phone_number",
        "email",
        "registered_phone",
        "registered_email",
        "telegram_invite_link",
    }
)


@dataclass(frozen=True)
class FieldSchema:
    key: str
    label: str
    field_type: str
    required: bool = False
    group: str = "Agent Context"
    placeholder: str = ""
    help_text: str = ""
    default_value: Any = None
    nullable: bool = True
    sensitive: bool = False
    never_speak_tts: bool = False
    allow_custom: bool = False
    options: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    show_in_table: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "field_type": self.field_type,
            "required": self.required,
            "group": self.group,
            "placeholder": self.placeholder,
            "help_text": self.help_text,
            "default_value": self.default_value,
            "nullable": self.nullable,
            "sensitive": self.sensitive,
            "never_speak_tts": self.never_speak_tts,
            "allow_custom": self.allow_custom,
            "options": list(self.options),
            "aliases": list(self.aliases),
            "show_in_table": self.show_in_table,
        }


@dataclass(frozen=True)
class AgentStudentSchema:
    agent_key: str
    display_name: str
    schema_version: str = SCHEMA_VERSION
    description: str = ""
    fields: tuple[FieldSchema, ...] = field(default_factory=tuple)

    @property
    def field_map(self) -> dict[str, FieldSchema]:
        return {f.key: f for f in self.fields}

    @property
    def required_keys(self) -> list[str]:
        return [f.key for f in self.fields if f.required]

    @property
    def optional_keys(self) -> list[str]:
        return [f.key for f in self.fields if not f.required]

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_key": self.agent_key,
            "display_name": self.display_name,
            "schema_version": self.schema_version,
            "description": self.description,
            "required_fields": self.required_keys,
            "optional_fields": self.optional_keys,
            "fields": [f.to_dict() for f in self.fields],
        }


def _common_identity_fields() -> tuple[FieldSchema, ...]:
    return (
        FieldSchema(
            key="student_name",
            label="Student Name",
            field_type="text",
            required=True,
            group="Core Student Identity",
            placeholder="Aarav Sharma",
            help_text="Full name used for identity verification during the call.",
            nullable=False,
            aliases=("full_name", "name", "student"),
            show_in_table=True,
        ),
        FieldSchema(
            key="phone_number",
            label="Phone Number",
            field_type="phone",
            required=True,
            group="Core Student Identity",
            placeholder="+91-9876543210",
            help_text="Primary contact number in normalized E.164 format (+91-XXXXXXXXXX).",
            nullable=False,
            sensitive=True,
            aliases=("phone", "mobile", "mobile_number", "contact", "registered_phone"),
            show_in_table=True,
        ),
    )


_AGENT_SCHEMAS: dict[str, AgentStudentSchema] = {
    "sara_post_admission": AgentStudentSchema(
        agent_key="sara_post_admission",
        display_name="Sara — Post-Admission",
        description=(
            "Requires student identity, enrolled university, enrolled course/program, and assigned mentor details."
        ),
        fields=(
            *_common_identity_fields(),
            FieldSchema(
                key="university_name",
                label="University Name",
                field_type="university_selector",
                required=True,
                group="Admission Details",
                placeholder="Select or enter university",
                help_text="University where the student has taken admission.",
                nullable=False,
                allow_custom=True,
                options=UNIVERSITY_CATALOG,
                aliases=("university", "enrolled_university"),
                show_in_table=True,
            ),
            FieldSchema(
                key="program_name",
                label="Course / Program Name",
                field_type="course_selector",
                required=True,
                group="Admission Details",
                placeholder="Select or enter course",
                help_text="Course or program in which the student is enrolled.",
                nullable=False,
                allow_custom=True,
                options=COURSE_CATALOG,
                aliases=("course", "course_name", "program"),
                show_in_table=True,
            ),
            FieldSchema(
                key="assigned_mentor_name",
                label="Assigned Mentor Name",
                field_type="text",
                required=True,
                group="Mentor Support",
                placeholder="Rohan Verma",
                help_text="Dedicated mentor introduced during the post-admission welcome call.",
                nullable=False,
                aliases=("mentor_name", "mentor"),
                show_in_table=True,
            ),
            FieldSchema(
                key="mentor_is_verified",
                label="Mentor Identity Verified",
                field_type="boolean",
                required=False,
                group="Mentor Support",
                help_text="Enable only when the assigned mentor record has been verified in CRM. Never assumed true automatically.",
                default_value=False,
                nullable=False,
                aliases=("mentor_verified",),
                show_in_table=True,
            ),
            FieldSchema(
                key="assigned_mentor_role",
                label="Assigned Mentor Role",
                field_type="text",
                required=False,
                group="Mentor Support",
                placeholder="Post-Admission Student Mentor",
                aliases=("mentor_role",),
            ),
            FieldSchema(
                key="mentor_support_hours",
                label="Mentor Support Hours",
                field_type="text",
                required=False,
                group="Mentor Support",
                placeholder="Mon-Sat, 10 AM to 6 PM",
                aliases=("mentor_availability",),
            ),
            FieldSchema(
                key="counselor_name",
                label="Admissions Counselor Name",
                field_type="text",
                required=False,
                group="Admission Details",
                placeholder="Priya Nair",
                aliases=("counsellor_name", "assigned_counselor_name"),
            ),
            FieldSchema(
                key="specialization",
                label="Specialization",
                field_type="text",
                required=False,
                group="Admission Details",
                placeholder="Finance / Data Science",
                aliases=("diploma_specialization", "branch"),
            ),
            FieldSchema(
                key="admission_session",
                label="Admission Session / Batch",
                field_type="text",
                required=False,
                group="Admission Details",
                placeholder="July 2026",
                aliases=("batch", "session"),
            ),
            FieldSchema(
                key="full_name_devanagari",
                label="Full Name (Hindi / Devanagari)",
                field_type="text",
                required=False,
                group="Core Student Identity",
                placeholder="आरव शर्मा",
            ),
            FieldSchema(
                key="email",
                label="Registered Email",
                field_type="email",
                required=False,
                group="Core Student Identity",
                placeholder="aarav@example.com",
                sensitive=True,
                aliases=("registered_email", "email_id"),
            ),
            FieldSchema(
                key="preferred_language",
                label="Preferred Language",
                field_type="dropdown",
                required=False,
                group="Core Student Identity",
                default_value="auto",
                options=("auto", "hi-IN", "en-IN"),
            ),
            FieldSchema(
                key="documents_known",
                label="Document Status Known",
                field_type="boolean",
                required=False,
                group="Documents & Benefits",
                help_text="Enable only when verified document status is supplied from CRM.",
                default_value=False,
                nullable=False,
                aliases=("documents_status_known",),
            ),
            FieldSchema(
                key="pending_documents",
                label="Pending Documents",
                field_type="multi_select",
                required=False,
                group="Documents & Benefits",
                allow_custom=True,
                options=_PENDING_DOCUMENTS_OPTIONS,
            ),
            FieldSchema(
                key="cv_kit_eligible",
                label="CV Kit Eligible",
                field_type="boolean",
                required=False,
                group="Documents & Benefits",
                default_value=None,
                nullable=True,
            ),
            FieldSchema(
                key="subsidy_applicable",
                label="Subsidy Applicable",
                field_type="boolean",
                required=False,
                group="Documents & Benefits",
                default_value=False,
                nullable=False,
            ),
            FieldSchema(
                key="referral_eligible",
                label="Referral Program Eligible",
                field_type="boolean",
                required=False,
                group="Documents & Benefits",
                default_value=None,
                nullable=True,
            ),
            FieldSchema(
                key="creator_club_eligible",
                label="Creator Club Eligible",
                field_type="boolean",
                required=False,
                group="Documents & Benefits",
                help_text="Defaults to Unknown unless explicitly confirmed.",
                default_value=None,
                nullable=True,
            ),
        ),
    ),
    "btech_qualification": AgentStudentSchema(
        agent_key="btech_qualification",
        display_name="Sara — B.Tech Qualification",
        description=(
            "Calls Diploma Holders of India leads, pitches 1:1 mentorship, and verifies diploma specialization and work experience."
        ),
        fields=(
            *_common_identity_fields(),
            FieldSchema(
                key="diploma_completed",
                label="Diploma Completed",
                field_type="boolean",
                required=False,
                group="Qualification Context",
                default_value=None,
                nullable=True,
                show_in_table=True,
            ),
            FieldSchema(
                key="specialization",
                label="Diploma Specialization",
                field_type="text",
                required=False,
                group="Qualification Context",
                placeholder="Mechanical / Electrical / Civil / CS",
                aliases=("diploma_specialization", "branch", "diploma_branch"),
                show_in_table=True,
            ),
            FieldSchema(
                key="currently_working",
                label="Currently Working",
                field_type="boolean",
                required=False,
                group="Qualification Context",
                default_value=None,
                nullable=True,
                show_in_table=True,
            ),
            FieldSchema(
                key="work_experience_years",
                label="Work Experience (Years)",
                field_type="number",
                required=False,
                group="Qualification Context",
                placeholder="1.5",
                help_text="Numeric years of work experience (minimum 1 year for working professional B.Tech).",
                aliases=("experience_years", "years_of_experience"),
                show_in_table=True,
            ),
            FieldSchema(
                key="eligibility_rule",
                label="Eligibility Rule",
                field_type="dropdown",
                required=False,
                group="Qualification Context",
                allow_custom=True,
                options=_ELIGIBILITY_RULE_OPTIONS,
            ),
            FieldSchema(
                key="assigned_counselor_name",
                label="Assigned Senior Counselor",
                field_type="text",
                required=False,
                group="Follow-Up & Mentorship",
                placeholder="Neha Kapoor",
                aliases=("counselor_name", "counsellor_name"),
            ),
            FieldSchema(
                key="preferred_callback_time",
                label="Preferred Callback Time",
                field_type="text",
                required=False,
                group="Follow-Up & Mentorship",
                placeholder="Tomorrow 5:00 PM",
                aliases=("callback_time",),
            ),
            FieldSchema(
                key="last_completed_stage",
                label="Last Completed Stage",
                field_type="dropdown",
                required=False,
                group="Follow-Up & Mentorship",
                allow_custom=True,
                options=_LAST_STAGE_OPTIONS,
            ),
            FieldSchema(
                key="telegram_invite_link",
                label="Telegram Invite Link",
                field_type="url",
                required=False,
                group="Protected Links (Never Spoken)",
                placeholder="https://t.me/+invite_token",
                help_text="Stored for CRM/WhatsApp reference only; never spoken aloud by TTS.",
                sensitive=True,
                never_speak_tts=True,
                aliases=("telegram_link",),
            ),
            FieldSchema(
                key="email",
                label="Email Address",
                field_type="email",
                required=False,
                group="Core Student Identity",
                placeholder="vikram@example.com",
                sensitive=True,
                aliases=("registered_email", "email_id"),
            ),
        ),
    ),
    "pre_admission": AgentStudentSchema(
        agent_key="pre_admission",
        display_name="Sara — Pre-Admission",
        description=(
            "Pre-admission enquiry lead qualification requiring student identity and target course enquiry."
        ),
        fields=(
            *_common_identity_fields(),
            FieldSchema(
                key="course_name",
                label="Enquired Course / Program",
                field_type="course_selector",
                required=True,
                group="Enquiry Details",
                placeholder="Select or enter course",
                help_text="Primary program/course the lead enquired about.",
                nullable=False,
                allow_custom=True,
                options=COURSE_CATALOG,
                aliases=("course", "program_name", "program"),
                show_in_table=True,
            ),
            FieldSchema(
                key="qualification",
                label="Highest Qualification",
                field_type="dropdown",
                required=False,
                group="Academic Background",
                placeholder="Select or enter qualification",
                allow_custom=True,
                options=_QUALIFICATION_OPTIONS,
                aliases=("highest_qualification",),
                show_in_table=True,
            ),
            FieldSchema(
                key="preferred_university",
                label="Preferred University",
                field_type="university_selector",
                required=False,
                group="Enquiry Details",
                placeholder="Select or enter university",
                allow_custom=True,
                options=UNIVERSITY_CATALOG,
                aliases=("university", "university_name"),
                show_in_table=True,
            ),
            FieldSchema(
                key="enquiry_purpose",
                label="Enquiry Motivation / Goal",
                field_type="long_text",
                required=False,
                group="Enquiry Details",
                placeholder="Career growth / degree completion while working",
            ),
            FieldSchema(
                key="admission_timeline",
                label="Admission Timeline",
                field_type="dropdown",
                required=False,
                group="Enquiry Details",
                allow_custom=True,
                options=_TIMELINE_OPTIONS,
                show_in_table=True,
            ),
            FieldSchema(
                key="total_budget",
                label="Estimated Fee Budget",
                field_type="text",
                required=False,
                group="Enquiry Details",
                placeholder="1.2L - 1.8L total / EMI preferred",
                aliases=("budget",),
            ),
            FieldSchema(
                key="enquiry_date",
                label="Enquiry Date",
                field_type="date",
                required=False,
                group="Enquiry Details",
                placeholder="YYYY-MM-DD",
            ),
            FieldSchema(
                key="email",
                label="Email Address",
                field_type="email",
                required=False,
                group="Core Student Identity",
                placeholder="student@example.com",
                sensitive=True,
                aliases=("registered_email", "email_id"),
            ),
        ),
    ),
    "sara_creator_club": AgentStudentSchema(
        agent_key="sara_creator_club",
        display_name="Sara — Creator Club",
        description=(
            "Enrolled student Creators Club & referral outreach. Creator Club eligibility defaults strictly to Unknown unless specified."
        ),
        fields=(
            *_common_identity_fields(),
            FieldSchema(
                key="course_name",
                label="Enrolled Course",
                field_type="course_selector",
                required=False,
                group="Enrollment Context",
                placeholder="Select or enter course",
                allow_custom=True,
                options=COURSE_CATALOG,
                aliases=("course", "program_name", "program"),
                show_in_table=True,
            ),
            FieldSchema(
                key="university_name",
                label="Enrolled University",
                field_type="university_selector",
                required=False,
                group="Enrollment Context",
                placeholder="Select or enter university",
                allow_custom=True,
                options=UNIVERSITY_CATALOG,
                aliases=("university",),
                show_in_table=True,
            ),
            FieldSchema(
                key="creator_club_eligible",
                label="Creator Club Eligible",
                field_type="boolean",
                required=False,
                group="Eligibility",
                help_text="Defaults to Unknown (null) and is never assumed eligible automatically.",
                default_value=None,
                nullable=True,
                show_in_table=True,
            ),
            FieldSchema(
                key="email",
                label="Email Address",
                field_type="email",
                required=False,
                group="Core Student Identity",
                placeholder="student@example.com",
                sensitive=True,
                aliases=("registered_email", "email_id"),
            ),
        ),
    ),
}


def get_agent_student_schema(
    agent_key: str,
    *,
    display_name: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> AgentStudentSchema:
    """Return the authoritative `AgentStudentSchema` for `agent_key`."""
    cleaned = str(agent_key or "").strip()
    if cleaned in _AGENT_SCHEMAS:
        schema = _AGENT_SCHEMAS[cleaned]
        if display_name and display_name != schema.display_name:
            return AgentStudentSchema(
                agent_key=schema.agent_key,
                display_name=display_name,
                schema_version=schema.schema_version,
                description=schema.description,
                fields=schema.fields,
            )
        return schema

    # Extensible fallback for any future folder-based agent declared via context_fields
    extra_fields: list[FieldSchema] = list(_common_identity_fields())
    known_keys = {f.key for f in extra_fields}
    raw_cf = metadata.get("context_fields") if isinstance(metadata, Mapping) else None
    if isinstance(raw_cf, Sequence) and not isinstance(raw_cf, (str, bytes)):
        for raw_key in raw_cf:
            key = str(raw_key or "").strip()
            if not key or key in known_keys or key in {"full_name"}:
                continue
            known_keys.add(key)
            extra_fields.append(
                FieldSchema(
                    key=key,
                    label=key.replace("_", " ").title(),
                    field_type="url" if "link" in key or "url" in key else "text",
                    required=False,
                    sensitive=key in SENSITIVE_PII_FIELDS,
                    never_speak_tts=("link" in key or "url" in key),
                )
            )
    return AgentStudentSchema(
        agent_key=cleaned or "generic",
        display_name=display_name or cleaned or "Custom Agent",
        schema_version=SCHEMA_VERSION,
        description="Dynamic schema derived from agent metadata context fields.",
        fields=tuple(extra_fields),
    )


def list_all_agent_student_schemas() -> list[AgentStudentSchema]:
    return list(_AGENT_SCHEMAS.values())


def schema_from_snapshot(
    snapshot_dict: Mapping[str, Any] | None,
    *,
    agent_key: str,
    display_name: str | None = None,
) -> AgentStudentSchema:
    """Reconstruct an `AgentStudentSchema` from a frozen campaign snapshot if present."""
    if not isinstance(snapshot_dict, Mapping) or not isinstance(snapshot_dict.get("fields"), list):
        return get_agent_student_schema(agent_key, display_name=display_name)
    parsed_fields: list[FieldSchema] = []
    for raw in snapshot_dict["fields"]:
        if not isinstance(raw, Mapping) or not raw.get("key"):
            continue
        parsed_fields.append(
            FieldSchema(
                key=str(raw["key"]),
                label=str(raw.get("label") or raw["key"]),
                field_type=str(raw.get("field_type") or "text"),
                required=bool(raw.get("required", False)),
                group=str(raw.get("group") or "Agent Context"),
                placeholder=str(raw.get("placeholder") or ""),
                help_text=str(raw.get("help_text") or ""),
                default_value=raw.get("default_value"),
                nullable=bool(raw.get("nullable", True)),
                sensitive=bool(raw.get("sensitive", False)),
                never_speak_tts=bool(raw.get("never_speak_tts", False)),
                allow_custom=bool(raw.get("allow_custom", False)),
                options=tuple(str(o) for o in (raw.get("options") or ())),
                aliases=tuple(str(a) for a in (raw.get("aliases") or ())),
                show_in_table=bool(raw.get("show_in_table", False)),
            )
        )
    if not parsed_fields:
        return get_agent_student_schema(agent_key, display_name=display_name)
    return AgentStudentSchema(
        agent_key=str(snapshot_dict.get("agent_key") or agent_key),
        display_name=str(snapshot_dict.get("display_name") or display_name or agent_key),
        schema_version=str(snapshot_dict.get("schema_version") or SCHEMA_VERSION),
        description=str(snapshot_dict.get("description") or ""),
        fields=tuple(parsed_fields),
    )


def _coerce_bool_value(raw: Any, *, field_label: str, nullable: bool, default_val: Any) -> Any:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default_val if not nullable else None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in {"true", "yes", "1", "y", "haan", "han"}:
            return True
        if norm in {"false", "no", "0", "n", "nahi"}:
            return False
        if norm in {"unknown", "null", "na", "n/a", "none", "unset"}:
            return None if nullable else bool(default_val)
    raise ValueError(f"{field_label} must be a boolean value (Yes/No).")


def _coerce_multi_select(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = [p.strip() for p in re.split(r"[,;|]", raw) if p.strip()]
        return parts
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        out: list[str] = []
        for item in raw:
            if isinstance(item, Mapping):
                name = str(item.get("name") or "").strip()
                if name:
                    out.append(name)
            else:
                text = str(item or "").strip()
                if text:
                    out.append(text)
        return out
    raise ValueError("Multi-select value must be a list or comma-separated text.")


def _extract_value_with_aliases(source: Mapping[str, Any], field_def: FieldSchema) -> Any:
    if field_def.key in source:
        val = source.get(field_def.key)
        if val is not None and (not isinstance(val, str) or val.strip() != ""):
            return val
    for alias in field_def.aliases:
        if alias in source:
            val = source.get(alias)
            if val is not None and (not isinstance(val, str) or val.strip() != ""):
                return val
    # Return explicit None/False/0 if explicitly set under canonical key
    if field_def.key in source:
        return source.get(field_def.key)
    for alias in field_def.aliases:
        if alias in source:
            return source.get(alias)
    return _MISSING


_MISSING = object()


def _flatten_legacy_student_additional(raw_additional: Mapping[str, Any] | None) -> dict[str, Any]:
    """Flatten nested post-admission legacy dicts (`mentor`, `cv_kit`, `creator_club`, etc.) into canonical keys."""
    if not isinstance(raw_additional, Mapping):
        return {}
    out: dict[str, Any] = dict(raw_additional)
    # Canonical renames for legacy keys
    if "diploma_specialization" in out and "specialization" not in out:
        out["specialization"] = out["diploma_specialization"]
    if "documents_status_known" in out and "documents_known" not in out:
        out["documents_known"] = out["documents_status_known"]
    mentor = out.get("mentor")
    if isinstance(mentor, Mapping):
        if mentor.get("name") and not out.get("assigned_mentor_name"):
            out["assigned_mentor_name"] = mentor.get("name")
        if mentor.get("role") and not out.get("assigned_mentor_role"):
            out["assigned_mentor_role"] = mentor.get("role")
        if mentor.get("availability") and not out.get("mentor_support_hours"):
            out["mentor_support_hours"] = mentor.get("availability")
        if "is_verified" in mentor and "mentor_is_verified" not in out:
            out["mentor_is_verified"] = bool(mentor.get("is_verified"))
    cv_kit = out.get("cv_kit")
    if isinstance(cv_kit, Mapping) and "cv_kit_eligible" not in out:
        out["cv_kit_eligible"] = cv_kit.get("eligible")
    subsidy = out.get("subsidy")
    if isinstance(subsidy, Mapping) and "subsidy_applicable" not in out:
        out["subsidy_applicable"] = bool(subsidy.get("applicable", False))
    referral = out.get("referral")
    if isinstance(referral, Mapping) and "referral_eligible" not in out:
        out["referral_eligible"] = referral.get("eligible")
    creator_club = out.get("creator_club")
    if isinstance(creator_club, Mapping) and "creator_club_eligible" not in out:
        # Respect nullable unknown default — never coerce None to True
        out["creator_club_eligible"] = creator_club.get("eligible")
    return out


def validate_and_normalize_agent_data(
    schema: AgentStudentSchema,
    payload: Mapping[str, Any],
    *,
    strict_required: bool = True,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Normalize aliases, coerce types, and validate against `schema`.

    Returns `(normalized_dict, missing_required_keys, validation_errors)`.
    """
    normalized: dict[str, Any] = {}
    missing_required: list[str] = []
    errors: list[str] = []

    flat_input = _flatten_legacy_student_additional(payload)

    for field_def in schema.fields:
        raw_val = _extract_value_with_aliases(flat_input, field_def)
        if raw_val is _MISSING:
            val = field_def.default_value
        else:
            val = raw_val

        # Treat empty strings cleanly
        if isinstance(val, str):
            val = val.strip()
            if val == "":
                val = field_def.default_value

        try:
            if field_def.field_type == "boolean":
                # Mandatory Correction #1 & #2: creator_club_eligible stays None, mentor_is_verified stays False
                coerced = _coerce_bool_value(
                    val,
                    field_label=field_def.label,
                    nullable=field_def.nullable,
                    default_val=field_def.default_value,
                )
                normalized[field_def.key] = coerced
                if field_def.required and coerced is None:
                    missing_required.append(field_def.key)
                continue

            if field_def.field_type == "multi_select":
                items = _coerce_multi_select(val)
                if items:
                    normalized[field_def.key] = items
                elif field_def.required:
                    missing_required.append(field_def.key)
                continue

            if field_def.field_type == "number":
                if val is None:
                    normalized[field_def.key] = None
                    if field_def.required:
                        missing_required.append(field_def.key)
                    continue
                if isinstance(val, bool):
                    raise ValueError(f"{field_def.label} must be a valid number.")
                num = float(val)
                if num < 0 or num > 70:
                    raise ValueError(f"{field_def.label} must be between 0 and 70.")
                normalized[field_def.key] = int(num) if num.is_integer() else round(num, 2)
                continue

            if val is None:
                if field_def.required:
                    missing_required.append(field_def.key)
                continue

            text = str(val).strip()
            if not text:
                if field_def.required:
                    missing_required.append(field_def.key)
                continue

            if field_def.field_type == "phone":
                norm_phone = normalize_indian_phone(text)
                if norm_phone is None:
                    raise ValueError("Phone number must contain a valid 10-digit Indian mobile number.")
                normalized[field_def.key] = norm_phone
            elif field_def.field_type == "email":
                if not _EMAIL_RE.match(text):
                    raise ValueError(f"{field_def.label} must be a valid email address.")
                normalized[field_def.key] = text.lower()
            elif field_def.field_type == "url":
                if not _URL_RE.match(text):
                    raise ValueError(f"{field_def.label} must start with http:// or https://.")
                normalized[field_def.key] = text
            elif field_def.field_type == "date":
                if not _DATE_RE.match(text):
                    raise ValueError(f"{field_def.label} must use YYYY-MM-DD format.")
                normalized[field_def.key] = text
            elif (
                field_def.field_type in {"dropdown", "university_selector", "course_selector"}
                and field_def.options
                and not field_def.allow_custom
                and text not in field_def.options
            ):
                raise ValueError(
                    f"{field_def.label} must be one of: {', '.join(field_def.options)}."
                )
            else:
                normalized[field_def.key] = text
        except ValueError as exc:
            errors.append(str(exc))

    # Preserve non-conflicting extra custom fields only under canonical names
    alias_to_canonical: dict[str, str] = {}
    for f in schema.fields:
        for alias in f.aliases:
            alias_to_canonical[alias] = f.key

    if strict_required and missing_required:
        labels = [schema.field_map[k].label for k in missing_required if k in schema.field_map]
        errors.append(f"Missing required field(s) for {schema.display_name}: {', '.join(labels)}.")

    return normalized, missing_required, errors


def build_effective_student_payload(
    *,
    student_name: str,
    phone_number: str,
    email: str | None,
    course: str | None,
    university: str | None,
    qualification: str | None,
    additional_data: Mapping[str, Any] | None,
    profile_data: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Combine core `Student` columns, flattened `additional_data`, and agent profile values."""
    combined: dict[str, Any] = _flatten_legacy_student_additional(additional_data)
    # Core student fields provide shared baselines
    combined["student_name"] = student_name
    combined["full_name"] = student_name
    combined["phone_number"] = phone_number
    if email:
        combined.setdefault("email", email)
    if course:
        combined.setdefault("course", course)
    if university:
        combined.setdefault("university", university)
    if qualification:
        combined.setdefault("qualification", qualification)

    # Agent-specific profile values take precedence for that agent
    if isinstance(profile_data, Mapping):
        for k, v in _flatten_legacy_student_additional(profile_data).items():
            if v is not None and (not isinstance(v, str) or v.strip() != ""):
                combined[k] = v
            elif k not in combined:
                combined[k] = v
    return combined


def extract_profile_storage_dict(
    schema: AgentStudentSchema,
    normalized: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract agent-specific fields stored inside `student_agent_profiles.profile_data`."""
    core_only = {"student_name", "phone_number"}
    stored: dict[str, Any] = {}
    for f in schema.fields:
        if f.key in core_only:
            continue
        if f.key in normalized:
            stored[f.key] = normalized[f.key]
        elif f.default_value is not None or f.key == "creator_club_eligible":
            stored[f.key] = f.default_value
    return stored


def build_runtime_student_dict(
    *,
    student_id: str,
    student_name: str,
    phone_number: str,
    email: str | None,
    course: str | None,
    university: str | None,
    qualification: str | None,
    additional_data: Mapping[str, Any] | None,
    agent_key: str,
    profile_data: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build runtime `student_data` mapped cleanly for `StudentContext` and `GenericRoleAdapter`.

    Mandatory rules enforced:
    - `mentor.is_verified` is NEVER hardcoded True; derived strictly from explicit `mentor_is_verified`
      (or nested legacy `mentor.is_verified`), defaulting False.
    - `creator_club.eligible` defaults strictly to None (unknown), NEVER True.
    - Normalized canonical keys (`specialization`, `documents_known`, `university_name`, `program_name`)
      are mapped without breaking existing workflows.
    """
    effective = build_effective_student_payload(
        student_name=student_name,
        phone_number=phone_number,
        email=email,
        course=course,
        university=university,
        qualification=qualification,
        additional_data=additional_data,
        profile_data=profile_data,
    )

    schema = get_agent_student_schema(agent_key)
    normalized, _, _ = validate_and_normalize_agent_data(
        schema,
        effective,
        strict_required=False,
    )

    uni_val = (
        normalized.get("university_name")
        or normalized.get("preferred_university")
        or university
    )
    prog_val = (
        normalized.get("program_name")
        or normalized.get("course_name")
        or course
    )
    qual_val = normalized.get("qualification") or qualification
    email_val = normalized.get("email") or email

    runtime_dict: dict[str, Any] = {
        "student_id": student_id,
        "student_name": normalized.get("student_name") or student_name,
        "full_name": normalized.get("student_name") or student_name,
        "phone_number": normalized.get("phone_number") or phone_number,
        "registered_phone": normalized.get("phone_number") or phone_number,
        "email": email_val,
        "registered_email": email_val,
        "course": prog_val,
        "course_name": normalized.get("course_name") or prog_val,
        "program_name": normalized.get("program_name") or prog_val,
        "university": uni_val,
        "university_name": normalized.get("university_name") or uni_val,
        "preferred_university": normalized.get("preferred_university") or uni_val,
        "qualification": qual_val,
    }

    # Copy normalized agent fields cleanly into runtime dict
    for k, v in normalized.items():
        if v is not None and k not in runtime_dict:
            runtime_dict[k] = v

    # Preserve non-conflicting legacy metadata if present
    if isinstance(additional_data, Mapping):
        for k, v in additional_data.items():
            if isinstance(k, str) and v is not None and k not in runtime_dict:
                runtime_dict[k] = v

    # Post-Admission StudentContext structured mapping
    if agent_key == "sara_post_admission":
        raw_mentor = effective.get("mentor")
        mentor_name = normalized.get("assigned_mentor_name")
        mentor_role = normalized.get("assigned_mentor_role")
        mentor_hours = normalized.get("mentor_support_hours")
        mentor_verified = bool(normalized.get("mentor_is_verified", False))
        mentor_contact = (
            raw_mentor.get("contact")
            if isinstance(raw_mentor, Mapping) and raw_mentor.get("contact")
            else effective.get("mentor_contact")
        )
        if mentor_name or mentor_role or mentor_hours or isinstance(raw_mentor, Mapping):
            runtime_dict["mentor"] = {
                "name": mentor_name,
                "role": mentor_role,
                "contact": mentor_contact,
                "availability": mentor_hours,
                "is_verified": mentor_verified,
            }

        pending_docs_raw = normalized.get("pending_documents") or []
        docs_list: list[dict[str, Any]] = []
        if isinstance(effective.get("documents"), list) and effective["documents"]:
            docs_list = list(effective["documents"])
        elif isinstance(pending_docs_raw, list) and pending_docs_raw:
            docs_list = [{"name": str(name), "status": "pending"} for name in pending_docs_raw if str(name).strip()]
        runtime_dict["documents"] = docs_list
        runtime_dict["documents_known"] = bool(
            normalized.get("documents_known", bool(docs_list))
        )

        cv_elig = normalized.get("cv_kit_eligible")
        if cv_elig is not None and "cv_kit" not in runtime_dict:
            runtime_dict["cv_kit"] = {
                "eligible": bool(cv_elig),
                "is_verified": bool(effective.get("cv_kit_is_verified", False)),
            }

        sub_app = normalized.get("subsidy_applicable")
        if sub_app is not None and "subsidy" not in runtime_dict:
            runtime_dict["subsidy"] = {
                "applicable": bool(sub_app),
                "is_verified": bool(effective.get("subsidy_is_verified", False)),
            }

        ref_elig = normalized.get("referral_eligible")
        if ref_elig is not None and "referral" not in runtime_dict:
            runtime_dict["referral"] = {
                "eligible": bool(ref_elig),
                "is_verified": bool(effective.get("referral_is_verified", False)),
            }

    # Creator Club defaults strictly to unknown (None), never True
    cc_elig = normalized.get("creator_club_eligible")
    if "creator_club" not in runtime_dict:
        runtime_dict["creator_club"] = {
            "eligible": cc_elig if isinstance(cc_elig, bool) else None,
            "is_verified": bool(effective.get("creator_club_is_verified", False)),
        }

    return runtime_dict


def masked_student_log_label(student_name: str, phone_number: str) -> str:
    return f"{student_name} ({mask_phone_number(phone_number)})"
