"""Typed data models and validation for College Vidya post-admission calls."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class DocumentStatus(str, Enum):
    """Explicit verification status for a student admission document."""

    VERIFIED = "verified"
    PENDING = "pending"
    UNDER_REVIEW = "under_review"
    NOT_REQUIRED = "not_required"
    UNKNOWN = "unknown"


class FeedbackSentiment(str, Enum):
    """Sentiment classification captured for counselor or experience feedback."""

    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class PostAdmissionStage(str, Enum):
    """Strict Python-owned post-admission workflow lifecycle stages."""

    CALL_OPENING = "CALL_OPENING"
    AVAILABILITY_CONFIRMATION = "AVAILABILITY_CONFIRMATION"
    RECORDING_DISCLOSURE = "RECORDING_DISCLOSURE"
    IDENTITY_VERIFICATION = "IDENTITY_VERIFICATION"
    BUSY_CALLBACK = "BUSY_CALLBACK"
    WRONG_PERSON = "WRONG_PERSON"
    CONGRATULATIONS = "CONGRATULATIONS"
    CONTACT_VERIFICATION = "CONTACT_VERIFICATION"
    COUNSELOR_FEEDBACK = "COUNSELOR_FEEDBACK"
    EXPERIENCE_FEEDBACK = "EXPERIENCE_FEEDBACK"
    MENTOR_INTRO_AND_SUPPORT = "MENTOR_INTRO_AND_SUPPORT"
    DOCUMENT_FOLLOWUP = "DOCUMENT_FOLLOWUP"
    CV_KIT_EXPLANATION = "CV_KIT_EXPLANATION"
    SUBSIDY_INFO = "SUBSIDY_INFO"
    FEEDBACK_LINK = "FEEDBACK_LINK"
    REFERRAL_PROGRAM = "REFERRAL_PROGRAM"
    CREATOR_CLUB = "CREATOR_CLUB"
    QUESTIONS_AND_CONCERNS = "QUESTIONS_AND_CONCERNS"
    CALL_CLOSURE = "CALL_CLOSURE"


class StudentContextValidationError(ValueError):
    """Raised when incoming structured student context data is invalid."""


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _clean_bool(value: Any, *, field_name: str, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    raise StudentContextValidationError(f"Field '{field_name}' must be a boolean.")


@dataclass(frozen=True)
class DocumentItem:
    """Single student document record with explicit verification status."""

    name: str
    status: DocumentStatus = DocumentStatus.UNKNOWN
    remarks: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DocumentItem:
        """Validate and construct a `DocumentItem` from a mapping."""
        if not isinstance(payload, dict):
            raise StudentContextValidationError("Each document entry must be a mapping.")
        name = _clean_optional_str(payload.get("name"))
        if not name:
            raise StudentContextValidationError("Document 'name' must be non-empty.")

        raw_status = _clean_optional_str(payload.get("status"))
        if raw_status is None:
            status = DocumentStatus.UNKNOWN
        else:
            normalized = raw_status.lower().replace("-", "_").replace(" ", "_")
            try:
                status = DocumentStatus(normalized)
            except ValueError as exc:
                allowed = ", ".join(s.value for s in DocumentStatus)
                raise StudentContextValidationError(
                    f"Invalid document status '{raw_status}' for '{name}'. Allowed: {allowed}."
                ) from exc

        return cls(
            name=name,
            status=status,
            remarks=_clean_optional_str(payload.get("remarks")),
        )


@dataclass(frozen=True)
class MentorInfo:
    """Verified or unverified assigned post-admission mentor metadata."""

    name: str | None = None
    role: str | None = None
    contact: str | None = None
    availability: str | None = None
    is_verified: bool = False

    @property
    def has_verified_identity(self) -> bool:
        """Return True when mentor record is verified and has a non-empty name."""
        return self.is_verified and bool(self.name)

    @property
    def has_verified_contact(self) -> bool:
        """Return True when mentor record is verified and includes contact details."""
        return self.is_verified and bool(self.contact)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MentorInfo:
        """Validate and construct `MentorInfo` from a mapping."""
        if not isinstance(payload, dict):
            raise StudentContextValidationError("'mentor' must be a mapping.")
        return cls(
            name=_clean_optional_str(payload.get("name")),
            role=_clean_optional_str(payload.get("role")),
            contact=_clean_optional_str(payload.get("contact")),
            availability=_clean_optional_str(payload.get("availability")),
            is_verified=_clean_bool(
                payload.get("is_verified"), field_name="mentor.is_verified", default=False
            ),
        )


@dataclass(frozen=True)
class CVKitInfo:
    """Verified College Vidya CV Kit eligibility and dispatch context."""

    eligible: bool | None = None
    status: str | None = None
    details: str | None = None
    is_verified: bool = False

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CVKitInfo:
        """Validate and construct `CVKitInfo` from a mapping."""
        if not isinstance(payload, dict):
            raise StudentContextValidationError("'cv_kit' must be a mapping.")
        raw_eligible = payload.get("eligible")
        if raw_eligible is not None and not isinstance(raw_eligible, bool):
            raise StudentContextValidationError("'cv_kit.eligible' must be a boolean.")
        return cls(
            eligible=raw_eligible,
            status=_clean_optional_str(payload.get("status")),
            details=_clean_optional_str(payload.get("details")),
            is_verified=_clean_bool(
                payload.get("is_verified"), field_name="cv_kit.is_verified", default=False
            ),
        )


@dataclass(frozen=True)
class SubsidyInfo:
    """Verified conditional subsidy details for the student."""

    applicable: bool = False
    scheme_name: str | None = None
    details: str | None = None
    status: str | None = None
    is_verified: bool = False

    @property
    def is_eligible_and_verified(self) -> bool:
        """Return True only when subsidy applies and verified details were supplied."""
        return (
            self.applicable
            and self.is_verified
            and bool(self.details or self.scheme_name)
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SubsidyInfo:
        """Validate and construct `SubsidyInfo` from a mapping."""
        if not isinstance(payload, dict):
            raise StudentContextValidationError("'subsidy' must be a mapping.")
        return cls(
            applicable=_clean_bool(
                payload.get("applicable"), field_name="subsidy.applicable", default=False
            ),
            scheme_name=_clean_optional_str(payload.get("scheme_name")),
            details=_clean_optional_str(payload.get("details")),
            status=_clean_optional_str(payload.get("status")),
            is_verified=_clean_bool(
                payload.get("is_verified"), field_name="subsidy.is_verified", default=False
            ),
        )


@dataclass(frozen=True)
class ReferralProgramInfo:
    """Verified referral program details supplied for the student."""

    eligible: bool | None = None
    reward_amount: int | float | str | None = None
    terms: str | None = None
    details: str | None = None
    is_verified: bool = False

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ReferralProgramInfo:
        """Validate and construct `ReferralProgramInfo` from a mapping."""
        if not isinstance(payload, dict):
            raise StudentContextValidationError("'referral' must be a mapping.")
        raw_eligible = payload.get("eligible")
        if raw_eligible is not None and not isinstance(raw_eligible, bool):
            raise StudentContextValidationError("'referral.eligible' must be a boolean.")
        raw_amount = payload.get("reward_amount")
        reward_amount: int | float | str | None
        if raw_amount is None:
            reward_amount = None
        elif isinstance(raw_amount, (int, float)) and not isinstance(raw_amount, bool):
            reward_amount = raw_amount
        else:
            reward_amount = _clean_optional_str(raw_amount)
        return cls(
            eligible=raw_eligible,
            reward_amount=reward_amount,
            terms=_clean_optional_str(payload.get("terms")),
            details=_clean_optional_str(payload.get("details")),
            is_verified=_clean_bool(
                payload.get("is_verified"), field_name="referral.is_verified", default=False
            ),
        )


@dataclass(frozen=True)
class CreatorClubInfo:
    """Verified College Vidya Creator Club details supplied for the student."""

    eligible: bool | None = None
    details: str | None = None
    is_verified: bool = False

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CreatorClubInfo:
        """Validate and construct `CreatorClubInfo` from a mapping."""
        if not isinstance(payload, dict):
            raise StudentContextValidationError("'creator_club' must be a mapping.")
        raw_eligible = payload.get("eligible")
        if raw_eligible is not None and not isinstance(raw_eligible, bool):
            raise StudentContextValidationError("'creator_club.eligible' must be a boolean.")
        return cls(
            eligible=raw_eligible,
            details=_clean_optional_str(payload.get("details")),
            is_verified=_clean_bool(
                payload.get("is_verified"),
                field_name="creator_club.is_verified",
                default=False,
            ),
        )


@dataclass(frozen=True)
class StudentContext:
    """Validated post-admission student context injected into workflow calls."""

    student_id: str
    full_name: str
    full_name_devanagari: str | None = None
    preferred_language: str = "auto"
    registered_phone: str | None = None
    registered_email: str | None = None
    university_name: str | None = None
    program_name: str | None = None
    specialization: str | None = None
    admission_status: str | None = None
    admission_session: str | None = None
    counselor_name: str | None = None
    support_contact: str | None = None
    mentor: MentorInfo | None = None
    documents: tuple[DocumentItem, ...] = ()
    documents_known: bool = False
    cv_kit: CVKitInfo | None = None
    subsidy: SubsidyInfo | None = None
    referral: ReferralProgramInfo | None = None
    creator_club: CreatorClubInfo | None = None

    @property
    def pending_documents(self) -> tuple[DocumentItem, ...]:
        """Return only documents explicitly marked as `pending`."""
        return tuple(d for d in self.documents if d.status == DocumentStatus.PENDING)

    @property
    def has_pending_documents(self) -> bool:
        """Return True strictly when verified document records list pending items."""
        return len(self.pending_documents) > 0

    @property
    def has_applicable_subsidy(self) -> bool:
        """Return True strictly when verified subsidy details apply to this student."""
        return self.subsidy is not None and self.subsidy.is_eligible_and_verified

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> StudentContext:
        """Validate and construct a `StudentContext` from a raw dictionary."""
        if not isinstance(payload, dict):
            raise StudentContextValidationError("Student context payload must be a dictionary.")

        student_id = _clean_optional_str(payload.get("student_id"))
        full_name = _clean_optional_str(payload.get("full_name"))
        if not student_id:
            raise StudentContextValidationError("Missing required 'student_id'.")
        if not full_name:
            raise StudentContextValidationError("Missing required 'full_name'.")

        preferred_language = _clean_optional_str(payload.get("preferred_language")) or "auto"
        if preferred_language not in {"auto", "en-IN", "hi-IN"}:
            raise StudentContextValidationError(
                f"Invalid 'preferred_language' '{preferred_language}'. Use auto, en-IN, or hi-IN."
            )

        raw_mentor = payload.get("mentor")
        mentor = MentorInfo.from_dict(raw_mentor) if raw_mentor is not None else None

        raw_docs = payload.get("documents")
        if raw_docs is None:
            documents: tuple[DocumentItem, ...] = ()
        else:
            if not isinstance(raw_docs, list):
                raise StudentContextValidationError("'documents' must be a list of objects.")
            documents = tuple(DocumentItem.from_dict(item) for item in raw_docs)

        documents_known_raw = payload.get("documents_known")
        if documents_known_raw is None:
            # An explicit non-empty documents list indicates record data was supplied.
            documents_known = bool(documents)
        else:
            documents_known = _clean_bool(
                documents_known_raw, field_name="documents_known", default=False
            )

        raw_cv_kit = payload.get("cv_kit")
        cv_kit = CVKitInfo.from_dict(raw_cv_kit) if raw_cv_kit is not None else None

        raw_subsidy = payload.get("subsidy")
        subsidy = SubsidyInfo.from_dict(raw_subsidy) if raw_subsidy is not None else None

        raw_referral = payload.get("referral")
        if raw_referral is not None:
            referral = ReferralProgramInfo.from_dict(raw_referral)
        elif payload.get("referral_amount") is not None or payload.get("referral_terms") is not None:
            referral = ReferralProgramInfo.from_dict(
                {
                    "eligible": True,
                    "reward_amount": payload.get("referral_amount"),
                    "terms": payload.get("referral_terms"),
                    "is_verified": bool(payload.get("referral_is_verified", True)),
                }
            )
        else:
            referral = None

        raw_creator_club = payload.get("creator_club")
        creator_club = (
            CreatorClubInfo.from_dict(raw_creator_club)
            if raw_creator_club is not None
            else None
        )

        return cls(
            student_id=student_id,
            full_name=full_name,
            full_name_devanagari=_clean_optional_str(payload.get("full_name_devanagari")),
            preferred_language=preferred_language,
            registered_phone=_clean_optional_str(payload.get("registered_phone")),
            registered_email=_clean_optional_str(payload.get("registered_email")),
            university_name=_clean_optional_str(payload.get("university_name")),
            program_name=_clean_optional_str(payload.get("program_name")),
            specialization=_clean_optional_str(payload.get("specialization")),
            admission_status=_clean_optional_str(payload.get("admission_status")),
            admission_session=_clean_optional_str(payload.get("admission_session")),
            counselor_name=_clean_optional_str(payload.get("counselor_name")),
            support_contact=_clean_optional_str(payload.get("support_contact")),
            mentor=mentor,
            documents=documents,
            documents_known=documents_known,
            cv_kit=cv_kit,
            subsidy=subsidy,
            referral=referral,
            creator_club=creator_club,
        )

    @classmethod
    def from_json_file(cls, file_path: Path | str) -> StudentContext:
        """Load and validate a `StudentContext` from a UTF-8 JSON file."""
        path = Path(file_path)
        if not path.exists():
            raise StudentContextValidationError(
                f"Student context file not found: '{path}'."
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise StudentContextValidationError(
                f"Invalid JSON in student context file '{path}': {exc}"
            ) from exc
        return cls.from_dict(data)


@dataclass
class FeedbackSummary:
    """Independent structured capture for either counselor or overall experience feedback."""

    collected: bool = False
    rating: int | None = None
    sentiment: FeedbackSentiment = FeedbackSentiment.UNKNOWN
    notes: str = ""
    unresolved_complaint: str | None = None


@dataclass
class WorkflowSessionState:
    """Mutable Python-owned workflow state stored outside bounded Gemini history."""

    stage: PostAdmissionStage = PostAdmissionStage.CALL_OPENING
    opening_delivered: bool = False
    recording_disclosed: bool = False
    identity_verified: bool = False
    wrong_person_detected: bool = False
    wrong_person_prompted: bool = False
    congratulations_delivered: bool = False
    counselor_feedback_prompted: bool = False
    counselor_feedback: FeedbackSummary = field(default_factory=FeedbackSummary)
    experience_feedback: FeedbackSummary = field(default_factory=FeedbackSummary)
    mentor_intro_done: bool = False
    document_followup_prompted: bool = False
    document_followup_done: bool = False
    cv_kit_explained: bool = False
    subsidy_explained: bool = False
    questions_prompted: bool = False
    questions_addressed: bool = False
    call_closed: bool = False
    escalated_to_mentor: bool = False
    unresolved_concerns: list[str] = field(default_factory=list)
    completed_stages: list[PostAdmissionStage] = field(default_factory=list)
    active_topic_hint: str | None = None
    active_language: str = "hi-IN"
    busy_detected: bool = False
    busy_prompted: bool = False
    callback_time: str | None = None
    callback_declined: bool = False
    contact_step: str = "phone_check"
    phone_verified: bool | None = None
    email_verified: bool | None = None
    pending_phone_correction: str | None = None
    pending_email_correction: str | None = None
    contact_followup_needed: bool = False
    contact_verified: bool | None = None
    feedback_link_announced: bool = False
    referral_shared: bool = False
    creator_club_shared: bool = False


@dataclass(frozen=True)
class WorkflowTurnDirective:
    """Result of preparing one workflow turn before invoking Gemini."""

    stage: PostAdmissionStage
    system_instruction: str
    privacy_restricted: bool
    early_topic: str | None = None
    forced_reply: str | None = None
    call_closed: bool = False
    active_language: str = "hi-IN"
