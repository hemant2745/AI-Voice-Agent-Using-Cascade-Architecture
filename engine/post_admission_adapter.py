"""Privacy-gated, prompt-driven role adapter for College Vidya Post-Admission calls."""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from typing import Any

from conversation.filters import is_incomplete_speech_fragment
from engine.conversation_engine import PreparedTurn
from security import (
    InputGateAction,
    InputGateResult,
    InputSecurityGate,
    OutputGateResult,
    OutputSecurityGate,
    SecurityPolicy,
    SecurityState,
)
from workflows.context_builder import format_referral_reward
from workflows.models import (
    DocumentStatus,
    FeedbackSentiment,
    FeedbackSummary,
    PostAdmissionStage,
    StudentContext,
)
from workflows.stages import (
    classify_availability_response,
    classify_document_upload_response,
    detect_early_topic,
    extract_callback_time,
    extract_feedback_from_text,
    is_busy_student_response,
    is_closing_confirmation,
    is_document_acknowledgment,
    is_explicit_call_ending,
    resolve_turn_language,
)

logger = logging.getLogger("college_vidya_agent.engine.post_admission_adapter")

_UNVERIFIED_PHRASES = (
    "thanks for confirming",
    "thank you for confirming",
    "thank you so much for confirming",
    "for confirming",
    "now that i know i m speaking with you",
    "now that i know i'm speaking with you",
    "congratulations",
    "upcoming classes",
    "your classes",
    "your admission",
    "your course",
    "your program",
    "your university",
    "your counselor",
    "your mentor",
    "cv kit",
    "subsidy",
    "document",
)

_DEFAULT_PRIVACY_FALLBACK = (
    "I'm sorry, I didn't quite catch that. Could you please repeat what you said?"
)


def _collect_protected_values(student: StudentContext) -> tuple[str, ...]:
    """Collect non-empty student fields that must never leak before identity verification."""
    values: list[str] = []
    for item in (
        student.university_name,
        student.program_name,
        student.specialization,
        student.admission_status,
        student.counselor_name,
        student.registered_phone,
        student.registered_email,
    ):
        if item:
            values.append(item)
    if student.mentor is not None:
        for item in (
            student.mentor.name,
            student.mentor.contact,
            student.mentor.availability,
            student.mentor.role,
        ):
            if item:
                values.append(item)
    for doc in student.documents:
        if doc.name:
            values.append(doc.name)
    if student.cv_kit and student.cv_kit.details:
        values.append(student.cv_kit.details)
    if student.subsidy:
        for item in (student.subsidy.scheme_name, student.subsidy.details):
            if item:
                values.append(item)
    return tuple(v for v in values if len(v.strip()) > 3)


def build_post_admission_security_policy(
    student: StudentContext,
    *,
    secrets: tuple[str, ...] = (),
) -> SecurityPolicy:
    """Build the authoritative Python-owned `SecurityPolicy` for a student session."""
    target_names = tuple(
        n for n in (student.full_name, student.full_name_devanagari) if n
    )
    never_disclose = (
        (student.mentor.contact,)
        if (student.mentor is not None and student.mentor.contact)
        else ()
    )
    return SecurityPolicy(
        require_identity_verification=True,
        target_names=target_names,
        protected_values=_collect_protected_values(student),
        never_disclose_values=never_disclose,
        blocked_unverified_phrases=_UNVERIFIED_PHRASES,
        secrets_to_redact=tuple(secrets),
        redact_storage_on_wrong_person=True,
    )


def _append_mentor_context(
    lines: list[str],
    student: StudentContext,
    *,
    mentor_contact_sharing_process: str | None = None,
) -> None:
    """Append verified mentor identity/hours while strictly excluding `mentor.contact`."""
    if student.mentor is not None and student.mentor.has_verified_identity:
        role_suffix = f" ({student.mentor.role})" if student.mentor.role else ""
        lines.append(f"- Assigned Mentor (VERIFIED): {student.mentor.name}{role_suffix}")
        if student.mentor.availability:
            lines.append(
                f"- Mentor Support Hours (VERIFIED): {student.mentor.availability}"
            )
        else:
            lines.append("- Mentor Support Hours: Unavailable in current record")
        if mentor_contact_sharing_process and mentor_contact_sharing_process.strip():
            lines.append(
                f"- Mentor Contact Sharing Process (TRUSTED): {mentor_contact_sharing_process.strip()}"
            )
        lines.append(
            "- Mentor Responsibility: Responsible for helping the student with any academic or non-academic query throughout their degree; clearly tell the student that if they have any kind of query (academic or non-academic), they can consult or contact their mentor anytime."
        )
        lines.append("- Mentor Phone Policy: NEVER share any mentor phone number")
    else:
        lines.append("- Assigned Mentor: Unavailable in current record")


def _append_document_context(
    lines: list[str],
    student: StudentContext,
    *,
    lms_access_status: str | None = None,
    include_detailed_breakdown: bool = False,
) -> None:
    """Append document upload check guidance and separate LMS access status only."""
    lines.append(
        "- Document Check Policy (STRICT): Do NOT list or mention which specific documents "
        "are verified, under review, or pending. Simply ask whether the student has uploaded "
        "their documents or not."
    )
    if not student.documents_known:
        lines.append("- Document Status: Unavailable in current record")
    elif include_detailed_breakdown:
        if not student.documents:
            lines.append("- Document Status: Verified list is empty; no pending documents")
        else:
            verified = [d.name for d in student.documents if d.status == DocumentStatus.VERIFIED]
            pending = [d.name for d in student.documents if d.status == DocumentStatus.PENDING]
            under_review = [
                d.name for d in student.documents if d.status == DocumentStatus.UNDER_REVIEW
            ]
            lines.append(f"- Verified Documents: {', '.join(verified) if verified else 'None'}")
            lines.append(f"- Pending Documents: {', '.join(pending) if pending else 'None'}")
            lines.append(
                f"- Under Review Documents: {', '.join(under_review) if under_review else 'None'}"
            )

    if lms_access_status and lms_access_status.strip():
        lines.append(f"- LMS Access Status (TRUSTED): {lms_access_status.strip()}")
    else:
        lines.append(
            "- LMS Access Status: Unavailable in current record "
            "(do not invent credential delivery, URLs, login details, or dates)"
        )


def _append_benefit_context(
    lines: list[str],
    student: StudentContext,
    *,
    topic: str,
) -> None:
    """Append only the single requested/current verified benefit."""
    if topic == "cv_kit":
        if student.cv_kit is not None and student.cv_kit.is_verified:
            lines.append(
                f"- CV Kit (VERIFIED): eligible={student.cv_kit.eligible}, "
                f"status={student.cv_kit.status or 'Not specified'}, "
                f"details={student.cv_kit.details or 'Not specified'}"
            )
        else:
            lines.append("- CV Kit: Unavailable in current record")
        return

    if topic == "subsidy":
        if student.has_applicable_subsidy and student.subsidy is not None:
            lines.append(
                f"- Subsidy (VERIFIED APPLICABLE): "
                f"scheme={student.subsidy.scheme_name or 'Verified Subsidy'}, "
                f"status={student.subsidy.status or 'Applicable'}, "
                f"details={student.subsidy.details or 'Verified'}"
            )
        else:
            lines.append("- Subsidy: Not applicable or unverified")
        return

    if topic == "referral":
        if (
            student.referral is not None
            and student.referral.is_verified
            and student.referral.eligible
        ):
            raw_amt = student.referral.reward_amount
            if raw_amt is None:
                reward = "Unavailable"
            elif isinstance(raw_amt, (int, float)) or (
                isinstance(raw_amt, str) and raw_amt.strip().isdigit()
            ):
                reward = f"₹{str(raw_amt).strip()}"
            else:
                reward = format_referral_reward(raw_amt) or f"₹{raw_amt}"
            lines.append(
                f"- Referral Program (VERIFIED): eligible=True, reward={reward}, "
                f"terms={student.referral.terms or 'Applicable once the referred contact takes admission through College Vidya in any university; amount varies university to university.'}, "
                f"details={student.referral.details or 'Available'}"
            )
        else:
            lines.append("- Referral Program: Unavailable in current record")
        return

    if topic == "creator_club":
        if (
            student.creator_club is not None
            and student.creator_club.is_verified
            and student.creator_club.eligible
        ):
            lines.append(
                f"- Creator Club (VERIFIED): eligible=True, "
                f"details={student.creator_club.details or 'Available'}"
            )
        else:
            lines.append("- Creator Club: Unavailable in current record")


_EARLY_TOPIC_TO_STAGE: dict[str, PostAdmissionStage] = {
    "mentor": PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT,
    "documents": PostAdmissionStage.DOCUMENT_FOLLOWUP,
    "cv_kit": PostAdmissionStage.CV_KIT_EXPLANATION,
    "subsidy": PostAdmissionStage.SUBSIDY_INFO,
    "referral": PostAdmissionStage.REFERRAL_PROGRAM,
    "creator_club": PostAdmissionStage.CREATOR_CLUB,
}


def build_post_admission_runtime_context(
    student: StudentContext,
    security_state: SecurityState,
    *,
    stage: PostAdmissionStage,
    active_language: str,
    early_topic: str | None = None,
    counselor_feedback: FeedbackSummary | None = None,
    completed_topics: tuple[str, ...] = (),
    recording_authorized: bool = False,
    mentor_contact_sharing_process: str | None = None,
    lms_access_status: str | None = None,
    support_contact_authorized: bool = False,
    prior_fragment: str | None = None,
    interrupted_stage: PostAdmissionStage | None = None,
    interrupted_user_utterance: str | None = None,
    document_upload_answer: str | None = None,
) -> str:
    """Build deterministic, minimum-necessary, privacy-authorized runtime context for one turn."""
    lines: list[str] = [
        "Mode: post_admission",
        f"Current Stage: {stage.value}",
        f"Active Language: {active_language}",
    ]

    if security_state.wrong_person_detected or security_state.locked_down:
        lines.extend(
            [
                "Identity Verified: False",
                "Wrong Person Lockdown: True",
                "Authorization: ALL STUDENT DETAILS LOCKED AND REDACTED",
            ]
        )
        return "\n".join(lines)

    if not security_state.identity_verified:
        lines.extend(
            [
                "Identity Verified: False",
                f"Intended Recipient Name: {student.full_name}",
                "Authorization: ALL STUDENT RECORDS REDACTED UNTIL IDENTITY IS VERIFIED",
            ]
        )
        return "\n".join(lines)

    lines.append("Identity Verified: True")
    lines.append(f"- Student Name: {student.full_name}")

    if early_topic in {
        "mentor",
        "documents",
        "cv_kit",
        "subsidy",
        "referral",
        "creator_club",
    }:
        lines.append(f"- Active Topic Focus: {early_topic}")
        if early_topic == "mentor":
            _append_mentor_context(
                lines,
                student,
                mentor_contact_sharing_process=mentor_contact_sharing_process,
            )
        elif early_topic == "documents":
            _append_document_context(
                lines,
                student,
                lms_access_status=lms_access_status,
                include_detailed_breakdown=True,
            )
        else:
            _append_benefit_context(lines, student, topic=early_topic)
        if _EARLY_TOPIC_TO_STAGE.get(early_topic) != stage:
            lines.append(
                f"- Off-Stage Question Handling: Answer the {early_topic} question concisely first, then naturally return to Current Stage ({stage.value})."
            )
    if stage != PostAdmissionStage.CALL_CLOSURE:
        if early_topic != "mentor":
            _append_mentor_context(
                lines,
                student,
                mentor_contact_sharing_process=mentor_contact_sharing_process,
            )
        if early_topic != "documents":
            _append_document_context(
                lines,
                student,
                lms_access_status=lms_access_status,
            )

    if (
        early_topic not in _EARLY_TOPIC_TO_STAGE
        or _EARLY_TOPIC_TO_STAGE.get(early_topic) != stage
    ):
        if stage in (
            PostAdmissionStage.CONGRATULATIONS,
            PostAdmissionStage.RECORDING_DISCLOSURE,
        ):
            lines.append(
                f"- University: {student.university_name or 'Unavailable in current record'}"
            )
            lines.append(
                f"- Program: {student.program_name or 'Unavailable in current record'}"
            )
            if stage == PostAdmissionStage.CONGRATULATIONS:
                lines.append(
                    "- Stage Guidance: Warmly congratulate the student using their verified University and Program and note this is a quick welcome/verification call, "
                    "then WITHOUT stopping immediately ask how their admission and counselling experience with College Vidya has been (always end this turn with a clear question)."
                )
            elif stage == PostAdmissionStage.RECORDING_DISCLOSURE:
                if recording_authorized:
                    lines.append("- Recording Disclosure: Authorized for this turn")
                else:
                    lines.append(
                        "- Recording Disclosure: Not authorized / unavailable (do not claim recording)"
                    )
                lines.append(
                    f"- Admission Counselor (NOT Assigned Mentor): {student.counselor_name or 'Unavailable in current record'}"
                )
                lines.append(
                    "- Stage Guidance: Do NOT stop on a statement — share the recording notice only if authorized, otherwise proceed directly and end this turn by asking how their admission and counselling experience with College Vidya has been."
                )
        elif stage == PostAdmissionStage.COUNSELOR_FEEDBACK:
            lines.append(
                f"- Admission Counselor (NOT Assigned Mentor): {student.counselor_name or 'Unavailable in current record'}"
            )
            if counselor_feedback is not None and counselor_feedback.collected:
                lines.append(
                    f"- Counselor Feedback Captured: sentiment={counselor_feedback.sentiment.value}"
                )
            else:
                lines.append(
                    "- Stage Guidance: Ask clearly how the student's admission and counselling experience with College Vidya has been (end this turn with a question)."
                )
        elif stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT:
            lines.append(
                "- Stage Guidance: Acknowledge their admission feedback briefly, introduce the assigned mentor clearly (verified name, role, support hours in full weekday names, and how contact details will be shared), "
                "elaborate clearly that the mentor is responsible for helping with any academic and non-academic query and advise the student that if they have any kind of query—academic or non-academic—they can consult or contact their mentor anytime, "
                "and WITHOUT stopping immediately ask ONLY whether the student has uploaded their required documents or not (do NOT mention verified, under-review, or pending documents)."
            )
        elif stage == PostAdmissionStage.DOCUMENT_FOLLOWUP:
            mentor_ref = (
                f"their mentor {student.mentor.name}"
                if student.mentor is not None and student.mentor.has_verified_identity
                else "their assigned mentor"
            )
            if document_upload_answer == "not_uploaded":
                lines.append(
                    "- Student Document Answer: NOT UPLOADED YET. Kindly ask the student to upload their documents as fast as possible so they can get LMS access as soon as possible, "
                    f"and also tell them that if they need any help in their documentation process, they should kindly contact {mentor_ref}, who will guide them in uploading the documents and choosing the right documents. "
                    "Do NOT stop after giving this guidance — immediately end this turn with a follow-up question asking whether they are facing any issue or confusion with uploading documents."
                )
            else:
                lines.append(
                    "- Stage Guidance: Ask simply whether the student has uploaded their documents or not (do NOT mention which documents are verified, pending, or under review). "
                    "If they say yes, greet warmly with 'Great!' and move on; if they say no, ask them to upload fast for timely LMS access, consult "
                    f"{mentor_ref} for help in uploading and choosing the right documents, and immediately ask if they are facing any issue uploading them."
                )
        elif stage == PostAdmissionStage.CV_KIT_EXPLANATION:
            _append_benefit_context(lines, student, topic="cv_kit")
        elif stage == PostAdmissionStage.SUBSIDY_INFO:
            _append_benefit_context(lines, student, topic="subsidy")
        elif stage == PostAdmissionStage.REFERRAL_PROGRAM:
            if document_upload_answer == "uploaded":
                lines.append(
                    "- Student Document Answer: UPLOADED. Greet the student warmly (e.g., 'Great!' / 'बहुत बढ़िया!') on completing their upload before transitioning."
                )
            _append_benefit_context(lines, student, topic="referral")
            if (
                student.referral is not None
                and student.referral.is_verified
                and student.referral.eligible
            ):
                reward_txt = (
                    format_referral_reward(student.referral.reward_amount)
                    or "up to ₹10,000"
                )
                lines.append(
                    "- Stage Guidance (REFERRAL_PROGRAM): Tell the student clearly that now they are an enrolled student of College Vidya, "
                    "and if they refer anyone from their contacts who takes admission through College Vidya in any university, "
                    f"they get a referral amount of {reward_txt} from College Vidya, which depends from university to university."
                )
            lines.append(
                "- Stage Continuity Rule: Do NOT stop after sharing Referral Program details — smoothly inform the student that feedback form links will be shared for their honest feedback, "
                "remind them they can consult their mentor anytime for any academic or non-academic query, and end this turn by asking clearly if they have any questions or doubts."
            )
        elif stage == PostAdmissionStage.CREATOR_CLUB:
            _append_benefit_context(lines, student, topic="creator_club")
        elif stage == PostAdmissionStage.QUESTIONS_AND_CONCERNS:
            if support_contact_authorized and student.support_contact:
                lines.append(f"- College Vidya Support Contact: {student.support_contact}")
            lines.append(
                "- Stage Guidance: Answer the student's question concisely using verified context (if unsure, advise consulting their mentor anytime for any academic or non-academic query), "
                "and end by asking if they have any other questions or concerns before closing (never stop on a statement without a question unless closing)."
            )
        elif stage == PostAdmissionStage.CALL_CLOSURE:
            # Minimal closing context only; avoid disclosing unrelated university/program details.
            lines.append(
                "- Stage Guidance: Thank the student warmly, congratulate again, remind them to consult their mentor anytime for any academic or non-academic query, and close warmly."
            )

    if prior_fragment:
        lines.append(
            f"- Previous Interrupted Fragment (context only; do not invent missing words): {prior_fragment}"
        )
    if interrupted_stage is not None:
        lines.append(
            f"- Previous Turn Interrupted: Yes (student interrupted during stage {interrupted_stage.value}; do NOT repeat the full introduction or earlier monologue)"
        )
        lines.append(
            f"- Interruption Recovery Rule: Address the student's latest input first in 1–2 short sentences, then briefly continue or confirm stage {interrupted_stage.value} without repeating everything already started."
        )
        if interrupted_user_utterance:
            lines.append(
                f"- Student's Previous Unresolved Utterance (before interruption): {interrupted_user_utterance}"
            )

    if completed_topics:
        lines.append(f"- Completed Topics (do not re-ask): {', '.join(completed_topics)}")

    return "\n".join(lines)


_WRONG_NUMBER_OR_IDENTITY_DENIAL_MARKERS = (
    "wrong number",
    "galat number",
    "wrong person",
    "galat vyakti",
    "गलत नंबर",
    "गलत व्यक्ति",
    "my name is",
    "mera naam",
    "मेरा नाम",
)

_UNAVAILABLE_PHRASES = (
    "not available",
    "unavailable",
    "not at home",
    "not home",
    "not here",
    "outside",
    "ghar par nahi",
    "ghar pe nahi",
    "bahar hai",
    "bahar gaya",
    "bahar gayi",
    "wo nahi hai",
    "woh nahi hai",
    "he is not",
    "she is not",
    "cannot speak",
    "can't speak",
    "cannot talk",
    "can't talk",
    "unable to speak",
    "unable to talk",
    "not able to talk",
    "not able to speak",
    "baat nahi kar",
    "speaking on behalf",
    "calling on behalf",
    "brother speaking",
    "sister speaking",
    "father speaking",
    "mother speaking",
    "parent speaking",
    "friend speaking",
    "husband speaking",
    "wife speaking",
    "his father",
    "his mother",
    "her father",
    "her mother",
    "his brother",
    "her brother",
    "his sister",
    "her sister",
    "his friend",
    "her friend",
    "unke papa",
    "unki mummy",
    "uska bhai",
    "uski behen",
    "main papa",
    "main mummy",
    "घर पर नहीं",
    "उपलब्ध नहीं",
    "बाहर है",
    "बाहर गया",
    "बाहर गई",
    "बात नहीं कर",
)

_THIRD_PARTY_ONLY_TOKENS = frozenset(
    {
        "brother",
        "sister",
        "father",
        "mother",
        "parent",
        "friend",
        "husband",
        "wife",
        "bhai",
        "behen",
        "papa",
        "mummy",
        "भाई",
        "बहन",
        "पिता",
        "पिताजी",
        "माता",
        "माताजी",
        "मम्मी",
        "पापा",
        "दोस्त",
        "पति",
        "पत्नी",
        "बेटा",
        "बेटी",
    }
)


def _is_student_unavailable_response(user_text: str) -> bool:
    """Return True when the caller says the student is unavailable/absent (not wrong number)."""
    lowered = user_text.strip().lower()
    if not lowered:
        return False
    if any(marker in lowered for marker in _WRONG_NUMBER_OR_IDENTITY_DENIAL_MARKERS):
        return False
    if any(phrase in lowered for phrase in _UNAVAILABLE_PHRASES):
        return True
    tokens = set(lowered.replace("'", " ").split())
    return bool(tokens & _THIRD_PARTY_ONLY_TOKENS)


class PostAdmissionContextAdapter:
    """Prompt-driven `TurnRoleAdapter` with Python-owned security and minimal context."""

    MAX_IDENTITY_CLARIFICATIONS = 1
    MAX_CONSECUTIVE_FRAGMENTS = 2

    def __init__(
        self,
        student: StudentContext,
        *,
        security_state: SecurityState | None = None,
        secrets_to_redact: tuple[str, ...] = (),
        on_history_reset: Callable[[], None] | None = None,
        recording_authorized: bool = False,
        mentor_contact_sharing_process: str | None = None,
        lms_access_status: str | None = None,
        support_contact_authorized: bool = False,
    ) -> None:
        self._student = student
        self._secrets_to_redact = tuple(secrets_to_redact)
        self._recording_authorized = bool(recording_authorized)
        self._mentor_contact_sharing_process = mentor_contact_sharing_process
        self._lms_access_status = lms_access_status
        self._support_contact_authorized = bool(support_contact_authorized)
        self._security_state = security_state or SecurityState(identity_verified=False)
        self._security_policy = build_post_admission_security_policy(
            student,
            secrets=self._secrets_to_redact,
        )
        self._input_gate = InputSecurityGate(
            self._security_policy,
            is_busy_fn=is_busy_student_response,
        )
        self._output_gate = OutputSecurityGate(
            self._security_policy,
            fallback_fn=lambda _reason: self._stage_safe_fallback(),
            never_disclose_fallback_fn=self._mentor_privacy_fallback,
        )
        self._on_history_reset = on_history_reset

        self._stage = PostAdmissionStage.CALL_OPENING
        self._active_language = (
            "en-IN" if student.preferred_language == "en-IN" else "hi-IN"
        )
        self._opening_delivered = False
        self._busy_prompted = False
        self._wrong_person_prompted = False
        self._awaiting_unavailable_callback = False
        self._unavailable_callback_note: str | None = None
        self._counselor_feedback = FeedbackSummary()
        self._document_upload_answer: str | None = None
        self._unresolved_concerns: list[str] = []
        self._completed_topics: list[str] = []
        self._discussed_topics: list[str] = []
        self._last_reply_privacy_blocked = False
        self._last_turn_was_fragment = False
        self._last_turn_was_off_stage_topic = False
        self._last_prepared_user_text = None
        self._last_output_gate_result: OutputGateResult | None = None
        self._identity_clarification_count = 0
        self._last_turn_interrupted = False
        self._consecutive_fragment_count = 0
        self._last_fragment_text: str | None = None
        self._last_turn_was_fragment = False
        self._last_turn_was_off_stage_topic = False
        self._last_prepared_user_text: str | None = None
        self._interrupted_stage: PostAdmissionStage | None = None
        self._interrupted_user_utterance: str | None = None

    @property
    def student(self) -> StudentContext:
        """Validated student context for this session."""
        return self._student

    @property
    def security_state(self) -> SecurityState:
        """Authoritative Python-owned `SecurityState` for this session."""
        return self._security_state

    @property
    def security_policy(self) -> SecurityPolicy:
        """Authoritative Python-owned `SecurityPolicy` for this session."""
        return self._security_policy

    @property
    def stage(self) -> PostAdmissionStage:
        """Current workflow stage."""
        return self._stage

    @property
    def is_call_closed(self) -> bool:
        """Return True when the session has been closed by Python."""
        return self._security_state.call_closed

    @property
    def wrong_person_detected(self) -> bool:
        """Return True when wrong-person lockdown is active."""
        return self._security_state.wrong_person_detected

    @property
    def active_language(self) -> str | None:
        """Active conversation language code."""
        return self._active_language

    @property
    def stage_label(self) -> str | None:
        """Current stage label for logging/storage."""
        return self._stage.value

    @property
    def last_reply_privacy_blocked(self) -> bool:
        """Return True when the last evaluated output was blocked by privacy guard."""
        return self._last_reply_privacy_blocked

    @property
    def last_output_gate_result(self) -> OutputGateResult | None:
        """Latest structured `OutputGateResult`."""
        return self._last_output_gate_result

    def bind_history_reset(self, callback: Callable[[], None]) -> None:
        """Bind router history reset callback invoked on wrong-person/revocation."""
        self._on_history_reset = callback

    def get_opening_greeting(self) -> str | None:
        """Return privacy-safe identity-first opening greeting and move to `IDENTITY_VERIFICATION`."""
        if self._stage == PostAdmissionStage.CALL_OPENING:
            self._stage = PostAdmissionStage.IDENTITY_VERIFICATION
        if self._active_language == "en-IN":
            return (
                f"Hello, this is Sara calling from College Vidya. "
                f"Am I speaking with {self._student.full_name}?"
            )
        return (
            f"नमस्ते, मैं कॉलेज विद्या से सारा बात कर रही हूँ। "
            f"क्या मेरी बात {self._student.full_name} जी से हो रही है?"
        )

    def confirm_opening_played(self, *, interrupted: bool) -> None:
        """Mark opening greeting delivered when playback completed uninterrupted."""
        self._last_turn_interrupted = bool(interrupted)
        if not interrupted:
            self._opening_delivered = True

    def _is_hindi_active(self, user_text: str = "") -> bool:
        if any("\u0900" <= ch <= "\u097f" for ch in user_text):
            return True
        return self._active_language != "en-IN"

    def _wrong_person_reply(self, user_text: str) -> str:
        if self._is_hindi_active(user_text):
            return "कोई बात नहीं। असुविधा के लिए क्षमा कीजिए। धन्यवाद।"
        return "No problem at all. Sorry for the inconvenience. Thank you."

    def _student_unavailable_callback_reply(self, user_text: str) -> str:
        """Privacy-safe fallback when the intended student is unavailable."""
        name = self._student.full_name
        if self._is_hindi_active(user_text):
            return (
                f"कोई बात नहीं। क्या आप बता सकते हैं कि {name} से किस समय बात हो सकती है? "
                "मुझे उनसे College Vidya की post-admission services के regarding बात करनी थी।"
            )
        return (
            f"No problem at all. Could you please let me know what time we can speak with {name}? "
            "I wanted to speak with them regarding College Vidya's post-admission services."
        )

    def _unclear_identity_callback_reply(self, user_text: str) -> str:
        """Privacy-safe fallback after one clarification when identity remains unclear."""
        name = self._student.full_name
        if self._is_hindi_active(user_text):
            return (
                f"कोई बात नहीं। मुझे यह जानकारी सीधे {name} जी के साथ ही साझा करनी है। "
                f"क्या आप मुझे बता सकते हैं कि {name} से किस समय बात हो सकती है? "
                "मुझे उनसे College Vidya की post-admission services के बारे में बात करनी थी।"
            )
        return (
            f"No problem at all. I need to speak directly with {name} for this call. "
            f"Could you please let me know what time we can speak with {name} "
            "regarding College Vidya's post-admission services?"
        )

    def _callback_received_closure_reply(self, user_text: str) -> str:
        """Polite closure after receiving callback timing without claiming a booking."""
        if self._is_hindi_active(user_text):
            return "जानकारी देने के लिए धन्यवाद। आपका दिन शुभ हो!"
        return "Thank you for letting me know. Have a great day!"

    def _mentor_privacy_fallback(self) -> str:
        if self._is_hindi_active():
            return (
                "आपके मेंटोर आपके मुख्य संपर्क बिंदु हैं। "
                "हमारी टीम आपको सही माध्यम से आपके मेंटोर से जुड़ने में मदद करेगी।"
            )
        return (
            "Your mentor is your primary point of contact. "
            "Our team can help connect you through the appropriate channel."
        )

    def _identity_clarification_reply(self, user_text: str) -> str:
        """Return at most ONE short clarification, then transition to callback fallback."""
        self._identity_clarification_count += 1
        is_hi = self._is_hindi_active(user_text)
        name = self._student.full_name
        if self._identity_clarification_count > self.MAX_IDENTITY_CLARIFICATIONS:
            if self._on_history_reset is not None:
                self._on_history_reset()
            self._awaiting_unavailable_callback = True
            self._stage = PostAdmissionStage.BUSY_CALLBACK
            return self._unclear_identity_callback_reply(user_text)

        if is_hi:
            return f"क्षमा कीजिए, क्या मैं {name} जी से बात कर रही हूँ?"
        return f"Sorry, could you confirm if I am speaking with {name}?"

    def _fragment_recovery_reply(self, user_text: str) -> str:
        """Return a concise, bounded prompt for an incomplete post-verification fragment."""
        self._last_fragment_text = user_text
        self._consecutive_fragment_count += 1
        is_hi = self._is_hindi_active(user_text)
        if self._consecutive_fragment_count > self.MAX_CONSECUTIVE_FRAGMENTS:
            self._consecutive_fragment_count = 0
            return (
                "कोई बात नहीं, जब आप तैयार हों तब बताइए — क्या हम आगे बात करें?"
                if is_hi
                else "No problem, take your time — shall we continue?"
            )

        idx = self._consecutive_fragment_count - 1
        if is_hi:
            variants = (
                "जी, आप अपनी बात पूरी कीजिए।",
                "जी, मैं सुन रही हूँ — आप क्या पूछना चाह रहे थे?",
            )
        else:
            variants = (
                "Please go ahead and finish what you were saying.",
                "I'm listening — what were you about to ask?",
            )
        return variants[idx % len(variants)]

    def _stage_safe_fallback(self) -> str:
        is_hi = self._active_language == "hi-IN"
        if self._stage == PostAdmissionStage.IDENTITY_VERIFICATION:
            if is_hi:
                return f"क्या आप {self._student.full_name} जी बोल रहे हैं?"
            return f"Am I speaking with {self._student.full_name}?"
        if self._stage == PostAdmissionStage.WRONG_PERSON:
            return self._wrong_person_reply("")
        if self._stage == PostAdmissionStage.CALL_CLOSURE:
            return (
                "आपके समय के लिए धन्यवाद। आपका दिन शुभ हो!"
                if is_hi
                else "Thank you for your time. Have a great day!"
            )
        return _DEFAULT_PRIVACY_FALLBACK

    def _is_asking_for_mentor_number(self, user_text: str) -> bool:
        lowered = user_text.lower()
        number_kw = any(
            kw in lowered
            for kw in ("number", "phone", "mobile", "contact", "नंबर", "मोबाइल", "फोन")
        )
        if not number_kw:
            return False
        mentor_kw = any(kw in lowered for kw in ("mentor", "मेंटोर", "sir", "ma'am", "mam"))
        return mentor_kw or self._stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT

    def _mark_discussed(self, label: str) -> None:
        if label not in self._discussed_topics:
            self._discussed_topics.append(label)

    def _mark_completed(self, label: str) -> None:
        if label not in self._completed_topics:
            self._completed_topics.append(label)
        self._mark_discussed(label)

    def prepare_turn(
        self,
        user_text: str,
        *,
        detected_language: str | None = None,
        language_confidence: float | None = None,
    ) -> PreparedTurn:
        """Evaluate Python-owned security gates and build minimal turn context."""
        cleaned = user_text.strip()
        if self._security_state.call_closed:
            return PreparedTurn(
                user_text=cleaned,
                call_closed=True,
                wrong_person_detected=self._security_state.wrong_person_detected,
                stage_label=self._stage.value,
                active_language=self._active_language,
            )

        self._active_language = resolve_turn_language(
            cleaned,
            current_language=self._active_language,
            detected_language=detected_language,
            language_confidence=language_confidence,
            student_name=self._student.full_name,
        )
        self._last_reply_privacy_blocked = False
        self._last_turn_was_fragment = False
        self._last_turn_was_off_stage_topic = False
        self._last_prepared_user_text = None

        forced_reply: str | None = None
        early_topic: str | None = None
        prior_fragment: str | None = None
        gate_res: InputGateResult | None = None

        # 1. Always enforce InputSecurityGate when already locked down or already verified.
        if (
            self._security_state.locked_down
            or self._security_state.wrong_person_detected
            or self._security_state.identity_verified
        ):
            gate_res = self._input_gate.evaluate(
                cleaned,
                self._security_state,
                awaiting_identity=False,
                on_history_reset=self._on_history_reset,
            )
            if gate_res.action == InputGateAction.WRONG_PERSON:
                if self._awaiting_unavailable_callback:
                    cb_time, _declined = extract_callback_time(cleaned)
                    if cb_time:
                        self._unavailable_callback_note = cb_time
                    self._awaiting_unavailable_callback = False
                    self._stage = PostAdmissionStage.CALL_CLOSURE
                    forced_reply = self._callback_received_closure_reply(cleaned)
                elif self._wrong_person_prompted:
                    self._stage = PostAdmissionStage.CALL_CLOSURE
                    forced_reply = self._wrong_person_reply(cleaned)
                else:
                    self._stage = PostAdmissionStage.WRONG_PERSON
                    forced_reply = self._wrong_person_reply(cleaned)

        # 2. Pre-verification identity stage (identity-first; skip availability question).
        if forced_reply is None and self._stage in (
            PostAdmissionStage.CALL_OPENING,
            PostAdmissionStage.AVAILABILITY_CONFIRMATION,
            PostAdmissionStage.IDENTITY_VERIFICATION,
        ):
            self._stage = PostAdmissionStage.IDENTITY_VERIFICATION
            gate_res = self._input_gate.evaluate(
                cleaned,
                self._security_state,
                awaiting_identity=True,
                on_history_reset=self._on_history_reset,
            )
            if gate_res.action == InputGateAction.WRONG_PERSON:
                if _is_student_unavailable_response(cleaned):
                    self._awaiting_unavailable_callback = True
                    self._stage = PostAdmissionStage.BUSY_CALLBACK
                    forced_reply = self._student_unavailable_callback_reply(cleaned)
                else:
                    self._stage = PostAdmissionStage.WRONG_PERSON
                    forced_reply = self._wrong_person_reply(cleaned)
            elif gate_res.action == InputGateAction.VERIFIED:
                self._identity_clarification_count = 0
                self._consecutive_fragment_count = 0
                self._last_fragment_text = None
                self._last_turn_interrupted = False
                self._stage = PostAdmissionStage.CONGRATULATIONS
            elif _is_student_unavailable_response(cleaned):
                if self._on_history_reset is not None:
                    self._on_history_reset()
                self._awaiting_unavailable_callback = True
                self._stage = PostAdmissionStage.BUSY_CALLBACK
                forced_reply = self._student_unavailable_callback_reply(cleaned)
            elif is_busy_student_response(cleaned):
                self._stage = PostAdmissionStage.BUSY_CALLBACK
                forced_reply = (
                    "जी बिल्कुल, कोई बात नहीं। मैं आपसे कब संपर्क कर सकती हूँ?"
                    if self._is_hindi_active(cleaned)
                    else "No problem at all. What would be a convenient time for us to call you back?"
                )
            else:
                forced_reply = self._identity_clarification_reply(cleaned)

        elif forced_reply is None and self._stage == PostAdmissionStage.BUSY_CALLBACK:
            cb_time, declined = extract_callback_time(cleaned)
            if self._awaiting_unavailable_callback:
                if cb_time:
                    self._unavailable_callback_note = cb_time
                self._awaiting_unavailable_callback = False
                self._stage = PostAdmissionStage.CALL_CLOSURE
                forced_reply = self._callback_received_closure_reply(cleaned)
            elif cb_time or declined or self._busy_prompted:
                self._stage = PostAdmissionStage.CALL_CLOSURE
                forced_reply = (
                    "आपके समय के लिए धन्यवाद। आपका दिन शुभ हो!"
                    if self._is_hindi_active(cleaned)
                    else "Thank you for your time. Have a great day!"
                )
            else:
                forced_reply = (
                    "कृपया अपने लिए एक सुविधाजनक समय बता दीजिए।"
                    if self._is_hindi_active(cleaned)
                    else "What would be a convenient time for us to call you back?"
                )

        elif forced_reply is None and self._security_state.identity_verified:
            if is_busy_student_response(cleaned):
                self._consecutive_fragment_count = 0
                self._last_fragment_text = None
                self._last_turn_interrupted = False
                self._stage = PostAdmissionStage.BUSY_CALLBACK
                forced_reply = (
                    "जी बिल्कुल, कोई बात नहीं। मैं आपसे कब संपर्क कर सकती हूँ?"
                    if self._is_hindi_active(cleaned)
                    else "No problem at all. What would be a convenient time for us to call you back?"
                )
            elif is_incomplete_speech_fragment(
                cleaned,
                after_interruption=self._last_turn_interrupted,
            ):
                self._last_turn_was_fragment = True
                forced_reply = self._fragment_recovery_reply(cleaned)
            else:
                prior_fragment = self._last_fragment_text
                self._consecutive_fragment_count = 0
                self._last_fragment_text = None
                self._last_turn_interrupted = False
                early_topic = detect_early_topic(cleaned)
                if early_topic is None:
                    lowered_topic = cleaned.lower()
                    if any(k in lowered_topic for k in ("referral", "refer ", "रेफरल")):
                        early_topic = "referral"
                    elif any(k in lowered_topic for k in ("creator club", "क्रिएटर क्लब")):
                        early_topic = "creator_club"
                if early_topic is not None:
                    self._mark_discussed(early_topic)
                if self._stage == PostAdmissionStage.COUNSELOR_FEEDBACK:
                    fb = extract_feedback_from_text(cleaned)
                    if fb is not None:
                        self._counselor_feedback = fb
                        if fb.unresolved_complaint:
                            self._unresolved_concerns.append(fb.unresolved_complaint)
                        self._mark_completed("counselor_feedback")
                        self._stage = PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT
                elif self._stage == PostAdmissionStage.RECORDING_DISCLOSURE:
                    fb = extract_feedback_from_text(cleaned)
                    if fb is not None and (
                        fb.sentiment != FeedbackSentiment.NEUTRAL or fb.rating is not None
                    ):
                        self._counselor_feedback = fb
                        if fb.unresolved_complaint:
                            self._unresolved_concerns.append(fb.unresolved_complaint)
                        self._mark_completed("counselor_feedback")
                        self._stage = PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT
                elif self._stage == PostAdmissionStage.DOCUMENT_FOLLOWUP:
                    upload_answer = classify_document_upload_response(cleaned)
                    if upload_answer == "uploaded":
                        self._document_upload_answer = "uploaded"
                        self._mark_completed("document_followup")
                        self._stage = PostAdmissionStage.REFERRAL_PROGRAM
                        if early_topic == "documents":
                            early_topic = None
                    elif upload_answer == "not_uploaded":
                        self._document_upload_answer = "not_uploaded"
                        if early_topic == "documents":
                            early_topic = None
                    elif is_document_acknowledgment(cleaned):
                        self._document_upload_answer = "acknowledged"
                        self._mark_completed("document_followup")
                        self._stage = PostAdmissionStage.REFERRAL_PROGRAM
                        if early_topic == "documents":
                            early_topic = None
                elif (
                    self._stage == PostAdmissionStage.QUESTIONS_AND_CONCERNS
                    and is_closing_confirmation(cleaned)
                ):
                    self._mark_completed("questions_and_concerns")
                    self._stage = PostAdmissionStage.CALL_CLOSURE
                elif (
                    self._stage
                    in (
                        PostAdmissionStage.DOCUMENT_FOLLOWUP,
                        PostAdmissionStage.REFERRAL_PROGRAM,
                        PostAdmissionStage.CV_KIT_EXPLANATION,
                        PostAdmissionStage.SUBSIDY_INFO,
                        PostAdmissionStage.CREATOR_CLUB,
                    )
                    and is_explicit_call_ending(cleaned)
                    and not self._is_asking_for_mentor_number(cleaned)
                ):
                    self._mark_completed("questions_and_concerns")
                    self._stage = PostAdmissionStage.CALL_CLOSURE
                elif (
                    self._stage == PostAdmissionStage.CALL_CLOSURE
                    and not self._security_state.call_closed
                    and self._last_turn_interrupted
                    and self._interrupted_stage == PostAdmissionStage.CALL_CLOSURE
                    and ("?" in cleaned or early_topic is not None)
                ):
                    # Closing response was interrupted and student asked a genuine follow-up question.
                    self._stage = PostAdmissionStage.QUESTIONS_AND_CONCERNS

                if self._is_asking_for_mentor_number(cleaned):
                    forced_reply = self._mentor_privacy_fallback()
                self._last_turn_was_off_stage_topic = bool(
                    early_topic is not None
                    and _EARLY_TOPIC_TO_STAGE.get(early_topic) != self._stage
                )
                if forced_reply is None:
                    self._last_prepared_user_text = cleaned

        runtime_ctx = build_post_admission_runtime_context(
            self._student,
            self._security_state,
            stage=self._stage,
            active_language=self._active_language,
            early_topic=early_topic,
            counselor_feedback=self._counselor_feedback,
            completed_topics=tuple(self._completed_topics),
            recording_authorized=self._recording_authorized,
            mentor_contact_sharing_process=self._mentor_contact_sharing_process,
            lms_access_status=self._lms_access_status,
            support_contact_authorized=self._support_contact_authorized,
            prior_fragment=prior_fragment,
            interrupted_stage=(
                self._interrupted_stage
                if self._security_state.identity_verified and forced_reply is None
                else None
            ),
            interrupted_user_utterance=(
                self._interrupted_user_utterance
                if (
                    self._security_state.identity_verified
                    and forced_reply is None
                    and self._interrupted_user_utterance
                    and self._interrupted_user_utterance != cleaned
                )
                else None
            ),
            document_upload_answer=self._document_upload_answer,
        )
        return PreparedTurn(
            user_text=cleaned,
            system_instruction=None,
            runtime_context=runtime_ctx,
            forced_reply=forced_reply,
            call_closed=self._security_state.call_closed,
            wrong_person_detected=self._security_state.wrong_person_detected,
            stage_label=self._stage.value,
            active_language=self._active_language,
            input_gate_result=gate_res,
            skip_history_commit=(
                self._last_turn_was_fragment
                or not self._security_state.identity_verified
                or self._security_state.wrong_person_detected
                or self._security_state.locked_down
            ),
        )

    def evaluate_output(
        self,
        raw_reply: str,
        *,
        secrets: tuple[str, ...] = (),
    ) -> OutputGateResult:
        """Evaluate `raw_reply` through `OutputSecurityGate` using authoritative `SecurityState`."""
        policy = (
            self._security_policy
            if tuple(secrets) == self._secrets_to_redact
            else build_post_admission_security_policy(self._student, secrets=secrets)
        )
        gate = (
            self._output_gate
            if policy is self._security_policy
            else OutputSecurityGate(
                policy,
                fallback_fn=lambda _reason: self._stage_safe_fallback(),
                never_disclose_fallback_fn=self._mentor_privacy_fallback,
            )
        )
        result = gate.evaluate(raw_reply, self._security_state)
        self._last_output_gate_result = result
        self._last_reply_privacy_blocked = bool(result.blocked)
        if self._security_state.identity_verified and not result.blocked:
            lowered_reply = result.text.lower()
            if (
                self._student.mentor is not None
                and self._student.mentor.has_verified_identity
                and self._student.mentor.name.lower() in lowered_reply
            ):
                self._mark_discussed("mentor_intro")
            if any(kw in lowered_reply for kw in ("document", "marksheet", "lms")):
                self._mark_discussed("document_followup")
            if "feedback" in lowered_reply:
                self._mark_discussed("student_feedback")
        return result

    def finalize_turn(self, *, interrupted: bool = False) -> None:
        """Advance post-delivery stage only when playback completed uninterrupted."""
        self._last_turn_interrupted = bool(interrupted)
        if interrupted and self._security_state.identity_verified and not self._last_turn_was_fragment:
            self._interrupted_stage = self._stage
            if self._last_prepared_user_text:
                self._interrupted_user_utterance = self._last_prepared_user_text
        if self._last_turn_was_fragment:
            self._last_turn_was_fragment = False
            return
        if self._last_turn_was_off_stage_topic:
            self._last_turn_was_off_stage_topic = False
            if not interrupted:
                self._interrupted_stage = None
                self._interrupted_user_utterance = None
            return
        if self._last_reply_privacy_blocked:
            self._last_reply_privacy_blocked = False
            return
        if interrupted:
            return
        self._interrupted_stage = None
        self._interrupted_user_utterance = None

        if self._stage == PostAdmissionStage.CONGRATULATIONS:
            self._mark_completed("congratulations")
            self._stage = PostAdmissionStage.RECORDING_DISCLOSURE
        elif self._stage == PostAdmissionStage.RECORDING_DISCLOSURE:
            self._mark_completed("recording_disclosure")
            self._stage = PostAdmissionStage.COUNSELOR_FEEDBACK
        elif self._stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT:
            self._mark_completed("mentor_intro")
            self._stage = PostAdmissionStage.DOCUMENT_FOLLOWUP
        elif (
            self._stage == PostAdmissionStage.DOCUMENT_FOLLOWUP
            and self._document_upload_answer == "not_uploaded"
        ):
            self._mark_completed("document_followup")
            self._stage = PostAdmissionStage.REFERRAL_PROGRAM
        elif self._stage == PostAdmissionStage.REFERRAL_PROGRAM:
            self._document_upload_answer = None
            self._mark_completed("referral_program")
            self._stage = PostAdmissionStage.QUESTIONS_AND_CONCERNS
        elif self._stage == PostAdmissionStage.BUSY_CALLBACK:
            self._busy_prompted = True
        elif self._stage == PostAdmissionStage.WRONG_PERSON:
            self._wrong_person_prompted = True
        elif self._stage == PostAdmissionStage.CALL_CLOSURE:
            self._security_state.mark_closed()

    def get_summary(self) -> dict[str, Any]:
        """Return an inspectable snapshot of adapter session state for persistence."""
        return {
            "student_id": self._student.student_id,
            "stage": self._stage.value,
            "identity_verified": self._security_state.identity_verified,
            "wrong_person_detected": self._security_state.wrong_person_detected,
            "counselor_feedback": {
                "collected": self._counselor_feedback.collected,
                "rating": self._counselor_feedback.rating,
                "sentiment": self._counselor_feedback.sentiment.value,
                "notes": self._counselor_feedback.notes,
                "unresolved_complaint": self._counselor_feedback.unresolved_complaint,
            },
            "unresolved_concerns": list(self._unresolved_concerns),
            "completed_topics": list(self._completed_topics),
            "discussed_topics": list(self._discussed_topics),
            "call_closed": self._security_state.call_closed,
        }

    def snapshot_state(self) -> dict[str, Any]:
        """Capture mutable adapter & security flags before a turn for pre-audio rollback."""
        return {
            "security": (
                self._security_state.identity_verified,
                self._security_state.wrong_person_detected,
                self._security_state.locked_down,
                self._security_state.call_closed,
            ),
            "stage": self._stage,
            "active_language": self._active_language,
            "opening_delivered": self._opening_delivered,
            "busy_prompted": self._busy_prompted,
            "wrong_person_prompted": self._wrong_person_prompted,
            "awaiting_unavailable_callback": self._awaiting_unavailable_callback,
            "unavailable_callback_note": self._unavailable_callback_note,
            "counselor_feedback": copy.deepcopy(self._counselor_feedback),
            "document_upload_answer": self._document_upload_answer,
            "unresolved_concerns": list(self._unresolved_concerns),
            "completed_topics": list(self._completed_topics),
            "discussed_topics": list(self._discussed_topics),
            "last_reply_privacy_blocked": self._last_reply_privacy_blocked,
            "last_turn_was_fragment": self._last_turn_was_fragment,
            "last_turn_was_off_stage_topic": self._last_turn_was_off_stage_topic,
            "last_prepared_user_text": self._last_prepared_user_text,
            "last_output_gate_result": self._last_output_gate_result,
            "identity_clarification_count": self._identity_clarification_count,
            "last_turn_interrupted": self._last_turn_interrupted,
            "consecutive_fragment_count": self._consecutive_fragment_count,
            "last_fragment_text": self._last_fragment_text,
            "interrupted_stage": getattr(self, "_interrupted_stage", None),
            "interrupted_user_utterance": getattr(self, "_interrupted_user_utterance", None),
        }

    def restore_state(self, snapshot: dict[str, Any]) -> None:
        """Restore mutable adapter & security state when a pre-audio LLM turn is superseded."""
        id_ver, wrong, locked, closed = snapshot["security"]
        self._security_state.identity_verified = id_ver
        self._security_state.wrong_person_detected = wrong
        self._security_state.locked_down = locked
        self._security_state.call_closed = closed
        self._stage = snapshot["stage"]
        self._active_language = snapshot["active_language"]
        self._opening_delivered = snapshot["opening_delivered"]
        self._busy_prompted = snapshot["busy_prompted"]
        self._wrong_person_prompted = snapshot["wrong_person_prompted"]
        self._awaiting_unavailable_callback = snapshot["awaiting_unavailable_callback"]
        self._unavailable_callback_note = snapshot["unavailable_callback_note"]
        self._counselor_feedback = copy.deepcopy(snapshot["counselor_feedback"])
        self._document_upload_answer = snapshot["document_upload_answer"]
        self._unresolved_concerns = list(snapshot["unresolved_concerns"])
        self._completed_topics = list(snapshot["completed_topics"])
        self._discussed_topics = list(snapshot["discussed_topics"])
        self._last_reply_privacy_blocked = snapshot["last_reply_privacy_blocked"]
        self._last_turn_was_fragment = snapshot["last_turn_was_fragment"]
        self._last_turn_was_off_stage_topic = snapshot["last_turn_was_off_stage_topic"]
        self._last_prepared_user_text = snapshot["last_prepared_user_text"]
        self._last_output_gate_result = snapshot["last_output_gate_result"]
        self._identity_clarification_count = snapshot["identity_clarification_count"]
        self._last_turn_interrupted = snapshot["last_turn_interrupted"]
        self._consecutive_fragment_count = snapshot["consecutive_fragment_count"]
        self._last_fragment_text = snapshot["last_fragment_text"]
        self._interrupted_stage = snapshot["interrupted_stage"]
        self._interrupted_user_utterance = snapshot["interrupted_user_utterance"]
