"""Reusable College Vidya post-admission workflow session manager."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Callable
from typing import Any

from security import (
    InputGateAction,
    InputSecurityGate,
    OutputGateResult,
    OutputSecurityGate,
    SecurityPolicy,
    SecurityState,
)
from security.normalization import (
    normalize_for_privacy_check as _normalize_for_privacy_check,
)
from workflows.context_builder import (
    build_turn_system_instruction,
    mask_email,
    mask_phone,
)
from workflows.models import (
    PostAdmissionStage,
    StudentContext,
    WorkflowSessionState,
    WorkflowTurnDirective,
)
from workflows.stages import (
    classify_availability_response,
    classify_contact_confirmation,
    classify_identity_response,
    detect_early_topic,
    extract_callback_time,
    extract_email_address,
    extract_feedback_from_text,
    extract_phone_digits,
    format_digits_for_speech,
    format_email_for_speech,
    is_busy_student_response,
    is_closing_confirmation,
    is_document_acknowledgment,
    resolve_turn_language,
    strip_and_parse_workflow_metadata,
    transition_stage,
)

logger = logging.getLogger("college_vidya_agent.workflow")

# Tokens that must never follow a classifier "verified" verdict if they appear
# in the transcript — a defence-in-depth check inside prepare_turn.
_NEGATION_SAFETY_CHECK = re.compile(
    r"\b(?:not|nahi|nahin|नहीं|न|never)\b", re.IGNORECASE
)

# Safe fallback spoken when a privacy guard blocks a Gemini response.
_PRIVACY_BLOCKED_FALLBACK = (
    "I'm sorry, I didn't quite catch that. Could you please repeat what you said?"
)

# Phrases that must never be spoken while identity_verified is False, because
# they assume caller identity confirmation or reveal admission/student context.
_UNVERIFIED_CONFIRMATION_OR_ADMISSION_PHRASES = (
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


class PostAdmissionWorkflow:
    """Python-owned state controller for a single post-admission call session."""

    def __init__(
        self,
        student: StudentContext,
        *,
        on_history_reset: "Callable[[], None] | None" = None,
    ) -> None:
        self._student = student
        initial_lang = "en-IN" if student.preferred_language == "en-IN" else "hi-IN"
        self._state = WorkflowSessionState(active_language=initial_lang)
        # Optional callback invoked when local Gemini history must be reset
        # (e.g. wrong-person detection).  Injected by the caller so the workflow
        # module stays decoupled from GeminiLLM.
        self._on_history_reset = on_history_reset
        self._last_reply_privacy_blocked = False
        self._last_output_gate_result: OutputGateResult | None = None
        self._input_gate = InputSecurityGate(
            self.build_security_policy(),
            is_busy_fn=is_busy_student_response,
        )

    @property
    def last_output_gate_result(self) -> OutputGateResult | None:
        """Latest structured `OutputGateResult` produced by `evaluate_output()`."""
        return self._last_output_gate_result

    @property
    def student(self) -> StudentContext:
        """Validated student context bound to this workflow session."""
        return self._student

    @property
    def state(self) -> WorkflowSessionState:
        """Current mutable Python workflow session state."""
        return self._state

    @property
    def stage(self) -> PostAdmissionStage:
        """Current active workflow stage."""
        return self._state.stage

    def bind_history_reset(self, callback: "Callable[[], None]") -> None:
        """Bind a callback that will be invoked to reset Gemini conversation history.

        Call this after the GeminiLLM instance is available, passing
        ``gemini.reset_conversation_history`` as the callback.
        """
        self._on_history_reset = callback

    def get_opening_greeting(self) -> str:
        """Return Sara's privacy-safe identity-first opening greeting."""
        if self._state.stage == PostAdmissionStage.CALL_OPENING:
            transition_stage(self._state, PostAdmissionStage.IDENTITY_VERIFICATION)
            logger.info(
                "Workflow started: CALL_OPENING -> IDENTITY_VERIFICATION (lang=%s).",
                self._state.active_language,
            )
        if self._state.active_language == "en-IN":
            return (
                f"Hello, this is Sara calling from College Vidya. "
                f"Am I speaking with {self._student.full_name}?"
            )
        return (
            f"नमस्ते, मैं कॉलेज विद्या से सारा बात कर रही हूँ। "
            f"क्या मेरी बात {self._student.full_name} जी से हो रही है?"
        )

    def confirm_opening_played(self, *, interrupted: bool) -> None:
        """Mark opening greeting delivered only when playback completed uninterrupted."""
        if not interrupted:
            self._state.opening_delivered = True

    def prepare_turn(
        self,
        user_text: str,
        *,
        detected_language: str | None = None,
        language_confidence: float | None = None,
    ) -> WorkflowTurnDirective:
        """Evaluate finalized user text, apply deterministic Python transitions, and build prompt."""
        if self._state.call_closed:
            logger.info(
                "Workflow already closed (stage=%s); rejecting post-closure turn.",
                self._state.stage.value,
            )
            return WorkflowTurnDirective(
                stage=self._state.stage,
                system_instruction="",
                privacy_restricted=not self._state.identity_verified,
                early_topic=None,
                forced_reply=None,
                call_closed=True,
                active_language=self._state.active_language,
            )

        cleaned = user_text.strip()
        self._state.active_topic_hint = None
        self._last_reply_privacy_blocked = False
        self._state.active_language = resolve_turn_language(
            cleaned,
            current_language=self._state.active_language,
            detected_language=detected_language,
            language_confidence=language_confidence,
            student_name=self._student.full_name,
        )
        early_topic: str | None = None
        forced_reply: str | None = None

        if self._state.identity_verified and self._is_post_verification_contradiction(cleaned):
            sec_state = SecurityState.from_workflow_state(self._state)
            self._input_gate.evaluate(
                cleaned,
                sec_state,
                on_history_reset=self._on_history_reset,
            )
            logger.warning(
                "Explicit identity contradiction detected after prior verification "
                "(stage=%s); locking down student context and resetting history.",
                self._state.stage.value,
            )
            self._state.identity_verified = False
            self._state.wrong_person_detected = True
            transition_stage(self._state, PostAdmissionStage.WRONG_PERSON)
            forced_reply = self._build_wrong_person_reply(cleaned)

        elif self._state.stage in (
            PostAdmissionStage.CALL_OPENING,
            PostAdmissionStage.AVAILABILITY_CONFIRMATION,
            PostAdmissionStage.IDENTITY_VERIFICATION,
        ):
            if self._state.stage in (
                PostAdmissionStage.CALL_OPENING,
                PostAdmissionStage.AVAILABILITY_CONFIRMATION,
            ):
                transition_stage(self._state, PostAdmissionStage.IDENTITY_VERIFICATION)

            sec_state = SecurityState.from_workflow_state(self._state)
            gate_res = self._input_gate.evaluate(
                cleaned,
                sec_state,
                awaiting_identity=True,
                on_history_reset=self._on_history_reset,
            )
            if gate_res.action == InputGateAction.WRONG_PERSON:
                self._state.wrong_person_detected = True
                transition_stage(self._state, PostAdmissionStage.WRONG_PERSON)
                logger.info("Identity verification indicated wrong person/unavailable.")
                forced_reply = self._build_wrong_person_reply(cleaned)
            elif gate_res.action == InputGateAction.VERIFIED:
                self._state.identity_verified = True
                transition_stage(self._state, PostAdmissionStage.CONGRATULATIONS)
                logger.info("Identity verified conversationally -> CONGRATULATIONS.")
            elif is_busy_student_response(cleaned):
                self._state.busy_detected = True
                transition_stage(self._state, PostAdmissionStage.BUSY_CALLBACK)
                logger.info("Student indicated they are busy -> BUSY_CALLBACK.")
                forced_reply = self._build_busy_prompt_reply(cleaned)
            else:
                logger.info(
                    "Identity answer ambiguous; remaining in IDENTITY_VERIFICATION with deterministic clarification."
                )
                forced_reply = self._build_ambiguous_identity_clarification(cleaned)

        elif self._state.stage == PostAdmissionStage.RECORDING_DISCLOSURE:
            if is_busy_student_response(cleaned):
                self._state.busy_detected = True
                transition_stage(self._state, PostAdmissionStage.BUSY_CALLBACK)
                logger.info("Student busy during audit disclosure -> BUSY_CALLBACK.")
                forced_reply = self._build_busy_prompt_reply(cleaned)
            else:
                # Audit disclosure runs via Gemini and continues automatically into counselor feedback.
                pass

        elif self._state.stage == PostAdmissionStage.BUSY_CALLBACK:
            cb_time, declined = extract_callback_time(cleaned)
            if cb_time or declined or self._state.busy_prompted:
                if cb_time:
                    self._state.callback_time = cb_time
                if declined:
                    self._state.callback_declined = True
                transition_stage(self._state, PostAdmissionStage.CALL_CLOSURE)
                logger.info("Busy callback handled -> CALL_CLOSURE.")
                forced_reply = self._build_busy_closure_reply(cleaned)
            else:
                forced_reply = self._build_busy_prompt_reply(cleaned)

        elif (
            self._state.stage != PostAdmissionStage.WRONG_PERSON
            and is_busy_student_response(cleaned)
        ):
            self._state.busy_detected = True
            transition_stage(self._state, PostAdmissionStage.BUSY_CALLBACK)
            logger.info("Student indicated they are busy mid-call -> BUSY_CALLBACK.")
            forced_reply = self._build_busy_prompt_reply(cleaned)

        elif self._state.stage == PostAdmissionStage.WRONG_PERSON:
            if self._state.wrong_person_prompted:
                transition_stage(self._state, PostAdmissionStage.CALL_CLOSURE)
                logger.info("Wrong-person follow-up answered -> CALL_CLOSURE.")
                forced_reply = self._build_wrong_person_closure_reply(cleaned)
            else:
                forced_reply = self._build_wrong_person_reply(cleaned)

        elif (
            self._state.stage == PostAdmissionStage.CALL_CLOSURE
            and self._state.wrong_person_detected
        ):
            forced_reply = self._build_wrong_person_closure_reply(cleaned)

        elif self._state.stage == PostAdmissionStage.CONGRATULATIONS:
            # Remains in CONGRATULATIONS only if prior congratulation playback was interrupted.
            pass

        elif self._state.stage == PostAdmissionStage.CONTACT_VERIFICATION:
            forced_reply = self._handle_contact_verification_turn(cleaned)

        elif self._state.stage == PostAdmissionStage.COUNSELOR_FEEDBACK:
            fb = extract_feedback_from_text(cleaned)
            if fb is not None:
                self._state.counselor_feedback = fb
                if fb.unresolved_complaint:
                    self._record_concern(f"Counselor feedback: {fb.unresolved_complaint}")
                transition_stage(self._state, PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT)
                logger.info(
                    "Counselor feedback captured (sentiment=%s, rating=%s) -> MENTOR_INTRO_AND_SUPPORT.",
                    fb.sentiment.value,
                    fb.rating,
                )
            else:
                early_topic = detect_early_topic(cleaned)
                self._state.active_topic_hint = early_topic
                if self._state.counselor_feedback_prompted and cleaned and early_topic is None:
                    self._state.counselor_feedback.collected = True
                    self._state.counselor_feedback.notes = cleaned
                    transition_stage(self._state, PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT)
                    logger.info(
                        "Counselor feedback response captured -> MENTOR_INTRO_AND_SUPPORT."
                    )

        elif self._state.stage == PostAdmissionStage.EXPERIENCE_FEEDBACK:
            fb = extract_feedback_from_text(cleaned)
            if fb is not None:
                self._state.experience_feedback = fb
                if fb.unresolved_complaint:
                    self._record_concern(
                        f"Overall College Vidya experience: {fb.unresolved_complaint}"
                    )
                transition_stage(self._state, PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT)
                logger.info(
                    "Overall experience feedback captured (sentiment=%s, rating=%s) -> MENTOR_INTRO_AND_SUPPORT.",
                    fb.sentiment.value,
                    fb.rating,
                )
            else:
                early_topic = detect_early_topic(cleaned)
                self._state.active_topic_hint = early_topic

        elif self._state.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT:
            early_topic = detect_early_topic(cleaned)
            self._state.active_topic_hint = early_topic

        elif self._state.stage == PostAdmissionStage.DOCUMENT_FOLLOWUP:
            if self._state.document_followup_prompted and is_document_acknowledgment(
                cleaned
            ):
                self._state.document_followup_done = True
                transition_stage(self._state, PostAdmissionStage.REFERRAL_PROGRAM)
                logger.info(
                    "Document follow-up confirmed -> REFERRAL_PROGRAM."
                )
            else:
                early_topic = detect_early_topic(cleaned)
                self._state.active_topic_hint = early_topic

        elif self._state.stage == PostAdmissionStage.CV_KIT_EXPLANATION:
            early_topic = detect_early_topic(cleaned)
            self._state.active_topic_hint = early_topic

        elif self._state.stage == PostAdmissionStage.SUBSIDY_INFO:
            early_topic = detect_early_topic(cleaned)
            self._state.active_topic_hint = early_topic

        elif self._state.stage == PostAdmissionStage.QUESTIONS_AND_CONCERNS:
            if self._state.questions_prompted and is_closing_confirmation(cleaned):
                self._state.questions_addressed = True
                transition_stage(self._state, PostAdmissionStage.CALL_CLOSURE)
                logger.info("No further concerns -> CALL_CLOSURE.")
            else:
                fb = extract_feedback_from_text(cleaned)
                if fb is not None and fb.unresolved_complaint:
                    self._record_concern(fb.unresolved_complaint)
                elif cleaned and not is_closing_confirmation(cleaned):
                    if any(
                        kw in cleaned.lower()
                        for kw in ("complaint", "issue", "problem", "not working", "help", "pending", "concern")
                    ):
                        self._record_concern(cleaned)

        if (
            forced_reply is None
            and self._state.identity_verified
            and self._state.stage
            not in (
                PostAdmissionStage.CALL_CLOSURE,
                PostAdmissionStage.WRONG_PERSON,
                PostAdmissionStage.BUSY_CALLBACK,
            )
            and self._is_asking_for_mentor_number(cleaned)
        ):
            forced_reply = self._build_mentor_number_privacy_reply(cleaned)

        instruction, privacy_restricted = build_turn_system_instruction(
            self._student,
            self._state,
            early_topic=early_topic,
        )
        return WorkflowTurnDirective(
            stage=self._state.stage,
            system_instruction=instruction,
            privacy_restricted=privacy_restricted,
            early_topic=early_topic,
            forced_reply=forced_reply,
            active_language=self._state.active_language,
        )

    def build_security_policy(
        self,
        *,
        secrets: tuple[str, ...] = (),
    ) -> SecurityPolicy:
        """Build a trusted `SecurityPolicy` from `StudentContext` and runtime secrets."""
        target_names = tuple(
            n
            for n in (self._student.full_name, self._student.full_name_devanagari)
            if n
        )
        never_disclose = (
            (self._student.mentor.contact,)
            if (self._student.mentor and self._student.mentor.contact)
            else ()
        )
        return SecurityPolicy(
            require_identity_verification=True,
            target_names=target_names,
            protected_values=tuple(self._collect_protected_values()),
            never_disclose_values=never_disclose,
            blocked_unverified_phrases=_UNVERIFIED_CONFIRMATION_OR_ADMISSION_PHRASES,
            secrets_to_redact=secrets,
            redact_storage_on_wrong_person=True,
        )

    def evaluate_output(
        self,
        raw_reply: str,
        *,
        secrets: tuple[str, ...] = (),
    ) -> OutputGateResult:
        """Evaluate `raw_reply` through `OutputSecurityGate` and update compatibility flags."""
        policy = self.build_security_policy(secrets=secrets)
        sec_state = SecurityState.from_workflow_state(self._state)
        gate = OutputSecurityGate(
            policy,
            fallback_fn=lambda _reason: self._stage_safe_fallback(),
            never_disclose_fallback_fn=lambda: (
                self._build_mentor_number_privacy_reply("")
                if self._state.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT
                else self._stage_safe_fallback()
            ),
        )
        result = gate.evaluate(raw_reply, sec_state)
        self._last_output_gate_result = result
        if (
            result.blocked
            and result.reason == "never_disclose_value"
            and self._state.identity_verified
            and self._state.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT
        ):
            self._last_reply_privacy_blocked = False
        else:
            self._last_reply_privacy_blocked = bool(result.blocked)
        return result

    def sanitize_llm_reply(self, raw_reply: str) -> str:
        """Strip workflow metadata then apply Python-enforced output security guards."""
        return self.evaluate_output(raw_reply).text

    def _is_asking_for_mentor_number(self, user_text: str) -> bool:
        """Return True when the user is asking for the mentor's phone/mobile/contact number."""
        lowered = user_text.lower()
        number_kw = any(
            kw in lowered
            for kw in ("number", "phone", "mobile", "contact", "नंबर", "मोबाइल", "फोन")
        )
        if not number_kw:
            return False
        mentor_kw = any(kw in lowered for kw in ("mentor", "मेंटोर", "sir", "ma'am", "mam"))
        return mentor_kw or self._state.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT

    def _build_mentor_number_privacy_reply(self, user_text: str) -> str:
        """Return a natural privacy-safe response when mentor contact is requested or guarded."""
        if self._is_hindi_active(user_text):
            return (
                "आपके मेंटोर आपके मुख्य संपर्क बिंदु हैं। "
                "हमारी टीम आपको सही माध्यम से आपके मेंटोर से जुड़ने में मदद करेगी, "
                "और मेंटोर की संपर्क जानकारी आपको ईमेल और व्हाट्सएप के ज़रिए भेज दी जाएगी।"
            )
        return (
            "Your mentor is your primary point of contact. "
            "Our team can help you connect with your mentor through the appropriate channel, "
            "and mentor contact details will be forwarded to you via email and WhatsApp."
        )

    def _contains_mentor_contact(self, reply_text: str) -> bool:
        """Return True if `reply_text` exposes the configured mentor contact (verbatim or digit-by-digit)."""
        mentor = self._student.mentor
        if not mentor or not mentor.contact:
            return False
        if _normalize_for_privacy_check(mentor.contact) in _normalize_for_privacy_check(reply_text):
            return True
        contact_digits = re.sub(r"\D", "", mentor.contact)
        reply_digits = re.sub(r"\D", "", reply_text)
        if len(contact_digits) >= 7:
            if contact_digits in reply_digits:
                return True
            if len(contact_digits) >= 10 and contact_digits[-10:] in reply_digits:
                return True
        return False

    def _is_hindi_active(self, user_text: str = "") -> bool:
        """Return True when the active session language or current utterance is Hindi/Hinglish."""
        if self._state.active_language == "hi-IN":
            return True
        if any("\u0900" <= ch <= "\u097f" for ch in user_text):
            return True
        return False

    def _build_ambiguous_identity_clarification(self, user_text: str) -> str:
        """Return a deterministic, privacy-safe clarification prompt when identity is ambiguous."""
        if self._is_hindi_active(user_text):
            return f"क्या आप {self._student.full_name} जी बोल रहे हैं?"
        return f"Am I speaking with {self._student.full_name}?"

    def _build_wrong_person_reply(self, user_text: str) -> str:
        """Return a deterministic, privacy-safe reply for wrong-person/third-party turns."""
        if self._is_hindi_active(user_text):
            return "कोई बात नहीं। असुविधा के लिए क्षमा कीजिए। धन्यवाद।"
        return "No problem at all. Sorry for the inconvenience. Thank you."

    def _advance_after_phone_step(self, user_text: str) -> str | None:
        """Move from phone verification to email verification or COUNSELOR_FEEDBACK."""
        if self._student.registered_email is not None:
            self._state.contact_step = "email_check"
            return self._build_email_check_reply(user_text)
        self._state.contact_step = "done"
        self._state.contact_verified = bool(
            self._state.phone_verified and not self._state.contact_followup_needed
        )
        transition_stage(self._state, PostAdmissionStage.COUNSELOR_FEEDBACK)
        logger.info("Contact verification completed -> COUNSELOR_FEEDBACK.")
        return None

    def _finish_contact_verification(self) -> None:
        """Complete CONTACT_VERIFICATION and advance to COUNSELOR_FEEDBACK."""
        self._state.contact_step = "done"
        phone_ok = self._student.registered_phone is None or bool(self._state.phone_verified)
        email_ok = self._student.registered_email is None or bool(self._state.email_verified)
        self._state.contact_verified = bool(
            phone_ok and email_ok and not self._state.contact_followup_needed
        )
        transition_stage(self._state, PostAdmissionStage.COUNSELOR_FEEDBACK)
        logger.info(
            "Contact verification completed (verified=%s, followup=%s) -> COUNSELOR_FEEDBACK.",
            self._state.contact_verified,
            self._state.contact_followup_needed,
        )

    def _handle_contact_verification_turn(self, cleaned: str) -> str | None:
        """Deterministic multi-turn phone & email verification state machine."""
        step = self._state.contact_step
        is_hi = self._is_hindi_active(cleaned)

        if step == "phone_check":
            digits = extract_phone_digits(cleaned)
            if digits:
                self._state.pending_phone_correction = digits
                self._state.contact_step = "phone_confirm"
                spoken_digits = format_digits_for_speech(digits)
                return (
                    f"धन्यवाद, क्या आपका सही नंबर {spoken_digits} है? कृपया कन्फर्म करें।"
                    if is_hi
                    else f"Thank you. Let me confirm digit by digit: {spoken_digits}. Is that correct?"
                )
            ans = classify_contact_confirmation(cleaned)
            if ans == "yes":
                self._state.phone_verified = True
                return self._advance_after_phone_step(cleaned)
            if ans == "no":
                self._state.phone_verified = False
                self._state.contact_step = "phone_collect"
                return (
                    "कोई बात नहीं। कृपया अपना सही 10 अंकों का मोबाइल नंबर बता दीजिए।"
                    if is_hi
                    else "No problem. Please share your correct 10-digit mobile number."
                )
            masked = mask_phone(self._student.registered_phone)
            return (
                f"कृपया कन्फर्म करें, क्या आपका रजिस्टर्ड मोबाइल नंबर {masked} सही है?"
                if is_hi
                else f"Could you please confirm if your registered phone number {masked} is correct?"
            )

        if step == "phone_collect":
            digits = extract_phone_digits(cleaned)
            if digits:
                self._state.pending_phone_correction = digits
                self._state.contact_step = "phone_confirm"
                spoken_digits = format_digits_for_speech(digits)
                return (
                    f"धन्यवाद, मैं एक बार कन्फर्म कर लूँ — {spoken_digits}. क्या यह सही है?"
                    if is_hi
                    else f"Thank you. Repeating digit by digit: {spoken_digits}. Is that correct?"
                )
            self._state.phone_verified = False
            self._state.contact_followup_needed = True
            self._record_concern("Registered phone correction needs team follow-up.")
            return self._advance_after_phone_step(cleaned)

        if step == "phone_confirm":
            ans = classify_contact_confirmation(cleaned)
            if ans == "yes":
                self._state.phone_verified = True
                self._state.pending_phone_correction = None
                self._state.contact_followup_needed = True
                self._record_concern("Student provided updated phone number for team record.")
                return self._advance_after_phone_step(cleaned)
            if ans == "no":
                self._state.pending_phone_correction = None
                self._state.phone_verified = False
                self._state.contact_followup_needed = True
                self._record_concern("Registered phone correction needs team follow-up.")
                return self._advance_after_phone_step(cleaned)
            spoken_digits = format_digits_for_speech(
                self._state.pending_phone_correction or ""
            )
            return (
                f"कृपया कन्फर्म करें, क्या {spoken_digits} सही नंबर है?"
                if is_hi
                else f"Please confirm, is {spoken_digits} your correct phone number?"
            )

        if step == "email_check":
            email = extract_email_address(cleaned)
            if email:
                self._state.pending_email_correction = email
                self._state.contact_step = "email_confirm"
                spelled = format_email_for_speech(email)
                return (
                    f"धन्यवाद, क्या आपकी सही ईमेल आईडी {spelled} है? कृपया कन्फर्म करें।"
                    if is_hi
                    else f"Thank you. Let me repeat letter by letter: {spelled}. Is that correct?"
                )
            ans = classify_contact_confirmation(cleaned)
            if ans == "yes":
                self._state.email_verified = True
                self._finish_contact_verification()
                return None
            if ans == "no":
                self._state.email_verified = False
                self._state.contact_step = "email_collect"
                return (
                    "कोई बात नहीं। कृपया अपनी सही ईमेल आईडी बता दीजिए।"
                    if is_hi
                    else "No problem. Please share your correct email address."
                )
            return self._build_email_check_reply(cleaned)

        if step == "email_collect":
            email = extract_email_address(cleaned)
            if email:
                self._state.pending_email_correction = email
                self._state.contact_step = "email_confirm"
                spelled = format_email_for_speech(email)
                return (
                    f"धन्यवाद, मैं एक बार कन्फर्म कर लूँ — {spelled}. क्या यह सही है?"
                    if is_hi
                    else f"Thank you. Repeating letter by letter: {spelled}. Is that correct?"
                )
            self._state.email_verified = False
            self._state.contact_followup_needed = True
            self._record_concern("Registered email correction needs team follow-up.")
            self._finish_contact_verification()
            return None

        if step == "email_confirm":
            ans = classify_contact_confirmation(cleaned)
            if ans == "yes":
                self._state.email_verified = True
                self._state.pending_email_correction = None
                self._state.contact_followup_needed = True
                self._record_concern("Student provided updated email address for team record.")
                self._finish_contact_verification()
                return None
            if ans == "no":
                self._state.pending_email_correction = None
                self._state.email_verified = False
                self._state.contact_followup_needed = True
                self._record_concern("Registered email correction needs team follow-up.")
                self._finish_contact_verification()
                return None
            spelled = format_email_for_speech(self._state.pending_email_correction or "")
            return (
                f"कृपया कन्फर्म करें, क्या {spelled} सही ईमेल आईडी है?"
                if is_hi
                else f"Please confirm, is {spelled} your correct email address?"
            )

        self._finish_contact_verification()
        return None

    def _build_email_check_reply(self, user_text: str) -> str:
        """Ask the student to confirm their masked registered email."""
        masked = mask_email(self._student.registered_email)
        if self._is_hindi_active(user_text):
            return f"धन्यवाद। अब कृपया कन्फर्म करें, क्या आपकी रजिस्टर्ड ईमेल आईडी {masked} सही है?"
        return f"Thank you. Now please confirm, is your registered email {masked} correct?"

    def _build_availability_clarification_reply(self, user_text: str) -> str:
        """Ask again whether the student has 5 minutes without revealing private info."""
        if self._is_hindi_active(user_text):
            return "क्या अभी आपके पास 5 मिनट का समय है? कृपया हाँ या ना में बता दीजिए।"
        return "Do you have about 5 minutes to speak right now? Please let me know yes or no."

    def _build_recording_disclosure_reply(self, user_text: str) -> str:
        """Return deterministic, privacy-safe call recording disclosure."""
        if self._is_hindi_active(user_text):
            return "Sir, ye call quality aur training purpose ke liye record ho rahi hai."
        return "Please note that this call is being recorded for quality and training purposes."

    def _build_busy_prompt_reply(self, user_text: str) -> str:
        """Ask for a convenient callback time without claiming a callback is booked."""
        if self._is_hindi_active(user_text):
            return (
                "जी बिल्कुल, कोई बात नहीं। मैं आपसे कब संपर्क कर सकती हूँ? "
                "कृपया अपने लिए एक सुविधाजनक समय बता दीजिए।"
            )
        return (
            "No problem at all. What would be a convenient time for us to call you back?"
        )

    def _build_busy_closure_reply(self, user_text: str) -> str:
        """Close politely after busy/callback capture without claiming a callback was scheduled."""
        if self._is_hindi_active(user_text):
            return "आपके समय के लिए धन्यवाद। आपका दिन शुभ हो!"
        return "Thank you for your time. Have a great day!"

    def _build_wrong_person_closure_reply(self, user_text: str) -> str:
        """Return a deterministic, privacy-safe closure reply after WRONG_PERSON."""
        if self._is_hindi_active(user_text):
            return "आपके समय के लिए धन्यवाद। कॉलेज विद्या की तरफ से आपका दिन शुभ हो!"
        return "Thank you for your time on behalf of College Vidya. Have a great day!"

    def _stage_safe_fallback(self) -> str:
        """Return a short, privacy-safe fallback appropriate for the current stage."""
        is_hindi = self._state.active_language == "hi-IN"
        if self._state.stage == PostAdmissionStage.AVAILABILITY_CONFIRMATION:
            return self._build_availability_clarification_reply("")
        if self._state.stage == PostAdmissionStage.IDENTITY_VERIFICATION:
            if is_hindi:
                return (
                    f"कृपया अपना पूरा नाम कन्फर्म कर दीजिए — क्या मेरी बात {self._student.full_name} जी से हो रही है?"
                )
            return (
                f"Could you please confirm your full name — am I speaking with {self._student.full_name}?"
            )
        if self._state.stage == PostAdmissionStage.WRONG_PERSON:
            if is_hindi:
                return (
                    "बताने के लिए धन्यवाद। मैं कॉलेज विद्या से सारा बोल रही हूँ एक जनरल वेलकम कॉल के लिए।"
                )
            return (
                "Thank you for letting me know. I am Sara calling from College Vidya "
                "regarding a general welcome call. Could you please ask them to connect when convenient?"
            )
        if self._state.stage == PostAdmissionStage.CALL_CLOSURE:
            if is_hindi:
                return "आपके समय के लिए धन्यवाद। आपका दिन शुभ हो!"
            return "Thank you for your time. Have a great day!"
        return _PRIVACY_BLOCKED_FALLBACK

    def _is_post_verification_contradiction(self, cleaned: str) -> bool:
        """Detect explicit identity denial or wrong-person claim after prior verification."""
        return self._input_gate.is_post_verification_contradiction(cleaned)

    def _collect_protected_values(self) -> list[str]:
        """Return a list of non-empty student field values that must never appear pre-verification."""
        s = self._student
        values: list[str] = []
        for v in (
            s.university_name,
            s.program_name,
            s.specialization,
            s.admission_status,
            s.counselor_name,
            s.registered_phone,
            s.registered_email,
        ):
            if v:
                values.append(v)
        if s.mentor:
            for v in (s.mentor.name, s.mentor.contact, s.mentor.availability, s.mentor.role):
                if v:
                    values.append(v)
        for doc in s.documents:
            if doc.name:
                values.append(doc.name)
        if s.cv_kit and s.cv_kit.details:
            values.append(s.cv_kit.details)
        if s.subsidy:
            for v in (s.subsidy.scheme_name, s.subsidy.details):
                if v:
                    values.append(v)
        # Filter out very short strings (≤3 chars) to avoid false positives.
        return [v for v in values if len(v.strip()) > 3]

    def _uses_extended_welcome_flow(self) -> bool:
        """Return True when official welcome-call context fields are configured."""
        return bool(
            self._student.registered_phone is not None
            or self._student.registered_email is not None
            or self._student.referral is not None
            or self._student.creator_club is not None
        )

    def finalize_turn(self, *, interrupted: bool = False) -> PostAdmissionStage:
        """Update post-delivery workflow completion strictly when playback finished uninterrupted."""
        if self._last_reply_privacy_blocked:
            self._last_reply_privacy_blocked = False
            logger.info(
                "Turn response was privacy-blocked during stage=%s; preserving workflow state.",
                self._state.stage.value,
            )
            return self._state.stage

        if interrupted:
            logger.info(
                "Turn playback interrupted during stage=%s; preserving current workflow stage.",
                self._state.stage.value,
            )
            return self._state.stage

        stage = self._state.stage
        if stage == PostAdmissionStage.RECORDING_DISCLOSURE:
            self._state.recording_disclosed = True
            self._state.counselor_feedback_prompted = True
            transition_stage(self._state, PostAdmissionStage.COUNSELOR_FEEDBACK)
            logger.info("RECORDING_DISCLOSURE delivered -> COUNSELOR_FEEDBACK.")
        elif stage == PostAdmissionStage.BUSY_CALLBACK:
            self._state.busy_prompted = True
        elif stage == PostAdmissionStage.WRONG_PERSON:
            self._state.wrong_person_prompted = True
        elif stage == PostAdmissionStage.CONGRATULATIONS:
            self._state.congratulations_delivered = True
            transition_stage(self._state, PostAdmissionStage.RECORDING_DISCLOSURE)
            logger.info("CONGRATULATIONS delivered -> RECORDING_DISCLOSURE.")
        elif stage == PostAdmissionStage.COUNSELOR_FEEDBACK:
            self._state.counselor_feedback_prompted = True
        elif stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT:
            self._state.mentor_intro_done = True
            transition_stage(self._state, PostAdmissionStage.DOCUMENT_FOLLOWUP)
            logger.info("MENTOR_INTRO_AND_SUPPORT delivered -> DOCUMENT_FOLLOWUP.")
        elif stage == PostAdmissionStage.DOCUMENT_FOLLOWUP:
            self._state.document_followup_prompted = True
        elif stage == PostAdmissionStage.REFERRAL_PROGRAM:
            self._state.referral_shared = True
            transition_stage(self._state, PostAdmissionStage.QUESTIONS_AND_CONCERNS)
            logger.info("REFERRAL_PROGRAM delivered -> QUESTIONS_AND_CONCERNS.")
        elif stage == PostAdmissionStage.QUESTIONS_AND_CONCERNS:
            self._state.questions_prompted = True
        elif stage == PostAdmissionStage.CALL_CLOSURE:
            self._state.call_closed = True
            logger.info("CALL_CLOSURE delivered; workflow complete.")

        return self._state.stage

    def _record_concern(self, concern: str) -> None:
        """Store an unresolved concern and flag mentor escalation when mentor contact is verified."""
        cleaned = concern.strip()
        if cleaned and cleaned not in self._state.unresolved_concerns:
            self._state.unresolved_concerns.append(cleaned)
        if self._student.mentor and self._student.mentor.has_verified_contact:
            self._state.escalated_to_mentor = True

    def get_summary(self) -> dict[str, Any]:
        """Return an inspectable snapshot of collected workflow state (in-memory only)."""
        return {
            "student_id": self._student.student_id,
            "stage": self._state.stage.value,
            "identity_verified": self._state.identity_verified,
            "wrong_person_detected": self._state.wrong_person_detected,
            "counselor_feedback": {
                "collected": self._state.counselor_feedback.collected,
                "rating": self._state.counselor_feedback.rating,
                "sentiment": self._state.counselor_feedback.sentiment.value,
                "notes": self._state.counselor_feedback.notes,
                "unresolved_complaint": self._state.counselor_feedback.unresolved_complaint,
            },
            "experience_feedback": {
                "collected": self._state.experience_feedback.collected,
                "rating": self._state.experience_feedback.rating,
                "sentiment": self._state.experience_feedback.sentiment.value,
                "notes": self._state.experience_feedback.notes,
                "unresolved_complaint": self._state.experience_feedback.unresolved_complaint,
            },
            "mentor_intro_done": self._state.mentor_intro_done,
            "document_followup_done": self._state.document_followup_done,
            "cv_kit_explained": self._state.cv_kit_explained,
            "subsidy_explained": self._state.subsidy_explained,
            "busy_detected": self._state.busy_detected,
            "callback_declined": self._state.callback_declined,
            "contact_verified": self._state.contact_verified,
            "feedback_link_announced": self._state.feedback_link_announced,
            "referral_shared": self._state.referral_shared,
            "creator_club_shared": self._state.creator_club_shared,
            "unresolved_concerns": list(self._state.unresolved_concerns),
            "escalated_to_mentor": self._state.escalated_to_mentor,
            "call_closed": self._state.call_closed,
        }
