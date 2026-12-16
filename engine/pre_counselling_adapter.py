"""Opt-in TurnRoleAdapter for Pre-Counselling automatic negative-interest closure."""

from __future__ import annotations

import re
from collections.abc import Callable

from engine.conversation_engine import PreparedTurn
from security import (
    InputGateAction,
    InputSecurityGate,
    OutputGateResult,
    OutputSecurityGate,
    SecurityPolicy,
    SecurityState,
)

_COUNSELLOR_OR_INFO_PATTERNS = (
    "counsellor",
    "counselor",
    "senior",
    "call back",
    "callback",
    "explain",
    "details",
    "more info",
    "information",
    "काउंसलर",
    "बात करनी",
    "जानकारी",
    "समझा",
    "कॉल बैक",
)

_UNSURE_PATTERNS = (
    "not sure",
    "unsure",
    "maybe",
    "think about",
    "let me think",
    "confused",
    "पता नहीं",
    "सोचकर",
    "सोच के",
    "शायद",
    "पक्का नहीं",
)

_POSITIVE_INTEREST_PATTERNS = (
    "i am interested",
    "i'm interested",
    "yes interested",
    "interested hoon",
    "interested hu",
    "interested हूँ",
    "रुचि है",
    "dilchaspi",
)

_EXPLICIT_DECLINE_PATTERNS = (
    "not interested",
    "no interest",
    "don't want",
    "do not want",
    "not looking for",
    "already enrolled",
    "already joined",
    "no thanks",
    "no thank you",
    "interested nahi",
    "interest nahi",
    "interested नहीं",
    "interest नहीं",
    "नहीं चाहिए",
    "nahi chahiye",
    "मन नहीं",
    "रुचि नहीं",
)

_STANDALONE_NO_RE = re.compile(
    r"^(?:no|nope|nah|nahi|nahin|नहीं|जी नहीं)(?:[\s,.।!]*)$",
    re.IGNORECASE,
)

_IDENTITY_CONFIRM_RE = re.compile(
    r"\b(?:yes|yeah|yep|speaking|haan|han|ji|main|bol raha|bol rahi|this is)\b|"
    r"(?:हाँ|जी|मैं|बोल रहा|बोल रही)",
    re.IGNORECASE,
)


def _contains_any(lowered: str, patterns: tuple[str, ...]) -> bool:
    return any(pattern in lowered for pattern in patterns)


def _classify_pre_counselling_intent(
    user_text: str,
    *,
    stage: str,
) -> str:
    """Classify verified/active user utterance into structured Pre-Counselling intent."""
    cleaned = user_text.strip()
    lowered = cleaned.lower()

    if _contains_any(lowered, _COUNSELLOR_OR_INFO_PATTERNS):
        return "counsellor_requested"
    if _contains_any(lowered, _UNSURE_PATTERNS):
        return "unsure"
    if _contains_any(lowered, _EXPLICIT_DECLINE_PATTERNS):
        return "not_interested"
    if stage == "interest_check" and _STANDALONE_NO_RE.match(cleaned):
        return "not_interested"
    if _contains_any(lowered, _POSITIVE_INTEREST_PATTERNS):
        return "interested"
    if stage == "identity_check" and _IDENTITY_CONFIRM_RE.search(cleaned):
        return "identity_confirmed"
    return "continue"


class PreCounsellingAdapter:
    """Prompt-driven TurnRoleAdapter that enables safe terminal closure on negative interest."""

    def __init__(
        self,
        *,
        base_runtime_context: str,
        secrets_to_redact: tuple[str, ...] = (),
    ) -> None:
        self._base_runtime_context = base_runtime_context.strip()
        self._security_state = SecurityState()
        policy = SecurityPolicy(
            require_identity_verification=False,
            secrets_to_redact=secrets_to_redact,
        )
        self._input_gate = InputSecurityGate(policy)
        self._output_gate = OutputSecurityGate(policy)
        self._on_history_reset: Callable[[], None] | None = None
        self._stage: str = "identity_check"
        self._pending_close: bool = False
        self._call_closed: bool = False
        self._wrong_person_detected: bool = False
        self._last_reply_privacy_blocked: bool = False

    @property
    def is_call_closed(self) -> bool:
        """Return True once terminal farewell playback completed uninterrupted."""
        return self._call_closed or self._security_state.call_closed

    @property
    def wrong_person_detected(self) -> bool:
        return self._wrong_person_detected or self._security_state.wrong_person_detected

    @property
    def active_language(self) -> str | None:
        return None

    @property
    def stage_label(self) -> str | None:
        return self._stage

    @property
    def last_reply_privacy_blocked(self) -> bool:
        return self._last_reply_privacy_blocked

    def get_opening_greeting(self) -> str | None:
        """Use the LLM-generated proactive opening rather than a static adapter greeting."""
        return None

    def confirm_opening_played(self, *, interrupted: bool) -> None:
        return None

    def bind_history_reset(self, callback: Callable[[], None]) -> None:
        self._on_history_reset = callback

    def prepare_turn(
        self,
        user_text: str,
        *,
        detected_language: str | None = None,
        language_confidence: float | None = None,
    ) -> PreparedTurn:
        """Evaluate input security and track structured Pre-Counselling closure intent."""
        del detected_language, language_confidence
        cleaned = user_text.strip()
        if self.is_call_closed:
            return PreparedTurn(
                user_text=cleaned,
                call_closed=True,
                stage_label=self._stage,
            )

        gate_res = self._input_gate.evaluate(
            cleaned,
            self._security_state,
            awaiting_identity=(self._stage == "identity_check"),
            on_history_reset=self._on_history_reset,
        )
        if gate_res.wrong_person_detected:
            self._wrong_person_detected = True

        self._pending_close = False
        intent = _classify_pre_counselling_intent(cleaned, stage=self._stage)

        if gate_res.action == InputGateAction.WRONG_PERSON:
            self._stage = "wrong_person_closure"
            self._pending_close = True
        elif intent == "identity_confirmed":
            self._stage = "interest_check"
        elif intent == "counsellor_requested":
            self._stage = "counsellor_callback"
        elif intent == "interested":
            self._stage = "interested_callback"
        elif intent == "unsure":
            self._stage = "unsure"
        elif intent == "not_interested":
            self._stage = "call_closure"
            self._pending_close = True

        runtime_ctx = self._base_runtime_context
        if self._pending_close and intent == "not_interested":
            runtime_ctx = (
                f"{runtime_ctx}\n"
                "Detected Student Intent: not_interested\n"
                "- Deliver the polite Stage 5 farewell now without asking for a callback time."
            )

        return PreparedTurn(
            user_text=cleaned,
            runtime_context=runtime_ctx,
            call_closed=self.is_call_closed,
            wrong_person_detected=self.wrong_person_detected,
            stage_label=self._stage,
            input_gate_result=gate_res,
        )

    def evaluate_output(
        self,
        raw_reply: str,
        *,
        secrets: tuple[str, ...] = (),
    ) -> OutputGateResult:
        """Evaluate LLM output through `OutputSecurityGate`."""
        del secrets
        result = self._output_gate.evaluate(raw_reply, self._security_state)
        self._last_reply_privacy_blocked = bool(result.blocked)
        return result

    def finalize_turn(self, *, interrupted: bool = False) -> None:
        """Mark the call closed only after uninterrupted farewell playback."""
        if self._last_reply_privacy_blocked:
            self._last_reply_privacy_blocked = False
            self._pending_close = False
            return
        if interrupted:
            self._pending_close = False
            return
        if self._pending_close:
            self._call_closed = True
            self._security_state.mark_closed()
            self._pending_close = False
