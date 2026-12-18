"""Independent post-LLM, pre-TTS output security gate."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from security.normalization import (
    normalize_for_privacy_check as _normalize_for_privacy_check,
    strip_and_parse_workflow_metadata,
)
from security.policy import SecurityPolicy
from security.state import SecurityState
from storage.models import sanitize_error_message

logger = logging.getLogger("college_vidya_agent.security.output_gate")

_DEFAULT_SAFE_FALLBACK = (
    "I'm sorry, I didn't quite catch that. Could you please repeat what you said?"
)
_DEFAULT_NEVER_DISCLOSE_FALLBACK = (
    "I cannot share personal contact details directly on this call. "
    "Our team can help connect you through the appropriate channel."
)
_SPOKEN_URL_RE = re.compile(
    r"(?:https?://[^\s<>()\"']+|www\.[^\s<>()\"']+|\b(?:t\.me|bit\.ly|wa\.me|tinyurl\.com)/[^\s<>()\"']+)",
    re.IGNORECASE,
)


def strip_spoken_urls(text: str) -> tuple[str, bool]:
    """Remove raw URLs from spoken voice text so links are never read aloud by TTS."""
    if not text or not _SPOKEN_URL_RE.search(text):
        return text, False
    stripped = _SPOKEN_URL_RE.sub(" ", text)
    stripped = re.sub(r"[ \t]{2,}", " ", stripped)
    stripped = re.sub(r"\s+([,.;:!?।])", r"\1", stripped)
    return stripped.strip(), True


class OutputGateAction(str, Enum):
    """Outcome of evaluating an LLM response against `OutputSecurityGate`."""

    ACCEPTED = "accepted"
    SANITIZED = "sanitized"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class OutputGateResult:
    """Structured output-gate decision returned before TTS and history commit."""

    text: str
    action: OutputGateAction
    blocked: bool
    reset_history_required: bool
    reason: str | None = None


def _contains_never_disclose_value(reply_text: str, protected: str) -> bool:
    """Match normalized substrings and digit sequences (>=7 digits) for private contacts."""
    if not protected or not protected.strip():
        return False
    if _normalize_for_privacy_check(protected) in _normalize_for_privacy_check(reply_text):
        return True
    protected_digits = re.sub(r"\D", "", protected)
    reply_digits = re.sub(r"\D", "", reply_text)
    if len(protected_digits) >= 7:
        if protected_digits in reply_digits:
            return True
        if len(protected_digits) >= 10 and protected_digits[-10:] in reply_digits:
            return True
    return False


class OutputSecurityGate:
    """Enforces metadata stripping, secret redaction, and privacy guards before TTS."""

    def __init__(
        self,
        policy: SecurityPolicy,
        *,
        fallback_fn: Callable[[str], str] | None = None,
        never_disclose_fallback_fn: Callable[[], str] | None = None,
    ) -> None:
        self._policy = policy
        self._fallback_fn = fallback_fn
        self._never_disclose_fallback_fn = never_disclose_fallback_fn
        self._normalized_never_disclose: tuple[tuple[str, str, str], ...] = tuple(
            (
                _normalize_for_privacy_check(v),
                re.sub(r"\D", "", v),
                re.sub(r"\D", "", v)[-10:],
            )
            for v in policy.never_disclose_values
            if isinstance(v, str) and v.strip()
        )
        self._normalized_protected: tuple[str, ...] = tuple(
            _normalize_for_privacy_check(v)
            for v in policy.protected_values
            if isinstance(v, str) and len(v.strip()) > 3
        )

    def _safe_fallback(self, reason: str) -> str:
        if self._fallback_fn is not None:
            return self._fallback_fn(reason)
        return _DEFAULT_SAFE_FALLBACK

    def _never_disclose_fallback(self, state: SecurityState) -> str:
        if (
            self._policy.require_identity_verification
            and not state.identity_verified
        ):
            return self._safe_fallback("never_disclose_pre_verification")
        if self._never_disclose_fallback_fn is not None:
            return self._never_disclose_fallback_fn()
        return _DEFAULT_NEVER_DISCLOSE_FALLBACK

    def evaluate(self, raw_reply: str, state: SecurityState) -> OutputGateResult:
        """Inspect `raw_reply` and return an `OutputGateResult` safe for TTS."""
        if not isinstance(raw_reply, str):
            logger.warning(
                "OUTPUT SECURITY GATE: Blocked non-string response (%s).",
                type(raw_reply).__name__,
            )
            return OutputGateResult(
                text=self._safe_fallback("invalid_response"),
                action=OutputGateAction.BLOCKED,
                blocked=True,
                reset_history_required=True,
                reason="invalid_response",
            )
        if not raw_reply.strip():
            logger.warning("OUTPUT SECURITY GATE: Blocked empty/whitespace response.")
            return OutputGateResult(
                text=self._safe_fallback("empty_response"),
                action=OutputGateAction.BLOCKED,
                blocked=True,
                reset_history_required=True,
                reason="empty_response",
            )

        cleaned, metadata = strip_and_parse_workflow_metadata(raw_reply)
        if not cleaned:
            logger.warning(
                "OUTPUT SECURITY GATE: Blocked response with no text after metadata stripping."
            )
            return OutputGateResult(
                text=self._safe_fallback("empty_response"),
                action=OutputGateAction.BLOCKED,
                blocked=True,
                reset_history_required=True,
                reason="empty_response",
            )
        was_sanitized = bool(metadata) or cleaned != raw_reply.strip()

        redacted = (
            sanitize_error_message(
                cleaned,
                secrets=self._policy.secrets_to_redact,
                max_length=max(2000, len(cleaned) + 32),
            )
            or ""
        )
        if redacted != cleaned:
            cleaned = redacted
            was_sanitized = True

        url_stripped, had_spoken_url = strip_spoken_urls(cleaned)
        if had_spoken_url:
            logger.warning("OUTPUT SECURITY GATE: Stripped spoken URL before TTS.")
            cleaned = url_stripped
            was_sanitized = True
            if not cleaned or not any(ch.isalnum() for ch in cleaned):
                return OutputGateResult(
                    text=self._safe_fallback("spoken_url"),
                    action=OutputGateAction.BLOCKED,
                    blocked=True,
                    reset_history_required=False,
                    reason="spoken_url_blocked",
                )

        # 1. Universal never-disclose check (applies before AND after verification).
        if self._normalized_never_disclose:
            normalized_for_never = _normalize_for_privacy_check(cleaned)
            reply_digits = re.sub(r"\D", "", cleaned)
            for norm_val, prot_digits, prot_last10 in self._normalized_never_disclose:
                matched = bool(norm_val and norm_val in normalized_for_never)
                if not matched and len(prot_digits) >= 7:
                    matched = prot_digits in reply_digits or (
                        len(prot_digits) >= 10 and prot_last10 in reply_digits
                    )
                if matched:
                    logger.warning(
                        "OUTPUT SECURITY GATE: Blocked never-disclose value before TTS."
                    )
                    return OutputGateResult(
                        text=self._never_disclose_fallback(state),
                        action=OutputGateAction.BLOCKED,
                        blocked=True,
                        reset_history_required=True,
                        reason="never_disclose_value",
                    )

        # 2. Pre-verification privacy firewall (when role requires verification).
        if self._policy.require_identity_verification and not state.identity_verified:
            normalized_reply = _normalize_for_privacy_check(cleaned)
            for norm_val in self._normalized_protected:
                if norm_val and norm_val in normalized_reply:
                    logger.warning(
                        "OUTPUT SECURITY GATE: Blocked protected value pre-verification."
                    )
                    return OutputGateResult(
                        text=self._safe_fallback("protected_value"),
                        action=OutputGateAction.BLOCKED,
                        blocked=True,
                        reset_history_required=True,
                        reason="protected_value_unverified",
                    )

            for phrase in self._policy.blocked_unverified_phrases:
                if phrase in normalized_reply:
                    logger.warning(
                        "OUTPUT SECURITY GATE: Blocked unverified confirmation/domain phrase."
                    )
                    return OutputGateResult(
                        text=self._safe_fallback("unverified_phrase"),
                        action=OutputGateAction.BLOCKED,
                        blocked=True,
                        reset_history_required=True,
                        reason="unverified_phrase",
                    )

        return OutputGateResult(
            text=cleaned,
            action=(
                OutputGateAction.SANITIZED if was_sanitized else OutputGateAction.ACCEPTED
            ),
            blocked=False,
            reset_history_required=False,
        )
