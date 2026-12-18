"""Independent post-LLM, pre-TTS output security gate."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from security.normalization import (
    extract_digits_including_words,
    extract_trailing_digits_including_words,
    normalize_for_privacy_check as _normalize_for_privacy_check,
    normalize_unicode_digits,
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
_STREAM_GATE_ERROR_FALLBACK = (
    "I apologize, please hold on while I check that safely for you."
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
    """Match normalized substrings, numeric digits, and spoken digit-words (>=7 digits)."""
    if not protected or not protected.strip():
        return False
    if _normalize_for_privacy_check(protected) in _normalize_for_privacy_check(reply_text):
        return True
    protected_digits = re.sub(r"\D", "", normalize_unicode_digits(protected))
    if len(protected_digits) >= 7:
        reply_digits = re.sub(r"\D", "", normalize_unicode_digits(reply_text))
        reply_word_digits = extract_digits_including_words(reply_text)
        last10 = protected_digits[-10:]
        for candidate in (reply_digits, reply_word_digits):
            if protected_digits in candidate:
                return True
            if len(protected_digits) >= 10 and last10 in candidate:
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
                re.sub(r"\D", "", normalize_unicode_digits(v)),
                re.sub(r"\D", "", normalize_unicode_digits(v))[-10:],
            )
            for v in policy.never_disclose_values
            if isinstance(v, str) and v.strip()
        )
        self._normalized_protected: tuple[str, ...] = tuple(
            _normalize_for_privacy_check(v)
            for v in policy.protected_values
            if isinstance(v, str) and len(v.strip()) > 3
        )

    def has_pending_never_disclose_prefix(self, text: str) -> bool:
        """Return True when `text` ends with digits/words/tokens that could complete a protected value."""
        if not self._normalized_never_disclose or not text or not text.strip():
            return False
        trailing_digits = extract_trailing_digits_including_words(text)
        if len(trailing_digits) >= 2:
            for _norm_val, prot_digits, prot_last10 in self._normalized_never_disclose:
                if len(prot_digits) < 7:
                    continue
                if trailing_digits in prot_digits or (
                    len(prot_last10) >= 7 and trailing_digits in prot_last10
                ):
                    return True
        norm_tail = _normalize_for_privacy_check(text)
        if len(norm_tail) >= 3:
            tail_window = norm_tail[-48:]
            for norm_val, prot_digits, _prot_last10 in self._normalized_never_disclose:
                if len(norm_val) < 4 or len(prot_digits) >= 7:
                    continue
                max_k = min(len(norm_val) - 1, len(tail_window))
                for k in range(3, max_k + 1):
                    if tail_window.endswith(norm_val[:k]):
                        return True
        return False

    def create_stream_buffer(
        self,
        state: SecurityState,
        *,
        evaluator: Callable[[str], OutputGateResult] | None = None,
    ) -> "StreamingOutputGateBuffer":
        """Create a per-turn trailing-buffer wrapper bound to this gate and `state`."""
        return StreamingOutputGateBuffer(self, state, evaluator=evaluator)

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
            reply_digits = re.sub(r"\D", "", normalize_unicode_digits(cleaned))
            reply_word_digits = extract_digits_including_words(cleaned)
            for norm_val, prot_digits, prot_last10 in self._normalized_never_disclose:
                matched = bool(norm_val and norm_val in normalized_for_never)
                if not matched and len(prot_digits) >= 7:
                    for candidate in (reply_digits, reply_word_digits):
                        if prot_digits in candidate or (
                            len(prot_digits) >= 10 and prot_last10 in candidate
                        ):
                            matched = True
                            break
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


class StreamingOutputGateBuffer:
    """Bounded per-turn trailing buffer guarding cross-chunk/cross-sentence leaks."""

    def __init__(
        self,
        gate: OutputSecurityGate,
        state: SecurityState,
        *,
        evaluator: Callable[[str], OutputGateResult] | None = None,
    ) -> None:
        self._gate = gate
        self._state = state
        self._evaluator = evaluator
        self._cumulative_raw: list[str] = []
        self._trailing_buffer: str = ""
        self._aborted: bool = False

    def _eval(self, text: str) -> OutputGateResult:
        if self._evaluator is not None:
            return self._evaluator(text)
        return self._gate.evaluate(text, self._state)

    @property
    def trailing_buffer(self) -> str:
        return self._trailing_buffer

    @property
    def aborted(self) -> bool:
        return self._aborted

    def _fail_closed_result(self) -> OutputGateResult:
        self._aborted = True
        self._trailing_buffer = ""
        return OutputGateResult(
            text=_STREAM_GATE_ERROR_FALLBACK,
            action=OutputGateAction.BLOCKED,
            blocked=True,
            reset_history_required=True,
            reason="stream_gate_error",
        )

    def check_raw_delta(self, delta: str) -> OutputGateResult | None:
        """Append a raw streamed delta and check cumulative buffer against protected values."""
        if self._aborted:
            return None
        try:
            if delta:
                self._cumulative_raw.append(delta)
            cum_res = self._eval("".join(self._cumulative_raw))
            if cum_res.blocked:
                self._aborted = True
                self._trailing_buffer = ""
                return cum_res
            return None
        except Exception:  # noqa: BLE001
            return self._fail_closed_result()

    def push_sentence(self, sentence: str) -> OutputGateResult | None:
        """Buffer trailing partial protected values across chunks/sentences and evaluate safely."""
        if self._aborted:
            return None
        try:
            raw_concat = f"{self._trailing_buffer}{sentence}".strip()
            combined = (
                f"{self._trailing_buffer} {sentence}".strip()
                if (self._trailing_buffer and sentence)
                else raw_concat
            )
            if not combined:
                self._trailing_buffer = ""
                return None

            cum_text = "".join(self._cumulative_raw) if self._cumulative_raw else raw_concat
            for candidate_check in (cum_text, raw_concat):
                gate_check = self._eval(candidate_check)
                if gate_check.blocked:
                    self._aborted = True
                    self._trailing_buffer = ""
                    return gate_check

            if self._gate.has_pending_never_disclose_prefix(combined):
                self._trailing_buffer = combined
                return None

            self._trailing_buffer = ""
            res = self._eval(combined)
            if res.blocked:
                self._aborted = True
            return res
        except Exception:  # noqa: BLE001
            return self._fail_closed_result()

    def flush(self) -> OutputGateResult | None:
        """Flush any held trailing text cleanly through `OutputSecurityGate`."""
        if self._aborted:
            self._trailing_buffer = ""
            return None
        pending = self._trailing_buffer.strip()
        self._trailing_buffer = ""
        if not pending:
            return None
        try:
            cum_res = self._eval("".join(self._cumulative_raw))
            if cum_res.blocked:
                self._aborted = True
                return cum_res
            res = self._eval(pending)
            if res.blocked:
                self._aborted = True
            return res
        except Exception:  # noqa: BLE001
            return self._fail_closed_result()
