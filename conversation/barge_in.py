"""Sentence-aware intelligent barge-in evaluation and pending-interruption coordination."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from conversation.filters import (
    _TOKEN_RE,
    _VALID_SHORT_RESPONSES,
    _is_filler_token,
    is_meaningless_filler,
    is_punctuation_only,
)

logger = logging.getLogger("college_vidya_agent.barge_in")

MIN_BARGE_IN_MEANINGFUL_WORDS = 7

_TERMINAL_PUNCT_RE = re.compile(r"[.?!।]\s*$")
_NON_INTERRUPTING_SHORT_ACKS = _VALID_SHORT_RESPONSES
DEFAULT_SHORT_STOP_PHRASES: frozenset[str] = frozenset(
    {
        "wait",
        "stop",
        "hold on",
        "pause",
        "ruko",
        "rukiye",
        "ek minute",
        "ek second",
        "one minute",
        "one second",
        "thodi der",
        "suno",
        "suniye",
        "excuse me",
        "रुको",
        "रुकिए",
        "एक मिनट",
        "एक सेकंड",
        "सुनो",
        "सुनिए",
        "ठहरिए",
    }
)
_SHORT_QUESTION_WORDS: frozenset[str] = frozenset(
    {
        "what",
        "which",
        "why",
        "how",
        "when",
        "where",
        "who",
        "whom",
        "whose",
        "fees",
        "fee",
        "cost",
        "price",
        "kya",
        "kaun",
        "kaunsa",
        "konsa",
        "kis",
        "kisko",
        "kiske",
        "kahan",
        "kab",
        "kaisa",
        "kaise",
        "kaisi",
        "kitna",
        "kitni",
        "kitne",
        "kyun",
        "kyu",
        "क्या",
        "कौन",
        "कौनसा",
        "कैसा",
        "कैसे",
        "कब",
        "कहाँ",
        "कितना",
        "कितनी",
        "कितने",
        "क्यों",
        "किस",
    }
)


@dataclass(frozen=True)
class BargeInTranscriptDecision:
    """Result of evaluating a recognized STT transcript for barge-in."""

    should_interrupt: bool
    reason: str
    meaningful_word_count: int


def count_meaningful_words(text: str) -> int:
    """Count non-filler, non-punctuation tokens in `text`."""
    cleaned = text.strip()
    if not cleaned or is_punctuation_only(cleaned):
        return 0
    tokens = _TOKEN_RE.findall(cleaned)
    return sum(1 for tok in tokens if not _is_filler_token(tok))


def _matches_short_stop_phrase(
    meaningful_tokens: list[str],
    normalized: str,
    stop_phrases: frozenset[str],
) -> bool:
    """Return True when a short utterance asks the agent to wait/stop."""
    if not stop_phrases:
        return False
    if normalized in stop_phrases:
        return True
    lowered_tokens = [tok.lower() for tok in meaningful_tokens]
    for phrase in stop_phrases:
        phrase_parts = phrase.split()
        if not phrase_parts:
            continue
        if len(phrase_parts) == 1 and phrase_parts[0] in lowered_tokens:
            return True
        if len(phrase_parts) > 1 and phrase in normalized:
            return True
    return False


def _is_short_question_phrase(
    cleaned: str,
    meaningful_tokens: list[str],
    normalized: str,
) -> bool:
    """Return True when a short utterance is a genuine question (with or without '?')."""
    if normalized in _NON_INTERRUPTING_SHORT_ACKS:
        return False
    if "?" in cleaned:
        return True
    return any(tok.lower() in _SHORT_QUESTION_WORDS for tok in meaningful_tokens)


def evaluate_barge_in_transcript(
    text: str,
    *,
    is_final: bool,
    vad_ended: bool = False,
    min_meaningful_words: int = MIN_BARGE_IN_MEANINGFUL_WORDS,
    allow_short_stop_phrases: bool = True,
    allow_short_questions: bool = True,
    stop_phrases: Iterable[str] | None = None,
) -> BargeInTranscriptDecision:
    """Decide whether recognized STT text constitutes a genuine barge-in interruption."""
    del is_final, vad_ended
    cleaned = text.strip()
    if not cleaned or is_punctuation_only(cleaned) or is_meaningless_filler(cleaned):
        return BargeInTranscriptDecision(
            should_interrupt=False,
            reason="filler_or_empty",
            meaningful_word_count=0,
        )

    tokens = _TOKEN_RE.findall(cleaned)
    meaningful_tokens = [tok for tok in tokens if not _is_filler_token(tok)]
    word_count = len(meaningful_tokens)
    if word_count == 0:
        return BargeInTranscriptDecision(
            should_interrupt=False,
            reason="filler_only",
            meaningful_word_count=0,
        )

    threshold = max(1, int(min_meaningful_words))
    if word_count >= threshold:
        return BargeInTranscriptDecision(
            should_interrupt=True,
            reason="min_meaningful_words_reached",
            meaningful_word_count=word_count,
        )

    normalized = " ".join(tok.lower() for tok in meaningful_tokens)
    if normalized in _NON_INTERRUPTING_SHORT_ACKS:
        return BargeInTranscriptDecision(
            should_interrupt=False,
            reason="short_acknowledgement_no_interrupt",
            meaningful_word_count=word_count,
        )

    active_stop_phrases = (
        frozenset(p.strip().lower() for p in stop_phrases if isinstance(p, str) and p.strip())
        | DEFAULT_SHORT_STOP_PHRASES
        if stop_phrases is not None
        else DEFAULT_SHORT_STOP_PHRASES
    )
    if allow_short_stop_phrases and _matches_short_stop_phrase(
        meaningful_tokens, normalized, active_stop_phrases
    ):
        return BargeInTranscriptDecision(
            should_interrupt=True,
            reason="short_stop_phrase",
            meaningful_word_count=word_count,
        )

    if allow_short_questions and _is_short_question_phrase(
        cleaned, meaningful_tokens, normalized
    ):
        return BargeInTranscriptDecision(
            should_interrupt=True,
            reason="short_question_phrase",
            meaningful_word_count=word_count,
        )

    return BargeInTranscriptDecision(
        should_interrupt=False,
        reason="below_word_threshold",
        meaningful_word_count=word_count,
    )


class SentenceAwareBargeInController:
    """Coordinates acoustic candidate forwarding and configurable immediate barge-in."""

    def __init__(
        self,
        *,
        on_interrupt: Callable[[BargeInTranscriptDecision], None] | None = None,
        min_meaningful_words: int = MIN_BARGE_IN_MEANINGFUL_WORDS,
        allow_short_stop_phrases: bool = True,
        allow_short_questions: bool = True,
        stop_phrases: Iterable[str] | None = None,
    ) -> None:
        self._on_interrupt = on_interrupt
        self._min_meaningful_words = max(1, int(min_meaningful_words))
        self._allow_short_stop_phrases = bool(allow_short_stop_phrases)
        self._allow_short_questions = bool(allow_short_questions)
        self._stop_phrases = (
            tuple(p.strip().lower() for p in stop_phrases if isinstance(p, str) and p.strip())
            if stop_phrases is not None
            else None
        )
        self._pending_interruption: bool = False
        self._pending_reason: str | None = None
        self._pending_utterance_id: int | None = None
        self._acoustic_candidate_active: bool = False
        self._utterance_last_text: dict[int, str] = {}
        self._utterance_vad_ended: set[int] = set()

    @property
    def is_interruption_pending(self) -> bool:
        """True when a genuine interruption has been recognized and awaits sentence boundary."""
        return self._pending_interruption

    @property
    def is_acoustic_candidate_active(self) -> bool:
        """True when acoustic speech during playback opened STT audio forwarding."""
        return self._acoustic_candidate_active

    @property
    def pending_reason(self) -> str | None:
        return self._pending_reason

    def mark_acoustic_candidate(self) -> None:
        """Open acoustic STT forwarding during playback without stopping speaker yet."""
        self._acoustic_candidate_active = True

    def clear_playback_state(self) -> None:
        """Reset transient playback-window candidate/pending state after playback stops."""
        self._pending_interruption = False
        self._pending_reason = None
        self._pending_utterance_id = None
        self._acoustic_candidate_active = False
        self._utterance_last_text.clear()
        self._utterance_vad_ended.clear()

    def on_vad_speech_end(self, utterance_idx: int | None) -> None:
        """Record Sarvam VAD speech_end for `utterance_idx`."""
        if utterance_idx is not None:
            self._utterance_vad_ended.add(utterance_idx)

    def on_transcript_event(
        self,
        *,
        kind: str,
        text: str,
        utterance_idx: int | None,
        playback_active: bool,
    ) -> BargeInTranscriptDecision:
        """Evaluate an STT partial/final event during playback without double-counting partials."""
        if not playback_active:
            return BargeInTranscriptDecision(
                should_interrupt=False,
                reason="playback_inactive",
                meaningful_word_count=0,
            )

        cleaned = text.strip()
        if kind == "partial" and utterance_idx is not None:
            prev = self._utterance_last_text.get(utterance_idx)
            if prev == cleaned:
                return BargeInTranscriptDecision(
                    should_interrupt=self._pending_interruption,
                    reason="duplicate_partial_snapshot",
                    meaningful_word_count=count_meaningful_words(cleaned),
                )
            self._utterance_last_text[utterance_idx] = cleaned

        vad_ended = utterance_idx is not None and utterance_idx in self._utterance_vad_ended
        decision = evaluate_barge_in_transcript(
            cleaned,
            is_final=(kind == "final"),
            vad_ended=vad_ended,
            min_meaningful_words=self._min_meaningful_words,
            allow_short_stop_phrases=self._allow_short_stop_phrases,
            allow_short_questions=self._allow_short_questions,
            stop_phrases=self._stop_phrases,
        )
        if decision.should_interrupt and not self._pending_interruption:
            self._pending_interruption = True
            self._pending_reason = decision.reason
            self._pending_utterance_id = utterance_idx
            logger.info(
                "Immediate barge-in triggered (utterance=%s, reason=%s, meaningful_words=%d).",
                utterance_idx,
                decision.reason,
                decision.meaningful_word_count,
            )
            if self._on_interrupt is not None:
                self._on_interrupt(decision)
        return decision
