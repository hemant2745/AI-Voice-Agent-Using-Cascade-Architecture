"""Sentence-aware intelligent barge-in evaluation and pending-interruption coordination."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from conversation.filters import (
    _TOKEN_RE,
    _VALID_SHORT_RESPONSES,
    _is_filler_token,
    is_meaningless_filler,
    is_punctuation_only,
)

logger = logging.getLogger("college_vidya_agent.barge_in")

_TERMINAL_PUNCT_RE = re.compile(r"[.?!।]\s*$")
_NON_INTERRUPTING_SHORT_ACKS = _VALID_SHORT_RESPONSES | frozenset(
    {
        "rukiye",
        "wait",
        "hold on",
        "one second",
        "ek second",
        "ek minute",
        "रुकिए",
        "एक सेकंड",
        "एक मिनट",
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


def evaluate_barge_in_transcript(
    text: str,
    *,
    is_final: bool,
    vad_ended: bool = False,
) -> BargeInTranscriptDecision:
    """Decide whether recognized STT text constitutes a genuine barge-in interruption.

    Rules:
    1. >= 5 meaningful (non-filler) words in the current utterance -> interrupt.
    2. < 5 meaningful words -> interrupt ONLY when STT finalized the utterance
       (`is_final=True`) with reliable sentence-completion evidence (not a bare
       acknowledgement/filler/short-interjection like "Haan", "Ji, okay", "Rukiye").
    """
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

    if word_count >= 5:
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

    if is_final:
        has_question = "?" in cleaned
        has_terminal_punct = bool(_TERMINAL_PUNCT_RE.search(cleaned))
        if has_question and word_count >= 2:
            return BargeInTranscriptDecision(
                should_interrupt=True,
                reason="final_complete_question",
                meaningful_word_count=word_count,
            )
        if word_count >= 3 and (has_terminal_punct or vad_ended):
            return BargeInTranscriptDecision(
                should_interrupt=True,
                reason="final_complete_sentence",
                meaningful_word_count=word_count,
            )

    return BargeInTranscriptDecision(
        should_interrupt=False,
        reason="below_word_threshold_and_incomplete",
        meaningful_word_count=word_count,
    )


class SentenceAwareBargeInController:
    """Coordinates acoustic candidate forwarding and sentence-boundary interruption."""

    def __init__(self) -> None:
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
        )
        if decision.should_interrupt and not self._pending_interruption:
            self._pending_interruption = True
            self._pending_reason = decision.reason
            self._pending_utterance_id = utterance_idx
            logger.info(
                "Sentence-aware barge-in pending (utterance=%s, reason=%s, meaningful_words=%d).",
                utterance_idx,
                decision.reason,
                decision.meaningful_word_count,
            )
        return decision
