"""Offline regression tests for sentence-aware intelligent barge-in."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any

import numpy as np

import main as app_main
from audio.vad import BargeInDetector, VoiceActivityDetector
from conversation.barge_in import (
    SentenceAwareBargeInController,
    evaluate_barge_in_transcript,
)
from conversation.state import ConversationState, ConversationStateManager
from services.sarvam_stt import TranscriptEvent
from services.sarvam_tts import TTSResult


def test_transcript_rules_word_count_and_sentence_completion() -> None:
    """5+ meaningful words or reliable final sentence completion interrupt; short acks do not."""
    # Short acknowledgements / incomplete fragments -> do NOT interrupt.
    assert evaluate_barge_in_transcript("Haan", is_final=False).should_interrupt is False
    assert evaluate_barge_in_transcript("Haan", is_final=True).should_interrupt is False
    assert evaluate_barge_in_transcript("Ji, okay", is_final=True).should_interrupt is False
    assert evaluate_barge_in_transcript("Rukiye", is_final=False).should_interrupt is False
    assert evaluate_barge_in_transcript("Rukiye", is_final=True).should_interrupt is False
    assert evaluate_barge_in_transcript("hmm umm uhh", is_final=True).should_interrupt is False

    # 5+ meaningful words -> interrupt even on partial.
    d1 = evaluate_barge_in_transcript(
        "Actually, mujhe ek baat poochni hai", is_final=False
    )
    assert d1.should_interrupt is True
    assert d1.meaningful_word_count >= 5

    d2 = evaluate_barge_in_transcript(
        "I have one question about my documents", is_final=False
    )
    assert d2.should_interrupt is True
    assert d2.meaningful_word_count >= 5

    # < 5 words with reliable final sentence-completion evidence -> interrupt on final only.
    assert (
        evaluate_barge_in_transcript("Fees kitni hai?", is_final=False).should_interrupt
        is False
    )
    d_q = evaluate_barge_in_transcript("Fees kitni hai?", is_final=True)
    assert d_q.should_interrupt is True
    assert d_q.reason == "final_complete_question"


def test_repeated_partials_do_not_accumulate_word_count() -> None:
    """Repeated or revised partial snapshots for one utterance never double-count words."""
    ctrl = SentenceAwareBargeInController()
    for _ in range(10):
        dec = ctrl.on_transcript_event(
            kind="partial",
            text="Haan",
            utterance_idx=3,
            playback_active=True,
        )
        assert dec.should_interrupt is False
        assert ctrl.is_interruption_pending is False

    # Revised partial that stays < 5 meaningful words still does not interrupt.
    dec2 = ctrl.on_transcript_event(
        kind="partial",
        text="Ji, okay",
        utterance_idx=3,
        playback_active=True,
    )
    assert dec2.should_interrupt is False
    assert ctrl.is_interruption_pending is False


def test_sentence_boundary_playback_finishes_current_sentence_then_stops() -> None:
    """Pending interruption lets Sentence 1 finish, stops before Sentence 2, and flushes captured final once."""
    class _FakeTTS:
        def __init__(self) -> None:
            self.synthesized: list[str] = []

        async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
            self.synthesized.append(text)
            return TTSResult(
                samples=np.zeros(160, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="hi-IN",
                duration_seconds=0.05,
                request_id="req-1",
            )

    class _FakeSpeaker:
        def __init__(
            self,
            ctrl: SentenceAwareBargeInController,
            display: app_main._TerminalPipelineDisplay,
        ) -> None:
            self.played_count = 0
            self.stop_calls = 0
            self._ctrl = ctrl
            self._display = display

        def stop(self) -> None:
            self.stop_calls += 1

        async def play(self, *_a: Any, should_continue: Any = None, **_kw: Any) -> Any:
            self.played_count += 1
            if self.played_count == 1:
                # Student speaks 5+ meaningful words during Sentence 1.
                self._display.handle_event(
                    TranscriptEvent(
                        kind="partial",
                        text="Actually, mujhe ek baat poochni hai",
                        utterance_idx=9,
                        language="hi-IN",
                    )
                )
                assert self._ctrl.is_interruption_pending is True
                # Current sentence must continue to completion (should_continue still True).
                assert should_continue() is True
                self._display.handle_event(
                    TranscriptEvent(kind="vad_speech_end", utterance_idx=9)
                )
                self._display.handle_event(
                    TranscriptEvent(
                        kind="final",
                        text="Actually, mujhe ek baat poochni hai.",
                        utterance_idx=9,
                        language="hi-IN",
                    )
                )
            return SimpleNamespace(interrupted=False)

    async def _run() -> None:
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        playback_active = asyncio.Event()
        ctrl = SentenceAwareBargeInController()
        forwarded: list[tuple[int, str]] = []
        display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
            "Sara",
            logging.getLogger("test_sentence_barge_in"),
            on_final_transcript=lambda tid, txt: forwarded.append((tid, txt)),
            is_playback_active=playback_active.is_set,
            barge_in_controller=ctrl,
        )
        tts = _FakeTTS()
        speaker = _FakeSpeaker(ctrl, display)

        ok, was_interrupted = await app_main._speak_tts_text(  # noqa: SLF001
            "First sentence finishes completely. Second sentence must not play.",
            turn_id=1,
            gen_id=sm.generation_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=display,
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_sentence_barge_in"),
            barge_in_controller=ctrl,
        )

        assert ok is True
        assert was_interrupted is True
        assert speaker.played_count == 1
        assert speaker.stop_calls == 0
        assert len(tts.synthesized) == 1
        assert sm.generation_id == 1
        assert ctrl.is_interruption_pending is False
        # Captured utterance was forwarded exactly once after sentence boundary.
        assert forwarded == [(1, "Actually, mujhe ek baat poochni hai.")]

        # Duplicate final for same utterance_idx must be ignored.
        display.handle_event(
            TranscriptEvent(
                kind="final",
                text="Actually, mujhe ek baat poochni hai.",
                utterance_idx=9,
                language="hi-IN",
            )
        )
        assert len(forwarded) == 1

    asyncio.run(_run())


def test_acoustic_energy_alone_forwards_to_stt_without_stopping_speaker() -> None:
    """With SentenceAwareBargeInController, acoustic speech forwards to STT without immediate speaker.stop()."""
    async def _run() -> None:
        raw_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        stt_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        playback_active = asyncio.Event()
        playback_active.set()
        stop_event = asyncio.Event()
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        sm.transition(ConversationState.PROCESSING, reason="test")
        sm.transition(ConversationState.GENERATING_SPEECH, reason="test")
        sm.transition(ConversationState.SPEAKING, reason="test")
        ctrl = SentenceAwareBargeInController()

        class _MockSpeaker:
            is_playing = True
            current_playback_rms = 500.0
            stop_calls = 0

            def stop(self) -> None:
                self.stop_calls += 1

        speaker = _MockSpeaker()
        barge_in = BargeInDetector(enabled=True, min_consecutive_chunks=2, preroll_chunks=3)
        vad = VoiceActivityDetector(enabled=True)

        gate = asyncio.create_task(
            app_main._gate_microphone_audio(  # noqa: SLF001
                raw_q,
                stt_q,
                playback_active,
                stop_event,
                logging.getLogger("test_gate"),
                vad=vad,
                barge_in=barge_in,
                speaker=speaker,  # type: ignore[arg-type]
                state_manager=sm,
                barge_in_controller=ctrl,
            )
        )
        loud = b"\xe8\x03" * 1600
        await raw_q.put(loud)
        await raw_q.put(loud)
        await raw_q.put(loud)
        await asyncio.sleep(0.05)
        await raw_q.put(None)
        await gate

        assert speaker.stop_calls == 0
        assert sm.generation_id == 0
        assert ctrl.is_acoustic_candidate_active is True
        assert not stt_q.empty()

    asyncio.run(_run())
