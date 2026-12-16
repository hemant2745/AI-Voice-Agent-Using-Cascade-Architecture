"""Offline regression tests for Phase 2.4 STT utterance lifecycle & queue-wait metrics."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import main as app_main
from services.sarvam_stt import TranscriptEvent


def test_pre_playback_utterance_finalized_during_playback_is_discarded() -> None:
    """A pre-playback utterance whose final arrives while playback_active=True is discarded."""
    forwarded: list[tuple[int, str]] = []
    playback_on = False

    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logging.getLogger("test_utterance"),
        on_final_transcript=lambda tid, txt: forwarded.append((tid, txt)),
        is_playback_active=lambda: playback_on,
    )

    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=7))
    playback_on = True
    display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=7))
    display.handle_event(
        TranscriptEvent(kind="final", text="We didn't think.", utterance_idx=7, language="hi-IN")
    )

    assert forwarded == []


def test_open_started_utterance_not_staled_on_playback_end() -> None:
    """Utterance still in 'started' (no vad_speech_end) when playback ends is preserved."""
    forwarded: list[tuple[int, str]] = []
    playback_on = False

    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logging.getLogger("test_utterance_open"),
        on_final_transcript=lambda tid, txt: forwarded.append((tid, txt)),
        is_playback_active=lambda: playback_on,
    )

    # Utterance 8 opens before playback, stays open during playback, user speaks after playback.
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=8))
    playback_on = True
    display.mark_open_utterances_stale()
    playback_on = False

    display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=8))
    display.handle_event(
        TranscriptEvent(kind="final", text="Haan, sab documents upload ho gaye.", utterance_idx=8)
    )
    assert forwarded == [(1, "Haan, sab documents upload ho gaye.")]


def test_ended_pending_final_utterance_is_staled_on_playback_end() -> None:
    """Utterance whose speech already ended before playback finishes is marked stale."""
    forwarded: list[tuple[int, str]] = []
    playback_on = False

    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logging.getLogger("test_utterance_ended"),
        on_final_transcript=lambda tid, txt: forwarded.append((tid, txt)),
        is_playback_active=lambda: playback_on,
    )

    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=4))
    display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=4))
    display.mark_open_utterances_stale()
    display.handle_event(
        TranscriptEvent(kind="final", text="Stale pre-playback echo.", utterance_idx=4)
    )
    assert forwarded == []

    # Genuine speech starting after playback ends is preserved.
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=5))
    display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=5))
    display.handle_event(
        TranscriptEvent(kind="final", text="Genuine post-playback speech.", utterance_idx=5)
    )
    assert forwarded == [(1, "Genuine post-playback speech.")]


def test_barge_in_clears_playback_and_processes_utterance_once() -> None:
    """After barge-in clears playback_active, final is processed once (duplicates ignored)."""
    forwarded: list[tuple[int, str]] = []
    playback_on = True

    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logging.getLogger("test_barge_in_once"),
        on_final_transcript=lambda tid, txt: forwarded.append((tid, txt)),
        is_playback_active=lambda: playback_on,
    )

    # Barge-in clears playback_active before preserved chunks reach STT.
    playback_on = False
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=10))
    display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=10))
    display.handle_event(TranscriptEvent(kind="final", text="Wait, one question.", utterance_idx=10))
    display.handle_event(TranscriptEvent(kind="final", text="Wait, one question.", utterance_idx=10))

    assert forwarded == [(1, "Wait, one question.")]


def test_queue_wait_ms_measured_separately_in_turn_latency_metrics() -> None:
    """TurnLatencyMetrics exposes queue_wait_ms without altering stt_to_llm_ms."""
    m = app_main.TurnLatencyMetrics(
        turn_id=6,
        t_stt_final=10.0,
        t_worker_dequeue=10.05,
        t_llm_request=10.06,
        t_llm_done=11.06,
        t_tts_request=11.07,
        t_tts_done=12.07,
        t_play_start=12.08,
        t_play_done=14.08,
        t_playback_cleared=14.10,
    )
    assert m.queue_wait_ms == 50.0
    assert m.stt_to_llm_ms == 60.0
    assert m.llm_duration_ms == 1000.0
    assert m.tts_duration_ms == 1000.0
    assert m.first_audio_ms == 2080.0
    assert m.total_turn_ms == 4100.0
    log_dict = m.to_log_dict()
    assert log_dict["queue_wait_ms"] == 50.0
    assert log_dict["stt_to_llm_ms"] == 60.0
