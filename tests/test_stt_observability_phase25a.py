"""Offline regression tests for Phase 2.5A STT observability, privacy-safe diagnostics, and prompt conciseness."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import main as app_main
from services.sarvam_stt import TranscriptEvent


def _extract_diagnostics(caplog_records: list[logging.LogRecord]) -> list[dict]:
    events: list[dict] = []
    for rec in caplog_records:
        msg = rec.getMessage()
        if '"stt_utterance_diagnostics"' in msg:
            events.append(json.loads(msg))
    return events


def test_local_vad_and_sarvam_vad_tracked_independently(caplog) -> None:
    """Local VAD end and Sarvam VAD end produce independent metrics without cross-contamination."""
    caplog.set_level(logging.INFO, logger="test_phase25a_independent")
    timings: list[tuple[int, dict[str, float | None]]] = []
    forwarded: list[tuple[int, str]] = []

    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logging.getLogger("test_phase25a_independent"),
        on_final_transcript=lambda tid, txt: forwarded.append((tid, txt)),
        on_final_transcript_timing=lambda tid, meta: timings.append((tid, meta)),
        call_id="call-test-001",
    )

    display.on_local_vad_speech_start()
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=1))
    display.handle_event(
        TranscriptEvent(kind="partial", text="Namaste", utterance_idx=1, language="hi-IN")
    )
    display.on_local_vad_speech_end()
    display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=1))
    display.handle_event(
        TranscriptEvent(
            kind="final",
            text="Namaste Sara",
            utterance_idx=1,
            language="hi-IN",
            language_confidence=0.95,
        )
    )

    assert forwarded == [(1, "Namaste Sara")]
    assert len(timings) == 1
    tid, meta = timings[0]
    assert tid == 1

    metrics = app_main.TurnLatencyMetrics(
        turn_id=tid,
        t_vad_speech_start=meta["vad_speech_start_timestamp"],
        t_vad_speech_end=meta["vad_speech_end_timestamp"],
        t_local_vad_speech_end=meta["local_vad_speech_end_timestamp"],
        t_stt_final=meta["stt_final_timestamp"],
        t_worker_dequeue=meta["stt_final_timestamp"],
    )
    log_dict = metrics.to_log_dict()
    assert log_dict["vad_speech_start_timestamp"] is not None
    assert log_dict["vad_speech_end_timestamp"] is not None
    assert log_dict["stt_final_timestamp"] is not None
    assert log_dict["speech_to_final_ms"] is not None and log_dict["speech_to_final_ms"] >= 0.0
    assert (
        log_dict["sarvam_vad_end_to_final_ms"] is not None
        and log_dict["sarvam_vad_end_to_final_ms"] >= 0.0
    )
    assert (
        log_dict["local_vad_end_to_final_ms"] is not None
        and log_dict["local_vad_end_to_final_ms"] >= 0.0
    )
    assert log_dict["queue_wait_ms"] == 0.0


def test_utterance_correlation_does_not_leak_across_utterances() -> None:
    """Timestamps from utterance 1 never bleed into utterance 2 when utterance 2 lacks VAD events."""
    timings: list[tuple[int, dict[str, float | None]]] = []

    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logging.getLogger("test_phase25a_corr"),
        on_final_transcript_timing=lambda tid, meta: timings.append((tid, meta)),
    )

    display.on_local_vad_speech_start()
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=10))
    display.on_local_vad_speech_end()
    display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=10))
    display.handle_event(TranscriptEvent(kind="final", text="First turn", utterance_idx=10))

    # Utterance 11 arrives without its own VAD events or local VAD end.
    display.handle_event(TranscriptEvent(kind="final", text="Second turn", utterance_idx=11))

    assert len(timings) == 2
    _, second_meta = timings[1]
    assert second_meta["vad_speech_start_timestamp"] is None
    assert second_meta["vad_speech_end_timestamp"] is None
    assert second_meta["local_vad_speech_end_timestamp"] is None
    assert second_meta["stt_final_timestamp"] is not None

    m2 = app_main.TurnLatencyMetrics(
        turn_id=2,
        t_vad_speech_start=second_meta["vad_speech_start_timestamp"],
        t_vad_speech_end=second_meta["vad_speech_end_timestamp"],
        t_local_vad_speech_end=second_meta["local_vad_speech_end_timestamp"],
        t_stt_final=second_meta["stt_final_timestamp"],
    )
    assert m2.speech_to_final_ms is None
    assert m2.sarvam_vad_end_to_final_ms is None
    assert m2.local_vad_end_to_final_ms is None


def test_missing_and_out_of_order_timestamps_never_negative() -> None:
    """Missing or out-of-order timestamps yield None rather than negative/fabricated durations."""
    metrics = app_main.TurnLatencyMetrics(
        turn_id=1,
        t_vad_speech_start=100.0,
        t_vad_speech_end=105.0,
        t_local_vad_speech_end=104.0,
        t_stt_final=99.0,  # out-of-order: earlier than VAD timestamps
        t_worker_dequeue=99.5,
        t_llm_request=100.0,
        t_llm_done=101.0,
        t_tts_request=101.0,
        t_tts_done=102.0,
        t_play_start=102.0,
        t_playback_cleared=105.0,
    )

    assert metrics.speech_to_final_ms is None
    assert metrics.sarvam_vad_end_to_final_ms is None
    assert metrics.local_vad_end_to_final_ms is None
    # Existing latency metrics remain preserved.
    assert metrics.queue_wait_ms == 500.0
    assert metrics.stt_to_llm_ms == 1000.0
    assert metrics.llm_duration_ms == 1000.0
    assert metrics.tts_duration_ms == 1000.0
    assert metrics.first_audio_ms == 3000.0
    assert metrics.total_turn_ms == 6000.0

    missing_metrics = app_main.TurnLatencyMetrics(turn_id=2)
    assert missing_metrics.speech_to_final_ms is None
    assert missing_metrics.sarvam_vad_end_to_final_ms is None
    assert missing_metrics.local_vad_end_to_final_ms is None


def test_reconnect_cleanup_resets_state_and_emits_no_final_diag(caplog) -> None:
    """reset_for_reconnect() emits no_final diagnostics for open partials and clears VAD state."""
    caplog.set_level(logging.INFO, logger="test_phase25a_reconnect")
    timings: list[tuple[int, dict[str, float | None]]] = []

    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logging.getLogger("test_phase25a_reconnect"),
        on_final_transcript_timing=lambda tid, meta: timings.append((tid, meta)),
        call_id="call-reconnect-01",
    )

    display.on_local_vad_speech_start()
    display.on_local_vad_speech_end()
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=3))
    display.handle_event(
        TranscriptEvent(kind="partial", text="Hello", utterance_idx=3, language="en-IN")
    )

    display.reset_for_reconnect()

    diags = _extract_diagnostics(caplog.records)
    assert len(diags) == 1
    assert diags[0]["call_id"] == "call-reconnect-01"
    assert diags[0]["utterance_id"] == 3
    assert diags[0]["partial_count"] == 1
    assert diags[0]["final_count"] == 0
    assert diags[0]["final_arrived"] is False
    assert diags[0]["outcome"] == "no_final"

    # After reconnect, a new utterance with index 1 must not inherit pre-reconnect local VAD end.
    display.handle_event(TranscriptEvent(kind="final", text="Fresh turn", utterance_idx=1))
    assert len(timings) == 1
    assert timings[0][1]["local_vad_speech_end_timestamp"] is None
    assert timings[0][1]["vad_speech_start_timestamp"] is None


def test_partials_never_enter_llm_and_diagnostics_have_no_pii_or_raw_text(caplog) -> None:
    """Partial transcripts stay display/diagnostic-only and diagnostic logs exclude all raw text/PII."""
    caplog.set_level(logging.INFO, logger="test_phase25a_privacy")
    forwarded: list[tuple[int, str]] = []

    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logging.getLogger("test_phase25a_privacy"),
        on_final_transcript=lambda tid, txt: forwarded.append((tid, txt)),
        call_id="call-privacy-01",
    )

    sensitive_partial = "My name is Aarav Sharma phone 9876543210"
    sensitive_final = "My name is Aarav Sharma email aarav@example.com"

    display.handle_event(
        TranscriptEvent(
            kind="partial", text=sensitive_partial, utterance_idx=5, language="en-IN"
        )
    )
    # Partials must never trigger on_final_transcript.
    assert forwarded == []

    display.handle_event(
        TranscriptEvent(
            kind="final",
            text=sensitive_final,
            utterance_idx=5,
            language="en-IN",
            language_confidence=0.92,
        )
    )
    assert forwarded == [(1, sensitive_final)]

    diags = _extract_diagnostics(caplog.records)
    assert len(diags) == 1
    d = diags[0]
    assert d["call_id"] == "call-privacy-01"
    assert d["turn_id"] == 1
    assert d["utterance_id"] == 5
    assert d["partial_count"] == 1
    assert d["final_count"] == 1
    assert d["partial_char_count"] == len(sensitive_partial)
    assert d["final_char_count"] == len(sensitive_final)
    assert d["partial_language"] == "en-IN"
    assert d["final_language"] == "en-IN"
    assert d["final_language_confidence"] == 0.92
    assert d["final_arrived"] is True
    assert d["outcome"] == "accepted"

    serialized = json.dumps(d)
    assert "Aarav" not in serialized
    assert "Sharma" not in serialized
    assert "9876543210" not in serialized
    assert "aarav@example.com" not in serialized


def test_post_admission_prompt_preserves_stages_and_conciseness_rules() -> None:
    """sara_system_prompt.txt enforces concise spoken turns while keeping all 7 stages and rules."""
    prompt_path = Path(__file__).resolve().parent.parent / "prompts" / "sara_system_prompt.txt"
    text = prompt_path.read_text(encoding="utf-8")

    assert "1–2 short, direct, natural spoken sentences per turn" in text
    assert "Ask at most one clear question at a time" in text
    for stage_marker in (
        "Stage 1 (Step 1",
        "Stage 2 (Step 2",
        "Stage 3 — Experience Feedback",
        "Stage 4 (Step 3",
        "Stage 5 (Step 4",
        "Stage 6 (Step 6",
        "Stage 7 (Step 7",
    ):
        assert stage_marker in text
    assert "IDENTITY AND PRIVACY BOUNDARIES (MANDATORY)" in text


def test_post_playback_active_at_stale_watermark_records_vad_end_and_clears_onsets(
    caplog,
) -> None:
    """post_playback_active at _stale_watermark_idx records vad_speech_end and clears pre-playback onsets."""
    caplog.set_level(logging.INFO, logger="test_phase25a2_post_playback")
    timings: list[tuple[int, dict[str, float | None]]] = []
    forwarded: list[tuple[int, str]] = []
    playback_on = False

    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logging.getLogger("test_phase25a2_post_playback"),
        on_final_transcript=lambda tid, txt: forwarded.append((tid, txt)),
        on_final_transcript_timing=lambda tid, meta: timings.append((tid, meta)),
        is_playback_active=lambda: playback_on,
        call_id="call-post-playback-01",
    )

    # Pre-playback onset for utterance 4
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=4))
    display.handle_event(
        TranscriptEvent(kind="partial", text="Ji", utterance_idx=4, language="en-IN")
    )
    playback_on = True
    playback_on = False
    display.mark_open_utterances_stale()
    assert display._stale_watermark_idx == 4  # noqa: SLF001
    assert display._utterance_states[4] == "stale_open"  # noqa: SLF001

    # Post-playback vad_speech_end promotes stale_open -> post_playback_active
    display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=4))
    assert display._utterance_states[4] == "post_playback_active"  # noqa: SLF001
    display.handle_event(
        TranscriptEvent(
            kind="final",
            text="Ji main baat kar raha hoon",
            utterance_idx=4,
            language="hi-IN",
        )
    )

    assert forwarded == [(1, "Ji main baat kar raha hoon")]
    assert len(timings) == 1
    meta = timings[0][1]
    assert meta["vad_speech_start_timestamp"] is None
    assert meta["vad_speech_end_timestamp"] is not None
    assert meta["stt_final_timestamp"] is not None

    m = app_main.TurnLatencyMetrics(
        turn_id=1,
        t_vad_speech_start=meta["vad_speech_start_timestamp"],
        t_vad_speech_end=meta["vad_speech_end_timestamp"],
        t_stt_final=meta["stt_final_timestamp"],
    )
    assert m.speech_to_final_ms is None
    assert m.sarvam_vad_end_to_final_ms is not None and m.sarvam_vad_end_to_final_ms >= 0.0

    diags = _extract_diagnostics(caplog.records)
    assert len(diags) == 1
    assert diags[0]["outcome"] == "accepted"
    assert diags[0]["partial_to_final_ms"] is None

    # Variant B: promoted by post-playback partial before vad_speech_end
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=7))
    display.handle_event(
        TranscriptEvent(kind="partial", text="Old", utterance_idx=7, language="hi-IN")
    )
    display.mark_open_utterances_stale()
    assert display._stale_watermark_idx == 7  # noqa: SLF001
    display.handle_event(
        TranscriptEvent(kind="partial", text="Baad mein", utterance_idx=7, language="hi-IN")
    )
    display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=7))
    display.handle_event(
        TranscriptEvent(kind="final", text="Baad mein.", utterance_idx=7, language="hi-IN")
    )

    assert len(timings) == 2
    meta2 = timings[1][1]
    assert meta2["vad_speech_start_timestamp"] is None
    assert meta2["vad_speech_end_timestamp"] is not None
    diags2 = _extract_diagnostics(caplog.records)
    assert len(diags2) == 2
    assert diags2[1]["partial_to_final_ms"] is not None
    assert diags2[1]["partial_to_final_ms"] >= 0.0


def test_truly_stale_utterance_and_duplicate_final_remain_rejected(caplog) -> None:
    """ended_pending_final -> stale remains rejected, and duplicate finals emit duplicate outcome."""
    caplog.set_level(logging.INFO, logger="test_phase25a2_stale")
    forwarded: list[tuple[int, str]] = []

    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logging.getLogger("test_phase25a2_stale"),
        on_final_transcript=lambda tid, txt: forwarded.append((tid, txt)),
        call_id="call-stale-01",
    )

    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=8))
    display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=8))
    display.mark_open_utterances_stale()
    display.handle_event(TranscriptEvent(kind="final", text="Stale text", utterance_idx=8))
    # Duplicate final for utterance 8
    display.handle_event(TranscriptEvent(kind="final", text="Stale text", utterance_idx=8))

    assert forwarded == []
    diags = _extract_diagnostics(caplog.records)
    assert [d["outcome"] for d in diags] == ["stale", "duplicate"]
