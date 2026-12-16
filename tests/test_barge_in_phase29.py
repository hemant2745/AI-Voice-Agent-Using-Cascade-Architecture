"""Offline regression tests for Phase 2.9 barge-in sensitivity & noise rejection."""

from __future__ import annotations

import asyncio
import logging
import struct
from typing import Any

from audio.vad import BargeInDetector
from config.settings import DEFAULT_BARGE_IN_MIN_CONSECUTIVE_CHUNKS
from conversation.state import ConversationStateManager
from engine import ConversationEngine, PostAdmissionContextAdapter
from llm import FallbackLLMRouter, LLMRequest, LLMResponse
from workflows import MentorInfo, PostAdmissionStage, StudentContext


def _speech_like_chunk(target_rms: float, target_peak: int, samples: int = 1600) -> bytes:
    """Create a 16-bit PCM chunk matching exact RMS and peak characteristics."""
    peak_val = max(0, min(32767, int(target_peak)))
    if target_rms <= 0 or samples < 4:
        return b"\x00\x00" * samples
    total_sq = (target_rms**2) * samples
    rem_sq = max(0.0, total_sq - float(peak_val**2))
    base_val = int((rem_sq / max(1, samples - 1)) ** 0.5)
    base_val = min(base_val, peak_val)
    arr = [peak_val] + [base_val if i % 2 == 0 else -base_val for i in range(samples - 1)]
    return struct.pack(f"<{samples}h", *arr)


def test_sustained_rms_above_800_triggers_in_300ms_and_logs_diagnostics(caplog) -> None:
    """Strong RMS speech > 800 for 3 chunks (300 ms) triggers with path=rms and preserves preroll."""
    caplog.set_level(logging.INFO, logger="college_vidya_agent.vad")
    assert DEFAULT_BARGE_IN_MIN_CONSECUTIVE_CHUNKS == 3

    detector = BargeInDetector()
    detector.seed_preroll(_speech_like_chunk(250.0, 600))

    c1 = _speech_like_chunk(850.0, 2000)
    c2 = _speech_like_chunk(900.0, 2200)
    c3 = _speech_like_chunk(920.0, 2300)

    assert detector.process_chunk_during_playback(c1, playback_rms=1000.0)[0] is False
    assert detector.process_chunk_during_playback(c2, playback_rms=1000.0)[0] is False
    triggered, preserved = detector.process_chunk_during_playback(c3, playback_rms=1000.0)

    assert triggered is True
    assert len(preserved) == 4  # 1 seeded preroll + 3 onset chunks
    trigger_logs = [
        r.getMessage() for r in caplog.records if "Barge-in triggered:" in r.getMessage()
    ]
    assert len(trigger_logs) == 1
    msg = trigger_logs[0]
    assert "path=rms" in msg
    assert "peak_floor=" in msg
    assert "min_assisted_rms=" in msg
    assert "consecutive=3/3" in msg


def test_background_bursts_325_to_448_rms_and_single_spike_rejected() -> None:
    """Background bursts (RMS 325-448, peak 1050-1586) and single spikes do not trigger."""
    detector = BargeInDetector()
    detector.update_background_noise(37.7)

    # Historical false-trigger bursts at RMS 325, 372, 448 for 200 ms -> all rejected.
    for rms, peak in ((324.6, 1057), (371.7, 1087), (448.2, 1586)):
        chunk = _speech_like_chunk(rms, peak)
        assert detector.process_chunk_during_playback(chunk, playback_rms=5000.0)[0] is False
        assert detector.process_chunk_during_playback(chunk, playback_rms=5000.0)[0] is False
        detector.reset()

    # Single high-RMS transient spike followed by quiet frame -> rejected.
    assert (
        detector.process_chunk_during_playback(
            _speech_like_chunk(1400.0, 4500), playback_rms=2000.0
        )[0]
        is False
    )
    assert (
        detector.process_chunk_during_playback(
            _speech_like_chunk(60.0, 180), playback_rms=2000.0
        )[0]
        is False
    )


def test_peak_assisted_requires_400ms_and_rejects_high_playback_echo(caplog) -> None:
    """Two chunks of peak-assisted speech do not trigger; 400 ms (4 chunks) triggers with path=peak_assisted."""
    caplog.set_level(logging.INFO, logger="college_vidya_agent.vad")
    detector = BargeInDetector()
    detector.update_background_noise(80.0)

    # High playback echo with low mic leakage -> rejected.
    echo_leak = _speech_like_chunk(180.0, 600)
    for _ in range(5):
        assert detector.process_chunk_during_playback(echo_leak, playback_rms=9000.0)[0] is False

    # Sustained peak-assisted speech (RMS 500 >= 450, peak 1450 >= 1300).
    speech = _speech_like_chunk(500.0, 1450)
    assert detector.process_chunk_during_playback(speech, playback_rms=3000.0)[0] is False
    assert detector.process_chunk_during_playback(speech, playback_rms=3000.0)[0] is False
    assert detector.process_chunk_during_playback(speech, playback_rms=3000.0)[0] is False
    triggered, preserved = detector.process_chunk_during_playback(
        speech, playback_rms=3000.0
    )

    assert triggered is True
    assert len(preserved) == 5
    trigger_logs = [
        r.getMessage() for r in caplog.records if "Barge-in triggered:" in r.getMessage()
    ]
    assert len(trigger_logs) == 1
    assert "path=peak_assisted" in trigger_logs[0]
    assert "consecutive=4/4" in trigger_logs[0]


def test_interruption_preserves_stage_identity_and_discards_uncommitted_history() -> None:
    """Genuine barge-in still discards uncommitted history and keeps Post-Admission stage/identity consistent."""
    class _FakeProvider:
        provider_name = "gemini"
        model_name = "gemini-test"

        async def generate(self, _req: LLMRequest) -> LLMResponse:
            return LLMResponse(
                text="Congratulations Aarav on your Online MBA!",
                provider="gemini",
                model="gemini-test",
                latency_seconds=0.05,
            )

    async def _run() -> None:
        sm = ConversationStateManager()
        router = FallbackLLMRouter(
            primary=_FakeProvider(),
            system_prompt="You are Sara.",
            is_generation_current=sm.is_generation_current,
        )
        student = StudentContext(
            student_id="CV-9001",
            full_name="Aarav Sharma",
            university_name="Amity Online",
            program_name="Online MBA",
            mentor=MentorInfo(name="Ananya", contact="+919876543210", is_verified=True),
        )
        adapter = PostAdmissionContextAdapter(student)
        engine = ConversationEngine(
            router,
            role_adapter=adapter,
            is_generation_current=sm.is_generation_current,
        )

        p1 = engine.prepare_turn("Yes, I am Aarav Sharma.")
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS
        assert adapter.security_state.identity_verified is True

        gen_id = sm.generation_id
        await engine.generate_and_evaluate(
            p1, turn_id=1, generation_id=gen_id, defer_history_commit=True
        )
        sm.interrupt(reason="barge-in")
        committed = await engine.commit_deferred_history(
            interrupted=True, generation_id=gen_id
        )
        engine.finalize_turn(interrupted=True)

        assert committed is False
        assert len(router.history) == 0
        assert adapter.stage == PostAdmissionStage.CONGRATULATIONS
        assert adapter.security_state.identity_verified is True

    asyncio.run(_run())
