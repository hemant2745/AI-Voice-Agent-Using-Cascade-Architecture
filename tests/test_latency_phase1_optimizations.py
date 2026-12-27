"""Focused offline tests for Phase 1 latency optimizations (telemetry, prewarm, VAD/endpointing)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import struct
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import sounddevice as sd

import main as app_main
from audio.speaker import PlaybackResult, SpeakerPlayer
from audio.vad import BargeInDetector, VoiceActivityDetector
from config.settings import (
    DEFAULT_STT_POST_SPEECH_TAIL_MS,
    DEFAULT_VAD_ADAPTIVE_NOISE_MULTIPLIER,
    DEFAULT_VAD_BORDERLINE_MIN_CHUNKS,
    DEFAULT_VAD_POST_PLAYBACK_SETTLE_CHUNKS,
    DEFAULT_VAD_START_HYSTERESIS_RATIO,
    BASE_DIR,
    ConfigurationError,
    Settings,
    load_settings,
)
from conversation.barge_in import SentenceAwareBargeInController
from conversation.state import ConversationState, ConversationStateManager
from engine import ConversationEngine, load_agent_profile_from_file
from runtime.call_loop import (
    TurnLatencyMetrics,
    _build_startup_prewarm_phrases,
    _split_tts_sentences,
)
from services.sarvam_stt import SarvamSTT, TranscriptEvent
from services.sarvam_tts import SarvamTTS, TTSResult


def _pcm_chunk(amplitude: int, samples: int = 1600) -> bytes:
    return struct.pack(f"<{samples}h", *([amplitude] * samples))


def _make_wav_b64(*, sample_rate: int = 22050, frames: int = 220) -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.full(frames, 120, dtype="<i2").tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _base_settings(tmp_path: Path, **overrides: Any) -> Settings:
    prompt_file = tmp_path / "prompt.txt"
    if not prompt_file.exists():
        prompt_file.write_text("You are Sara.", encoding="utf-8")
    kwargs: dict[str, Any] = {
        "sarvam_api_key": "s-test",
        "gemini_api_key": "g-test",
        "gemini_model": "gemini-3.5-flash-lite",
        "sara_system_prompt_path": prompt_file,
        "agent_prompt_path": prompt_file,
        "log_dir": tmp_path,
    }
    kwargs.update(overrides)
    return Settings(**kwargs)


# ---------------------------------------------------------------------------
# 1. Playback Telemetry Tests
# ---------------------------------------------------------------------------


def test_speaker_player_captures_started_and_completed_after_output_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SpeakerPlayer records started_at_perf after OutputStream init and completed_at_perf after close."""
    timeline: list[tuple[str, float]] = []

    class _FakeOutputStream:
        def __init__(self, **_kw: Any) -> None:
            # Simulate audio device open overhead BEFORE first write
            time.sleep(0.02)
            timeline.append(("stream_open", time.perf_counter()))

        def __enter__(self) -> _FakeOutputStream:
            return self

        def __exit__(self, *_args: Any) -> None:
            timeline.append(("stream_close", time.perf_counter()))

        def write(self, _chunk: np.ndarray) -> bool:
            timeline.append(("write", time.perf_counter()))
            time.sleep(0.015)
            return False

    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda: [{"name": "Test Speaker", "max_output_channels": 1, "default_samplerate": 16000}],
    )
    monkeypatch.setattr(sd, "check_output_settings", lambda **_kw: None)
    monkeypatch.setattr(sd, "default", SimpleNamespace(device=(0, 0)))
    monkeypatch.setattr(sd, "OutputStream", _FakeOutputStream)

    player = SpeakerPlayer()
    t_before_play = time.perf_counter()
    res = asyncio.run(player.play(np.ones(800, dtype=np.int16), 16000, 1, turn_id=1))

    assert isinstance(res, PlaybackResult)
    assert res.started_at_perf is not None
    assert res.completed_at_perf is not None
    assert res.playback_wall_ms is not None
    open_ts = next(ts for name, ts in timeline if name == "stream_open")
    close_ts = next(ts for name, ts in timeline if name == "stream_close")
    assert res.started_at_perf >= open_ts > t_before_play
    assert res.completed_at_perf >= close_ts > res.started_at_perf
    # playback_wall_ms excludes the 20 ms OutputStream open delay
    assert res.playback_wall_ms >= 10.0

    # Streamed playback also excludes async iterator wait time before first chunk!
    timeline.clear()

    async def _delayed_chunks() -> Any:
        await asyncio.sleep(0.05)  # simulate LLM/TTS wait before first chunk
        yield SimpleNamespace(samples=np.ones(800, dtype=np.int16), sample_rate=16000, channels=1)

    t_before_stream = time.perf_counter()
    stream_res = asyncio.run(player.play_stream(_delayed_chunks(), turn_id=2))
    assert stream_res.started_at_perf is not None
    assert stream_res.completed_at_perf is not None
    assert stream_res.playback_wall_ms is not None
    # Total elapsed > 70ms (50ms chunk wait + 20ms init + 15ms write), but playback_wall_ms excludes chunk wait & init
    assert (stream_res.started_at_perf - t_before_stream) * 1000.0 >= 65.0
    assert stream_res.playback_wall_ms < 45.0


def test_stream_telemetry_excludes_pre_audio_wait_from_actual_playback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slow LLM + TTS first-chunk delay goes into pre_audio_wait_ms, never actual_playback_ms."""

    class _SlowFirstTokenLLM:
        async def generate_stream(self, _u: str, **_kw: Any) -> Any:
            await asyncio.sleep(0.08)
            yield "First complete sentence here. "

        async def commit_streamed_turn(self, _u: str, _a: str, **_kw: Any) -> bool:
            return True

    class _SlowWSTTS:
        async def synthesize_stream(self, text: str, **_kw: Any) -> Any:
            await asyncio.sleep(0.04)
            yield TTSResult(
                samples=np.full(800, 10, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.05,
                chars_synthesized=len(text),
            )

    class _FakeStreamOutput:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> _FakeStreamOutput:
            return self

        def __exit__(self, *_args: Any) -> None:
            pass

        def write(self, _chunk: np.ndarray) -> bool:
            time.sleep(0.015)
            return False

    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda: [{"name": "Test Speaker", "max_output_channels": 1, "default_samplerate": 16000}],
    )
    monkeypatch.setattr(sd, "check_output_settings", lambda **_kw: None)
    monkeypatch.setattr(sd, "default", SimpleNamespace(device=(0, 0)))
    monkeypatch.setattr(sd, "OutputStream", _FakeStreamOutput)

    async def _run() -> TurnLatencyMetrics:
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        sm.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
        playback_active = asyncio.Event()
        engine = ConversationEngine(_SlowFirstTokenLLM(), is_generation_current=sm.is_generation_current)
        prepared = engine.prepare_turn("Hello")
        metrics = TurnLatencyMetrics(
            turn_id=1,
            streaming_used=True,
            t_stt_final=time.perf_counter(),
        )
        player = SpeakerPlayer()
        _, ok, interrupted = await app_main._speak_tts_stream(  # noqa: SLF001
            engine,
            prepared,
            turn_id=1,
            gen_id=sm.generation_id,
            tts=_SlowWSTTS(),  # type: ignore[arg-type]
            speaker=player,
            display=app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test_tele")),  # noqa: SLF001
            playback_active=playback_active,
            post_playback_delay_s=0.01,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_tele"),
            latency_metrics=metrics,
        )
        assert ok is True
        assert interrupted is False
        return metrics

    m = asyncio.run(_run())
    assert m.first_audio_ready_ms is not None and m.first_audio_ready_ms >= 110.0
    assert m.first_audio_ready_ms == m.first_tts_ready_ms
    assert m.first_audible_audio_ms is not None
    assert m.pre_audio_wait_ms is not None and m.pre_audio_wait_ms >= 110.0
    assert m.actual_playback_ms is not None and m.actual_playback_ms < 50.0
    assert m.playback_duration_ms == m.actual_playback_ms
    assert m.total_turn_ms is not None
    assert m.total_turn_ms >= (m.pre_audio_wait_ms + m.actual_playback_ms - 1.0)
    log_dict = m.to_log_dict()
    for key in (
        "pre_audio_wait_ms",
        "actual_playback_ms",
        "first_audio_ready_ms",
        "first_audible_audio_ms",
        "playback_duration_ms",
        "total_turn_ms",
    ):
        assert log_dict[key] is not None


# ---------------------------------------------------------------------------
# 2. TTS Prewarm Cache Consistency Tests
# ---------------------------------------------------------------------------


def test_btech_stage1b_stage2_and_opening_prewarm_exact_cache_hits(
    tmp_path: Path,
) -> None:
    """Stage 1B, Stage 2, and opening greeting hit prewarm cache with identical keys and 0 billed chars."""
    loaded = load_agent_profile_from_file(
        "agents/btech_qualification_profile.json",
        base_settings=_base_settings(tmp_path),
        base_dir=BASE_DIR,
    )
    meta = dict(loaded.settings.agent_runtime_metadata)
    opening_greeting = (
        str(loaded.settings.agent_opening_greeting).replace("{student_name}", "Vikram Patel")
    )

    phrases = _build_startup_prewarm_phrases(
        opening_greeting=opening_greeting,
        split_opening=False,
        runtime_metadata=meta,
    )
    stage_1b_chunks = _split_tts_sentences(meta["stage_1b_fast_reply"])
    stage_2_chunks = _split_tts_sentences(meta["stage_2_fast_reply"])
    for c in stage_1b_chunks + stage_2_chunks:
        assert c in phrases

    wav_b64 = _make_wav_b64()
    rest_calls: list[str] = []

    class _CountingRestTTS:
        async def convert(self, **kwargs: Any) -> Any:
            rest_calls.append(kwargs["text"])
            return SimpleNamespace(request_id=f"req-{len(rest_calls)}", audios=[wav_b64])

    fake_client = SimpleNamespace(text_to_speech=_CountingRestTTS())
    tts = SarvamTTS(loaded.settings, client_factory=lambda _k: fake_client)

    class _FastSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            pass

        async def play(self, *_a: Any, **_kw: Any) -> PlaybackResult:
            now = time.perf_counter()
            return PlaybackResult(
                duration_seconds=0.01,
                interrupted=False,
                started_at_perf=now,
                completed_at_perf=now + 0.01,
                playback_wall_ms=10.0,
            )

    async def _run() -> tuple[TurnLatencyMetrics, TurnLatencyMetrics, dict[str, int]]:
        warmed = await tts.prewarm(phrases)
        assert warmed == len(phrases)
        calls_after_prewarm = len(rest_calls)

        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        playback_active = asyncio.Event()
        ctrl = SentenceAwareBargeInController()
        display = app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test_prewarm"))  # noqa: SLF001
        totals: dict[str, int] = {}

        # Opening greeting (adapter path, split_sentences=False) -> cache hit!
        ok_open, _ = await app_main._speak_tts_text(  # noqa: SLF001
            opening_greeting,
            turn_id=None,
            gen_id=sm.generation_id,
            tts=tts,
            speaker=_FastSpeaker(),  # type: ignore[arg-type]
            display=display,
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_prewarm"),
            language_code="hi-IN",
            tts_totals=totals,
        )
        assert ok_open is True
        assert totals.get("tts_billed_chars", 0) == 0

        # Stage 1B fast reply (barge_in_controller enabled -> splits sentences) -> 100% cache hit!
        m1 = TurnLatencyMetrics(turn_id=1, used_forced_reply=True, t_stt_final=time.perf_counter())
        ok_1b, _ = await app_main._speak_tts_text(  # noqa: SLF001
            meta["stage_1b_fast_reply"],
            turn_id=1,
            gen_id=sm.generation_id,
            tts=tts,
            speaker=_FastSpeaker(),  # type: ignore[arg-type]
            display=display,
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_prewarm"),
            language_code="hi-IN",
            latency_metrics=m1,
            barge_in_controller=ctrl,
            tts_totals=totals,
        )
        assert ok_1b is True

        # Stage 2 fast reply -> 100% cache hit!
        m2 = TurnLatencyMetrics(turn_id=2, used_forced_reply=True, t_stt_final=time.perf_counter())
        ok_2, _ = await app_main._speak_tts_text(  # noqa: SLF001
            meta["stage_2_fast_reply"],
            turn_id=2,
            gen_id=sm.generation_id,
            tts=tts,
            speaker=_FastSpeaker(),  # type: ignore[arg-type]
            display=display,
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_prewarm"),
            language_code="hi-IN",
            latency_metrics=m2,
            barge_in_controller=ctrl,
            tts_totals=totals,
        )
        assert ok_2 is True
        assert len(rest_calls) == calls_after_prewarm
        return m1, m2, totals

    m1, m2, totals = asyncio.run(_run())
    assert m1.tts_chars > 0
    assert m1.tts_billed_chars == 0
    assert m2.tts_chars > 0
    assert m2.tts_billed_chars == 0
    assert totals["tts_billed_chars"] == 0


def test_split_opening_greeting_prewarm_matches_runtime_proactive_general_mode(
    tmp_path: Path,
) -> None:
    """Two-sentence opening greeting split in general proactive mode hits prewarmed chunks cleanly."""
    two_sentence_opening = (
        "नमस्ते, मैं College Vidya से सारा बात कर रही हूँ। क्या मेरी बात Aarav Sharma जी से हो रही है?"
    )
    phrases = _build_startup_prewarm_phrases(
        opening_greeting=two_sentence_opening,
        split_opening=True,
        runtime_metadata={},
    )
    expected_chunks = _split_tts_sentences(two_sentence_opening)
    assert len(expected_chunks) == 2
    for chunk in expected_chunks:
        assert chunk in phrases

    wav_b64 = _make_wav_b64()
    rest_calls: list[str] = []

    async def _fake_convert(**kw: Any) -> Any:
        rest_calls.append(kw["text"])
        return SimpleNamespace(request_id="r1", audios=[wav_b64])

    fake_client = SimpleNamespace(
        text_to_speech=SimpleNamespace(convert=_fake_convert)
    )
    tts = SarvamTTS(_base_settings(tmp_path), client_factory=lambda _k: fake_client)

    class _FastSpeaker:
        def stop(self) -> None:
            pass

        async def play(self, *_a: Any, **_kw: Any) -> PlaybackResult:
            return PlaybackResult(duration_seconds=0.01)

    async def _run() -> dict[str, int]:
        await tts.prewarm(phrases)
        before_calls = len(rest_calls)
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        totals: dict[str, int] = {}
        ok, _ = await app_main._speak_tts_text(  # noqa: SLF001
            two_sentence_opening,
            turn_id=None,
            gen_id=sm.generation_id,
            tts=tts,
            speaker=_FastSpeaker(),  # type: ignore[arg-type]
            display=app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test_open_split")),  # noqa: SLF001
            playback_active=asyncio.Event(),
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_open_split"),
            language_code="hi-IN",
            split_sentences=True,
            tts_totals=totals,
        )
        assert ok is True
        assert len(rest_calls) == before_calls
        return totals

    totals = asyncio.run(_run())
    assert totals["tts_chars"] > 0
    assert totals["tts_billed_chars"] == 0


# ---------------------------------------------------------------------------
# 3. VAD Hysteresis, Endpointing & Stale/Barge-In Tests
# ---------------------------------------------------------------------------


def test_vad_borderline_noise_rejected_while_quiet_speech_and_tail_preserved() -> None:
    """Single/brief borderline frames (166 RMS) never open; quiet sustained speech (182 RMS) opens cleanly."""
    vad = VoiceActivityDetector(
        enabled=True,
        rms_threshold=160.0,
        chunk_duration_ms=100,
        min_speech_duration_ms=200,
        silence_duration_ms=300,
        preroll_chunks=2,
        start_hysteresis_ratio=1.25,
        borderline_min_consecutive_chunks=3,
        adaptive_noise_multiplier=1.75,
        post_playback_settle_chunks=2,
    )

    # 1. Single borderline frame (rms=166) does NOT open; returns to idle cleanly
    d1 = vad.process_chunk(_pcm_chunk(166))
    assert d1.speech_started is False
    assert d1.chunks_to_forward == ()
    d2 = vad.process_chunk(_pcm_chunk(90))
    assert d2.speech_started is False
    assert d2.noise_rejected is True

    # 2. Even 2 consecutive borderline frames (166, 167) do NOT trigger start
    assert vad.process_chunk(_pcm_chunk(166)).speech_started is False
    assert vad.process_chunk(_pcm_chunk(167)).speech_started is False
    assert vad.in_speech is False
    assert vad.process_chunk(_pcm_chunk(85)).noise_rejected is True

    # 3. Room noise adaptation (~102 RMS) pushes start_floor > 166, rejecting steady 166 noise
    vad.reset()
    for _ in range(10):
        vad.process_chunk(_pcm_chunk(102))
    assert vad.noise_floor_rms > 95.0
    for _ in range(4):
        dec = vad.process_chunk(_pcm_chunk(166))
        assert dec.speech_started is False
        assert dec.in_speech is False

    # 4. Sustained quiet speech (rms=185 >= adaptive_cap ~179.2) opens after 3 frames with preroll intact!
    vad_quiet = VoiceActivityDetector(
        enabled=True,
        rms_threshold=160.0,
        chunk_duration_ms=100,
        min_speech_duration_ms=200,
        silence_duration_ms=300,
        preroll_chunks=2,
        start_hysteresis_ratio=1.25,
        borderline_min_consecutive_chunks=3,
        adaptive_noise_multiplier=1.75,
    )
    vad_quiet.process_chunk(_pcm_chunk(50))
    vad_quiet.process_chunk(_pcm_chunk(55))
    assert vad_quiet.process_chunk(_pcm_chunk(182)).speech_started is False
    assert vad_quiet.process_chunk(_pcm_chunk(185)).speech_started is False
    q3 = vad_quiet.process_chunk(_pcm_chunk(184))
    assert q3.speech_started is True
    assert q3.in_speech is True
    assert len(q3.chunks_to_forward) == 5  # 2 preroll + 3 borderline speech frames

    # Soft ending (>= 88) is not prematurely truncated; 300ms silence ends cleanly
    assert vad_quiet.process_chunk(_pcm_chunk(100)).speech_ended is False
    assert vad_quiet.process_chunk(_pcm_chunk(40)).speech_ended is False
    assert vad_quiet.process_chunk(_pcm_chunk(40)).speech_ended is False
    assert vad_quiet.process_chunk(_pcm_chunk(40)).speech_ended is True


def test_vad_post_playback_settle_blocks_echo_tail_but_allows_immediate_clear_speech() -> None:
    """Post-playback settle ignores borderline reverb (~166) while clear immediate speech opens on time."""
    vad = VoiceActivityDetector(
        enabled=True,
        rms_threshold=160.0,
        chunk_duration_ms=100,
        min_speech_duration_ms=200,
        silence_duration_ms=300,
        preroll_chunks=2,
        post_playback_settle_chunks=2,
    )
    vad.on_playback_ended()
    # Two borderline post-playback chunks (166, 167) stay suppressed as echo tail
    assert vad.process_chunk(_pcm_chunk(166)).in_speech is False
    assert vad.process_chunk(_pcm_chunk(167)).in_speech is False
    # If another borderline pair follows, still needs 3 consecutive frames
    assert vad.process_chunk(_pcm_chunk(166)).speech_started is False
    assert vad.process_chunk(_pcm_chunk(166)).speech_started is False

    # Clear immediate human speech (rms=400) right after playback ends bypasses settle immediately
    vad.on_playback_ended()
    assert vad.process_chunk(_pcm_chunk(400)).speech_started is False
    assert vad.process_chunk(_pcm_chunk(400)).speech_started is True


def test_phase1_vad_and_stt_settings_validation_and_sarvam_connect_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New Phase 1 settings parse cleanly and optional Sarvam VAD params forward only when set."""
    for key in (
        "SARVAM_API_KEY",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "STT_POST_SPEECH_TAIL_MS",
        "SARVAM_STT_THRESHOLD",
        "SARVAM_STT_SILENCE_DURATION_MS",
        "SARVAM_STT_MIN_SPEECH_DURATION_MS",
        "VAD_START_HYSTERESIS_RATIO",
        "VAD_BORDERLINE_MIN_CHUNKS",
        "VAD_ADAPTIVE_NOISE_MULTIPLIER",
        "VAD_POST_PLAYBACK_SETTLE_CHUNKS",
    ):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)

    env_default = tmp_path / ".default.env"
    env_default.write_text(
        "SARVAM_API_KEY=s\nGEMINI_API_KEY=g\nGEMINI_MODEL=gemini-3.5-flash-lite\n",
        encoding="utf-8",
    )
    cfg = load_settings(env_path=env_default, override_env=True)
    assert cfg.stt_post_speech_tail_ms == DEFAULT_STT_POST_SPEECH_TAIL_MS == 850
    assert cfg.vad_start_hysteresis_ratio == DEFAULT_VAD_START_HYSTERESIS_RATIO == 1.25
    assert cfg.vad_borderline_min_chunks == DEFAULT_VAD_BORDERLINE_MIN_CHUNKS == 3
    assert cfg.vad_adaptive_noise_multiplier == DEFAULT_VAD_ADAPTIVE_NOISE_MULTIPLIER == 1.75
    assert cfg.vad_post_playback_settle_chunks == DEFAULT_VAD_POST_PLAYBACK_SETTLE_CHUNKS == 2
    assert cfg.sarvam_stt_threshold is None
    assert cfg.sarvam_stt_silence_duration_ms is None
    assert cfg.sarvam_stt_min_speech_duration_ms is None

    env_tuned = tmp_path / ".tuned.env"
    env_tuned.write_text(
        "\n".join(
            [
                "SARVAM_API_KEY=s",
                "GEMINI_API_KEY=g",
                "GEMINI_MODEL=gemini-3.5-flash-lite",
                "STT_POST_SPEECH_TAIL_MS=450",
                "SARVAM_STT_THRESHOLD=0.45",
                "SARVAM_STT_SILENCE_DURATION_MS=700",
                "SARVAM_STT_MIN_SPEECH_DURATION_MS=200",
            ]
        ),
        encoding="utf-8",
    )
    tuned = load_settings(env_path=env_tuned, override_env=True)
    observed: dict[str, Any] = {}

    class _FakeWS:
        async def __aenter__(self) -> Any:
            return SimpleNamespace(send_realtime_end=lambda *_a: asyncio.sleep(0))

        async def __aexit__(self, *_a: Any) -> None:
            pass

    stt = SarvamSTT(
        tuned,
        client_factory=lambda _k: SimpleNamespace(
            speech_to_text_realtime_streaming=SimpleNamespace(
                connect=lambda **kw: observed.update(kw) or _FakeWS()
            )
        ),
    )
    asyncio.run(stt.connect())
    assert observed["threshold"] == "0.45"
    assert observed["silence_duration_ms"] == "700"
    assert observed["min_speech_duration_ms"] == "200"
    asyncio.run(stt.close())

    bad_env = tmp_path / ".bad.env"
    bad_env.write_text(
        "SARVAM_API_KEY=s\nGEMINI_API_KEY=g\nGEMINI_MODEL=gemini-3.5-flash-lite\nVAD_START_HYSTERESIS_RATIO=0.8\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Invalid VAD_START_HYSTERESIS_RATIO"):
        load_settings(env_path=bad_env, override_env=True)


def test_playback_non_interrupting_final_clears_acoustic_candidate_and_stale_end_ts() -> None:
    """Non-interrupting acoustic candidate stops forwarding echo and clears stale local_vad_end."""
    forwarded: list[tuple[int, str]] = []
    timings: list[tuple[int, dict[str, float | None]]] = []
    playback_on = True
    ctrl = SentenceAwareBargeInController()
    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logging.getLogger("test_echo_clear"),
        on_final_transcript=lambda tid, txt: forwarded.append((tid, txt)),
        on_final_transcript_timing=lambda tid, meta: timings.append((tid, meta)),
        is_playback_active=lambda: playback_on,
        barge_in_controller=ctrl,
    )

    ctrl.mark_acoustic_candidate()
    assert ctrl.is_acoustic_candidate_active is True

    # Non-interrupting short echo during playback finalizes as noise -> clears candidate & local_vad_end!
    display.on_local_vad_speech_end()
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=1))
    display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=1))
    display.handle_event(TranscriptEvent(kind="final", text="Hello.", utterance_idx=1))
    assert ctrl.is_acoustic_candidate_active is False
    assert forwarded == []

    # Next post-playback genuine speech must not inherit stale local_vad_end from utterance 1
    playback_on = False
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=2))
    display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=2))
    display.handle_event(TranscriptEvent(kind="final", text="Haan batao.", utterance_idx=2))
    assert forwarded == [(1, "Haan batao.")]
    assert timings[0][1]["local_vad_speech_end_timestamp"] is None


def test_barge_in_still_triggers_during_playback_after_phase1_vad_updates() -> None:
    """Genuine loud barge-in stops speaker and forwards preserved chunks intact."""
    async def _run() -> list[bytes | None]:
        raw_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        stt_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        playback_active = asyncio.Event()
        playback_active.set()
        stop_event = asyncio.Event()
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        sm.transition(ConversationState.PROCESSING, turn_id=1, reason="t")
        sm.transition(ConversationState.GENERATING_SPEECH, turn_id=1, reason="t")
        sm.transition(ConversationState.SPEAKING, turn_id=1, reason="t")

        class _MockSpeaker:
            is_playing = True
            current_playback_rms = 300.0
            stop_calls = 0

            def stop(self) -> None:
                self.stop_calls += 1

        speaker = _MockSpeaker()
        vad = VoiceActivityDetector(enabled=True, rms_threshold=160.0)
        barge_in = BargeInDetector(enabled=True, rms_threshold=800.0, min_consecutive_chunks=2)

        gate = asyncio.create_task(
            app_main._gate_microphone_audio(  # noqa: SLF001
                raw_q,
                stt_q,
                playback_active,
                stop_event,
                logging.getLogger("test_bargein_ok"),
                vad=vad,
                barge_in=barge_in,
                speaker=speaker,  # type: ignore[arg-type]
                state_manager=sm,
            )
        )
        # First echo chunk ignored, then two loud speech chunks trigger barge-in
        await raw_q.put(_pcm_chunk(100))
        await raw_q.put(_pcm_chunk(1200))
        await raw_q.put(_pcm_chunk(1200))
        await asyncio.sleep(0.05)
        await raw_q.put(None)
        await gate
        assert speaker.stop_calls == 1
        assert playback_active.is_set() is False

        out: list[bytes | None] = []
        while not stt_q.empty():
            out.append(stt_q.get_nowait())
        return out

    forwarded = asyncio.run(_run())
    assert len(forwarded) >= 3
    assert forwarded[-1] is None
