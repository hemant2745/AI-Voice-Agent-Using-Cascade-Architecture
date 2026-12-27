"""Comprehensive offline tests for real-time noise cancellation, VAD/barge-in/STT compatibility, and A/B WAV output."""

from __future__ import annotations

import asyncio
import logging
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import main as app_main
from audio.audio_utils import calculate_pcm_rms, to_int16_pcm
from audio.vad import BargeInDetector, VoiceActivityDetector
from audio_processing import (
    NoiseCancellationConfig,
    NoiseCancellationError,
    RealtimeNoiseCanceller,
    build_noise_canceller_from_settings,
)
from config.settings import ConfigurationError, Settings, load_settings
from conversation.barge_in import SentenceAwareBargeInController, evaluate_barge_in_transcript
from conversation.state import ConversationStateManager
from services.sarvam_stt import SarvamSTT
from tools.compare_noise_cancellation import compare_wav_files_ab

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1600  # 100 ms @ 16 kHz


def _float_to_pcm_chunks(arr: np.ndarray, *, chunk_samples: int = CHUNK_SAMPLES) -> list[bytes]:
    pcm_all = to_int16_pcm(np.clip(arr.astype(np.float32), -1.0, 1.0))
    byte_step = chunk_samples * 2
    return [pcm_all[i : i + byte_step] for i in range(0, len(pcm_all), byte_step)]


def _pcm_chunks_to_float(chunks: list[bytes]) -> np.ndarray:
    raw = b"".join(chunks)
    if not raw:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _make_modulated_speech(duration_s: float, *, amplitude: float = 0.08, seed: int = 7) -> np.ndarray:
    """Create a realistic bursty speech-band waveform (word/syllable modulation + formants + pauses)."""
    del seed
    n = int(round(duration_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    f0 = 155.0 + 40.0 * np.sin(2.0 * np.pi * 3.5 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / SAMPLE_RATE
    harm = (
        0.55 * np.sin(2.0 * phase)
        + 0.35 * np.sin(3.0 * phase)
        + 0.25 * np.sin(5.0 * phase)
        + 0.15 * np.sin(7.0 * phase)
    )
    if duration_s >= 0.6:
        # Word-like syllable bursts separated by brief natural pauses so minimum-statistics
        # noise tracking never misclassifies an uninterrupted flat tone as stationary noise.
        syllable_gate = np.where(np.sin(2.0 * np.pi * 1.4 * t) > -0.25, 1.0, 0.05)
        syllable_mod = 0.65 + 0.35 * np.sin(2.0 * np.pi * 4.5 * t)
        env = syllable_gate * syllable_mod
    else:
        env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 4.5 * t)
    return (amplitude * env * harm).astype(np.float32)


def _best_lag_correlation(ref: np.ndarray, test: np.ndarray, *, max_lag: int = 320) -> float:
    """Compute phase-invariant speech-band (>125 Hz) short-time magnitude spectrum correlation."""
    del max_lag
    n = min(len(ref), len(test))
    frame_len = 256
    usable = (n // frame_len) * frame_len
    if usable < frame_len:
        return 0.0
    win = np.hanning(frame_len).astype(np.float32)
    ref_frames = ref[:usable].reshape(-1, frame_len) * win
    test_frames = test[:usable].reshape(-1, frame_len) * win
    mag_ref = np.abs(np.fft.rfft(ref_frames, axis=1))[:, 2:].ravel()
    mag_test = np.abs(np.fft.rfft(test_frames, axis=1))[:, 2:].ravel()
    denom = float(np.linalg.norm(mag_ref) * np.linalg.norm(mag_test))
    if denom <= 1e-9:
        return 0.0
    return float(np.dot(mag_ref, mag_test) / denom)


def _run_canceller(signal: np.ndarray, *, strength: str = "balanced") -> tuple[np.ndarray, RealtimeNoiseCanceller]:
    nc = RealtimeNoiseCanceller(
        NoiseCancellationConfig(
            enabled=True,
            backend="webrtc",
            strength=strength,
            sample_rate=SAMPLE_RATE,
            channels=1,
            fail_open=False,
        )
    )
    outs = [nc.process_pcm_chunk(c) for c in _float_to_pcm_chunks(signal)]
    tail = nc.flush()
    if tail:
        outs.append(tail)
    return _pcm_chunks_to_float(outs), nc


def test_clean_speech_preservation_and_zero_clipping() -> None:
    """1. Clean foreground speech preserves intelligibility correlation and produces zero clipping."""
    silence_lead = np.zeros(SAMPLE_RATE, dtype=np.float32)
    clean_speech = _make_modulated_speech(2.0, amplitude=0.14)
    full = np.concatenate((silence_lead, clean_speech))

    out, nc = _run_canceller(full)
    try:
        assert len(out) == len(full)
        in_seg = full[SAMPLE_RATE:]
        out_seg = out[SAMPLE_RATE:]
        in_rms = float(np.sqrt(np.mean(in_seg**2)))
        out_rms = float(np.sqrt(np.mean(out_seg**2)))
        assert out_rms >= in_rms * 0.65
        assert _best_lag_correlation(in_seg, out_seg) >= 0.80
        assert nc.stats.clipping_events == 0
        assert float(np.max(np.abs(out))) < 0.99
    finally:
        nc.close()


def test_fan_noise_suppression_and_snr_improvement() -> None:
    """2. Low-frequency fan + broadband airflow noise is strongly attenuated while speech stays intelligible."""
    rng = np.random.default_rng(101)
    n_warmup = SAMPLE_RATE * 2
    n_speech = SAMPLE_RATE * 2
    t = np.arange(n_warmup + n_speech, dtype=np.float32) / SAMPLE_RATE
    fan = (
        0.025 * np.sin(2.0 * np.pi * 55.0 * t)
        + 0.015 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.018 * rng.normal(0.0, 1.0, t.size)
    ).astype(np.float32)
    clean_voice = np.concatenate((np.zeros(n_warmup, dtype=np.float32), _make_modulated_speech(2.0, amplitude=0.14)))
    noisy = (fan + clean_voice).astype(np.float32)

    out, nc = _run_canceller(noisy)
    try:
        # Compare noise floor after warmup settling and speech segment clarity
        fan_in_rms = float(np.sqrt(np.mean(fan[SAMPLE_RATE:n_warmup] ** 2)))
        fan_out_rms = float(np.sqrt(np.mean(out[SAMPLE_RATE:n_warmup] ** 2)))
        attenuation_db = 20.0 * np.log10(fan_in_rms / max(1e-9, fan_out_rms))
        assert attenuation_db >= 10.0

        clean_seg = clean_voice[n_warmup:]
        noisy_seg = noisy[n_warmup:]
        out_seg = out[n_warmup:]
        assert _best_lag_correlation(clean_seg, out_seg) > _best_lag_correlation(clean_seg, noisy_seg)
        assert float(np.sqrt(np.mean(out_seg**2))) >= float(np.sqrt(np.mean(clean_seg**2))) * 0.50
    finally:
        nc.close()


def test_ac_noise_and_electrical_static_suppression() -> None:
    """3. Continuous AC compressor hum (60/120 Hz) and white electrical static are attenuated."""
    rng = np.random.default_rng(202)
    n = SAMPLE_RATE * 3
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    ac_static = (
        0.03 * np.sin(2.0 * np.pi * 60.0 * t)
        + 0.02 * np.sin(2.0 * np.pi * 120.0 * t)
        + 0.015 * rng.normal(0.0, 1.0, n)
    ).astype(np.float32)

    out, nc = _run_canceller(ac_static)
    try:
        in_rms = float(np.sqrt(np.mean(ac_static[SAMPLE_RATE:] ** 2)))
        out_rms = float(np.sqrt(np.mean(out[SAMPLE_RATE:] ** 2)))
        assert out_rms < in_rms * 0.30  # >10 dB suppression after noise estimation settles
    finally:
        nc.close()


def test_keyboard_typing_noise_suppression_without_distorting_voice() -> None:
    """4. Keyboard typing transients over light ambient noise do not blow clipping or suppress voice."""
    rng = np.random.default_rng(303)
    n = SAMPLE_RATE * 3
    ambient = (0.008 * rng.normal(0.0, 1.0, n)).astype(np.float32)
    typing = np.zeros(n, dtype=np.float32)
    for click_start in range(int(0.5 * SAMPLE_RATE), n - 400, int(0.22 * SAMPLE_RATE)):
        burst_t = np.arange(240, dtype=np.float32) / SAMPLE_RATE
        typing[click_start : click_start + 240] = (
            0.09 * np.exp(-burst_t * 90.0) * rng.normal(0.0, 1.0, 240)
        )
    speech = np.concatenate((np.zeros(SAMPLE_RATE, dtype=np.float32), _make_modulated_speech(2.0, amplitude=0.12)))
    mixed = (ambient + typing + speech).astype(np.float32)

    out, nc = _run_canceller(mixed)
    try:
        assert nc.stats.clipping_events == 0
        # Ambient + click floor during first 1s non-speech drops well below raw
        assert float(np.sqrt(np.mean(out[4000:SAMPLE_RATE] ** 2))) < float(
            np.sqrt(np.mean(mixed[4000:SAMPLE_RATE] ** 2))
        )
        assert _best_lag_correlation(speech[SAMPLE_RATE:], out[SAMPLE_RATE:]) >= 0.70
    finally:
        nc.close()


def test_background_conversation_and_foreground_speech_clarity() -> None:
    """5. Distant quiet background chatter does not drown out foreground voice or cause cutoff."""
    n = SAMPLE_RATE * 3
    # Distant low-amplitude background murmur + loud nearby foreground speech
    bg_murmur = _make_modulated_speech(3.0, amplitude=0.015) * 0.6
    bg_murmur = np.roll(bg_murmur, 3700)
    fg = np.concatenate((np.zeros(SAMPLE_RATE, dtype=np.float32), _make_modulated_speech(2.0, amplitude=0.16)))
    mixed = (bg_murmur + fg).astype(np.float32)

    out, nc = _run_canceller(mixed)
    try:
        assert float(np.sqrt(np.mean(out[:SAMPLE_RATE] ** 2))) < float(
            np.sqrt(np.mean(bg_murmur[:SAMPLE_RATE] ** 2))
        )
        assert _best_lag_correlation(fg[SAMPLE_RATE:], out[SAMPLE_RATE:]) >= 0.85
    finally:
        nc.close()


def test_low_volume_hindi_speech_and_soft_sentence_ending_preserved() -> None:
    """6 & 7. Low-volume Hindi & Hinglish phrases with soft endings stay audible above noise floor."""
    rng = np.random.default_rng(404)
    n_noise = SAMPLE_RATE
    n_main = int(1.4 * SAMPLE_RATE)
    n_tail = int(0.8 * SAMPLE_RATE)
    ambient = (0.005 * rng.normal(0.0, 1.0, n_noise + n_main + n_tail)).astype(np.float32)

    main_phrase = _make_modulated_speech(1.4, amplitude=0.055)
    soft_ending = _make_modulated_speech(0.8, amplitude=0.025)
    speech_track = np.concatenate((np.zeros(n_noise, dtype=np.float32), main_phrase, soft_ending))
    mixed = (ambient + speech_track).astype(np.float32)

    out, nc = _run_canceller(mixed, strength="balanced")
    try:
        noise_rms_i16 = float(np.sqrt(np.mean((out[3200:n_noise] * 32767.0) ** 2)))
        main_rms_i16 = float(np.sqrt(np.mean((out[n_noise : n_noise + n_main] * 32767.0) ** 2)))
        tail_rms_i16 = float(np.sqrt(np.mean((out[n_noise + n_main :] * 32767.0) ** 2)))
        # Quiet Hindi ending remains well separated from denoised idle background floor
        assert main_rms_i16 > noise_rms_i16 * 3.0
        assert tail_rms_i16 > noise_rms_i16 * 2.0
        assert tail_rms_i16 > 80.0
    finally:
        nc.close()


def test_continuous_streaming_latency_and_persistent_state() -> None:
    """8. Streaming 100 consecutive 100 ms chunks stays well under real-time budget with persistent state."""
    nc = RealtimeNoiseCanceller(
        NoiseCancellationConfig(enabled=True, backend="webrtc", strength="balanced")
    )
    rng = np.random.default_rng(505)
    noise_chunk = _float_to_pcm_chunks(0.02 * rng.normal(0.0, 1.0, CHUNK_SAMPLES))[0]
    try:
        for _ in range(100):
            out = nc.process_pcm_chunk(noise_chunk)
            assert len(out) == len(noise_chunk)
        stats = nc.stats
        assert stats.chunks_processed == 100
        assert stats.frames_processed == 1000  # 10 x 10ms frames per 100ms chunk
        assert stats.p95_process_ms < 10.0  # Real-time 100ms budget easily satisfied (<10ms; typically <1ms)
        assert stats.errors == 0
    finally:
        nc.close()


def test_incomplete_audio_frames_preserve_exact_sample_count_and_no_drops() -> None:
    """9. Arbitrary non-10ms chunk sizes buffer cleanly and `flush()` recovers all samples."""
    speech = _make_modulated_speech(0.55, amplitude=0.1)  # 8800 samples = 17600 bytes
    full_pcm = to_int16_pcm(speech)
    # Split into irregular byte chunks that are not 10 ms (320-byte) aligned, e.g., 102, 214, 510 bytes
    splits = [102, 214, 510, 88, 998, 4000]
    idx = 0
    pieces: list[bytes] = []
    s_i = 0
    while idx < len(full_pcm):
        step = splits[s_i % len(splits)]
        pieces.append(full_pcm[idx : idx + step])
        idx += step
        s_i += 1

    nc = RealtimeNoiseCanceller(NoiseCancellationConfig(enabled=True, backend="webrtc"))
    try:
        out_parts = [nc.process_pcm_chunk(p) for p in pieces]
        tail = nc.flush()
        if tail:
            out_parts.append(tail)
        total_out = b"".join(out_parts)
        assert len(total_out) == len(full_pcm)
        assert nc.stats.buffered_tail_samples == 0
    finally:
        nc.close()


def test_silence_handling_produces_no_artifacts_or_clipping() -> None:
    """10. Pure digital zero silence produces zero-or-near-zero PCM with zero clipping."""
    silent_chunk = b"\x00\x00" * CHUNK_SAMPLES
    nc = RealtimeNoiseCanceller(NoiseCancellationConfig(enabled=True, backend="webrtc"))
    try:
        for _ in range(10):
            out = nc.process_pcm_chunk(silent_chunk)
            rms, peak = calculate_pcm_rms(out)
            assert rms == 0.0
            assert peak == 0
        assert nc.stats.clipping_events == 0
    finally:
        nc.close()


def test_model_initialization_failure_fail_open_and_fail_closed() -> None:
    """11. Init failure falls back cleanly in fail-open mode and raises in fail-closed mode."""
    def _broken_backend(_cfg: NoiseCancellationConfig) -> Any:
        raise RuntimeError("backend load boom")

    pcm = to_int16_pcm(_make_modulated_speech(0.1, amplitude=0.1))

    nc_open = RealtimeNoiseCanceller(
        NoiseCancellationConfig(enabled=True, fail_open=True),
        backend_factory=_broken_backend,
    )
    assert nc_open.degraded_passthrough is True
    assert nc_open.stats.errors == 1
    assert nc_open.process_pcm_chunk(pcm) == pcm
    assert nc_open.stats.fallback_passthrough_chunks == 1

    with pytest.raises(NoiseCancellationError, match="initialization failed"):
        RealtimeNoiseCanceller(
            NoiseCancellationConfig(enabled=True, fail_open=False),
            backend_factory=_broken_backend,
        )


def test_processing_failure_and_recovery() -> None:
    """12. Transient backend processing error triggers safe passthrough in fail-open and recovers next chunk."""
    class _FlakyBackend:
        backend_name = "mock"
        frame_samples = 160
        last_speech_probability = 0.5

        def __init__(self) -> None:
            self.calls = 0

        def process_frames(self, arr: np.ndarray) -> np.ndarray:
            self.calls += 1
            if self.calls == 2:
                raise ValueError("transient frame error")
            return arr * 0.5

        def reset(self) -> None:
            return None

        def close(self) -> None:
            return None

    pcm = to_int16_pcm(_make_modulated_speech(0.1, amplitude=0.1))

    nc = RealtimeNoiseCanceller(
        NoiseCancellationConfig(enabled=True, fail_open=True),
        backend_factory=lambda _c: _FlakyBackend(),
    )
    out1 = nc.process_pcm_chunk(pcm)
    out2 = nc.process_pcm_chunk(pcm)  # transient failure -> passthrough
    out3 = nc.process_pcm_chunk(pcm)  # recovered!
    assert nc.stats.errors == 1
    assert nc.stats.fallback_passthrough_chunks == 1
    assert out1 != out2
    assert len(out2) == len(pcm)
    assert out3 == out1  # recovered back to denoised path

    nc_closed = RealtimeNoiseCanceller(
        NoiseCancellationConfig(enabled=True, fail_open=False),
        backend_factory=lambda _c: _FlakyBackend(),
    )
    nc_closed.process_pcm_chunk(pcm)
    with pytest.raises(NoiseCancellationError, match="transient frame error"):
        nc_closed.process_pcm_chunk(pcm)


def test_noise_cancellation_disabled_mode_is_byte_exact() -> None:
    """13. When disabled, noise cancellation skips backend init and passes bytes through untouched."""
    called = False

    def _should_not_run(_cfg: NoiseCancellationConfig) -> Any:
        nonlocal called
        called = True
        raise AssertionError("Backend must not initialize when disabled")

    nc = RealtimeNoiseCanceller(
        NoiseCancellationConfig(enabled=False),
        backend_factory=_should_not_run,
    )
    pcm = to_int16_pcm(_make_modulated_speech(0.1, amplitude=0.1))
    assert not called
    assert nc.enabled is False
    assert nc.process_pcm_chunk(pcm) == pcm
    assert nc.stats.chunks_processed == 0


def test_vad_and_barge_in_compatibility_after_denoising() -> None:
    """14 & 15. Denoised fan noise does not trigger VAD; denoised speech and short barge-in work normally."""
    rng = np.random.default_rng(606)
    fan = (
        0.025 * np.sin(2.0 * np.pi * 55.0 * (np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE))
        + 0.015 * rng.normal(0.0, 1.0, SAMPLE_RATE * 2)
    ).astype(np.float32)
    voice = _make_modulated_speech(1.0, amplitude=0.15)
    stream = np.concatenate((fan, voice))

    out, nc = _run_canceller(stream)
    try:
        vad = VoiceActivityDetector(
            enabled=True,
            rms_threshold=160.0,
            chunk_duration_ms=100,
            min_speech_duration_ms=200,
            silence_duration_ms=600,
            preroll_chunks=3,
        )
        chunks = _float_to_pcm_chunks(out)
        # Chunks 10..19 (after noise calibration warmup): fan noise must stay below speech onset.
        fan_triggers = [vad.process_chunk(c).speech_started for c in chunks[10:20]]
        assert not any(fan_triggers)

        # Speech onset in chunks 20..29 must trigger VAD cleanly!
        speech_decisions = [vad.process_chunk(c) for c in chunks[20:]]
        assert any(d.speech_started for d in speech_decisions)

        # BargeInDetector still detects clear speech onset during playback ("Wait", "Ruko", etc.).
        barge = BargeInDetector(enabled=True, rms_threshold=400.0, min_consecutive_chunks=2)
        barge_hits = [
            barge.process_chunk_during_playback(c, playback_rms=1200.0)[0]
            for c in chunks[20:26]
        ]
        assert any(barge_hits)

        ctrl = SentenceAwareBargeInController(allow_short_stop_phrases=True)
        for stop_word in ("Wait", "Ruko", "Ek minute", "Nahi", "Haan"):
            res = evaluate_barge_in_transcript(
                stop_word,
                is_final=True,
                allow_short_stop_phrases=True,
            )
            ctrl_res = ctrl.on_transcript_event(
                kind="final",
                text=stop_word,
                utterance_idx=1,
                playback_active=True,
            )
            if stop_word in ("Wait", "Ruko", "Ek minute"):
                assert res.should_interrupt is True
                assert ctrl_res.should_interrupt is True
            else:
                # Short acks ('Nahi', 'Haan') stay non-interrupting by design so short replies aren't dropped
                assert res.should_interrupt is False
                assert ctrl_res.reason == "short_acknowledgement_no_interrupt"
    finally:
        nc.close()


def test_gate_and_sarvam_stt_streaming_receive_denoised_pcm(tmp_path: Path) -> None:
    """16. `_gate_microphone_audio` runs noise cancellation before VAD & forwards valid PCM to SarvamSTT."""
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("You are Sara.", encoding="utf-8")
    settings = Settings(
        sarvam_api_key="test-sarvam",
        gemini_api_key="test-gemini",
        sara_system_prompt_path=prompt_file,
        log_dir=tmp_path,
        audio_noise_cancellation_enabled=True,
        audio_noise_cancellation_backend="webrtc",
        audio_noise_cancellation_strength="balanced",
    )
    nc = build_noise_canceller_from_settings(settings)
    vad = VoiceActivityDetector(enabled=True, rms_threshold=120.0, min_speech_duration_ms=200)
    barge_in = BargeInDetector(enabled=True, rms_threshold=400.0)
    raw_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    stt_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    playback_ev = asyncio.Event()
    stop_ev = asyncio.Event()

    speech_pcm = to_int16_pcm(
        np.concatenate((np.zeros(SAMPLE_RATE, dtype=np.float32), _make_modulated_speech(1.2, amplitude=0.16)))
    )
    for c in [speech_pcm[i : i + 3200] for i in range(0, len(speech_pcm), 3200)]:
        raw_q.put_nowait(c)
    raw_q.put_nowait(None)

    async def _run() -> list[bytes]:
        await app_main._gate_microphone_audio(  # noqa: SLF001
            raw_q,
            stt_q,
            playback_ev,
            stop_ev,
            logging.getLogger("test_nc_gate"),
            vad=vad,
            barge_in=barge_in,
            state_manager=ConversationStateManager(),
            noise_canceller=nc,
        )
        forwarded: list[bytes] = []
        while not stt_q.empty():
            item = stt_q.get_nowait()
            if item is None:
                break
            forwarded.append(item)
        return forwarded

    forwarded = asyncio.run(_run())
    nc.close()
    assert len(forwarded) >= 1
    assert nc.stats.chunks_processed == 22
    stt = SarvamSTT(settings)
    for chunk in forwarded:
        msg = stt.build_audio_message(chunk)
        assert msg.audio


def test_noise_cancellation_env_settings_and_ab_wav_utility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Config env vars parse/validate properly and A/B WAV generator produces synchronized files."""
    for key in (
        "AUDIO_NOISE_CANCELLATION_ENABLED",
        "AUDIO_NOISE_CANCELLATION_BACKEND",
        "AUDIO_NOISE_CANCELLATION_STRENGTH",
        "AUDIO_NOISE_CANCELLATION_FAIL_OPEN",
        "AUDIO_NOISE_CANCELLATION_DEBUG",
    ):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "AUDIO_NOISE_CANCELLATION_ENABLED=true",
                "AUDIO_NOISE_CANCELLATION_BACKEND=webrtc",
                "AUDIO_NOISE_CANCELLATION_STRENGTH=aggressive",
                "AUDIO_NOISE_CANCELLATION_FAIL_OPEN=false",
                "AUDIO_NOISE_CANCELLATION_DEBUG=true",
            ]
        ),
        encoding="utf-8",
    )
    cfg = load_settings(env_path=env_file, require_api_keys=False, require_gemini=False, override_env=True)
    assert cfg.audio_noise_cancellation_enabled is True
    assert cfg.audio_noise_cancellation_backend == "webrtc"
    assert cfg.audio_noise_cancellation_strength == "aggressive"
    assert cfg.audio_noise_cancellation_fail_open is False
    assert cfg.audio_noise_cancellation_debug is True

    bad_env = tmp_path / ".bad.env"
    bad_env.write_text("AUDIO_NOISE_CANCELLATION_BACKEND=unknown_algo\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="AUDIO_NOISE_CANCELLATION_BACKEND"):
        load_settings(env_path=bad_env, require_api_keys=False, require_gemini=False, override_env=True)

    # A/B comparison utility preserves exact sample count, channel count, and rate.
    raw_pcm = to_int16_pcm(_make_modulated_speech(1.0, amplitude=0.1))
    orig_wav, den_wav, stats = compare_wav_files_ab(raw_pcm, out_dir=tmp_path / "ab")
    assert orig_wav.exists() and den_wav.exists()
    with wave.open(str(orig_wav), "rb") as w_a, wave.open(str(den_wav), "rb") as w_b:
        assert w_a.getframerate() == w_b.getframerate() == 16000
        assert w_a.getnchannels() == w_b.getnchannels() == 1
        assert w_a.getnframes() == w_b.getnframes() == 16000
    assert stats.chunks_processed == 10
