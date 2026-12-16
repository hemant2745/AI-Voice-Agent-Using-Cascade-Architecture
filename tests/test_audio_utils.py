"""Unit tests for audio conversion, resampling, and PCM validation utilities."""

from __future__ import annotations

import base64

import numpy as np
import pytest

from audio.audio_utils import (
    AudioValidationError,
    calculate_chunk_duration_ms,
    calculate_expected_bytes,
    calculate_expected_samples,
    calculate_pcm_rms,
    format_volume_meter,
    is_pcm_silent,
    pcm_to_base64,
    resample_pcm_int16,
    to_int16_pcm,
    validate_audio_config,
    validate_pcm_chunk,
)


def test_pcm_conversion_from_float32_and_int16() -> None:
    """Float32 and int16 arrays convert cleanly to little-endian signed 16-bit PCM."""
    float_samples = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    pcm_from_float = to_int16_pcm(float_samples)
    decoded_float = np.frombuffer(pcm_from_float, dtype="<i2")

    assert len(pcm_from_float) == 6
    assert decoded_float.tolist() == [-32767, 0, 32767]

    int_samples = np.array([-500, 0, 500], dtype=np.int16)
    pcm_from_int = to_int16_pcm(int_samples)
    assert np.frombuffer(pcm_from_int, dtype="<i2").tolist() == [-500, 0, 500]


def test_pcm_conversion_collapses_stereo_to_mono() -> None:
    """Multi-channel samples average cleanly into mono 16-bit PCM."""
    stereo = np.array([[1000, -1000], [2000, 2000]], dtype=np.int16)
    pcm_bytes = to_int16_pcm(stereo)
    decoded = np.frombuffer(pcm_bytes, dtype="<i2")
    assert decoded.tolist() == [0, 2000]


def test_expected_chunk_size_and_duration_calculations() -> None:
    """100 ms at 16000 Hz mono 16-bit equals 1600 samples and 3200 bytes."""
    assert calculate_expected_samples(16000, 100) == 1600
    assert calculate_expected_bytes(16000, channels=1, chunk_duration_ms=100) == 3200
    assert calculate_chunk_duration_ms(3200, sample_rate=16000, channels=1) == pytest.approx(100.0)


def test_validate_pcm_chunk_accepts_valid_and_rejects_bad_chunks() -> None:
    """Valid 100ms chunks pass; empty, unaligned, or oversized chunks fail."""
    valid_pcm = b"\x00\x00" * 1600
    validate_pcm_chunk(valid_pcm, sample_rate=16000, channels=1)

    with pytest.raises(AudioValidationError, match="empty"):
        validate_pcm_chunk(b"")

    with pytest.raises(AudioValidationError, match="aligned"):
        validate_pcm_chunk(b"\x00\x01\x02")

    oversized_pcm = b"\x00\x00" * 32000  # 2000 ms at 16 kHz
    with pytest.raises(AudioValidationError, match="exceeds maximum"):
        validate_pcm_chunk(oversized_pcm, sample_rate=16000, channels=1, max_duration_ms=1000.0)


@pytest.mark.parametrize("bad_rate", [0, -16000, 44100])
def test_validate_audio_config_rejects_invalid_sample_rates(bad_rate: int) -> None:
    """Unsupported sample rates raise AudioValidationError."""
    with pytest.raises(AudioValidationError):
        validate_audio_config(sample_rate=bad_rate, channels=1, chunk_duration_ms=100)


@pytest.mark.parametrize("bad_channels", [0, 2, -1])
def test_validate_audio_config_rejects_non_mono_channels(bad_channels: int) -> None:
    """Non-mono channel counts raise AudioValidationError."""
    with pytest.raises(AudioValidationError, match="Mono"):
        validate_audio_config(sample_rate=16000, channels=bad_channels, chunk_duration_ms=100)


def test_resample_pcm_int16_produces_expected_length() -> None:
    """Resampling 100 ms from 48000 Hz to 16000 Hz produces 1600 int16 samples."""
    orig = (np.sin(np.linspace(0, 2 * np.pi, 4800, endpoint=False)) * 10000).astype(
        np.int16
    )
    resampled = resample_pcm_int16(orig, orig_rate=48000, target_rate=16000)
    assert resampled.dtype == np.int16
    assert len(resampled) == 1600


def test_pcm_to_base64_round_trip() -> None:
    """Base64 encoding preserves raw PCM bytes cleanly."""
    raw = b"\x01\x02\x03\x04"
    encoded = pcm_to_base64(raw)
    assert isinstance(encoded, str)
    assert base64.b64decode(encoded) == raw


def test_pcm_rms_silence_and_volume_meter() -> None:
    """RMS, silence detection, and volume bar work for silent and active PCM."""
    silence_pcm = b"\x00\x00" * 1600
    rms_silent, peak_silent = calculate_pcm_rms(silence_pcm)
    assert rms_silent == 0.0
    assert peak_silent == 0
    assert is_pcm_silent(silence_pcm) is True

    active_samples = np.full(1600, 1500, dtype=np.int16)
    active_pcm = to_int16_pcm(active_samples)
    rms_active, peak_active = calculate_pcm_rms(active_pcm)
    assert rms_active == pytest.approx(1500.0)
    assert peak_active == 1500
    assert is_pcm_silent(active_pcm) is False

    meter = format_volume_meter(rms_active, max_rms=3000.0, width=10)
    assert meter.startswith("Microphone Level: ")
    assert "█" in meter
