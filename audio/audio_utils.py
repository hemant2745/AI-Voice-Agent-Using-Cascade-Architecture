"""Pure audio conversion, resampling, and validation utilities for 16-bit PCM."""

from __future__ import annotations

import base64
from collections.abc import Collection

import numpy as np

PCM_SAMPLE_WIDTH_BYTES = 2
SUPPORTED_REALTIME_SAMPLE_RATES = frozenset({8000, 16000})


class AudioValidationError(ValueError):
    """Raised when audio configuration or PCM chunk parameters are invalid."""


def validate_audio_config(
    sample_rate: int,
    channels: int,
    chunk_duration_ms: int,
    *,
    allowed_sample_rates: Collection[int] | None = SUPPORTED_REALTIME_SAMPLE_RATES,
) -> None:
    """Validate audio stream parameters for mono 16-bit PCM capture."""
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise AudioValidationError(
            f"Invalid sample_rate '{sample_rate}'. Must be a positive integer."
        )
    if allowed_sample_rates is not None and sample_rate not in allowed_sample_rates:
        allowed = ", ".join(str(rate) for rate in sorted(allowed_sample_rates))
        raise AudioValidationError(
            f"Unsupported sample_rate '{sample_rate}' Hz. Supported rates: {allowed} Hz."
        )

    if not isinstance(channels, int) or channels != 1:
        raise AudioValidationError(
            f"Invalid channels '{channels}'. Mono audio (channels=1) is required."
        )

    if not isinstance(chunk_duration_ms, int) or not (20 <= chunk_duration_ms <= 500):
        raise AudioValidationError(
            f"Invalid chunk_duration_ms '{chunk_duration_ms}'. Must be between 20 and 500 ms."
        )


def calculate_expected_samples(sample_rate: int, chunk_duration_ms: int) -> int:
    """Calculate the expected number of samples per mono chunk."""
    if sample_rate <= 0:
        raise AudioValidationError("sample_rate must be > 0.")
    if chunk_duration_ms <= 0:
        raise AudioValidationError("chunk_duration_ms must be > 0.")
    return (sample_rate * chunk_duration_ms) // 1000


def calculate_expected_bytes(
    sample_rate: int,
    channels: int = 1,
    chunk_duration_ms: int = 100,
    sample_width_bytes: int = PCM_SAMPLE_WIDTH_BYTES,
) -> int:
    """Calculate expected PCM byte size for a given chunk duration."""
    if channels <= 0 or sample_width_bytes <= 0:
        raise AudioValidationError("channels and sample_width_bytes must be > 0.")
    samples = calculate_expected_samples(sample_rate, chunk_duration_ms)
    return samples * channels * sample_width_bytes


def calculate_chunk_duration_ms(
    num_bytes: int,
    sample_rate: int,
    channels: int = 1,
    sample_width_bytes: int = PCM_SAMPLE_WIDTH_BYTES,
) -> float:
    """Calculate the duration in milliseconds of a PCM byte buffer."""
    if num_bytes < 0:
        raise AudioValidationError("num_bytes cannot be negative.")
    if sample_rate <= 0 or channels <= 0 or sample_width_bytes <= 0:
        raise AudioValidationError(
            "sample_rate, channels, and sample_width_bytes must be > 0."
        )
    bytes_per_second = sample_rate * channels * sample_width_bytes
    return (num_bytes / bytes_per_second) * 1000.0


def validate_pcm_chunk(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    max_duration_ms: float = 1000.0,
) -> None:
    """Validate that a raw PCM chunk is non-empty, aligned, and within frame limits."""
    if not pcm_bytes:
        raise AudioValidationError("PCM chunk must not be empty.")
    frame_size = channels * PCM_SAMPLE_WIDTH_BYTES
    if len(pcm_bytes) % frame_size != 0:
        raise AudioValidationError(
            f"PCM chunk byte length ({len(pcm_bytes)}) is not aligned to {frame_size}-byte frames."
        )
    duration_ms = calculate_chunk_duration_ms(
        len(pcm_bytes), sample_rate=sample_rate, channels=channels
    )
    if duration_ms > max_duration_ms:
        raise AudioValidationError(
            f"PCM chunk duration ({duration_ms:.1f} ms) exceeds maximum allowed ({max_duration_ms:.1f} ms)."
        )


def _to_mono_array(samples: np.ndarray) -> np.ndarray:
    """Collapse multi-channel samples to 1D mono while preserving sample scale."""
    arr = np.asarray(samples)
    if arr.ndim == 0:
        raise AudioValidationError("Audio sample array cannot be 0-dimensional.")
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            return arr[:, 0]
        averaged = np.mean(arr.astype(np.float64), axis=1)
        if np.issubdtype(arr.dtype, np.integer):
            return np.round(averaged).astype(arr.dtype)
        return averaged
    raise AudioValidationError(f"Unsupported audio array dimensions: {arr.ndim}.")


def _array_to_int16(samples: np.ndarray) -> np.ndarray:
    """Convert a 1D numeric audio array to signed 16-bit integer samples."""
    mono = _to_mono_array(samples)
    if mono.size == 0:
        raise AudioValidationError("Audio sample array must not be empty.")

    if mono.dtype == np.int16:
        return mono
    if np.issubdtype(mono.dtype, np.floating):
        clipped = np.clip(mono, -1.0, 1.0)
        return np.round(clipped * 32767.0).astype(np.int16)
    if mono.dtype == np.int32:
        return (mono >> 16).astype(np.int16)
    if np.issubdtype(mono.dtype, np.integer):
        return np.clip(mono, -32768, 32767).astype(np.int16)

    raise AudioValidationError(f"Unsupported audio sample dtype: {mono.dtype}.")


def resample_pcm_int16(
    samples: np.ndarray, orig_rate: int, target_rate: int
) -> np.ndarray:
    """Resample 1D int16 audio samples from `orig_rate` to `target_rate`."""
    if orig_rate <= 0 or target_rate <= 0:
        raise AudioValidationError("Sample rates for resampling must be > 0.")
    int16_samples = _array_to_int16(samples)
    if orig_rate == target_rate:
        return int16_samples

    target_count = max(1, int(round(len(int16_samples) * target_rate / orig_rate)))
    orig_positions = np.linspace(0.0, 1.0, num=len(int16_samples), endpoint=False)
    target_positions = np.linspace(0.0, 1.0, num=target_count, endpoint=False)
    interpolated = np.interp(
        target_positions, orig_positions, int16_samples.astype(np.float64)
    )
    return np.clip(np.round(interpolated), -32768, 32767).astype(np.int16)


def to_int16_pcm(
    samples: np.ndarray,
    *,
    orig_sample_rate: int | None = None,
    target_sample_rate: int | None = None,
) -> bytes:
    """Convert audio samples to little-endian signed 16-bit mono PCM bytes."""
    int16_samples = _array_to_int16(samples)
    if (
        orig_sample_rate is not None
        and target_sample_rate is not None
        and orig_sample_rate != target_sample_rate
    ):
        int16_samples = resample_pcm_int16(
            int16_samples, orig_rate=orig_sample_rate, target_rate=target_sample_rate
        )
    return np.ascontiguousarray(int16_samples, dtype="<i2").tobytes()


def pcm_to_base64(pcm_bytes: bytes) -> str:
    """Encode raw PCM bytes to an ASCII Base64 string for Sarvam WebSocket input."""
    if not pcm_bytes:
        raise AudioValidationError("Cannot Base64-encode an empty PCM buffer.")
    return base64.b64encode(pcm_bytes).decode("ascii")


def calculate_pcm_rms(pcm_bytes: bytes) -> tuple[float, int]:
    """Compute RMS energy and peak absolute amplitude for 16-bit signed PCM bytes."""
    if not pcm_bytes:
        raise AudioValidationError("Cannot compute RMS for an empty PCM buffer.")
    if len(pcm_bytes) % PCM_SAMPLE_WIDTH_BYTES != 0:
        raise AudioValidationError("PCM buffer length must be a multiple of 2 bytes.")
    samples = np.frombuffer(pcm_bytes, dtype="<i2")
    if samples.size == 0:
        return 0.0, 0
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    peak = int(np.max(np.abs(samples.astype(np.int32))))
    return rms, peak


def is_pcm_silent(pcm_bytes: bytes, *, rms_threshold: float = 15.0) -> bool:
    """Return True if the 16-bit PCM chunk RMS falls below the silence threshold."""
    rms, _ = calculate_pcm_rms(pcm_bytes)
    return rms < rms_threshold


def format_volume_meter(
    rms: float, *, max_rms: float = 3500.0, width: int = 16
) -> str:
    """Render a compact terminal microphone volume bar from an RMS value."""
    if width <= 0:
        raise AudioValidationError("Volume meter width must be > 0.")
    ratio = 0.0 if max_rms <= 0 else min(1.0, max(0.0, rms / max_rms))
    filled = int(round(ratio * width))
    bar = "█" * filled + "░" * (width - filled)
    return f"Microphone Level: {bar}"
