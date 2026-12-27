"""Real-time microphone noise cancellation before VAD, barge-in, and Sarvam STT."""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from audio.audio_utils import PCM_SAMPLE_WIDTH_BYTES

logger = logging.getLogger("college_vidya_agent.noise_cancellation")

DEFAULT_NOISE_CANCELLATION_BACKEND = "webrtc"
DEFAULT_NOISE_CANCELLATION_STRENGTH = "balanced"

VALID_NOISE_CANCELLATION_BACKENDS: frozenset[str] = frozenset({"webrtc"})
VALID_NOISE_CANCELLATION_STRENGTHS: frozenset[str] = frozenset(
    {"minimal", "low", "gentle", "moderate", "balanced", "high", "aggressive", "very_high"}
)

_BACKEND_ALIASES: dict[str, str] = {
    "webrtc": "webrtc",
    "webrtc_apm": "webrtc",
    "pywebrtc": "webrtc",
    "pywebrtc-audio": "webrtc",
}

_STRENGTH_TO_WEBRTC_LEVEL: dict[str, int] = {
    "minimal": 0,     # ~6 dB
    "low": 1,         # ~12 dB
    "gentle": 1,      # ~12 dB
    "moderate": 1,    # ~12 dB
    "balanced": 2,    # ~18 dB (effective against fan/AC/keyboard while preserving soft endings)
    "high": 2,        # ~18 dB
    "aggressive": 3,  # ~21 dB
    "very_high": 3,   # ~21 dB
}


class NoiseCancellationError(RuntimeError):
    """Raised when noise cancellation fails initialization or processing in fail-closed mode."""


def normalize_noise_cancellation_backend(backend: str | None) -> str:
    """Normalize backend identifier aliases to canonical backend names."""
    raw = (backend or DEFAULT_NOISE_CANCELLATION_BACKEND).strip().lower()
    return _BACKEND_ALIASES.get(raw, raw)


def resolve_webrtc_ns_level(strength: str | None) -> int:
    """Map configured strength preset string to WebRTC NS level (0-3)."""
    cleaned = (strength or DEFAULT_NOISE_CANCELLATION_STRENGTH).strip().lower()
    if cleaned not in _STRENGTH_TO_WEBRTC_LEVEL:
        allowed = ", ".join(sorted(VALID_NOISE_CANCELLATION_STRENGTHS))
        raise NoiseCancellationError(
            f"Unsupported AUDIO_NOISE_CANCELLATION_STRENGTH '{strength}'. Supported values: {allowed}."
        )
    return _STRENGTH_TO_WEBRTC_LEVEL[cleaned]


def _pcm16_bytes_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert little-endian int16 mono PCM bytes to float32 in [-1.0, 1.0)."""
    samples_i16 = np.frombuffer(pcm_bytes, dtype="<i2")
    return samples_i16.astype(np.float32) * np.float32(1.0 / 32768.0)


def _float32_to_pcm16_bytes(samples: np.ndarray) -> tuple[bytes, int]:
    """Safely clip float32 audio in [-1.0, 1.0] and convert to little-endian int16 PCM."""
    if samples.size == 0:
        return b"", 0
    clipped_mask = (samples > 1.0) | (samples < -1.0)
    clip_count = int(np.count_nonzero(clipped_mask))
    safe = np.clip(samples, -1.0, 1.0)
    scaled = np.rint(safe * np.float32(32767.0))
    pcm_i16 = np.clip(scaled, -32768.0, 32767.0).astype("<i2", copy=False)
    return np.ascontiguousarray(pcm_i16, dtype="<i2").tobytes(), clip_count


@dataclass(frozen=True)
class NoiseCancellationConfig:
    """Configuration for real-time microphone noise cancellation."""

    enabled: bool = True
    backend: str = DEFAULT_NOISE_CANCELLATION_BACKEND
    strength: str = DEFAULT_NOISE_CANCELLATION_STRENGTH
    sample_rate: int = 16000
    channels: int = 1
    fail_open: bool = True
    debug: bool = False
    high_pass_filter: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.sample_rate, int) or self.sample_rate < 8000:
            raise NoiseCancellationError(
                f"Invalid sample_rate '{self.sample_rate}'. Must be >= 8000 Hz."
            )
        if self.sample_rate % 100 != 0:
            raise NoiseCancellationError(
                f"Invalid sample_rate '{self.sample_rate}'. Must produce integer 10 ms frames."
            )
        if self.channels != 1:
            raise NoiseCancellationError(
                f"Invalid channels '{self.channels}'. Mono (channels=1) is required."
            )
        canonical_backend = normalize_noise_cancellation_backend(self.backend)
        object.__setattr__(self, "backend", canonical_backend)
        resolve_webrtc_ns_level(self.strength)

    @property
    def frame_samples(self) -> int:
        """Number of mono samples per 10 ms frame (160 at 16 kHz)."""
        return self.sample_rate // 100


@dataclass(frozen=True)
class NoiseCancellationStats:
    """Runtime telemetry snapshot for microphone noise cancellation."""

    enabled: bool
    active_backend: str
    strength: str
    degraded_passthrough: bool
    chunks_processed: int
    frames_processed: int
    buffered_tail_samples: int
    errors: int
    fallback_passthrough_chunks: int
    clipping_events: int
    init_time_ms: float
    mean_process_ms: float
    p50_process_ms: float
    p95_process_ms: float
    max_process_ms: float
    last_speech_probability: float | None


class NoiseCancellationBackend(Protocol):
    """Adapter interface for real-time 10 ms frame noise-cancellation engines."""

    backend_name: str
    frame_samples: int

    @property
    def last_speech_probability(self) -> float | None: ...

    def process_frames(self, float_frames: np.ndarray) -> np.ndarray: ...

    def reset(self) -> None: ...

    def close(self) -> None: ...


class WebRTCAPMBackend:
    """WebRTC AudioProcessing backend via `pywebrtc_audio.AudioProcessor` (native 16 kHz, 10 ms)."""

    backend_name = "webrtc"

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        ns_level: int = 2,
        high_pass_filter: bool = True,
        processor_factory: Callable[..., Any] | None = None,
    ) -> None:
        if sample_rate <= 0 or sample_rate % 100 != 0:
            raise NoiseCancellationError(
                f"WebRTCAPMBackend requires sample_rate divisible by 100 (got {sample_rate})."
            )
        if channels != 1:
            raise NoiseCancellationError(
                f"WebRTCAPMBackend supports mono audio only (got channels={channels})."
            )
        if not (0 <= ns_level <= 3):
            raise NoiseCancellationError(
                f"WebRTCAPMBackend ns_level must be in [0, 3] (got {ns_level})."
            )

        self.sample_rate = sample_rate
        self.channels = channels
        self.ns_level = ns_level
        self.frame_samples = sample_rate // 100
        self._last_speech_probability: float | None = None

        try:
            if processor_factory is None:
                from pywebrtc_audio import AudioProcessor as _WebRTCAudioProcessor

                processor_factory = _WebRTCAudioProcessor
            # Genuine AEC requires a time-aligned far-end render signal on the same clock;
            # independent sounddevice streams lack hardware loopback sync, so keep AEC off here
            # and preserve existing half-duplex suppression rather than faking AEC.
            self._processor = processor_factory(
                sample_rate=sample_rate,
                num_channels=channels,
                echo_cancellation=False,
                noise_suppression=True,
                high_pass_filter=high_pass_filter,
                auto_gain_control=False,
                ns_level=ns_level,
            )
        except Exception as exc:  # noqa: BLE001
            raise NoiseCancellationError(
                f"Failed to initialize WebRTC AudioProcessor (rate={sample_rate}, ns_level={ns_level}): {exc}"
            ) from exc

    @property
    def last_speech_probability(self) -> float | None:
        """Latest spectral speech probability reported by WebRTC NS (0.0-1.0)."""
        return self._last_speech_probability

    def process_frames(self, float_frames: np.ndarray) -> np.ndarray:
        """Process 1D contiguous float32 audio sized to exact 10 ms frame multiples."""
        if float_frames.ndim != 1:
            raise NoiseCancellationError(
                f"Expected 1D mono frame array, got ndim={float_frames.ndim}."
            )
        if float_frames.size == 0:
            return float_frames
        if float_frames.size % self.frame_samples != 0:
            raise NoiseCancellationError(
                f"Sample count ({float_frames.size}) must be a multiple of frame_samples ({self.frame_samples})."
            )

        contiguous = np.ascontiguousarray(float_frames, dtype=np.float32)
        processed = self._processor.process(contiguous)
        out = np.asarray(processed, dtype=np.float32).reshape(-1)
        if out.size != contiguous.size:
            raise NoiseCancellationError(
                f"WebRTC processor returned unexpected sample count ({out.size} != {contiguous.size})."
            )
        prob = getattr(self._processor, "speech_probability", None)
        if isinstance(prob, (int, float)) and not isinstance(prob, bool):
            self._last_speech_probability = max(0.0, min(1.0, float(prob)))
        return out

    def reset(self) -> None:
        """Reset internal WebRTC filter and noise estimation state."""
        reset_fn = getattr(self._processor, "reset", None)
        if callable(reset_fn):
            reset_fn()
        self._last_speech_probability = None

    def close(self) -> None:
        """Reset and release reference to underlying native processor."""
        self.reset()


def _create_backend(
    config: NoiseCancellationConfig,
    backend_factory: Callable[[NoiseCancellationConfig], NoiseCancellationBackend] | None = None,
) -> NoiseCancellationBackend:
    """Instantiate configured noise-cancellation backend once."""
    if backend_factory is not None:
        return backend_factory(config)
    if config.backend in VALID_NOISE_CANCELLATION_BACKENDS:
        return WebRTCAPMBackend(
            sample_rate=config.sample_rate,
            channels=config.channels,
            ns_level=resolve_webrtc_ns_level(config.strength),
            high_pass_filter=config.high_pass_filter,
        )
    allowed = ", ".join(sorted(VALID_NOISE_CANCELLATION_BACKENDS))
    raise NoiseCancellationError(
        f"Unsupported AUDIO_NOISE_CANCELLATION_BACKEND '{config.backend}'. Supported: {allowed}."
    )


class RealtimeNoiseCanceller:
    """Stateful streaming PCM noise canceller with 10 ms framing and fail-open recovery."""

    def __init__(
        self,
        config: NoiseCancellationConfig | None = None,
        *,
        backend_factory: Callable[[NoiseCancellationConfig], NoiseCancellationBackend] | None = None,
    ) -> None:
        self._config = config or NoiseCancellationConfig()
        self._backend_factory = backend_factory
        self._backend: NoiseCancellationBackend | None = None
        self._degraded_passthrough = False
        self._init_time_ms = 0.0
        self._residue = np.empty(0, dtype=np.float32)

        self._chunks_processed = 0
        self._frames_processed = 0
        self._errors = 0
        self._fallback_passthrough_chunks = 0
        self._clipping_events = 0
        self._latencies_ms: deque[float] = deque(maxlen=1000)

        if self._config.enabled:
            self._initialize_backend()

    def _initialize_backend(self) -> None:
        t0 = time.perf_counter()
        try:
            self._backend = _create_backend(self._config, self._backend_factory)
            self._degraded_passthrough = False
            self._init_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.info(
                "Initialized real-time noise cancellation (backend=%s, strength=%s, rate=%d Hz, frame=%d samples, init=%.2f ms, fail_open=%s).",
                self._backend.backend_name,
                self._config.strength,
                self._config.sample_rate,
                self._backend.frame_samples,
                self._init_time_ms,
                self._config.fail_open,
            )
        except Exception as exc:  # noqa: BLE001
            self._init_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._backend = None
            self._errors += 1
            if not self._config.fail_open:
                raise NoiseCancellationError(
                    f"Noise cancellation initialization failed (fail_open=False): {exc}"
                ) from exc
            self._degraded_passthrough = True
            logger.error(
                "Noise cancellation initialization failed; falling back to clean PCM passthrough (fail_open=True): %s",
                exc,
            )

    @property
    def config(self) -> NoiseCancellationConfig:
        """Active noise-cancellation configuration."""
        return self._config

    @property
    def enabled(self) -> bool:
        """True when noise cancellation is configured ON."""
        return self._config.enabled

    @property
    def degraded_passthrough(self) -> bool:
        """True if initialization failed in fail-open mode."""
        return self._degraded_passthrough

    @property
    def stats(self) -> NoiseCancellationStats:
        """Snapshot of runtime counts and measured per-chunk processing latency."""
        if self._latencies_ms:
            arr = np.fromiter(self._latencies_ms, dtype=np.float64)
            mean_ms = float(np.mean(arr))
            p50_ms = float(np.percentile(arr, 50))
            p95_ms = float(np.percentile(arr, 95))
            max_ms = float(np.max(arr))
        else:
            mean_ms = p50_ms = p95_ms = max_ms = 0.0
        return NoiseCancellationStats(
            enabled=self._config.enabled,
            active_backend=(
                self._backend.backend_name if self._backend is not None else "passthrough"
            ),
            strength=self._config.strength,
            degraded_passthrough=self._degraded_passthrough,
            chunks_processed=self._chunks_processed,
            frames_processed=self._frames_processed,
            buffered_tail_samples=int(self._residue.size),
            errors=self._errors,
            fallback_passthrough_chunks=self._fallback_passthrough_chunks,
            clipping_events=self._clipping_events,
            init_time_ms=self._init_time_ms,
            mean_process_ms=round(mean_ms, 3),
            p50_process_ms=round(p50_ms, 3),
            p95_process_ms=round(p95_ms, 3),
            max_process_ms=round(max_ms, 3),
            last_speech_probability=(
                self._backend.last_speech_probability if self._backend is not None else None
            ),
        )

    def _validate_pcm_input(self, pcm_bytes: bytes) -> None:
        if len(pcm_bytes) % PCM_SAMPLE_WIDTH_BYTES != 0:
            raise NoiseCancellationError(
                f"PCM chunk byte length ({len(pcm_bytes)}) is not 16-bit frame aligned."
            )

    def process_pcm_chunk(self, pcm_bytes: bytes) -> bytes:
        """Process one 16-bit mono PCM chunk, buffering any incomplete <10 ms tail."""
        if not pcm_bytes:
            return b""
        self._validate_pcm_input(pcm_bytes)

        if not self._config.enabled:
            return pcm_bytes

        if self._degraded_passthrough or self._backend is None:
            self._fallback_passthrough_chunks += 1
            return pcm_bytes

        t0 = time.perf_counter()
        float_in = _pcm16_bytes_to_float32(pcm_bytes)
        if self._residue.size > 0:
            combined = np.concatenate((self._residue, float_in))
        else:
            combined = float_in

        frame_samples = self._backend.frame_samples
        complete_samples = (combined.size // frame_samples) * frame_samples
        tail_samples = combined.size - complete_samples
        self._residue = (
            np.array(combined[complete_samples:], copy=True, dtype=np.float32)
            if tail_samples > 0
            else np.empty(0, dtype=np.float32)
        )
        if complete_samples == 0:
            return b""

        complete_float = np.ascontiguousarray(combined[:complete_samples], dtype=np.float32)
        try:
            enhanced_float = self._backend.process_frames(complete_float)
            if not np.all(np.isfinite(enhanced_float)):
                raise NoiseCancellationError("Noise canceller produced non-finite samples.")
            out_bytes, clip_count = _float32_to_pcm16_bytes(enhanced_float)
            self._clipping_events += clip_count
            self._chunks_processed += 1
            self._frames_processed += complete_samples // frame_samples
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._latencies_ms.append(elapsed_ms)

            if self._config.debug and (
                self._chunks_processed <= 3 or self._chunks_processed % 25 == 0
            ):
                in_rms = float(np.sqrt(np.mean((complete_float * 32767.0) ** 2)))
                out_rms = float(np.sqrt(np.mean((enhanced_float * 32767.0) ** 2)))
                logger.debug(
                    "NC debug chunk=%d frames=%d in_rms=%.1f out_rms=%.1f speech_prob=%s proc=%.3f ms tail=%d",
                    self._chunks_processed,
                    complete_samples // frame_samples,
                    in_rms,
                    out_rms,
                    self._backend.last_speech_probability,
                    elapsed_ms,
                    int(self._residue.size),
                )
            return out_bytes
        except Exception as exc:  # noqa: BLE001
            self._errors += 1
            if not self._config.fail_open:
                logger.error("Noise cancellation chunk processing failed (fail_open=False): %s", exc)
                if isinstance(exc, NoiseCancellationError):
                    raise
                raise NoiseCancellationError(
                    f"Noise cancellation processing failed: {exc}"
                ) from exc

            self._fallback_passthrough_chunks += 1
            if self._errors == 1 or self._errors % 25 == 0:
                logger.warning(
                    "Noise cancellation error #%d; passing validated uncorrupted PCM through (fail_open=True): %s",
                    self._errors,
                    exc,
                )
            passthrough_bytes, _ = _float32_to_pcm16_bytes(complete_float)
            return passthrough_bytes

    def flush(self) -> bytes:
        """Emit and clear any buffered incomplete tail samples without dropping audio."""
        if self._residue.size == 0:
            return b""
        tail = self._residue
        self._residue = np.empty(0, dtype=np.float32)

        if not self._config.enabled or self._degraded_passthrough or self._backend is None:
            out_bytes, _ = _float32_to_pcm16_bytes(tail)
            return out_bytes

        frame_samples = self._backend.frame_samples
        pad_len = (frame_samples - (tail.size % frame_samples)) % frame_samples
        padded = (
            np.concatenate((tail, np.zeros(pad_len, dtype=np.float32)))
            if pad_len > 0
            else tail
        )
        try:
            enhanced = self._backend.process_frames(np.ascontiguousarray(padded, dtype=np.float32))
            if not np.all(np.isfinite(enhanced)):
                raise NoiseCancellationError("Noise canceller flush produced non-finite samples.")
            trimmed = enhanced[: tail.size]
            out_bytes, clip_count = _float32_to_pcm16_bytes(trimmed)
            self._clipping_events += clip_count
            return out_bytes
        except Exception as exc:  # noqa: BLE001
            self._errors += 1
            if not self._config.fail_open:
                if isinstance(exc, NoiseCancellationError):
                    raise
                raise NoiseCancellationError(f"Noise cancellation flush failed: {exc}") from exc
            self._fallback_passthrough_chunks += 1
            out_bytes, _ = _float32_to_pcm16_bytes(tail)
            return out_bytes

    def reset(self) -> None:
        """Reset buffered frame residue and backend filter state cleanly."""
        self._residue = np.empty(0, dtype=np.float32)
        if self._backend is not None:
            try:
                self._backend.reset()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to reset noise cancellation backend: %s", exc)

    def close(self) -> None:
        """Clear residual buffers and close backend resources."""
        self._residue = np.empty(0, dtype=np.float32)
        if self._backend is not None:
            try:
                self._backend.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to close noise cancellation backend: %s", exc)


def build_noise_canceller_from_settings(settings: Any) -> RealtimeNoiseCanceller:
    """Construct a `RealtimeNoiseCanceller` from validated application `Settings`."""
    config = NoiseCancellationConfig(
        enabled=bool(getattr(settings, "audio_noise_cancellation_enabled", True)),
        backend=str(getattr(settings, "audio_noise_cancellation_backend", DEFAULT_NOISE_CANCELLATION_BACKEND)),
        strength=str(getattr(settings, "audio_noise_cancellation_strength", DEFAULT_NOISE_CANCELLATION_STRENGTH)),
        sample_rate=int(getattr(settings, "audio_sample_rate", 16000)),
        channels=int(getattr(settings, "audio_channels", 1)),
        fail_open=bool(getattr(settings, "audio_noise_cancellation_fail_open", True)),
        debug=bool(getattr(settings, "audio_noise_cancellation_debug", False)),
    )
    return RealtimeNoiseCanceller(config)
