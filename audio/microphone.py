"""Real-time microphone capture using sounddevice and bounded asyncio queues."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import sys
import uuid
from ctypes import POINTER, Structure, c_float, c_int, c_uint, c_void_p
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import sounddevice as sd  # type: ignore[import-untyped]

    _SOUNDDEVICE_IMPORT_ERROR: Exception | None = None
except (ImportError, OSError) as exc:  # pragma: no cover - headless Linux without PortAudio
    sd = None  # type: ignore[assignment]
    _SOUNDDEVICE_IMPORT_ERROR = exc

from audio.audio_utils import (
    calculate_expected_samples,
    calculate_pcm_rms,
    to_int16_pcm,
    validate_audio_config,
)

logger = logging.getLogger("college_vidya_agent.microphone")


class MicrophoneError(RuntimeError):
    """Base exception for microphone initialization and streaming errors."""


class MicrophoneDeviceNotFoundError(MicrophoneError):
    """Raised when no usable microphone or requested device index is found."""


class MicrophoneStreamError(MicrophoneError):
    """Raised when the active microphone stream disconnects or fails."""


def _require_sounddevice() -> Any:
    if sd is None:
        detail = f": {_SOUNDDEVICE_IMPORT_ERROR}" if _SOUNDDEVICE_IMPORT_ERROR else ""
        raise MicrophoneError(
            f"Local microphone capture requires 'sounddevice' and PortAudio{detail}."
        )
    return sd


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Metadata describing an available audio input device."""

    index: int
    name: str
    max_input_channels: int
    default_samplerate: int
    is_default: bool = False


def list_input_devices() -> list[AudioDeviceInfo]:
    """Return all available audio devices capable of microphone input."""
    sd_mod = _require_sounddevice()
    try:
        devices = sd_mod.query_devices()
        default_input_idx = sd_mod.default.device[0] if sd_mod.default.device else None
    except sd_mod.PortAudioError as exc:
        raise MicrophoneError(f"Failed to query audio devices: {exc}") from exc

    input_devices: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(devices):
        max_channels = int(dev.get("max_input_channels", 0))
        if max_channels > 0:
            input_devices.append(
                AudioDeviceInfo(
                    index=idx,
                    name=str(dev.get("name", f"Device {idx}")),
                    max_input_channels=max_channels,
                    default_samplerate=int(round(float(dev.get("default_samplerate", 16000)))),
                    is_default=(idx == default_input_idx),
                )
            )
    return input_devices


def format_input_devices(devices: list[AudioDeviceInfo] | None = None) -> str:
    """Format available input devices as a readable table."""
    resolved = list_input_devices() if devices is None else devices
    if not resolved:
        return "No microphone input devices detected."

    lines = ["Available microphone input devices:"]
    for dev in resolved:
        marker = " (default)" if dev.is_default else ""
        lines.append(
            f"  [{dev.index}] {dev.name}{marker} "
            f"- channels: {dev.max_input_channels}, default rate: {dev.default_samplerate} Hz"
        )
    return "\n".join(lines)


def _classify_portaudio_error(exc: Exception, context: str) -> MicrophoneError:
    """Translate PortAudio exceptions into clear, user-actionable errors."""
    msg = str(exc)
    lowered = msg.lower()
    if "permission" in lowered or "denied" in lowered or "access" in lowered:
        return MicrophoneError(
            f"{context}: Microphone permission denied. Check Windows microphone privacy settings."
        )
    if "busy" in lowered or "in use" in lowered or "unavailable" in lowered:
        return MicrophoneError(
            f"{context}: Microphone device is busy or unavailable in another application."
        )
    if "sample rate" in lowered or "invalid sample rate" in lowered:
        return MicrophoneError(
            f"{context}: Unsupported microphone sample rate ({msg})."
        )
    return MicrophoneError(f"{context}: {msg}")


class _ComGuid(Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


def _make_guid(guid_str: str) -> _ComGuid:
    parsed = uuid.UUID(guid_str)
    return _ComGuid(
        parsed.time_low,
        parsed.time_mid,
        parsed.time_hi_version,
        (ctypes.c_ubyte * 8).from_buffer_copy(parsed.bytes[8:]),
    )


def get_windows_mic_mute_state() -> tuple[float, bool] | None:
    """Query Windows CoreAudio default capture device volume (%) and mute state.

    Returns None on non-Windows platforms or if CoreAudio cannot be queried.
    """
    if sys.platform != "win32":
        return None
    try:
        ole32 = ctypes.OleDLL("ole32")
        ole32.CoInitialize(None)
        clsid_enum = _make_guid("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
        iid_enum = _make_guid("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
        iid_vol = _make_guid("{5CDF2C82-841E-4546-9722-0CF74078229A}")

        def _vtbl_call(obj: c_void_p, idx: int, restype: Any, *argtypes: Any) -> Any:
            vtbl = ctypes.cast(
                ctypes.cast(obj, POINTER(c_void_p))[0], POINTER(c_void_p)
            )
            return ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)(vtbl[idx])

        enumerator = c_void_p()
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid_enum),
            None,
            0x17,  # CLSCTX_ALL
            ctypes.byref(iid_enum),
            ctypes.byref(enumerator),
        )
        if hr != 0 or not enumerator:
            return None

        get_default = _vtbl_call(
            enumerator, 4, ctypes.c_long, c_int, c_int, POINTER(c_void_p)
        )
        endpoint = c_void_p()
        if get_default(enumerator, 1, 1, ctypes.byref(endpoint)) != 0 or not endpoint:
            return None

        activate = _vtbl_call(
            endpoint, 3, ctypes.c_long, POINTER(_ComGuid), c_uint, c_void_p, POINTER(c_void_p)
        )
        vol = c_void_p()
        if activate(endpoint, ctypes.byref(iid_vol), 0x17, None, ctypes.byref(vol)) != 0 or not vol:
            return None

        get_scalar = _vtbl_call(vol, 9, ctypes.c_long, POINTER(c_float))
        get_mute = _vtbl_call(vol, 15, ctypes.c_long, POINTER(c_int))
        level = c_float()
        muted = c_int()
        get_scalar(vol, ctypes.byref(level))
        get_mute(vol, ctypes.byref(muted))
        return round(float(level.value) * 100.0, 1), bool(muted.value)
    except Exception as exc:  # noqa: BLE001 - best-effort OS diagnostic
        logger.debug("Unable to query Windows CoreAudio mic state: %s", exc)
        return None


class MicrophoneInput:
    """Continuous mono 16-bit PCM microphone stream feeding an asyncio queue."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_duration_ms: int = 100,
        device_index: int | None = None,
        max_queue_size: int = 50,
    ) -> None:
        validate_audio_config(sample_rate, channels, chunk_duration_ms)
        if max_queue_size <= 0:
            raise ValueError("max_queue_size must be > 0.")

        self.target_sample_rate = sample_rate
        self.channels = channels
        self.chunk_duration_ms = chunk_duration_ms
        self.configured_device_index = device_index
        self.max_queue_size = max_queue_size

        self._device: AudioDeviceInfo | None = None
        self._capture_sample_rate: int = sample_rate
        self._capture_channels: int = channels
        self._stream: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[bytes | None] | None = None
        self._overflow_count = 0
        self._last_logged_overflow_count = 0
        self._dropped_chunk_count = 0
        self._callback_count = 0
        self._frames_captured = 0
        self._chunks_produced = 0
        self._last_rms = 0.0
        self._last_peak = 0
        self._stream_error: str | None = None
        self._closed = False

    @property
    def device_info(self) -> AudioDeviceInfo | None:
        """Selected input device metadata once resolved."""
        return self._device

    @property
    def device_name(self) -> str:
        """Human-readable name of the selected input device."""
        return self._device.name if self._device is not None else "Laptop Microphone"

    @property
    def capture_sample_rate(self) -> int:
        """Actual hardware capture rate (may differ from target if resampling)."""
        return self._capture_sample_rate

    @property
    def capture_channels(self) -> int:
        """Actual hardware channel count opened on the input device."""
        return self._capture_channels

    @property
    def needs_resampling(self) -> bool:
        """True when hardware capture rate differs from Sarvam target rate."""
        return self._capture_sample_rate != self.target_sample_rate

    @property
    def overflow_count(self) -> int:
        """Total PortAudio input overflow events seen during this session."""
        return self._overflow_count

    @property
    def dropped_chunk_count(self) -> int:
        """Number of oldest queued chunks dropped due to consumer backpressure."""
        return self._dropped_chunk_count

    @property
    def callback_count(self) -> int:
        """Total number of audio callback invocations in the current session."""
        return self._callback_count

    @property
    def frames_captured(self) -> int:
        """Total number of audio frames received from PortAudio."""
        return self._frames_captured

    @property
    def chunks_produced(self) -> int:
        """Total number of PCM chunks enqueued for streaming."""
        return self._chunks_produced

    @property
    def last_rms(self) -> float:
        """RMS level of the most recently captured PCM chunk."""
        return self._last_rms

    @property
    def last_peak(self) -> int:
        """Peak amplitude (0..32768) of the most recently captured PCM chunk."""
        return self._last_peak

    @property
    def queue_size(self) -> int:
        """Current number of buffered chunks waiting in the asyncio queue."""
        return self._queue.qsize() if self._queue is not None else 0

    @property
    def is_active(self) -> bool:
        """Whether the underlying sounddevice stream is open and active."""
        return bool(self._stream is not None and getattr(self._stream, "active", False))

    @property
    def stream_error(self) -> str | None:
        """Captured stream error message, if any."""
        return self._stream_error

    def resolve_device(self) -> AudioDeviceInfo:
        """Select and validate the microphone device and supported capture sample rate."""
        devices = list_input_devices()
        if not devices:
            raise MicrophoneDeviceNotFoundError(
                "No microphone detected. Connect a microphone and verify Windows audio settings."
            )

        selected: AudioDeviceInfo | None = None
        if self.configured_device_index is not None:
            for dev in devices:
                if dev.index == self.configured_device_index:
                    selected = dev
                    break
            if selected is None:
                available = ", ".join(f"[{d.index}] {d.name}" for d in devices)
                raise MicrophoneDeviceNotFoundError(
                    f"Configured AUDIO_DEVICE_INDEX={self.configured_device_index} is invalid or not an input device. "
                    f"Available devices: {available}"
                )
        else:
            selected = next((d for d in devices if d.is_default), devices[0])

        if selected.max_input_channels < 1:
            raise MicrophoneError(
                f"Selected microphone [{selected.index}] '{selected.name}' has no input channels."
            )

        # Try mono 16 kHz first, then device default rate / native channel count if needed.
        candidate_configs: list[tuple[int, int]] = [
            (self.target_sample_rate, self.channels),
        ]
        if selected.default_samplerate != self.target_sample_rate:
            candidate_configs.append((selected.default_samplerate, self.channels))
        if selected.max_input_channels != self.channels:
            candidate_configs.append((self.target_sample_rate, selected.max_input_channels))
            if selected.default_samplerate != self.target_sample_rate:
                candidate_configs.append(
                    (selected.default_samplerate, selected.max_input_channels)
                )

        last_exc: sd.PortAudioError | None = None
        configured = False
        for candidate_rate, candidate_channels in candidate_configs:
            try:
                sd.check_input_settings(
                    device=selected.index,
                    samplerate=candidate_rate,
                    channels=candidate_channels,
                    dtype="int16",
                )
                self._capture_sample_rate = candidate_rate
                self._capture_channels = candidate_channels
                configured = True
                break
            except sd.PortAudioError as exc:
                last_exc = exc

        if not configured:
            assert last_exc is not None
            raise _classify_portaudio_error(
                last_exc,
                f"Cannot configure microphone [{selected.index}] '{selected.name}'",
            ) from last_exc

        if (
            self._capture_sample_rate != self.target_sample_rate
            or self._capture_channels != self.channels
        ):
            logger.warning(
                "Microphone [%d] '%s' capturing at %d Hz / %d ch; converting to %d Hz / %d ch.",
                selected.index,
                selected.name,
                self._capture_sample_rate,
                self._capture_channels,
                self.target_sample_rate,
                self.channels,
            )

        self._device = selected
        logger.info(
            "Selected microphone: device_id=%d, name=%s, sample_rate=%d Hz, channels=%d",
            selected.index,
            selected.name,
            self._capture_sample_rate,
            self._capture_channels,
        )
        return selected

    def _enqueue_chunk(self, pcm_bytes: bytes, rms: float, peak: int) -> None:
        """Push a PCM chunk onto the bounded asyncio queue on the event loop thread."""
        if self._closed or self._queue is None:
            return
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self._dropped_chunk_count += 1
            except asyncio.QueueEmpty:
                pass
        try:
            self._queue.put_nowait(pcm_bytes)
            self._chunks_produced += 1
            self._last_rms = rms
            self._last_peak = peak
            if self._overflow_count > self._last_logged_overflow_count and (
                self._overflow_count == 1 or self._overflow_count % 25 == 0
            ):
                self._last_logged_overflow_count = self._overflow_count
                logger.warning(
                    "PortAudio microphone input overflow detected (total_overflows=%d, dropped_chunks=%d).",
                    self._overflow_count,
                    self._dropped_chunk_count,
                )
            if self._chunks_produced == 1 or self._chunks_produced % 50 == 0:
                device_id = self._device.index if self._device is not None else -1
                logger.info(
                    "Audio capture stats: device_id=%d, name=%s, sample_rate=%d Hz, channels=%d, rms=%.1f, peak=%d, callbacks=%d, frames=%d, chunks_produced=%d, queue_size=%d, silent=%s, overflows=%d",
                    device_id,
                    self.device_name,
                    self._capture_sample_rate,
                    self._capture_channels,
                    rms,
                    peak,
                    self._callback_count,
                    self._frames_captured,
                    self._chunks_produced,
                    self._queue.qsize(),
                    rms < 15.0,
                    self._overflow_count,
                )
        except asyncio.QueueFull:
            self._dropped_chunk_count += 1

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        """PortAudio real-time callback; never blocks or performs network I/O."""
        del time_info
        if self._closed or self._loop is None:
            return

        try:
            self._callback_count += 1
            self._frames_captured += int(frames)

            if status:
                if getattr(status, "input_overflow", False):
                    self._overflow_count += 1
                else:
                    self._stream_error = f"Audio input status error: {status}"

            if indata is None or len(indata) == 0:
                return

            samples_copy = np.array(indata, copy=True)
            pcm_bytes = to_int16_pcm(
                samples_copy,
                orig_sample_rate=self._capture_sample_rate,
                target_sample_rate=self.target_sample_rate,
            )
            rms, peak = calculate_pcm_rms(pcm_bytes)
            self._loop.call_soon_threadsafe(self._enqueue_chunk, pcm_bytes, rms, peak)
        except RuntimeError:
            # Event loop already closed during shutdown.
            return
        except Exception as exc:  # noqa: BLE001 - capture unexpected C-callback failure
            self._stream_error = f"Unexpected microphone callback error: {type(exc).__name__}: {exc}"
            return

    def start(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
        """Open and start the continuous microphone stream (preventing duplicates)."""
        _require_sounddevice()
        if self._stream is not None:
            logger.warning("Existing microphone stream detected; closing before restarting.")
            self.close()

        if self._device is None:
            self.resolve_device()

        assert self._device is not None
        self._closed = False
        self._stream_error = None
        self._overflow_count = 0
        self._last_logged_overflow_count = 0
        self._dropped_chunk_count = 0
        self._callback_count = 0
        self._frames_captured = 0
        self._chunks_produced = 0
        self._last_rms = 0.0
        self._last_peak = 0
        self._loop = loop
        self._queue = asyncio.Queue(maxsize=self.max_queue_size)

        blocksize = calculate_expected_samples(
            self._capture_sample_rate, self.chunk_duration_ms
        )

        try:
            self._stream = sd.InputStream(
                samplerate=self._capture_sample_rate,
                blocksize=blocksize,
                device=self._device.index,
                channels=self._capture_channels,
                dtype="int16",
                callback=self._audio_callback,
            )
            self._stream.start()
        except sd.PortAudioError as exc:
            self._stream = None
            raise _classify_portaudio_error(
                exc,
                f"Failed to start microphone [{self._device.index}] '{self._device.name}'",
            ) from exc

        logger.info(
            "Microphone stream started: device_id=%d, name=%s, capture_rate=%d Hz, capture_channels=%d, target_rate=%d Hz, target_channels=%d, chunk=%d ms",
            self._device.index,
            self._device.name,
            self._capture_sample_rate,
            self._capture_channels,
            self.target_sample_rate,
            self.channels,
            self.chunk_duration_ms,
        )
        return self._queue

    def close(self) -> None:
        """Stop and close the microphone stream and signal consumers safely."""
        if self._closed and self._stream is None:
            return
        self._closed = True

        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            except sd.PortAudioError as exc:
                logger.warning("Error stopping microphone stream: %s", exc)
            try:
                stream.close()
            except sd.PortAudioError as exc:
                logger.warning("Error closing microphone stream: %s", exc)

        if self._queue is not None and self._loop is not None and not self._loop.is_closed():
            def _push_sentinel() -> None:
                if self._queue is None:
                    return
                if self._queue.full():
                    try:
                        self._queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    self._queue.put_nowait(None)
                except asyncio.QueueFull:
                    pass

            try:
                if self._loop.is_running():
                    self._loop.call_soon_threadsafe(_push_sentinel)
                else:
                    _push_sentinel()
            except RuntimeError:
                pass

        logger.info("Microphone stream closed.")
