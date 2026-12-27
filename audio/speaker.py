"""Non-blocking, interruptible speaker audio playback using sounddevice."""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import sounddevice as sd  # type: ignore[import-untyped]

    _SOUNDDEVICE_IMPORT_ERROR: Exception | None = None
except (ImportError, OSError) as exc:  # pragma: no cover - headless Linux without PortAudio
    sd = None  # type: ignore[assignment]
    _SOUNDDEVICE_IMPORT_ERROR = exc

from audio.audio_utils import resample_pcm_int16

logger = logging.getLogger("college_vidya_agent.speaker")

PLAYBACK_BLOCK_MS = 50


class SpeakerPlaybackError(RuntimeError):
    """Raised when speaker device selection or audio playback fails."""


def _require_sounddevice() -> Any:
    if sd is None:
        detail = f": {_SOUNDDEVICE_IMPORT_ERROR}" if _SOUNDDEVICE_IMPORT_ERROR else ""
        raise SpeakerPlaybackError(
            f"Local speaker playback requires 'sounddevice' and PortAudio{detail}."
        )
    return sd


@dataclass(frozen=True)
class PlaybackResult:
    """Summary of a speaker playback operation."""

    duration_seconds: float
    interrupted: bool = False
    underflow_count: int = 0
    started_at_perf: float | None = None
    completed_at_perf: float | None = None
    playback_wall_ms: float | None = None


def _prepare_output_array(
    samples: np.ndarray,
    *,
    source_rate: int,
    target_rate: int,
    source_channels: int,
    target_channels: int,
) -> np.ndarray:
    """Adapt int16 audio array sample rate and channels to match output hardware."""
    arr = np.asarray(samples, dtype=np.int16)
    if arr.size == 0:
        raise SpeakerPlaybackError("Cannot play an empty audio buffer.")

    if source_rate != target_rate:
        if arr.ndim == 1 or source_channels == 1:
            arr = resample_pcm_int16(
                arr.reshape(-1), orig_rate=source_rate, target_rate=target_rate
            )
        else:
            resampled_cols = [
                resample_pcm_int16(
                    arr[:, ch], orig_rate=source_rate, target_rate=target_rate
                )
                for ch in range(arr.shape[1])
            ]
            arr = np.column_stack(resampled_cols)

    if target_channels == 1:
        if arr.ndim == 2 and arr.shape[1] > 1:
            arr = np.round(np.mean(arr.astype(np.float64), axis=1)).astype(np.int16)
        return np.ascontiguousarray(arr.reshape(-1, 1), dtype=np.int16)

    if arr.ndim == 1:
        arr = np.repeat(arr[:, np.newaxis], target_channels, axis=1)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, target_channels, axis=1)
    elif arr.shape[1] != target_channels:
        mono = np.round(np.mean(arr.astype(np.float64), axis=1)).astype(np.int16)
        arr = np.repeat(mono[:, np.newaxis], target_channels, axis=1)

    return np.ascontiguousarray(arr, dtype=np.int16)


class SpeakerPlayer:
    """Async-safe, interruptible WAV/PCM speaker output using sounddevice."""

    def __init__(self, *, output_device_index: int | None = None) -> None:
        self._output_device_index = output_device_index
        self._play_lock = asyncio.Lock()
        self._cancel_event = threading.Event()
        self._current_playback_rms: float = 0.0
        self._is_playing: bool = False
        self._resolved_config_cache: dict[tuple[int, int], tuple[int, int, int]] = {}

    @property
    def current_playback_rms(self) -> float:
        """Approximate RMS energy of the audio block currently playing."""
        return self._current_playback_rms

    @property
    def is_playing(self) -> bool:
        """True while audio frames are actively streaming to the speaker."""
        return self._is_playing

    def stop(self) -> None:
        """Signal any active speaker playback to stop immediately."""
        self._cancel_event.set()

    def _resolve_output_config(
        self, requested_rate: int, requested_channels: int
    ) -> tuple[int, int, int]:
        """Determine supported output device index, sample rate, and channel count."""
        cache_key = (requested_rate, requested_channels)
        cached = self._resolved_config_cache.get(cache_key)
        if cached is not None:
            return cached

        sd_mod = _require_sounddevice()
        try:
            devices = sd_mod.query_devices()
            default_out = sd_mod.default.device[1] if sd_mod.default.device else None
        except sd_mod.PortAudioError as exc:
            raise SpeakerPlaybackError(
                f"Failed to query audio output devices: {exc}"
            ) from exc

        output_devices = [
            (idx, dev)
            for idx, dev in enumerate(devices)
            if int(dev.get("max_output_channels", 0)) > 0
        ]
        if not output_devices:
            raise SpeakerPlaybackError(
                "No speaker/audio output device detected on this system."
            )

        selected_idx: int | None = self._output_device_index
        selected_dev: dict[str, Any] | None = None
        if selected_idx is not None:
            for idx, dev in output_devices:
                if idx == selected_idx:
                    selected_dev = dev
                    break
            if selected_dev is None:
                raise SpeakerPlaybackError(
                    f"Configured output device index {selected_idx} is invalid."
                )
        else:
            for idx, dev in output_devices:
                if idx == default_out:
                    selected_idx = idx
                    selected_dev = dev
                    break
            if selected_dev is None:
                selected_idx, selected_dev = output_devices[0]

        assert selected_idx is not None and selected_dev is not None
        default_rate = int(round(float(selected_dev.get("default_samplerate", requested_rate))))
        max_out_ch = int(selected_dev.get("max_output_channels", requested_channels))

        candidates: list[tuple[int, int]] = [(requested_rate, requested_channels)]
        if default_rate != requested_rate:
            candidates.append((default_rate, requested_channels))
        if max_out_ch >= 2 and requested_channels != 2:
            candidates.append((requested_rate, 2))
            if default_rate != requested_rate:
                candidates.append((default_rate, 2))

        last_exc: sd.PortAudioError | None = None
        for rate, ch in candidates:
            try:
                sd.check_output_settings(
                    device=selected_idx,
                    samplerate=rate,
                    channels=ch,
                    dtype="int16",
                )
                resolved = (selected_idx, rate, ch)
                self._resolved_config_cache[cache_key] = resolved
                return resolved
            except sd.PortAudioError as exc:
                last_exc = exc

        raise SpeakerPlaybackError(
            f"Speaker [{selected_idx}] rejected output settings: {last_exc}"
        )

    def _play_blocking(
        self,
        samples: np.ndarray,
        sample_rate: int,
        channels: int,
        *,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        """Play audio frames in small interruptible chunks on PortAudio OutputStream."""
        if self._cancel_event.is_set() or (
            should_continue is not None and not should_continue()
        ):
            return PlaybackResult(
                duration_seconds=0.0, interrupted=True, underflow_count=0
            )

        dev_idx, play_rate, play_channels = self._resolve_output_config(
            sample_rate, channels
        )
        output_array = _prepare_output_array(
            samples,
            source_rate=sample_rate,
            target_rate=play_rate,
            source_channels=channels,
            target_channels=play_channels,
        )
        block_frames = max(1, (play_rate * PLAYBACK_BLOCK_MS) // 1000)
        played_frames = 0
        underflows = 0
        interrupted = False
        rms_envelope = 0.0
        started_at_perf: float | None = None
        completed_at_perf: float | None = None

        self._is_playing = True
        try:
            with sd.OutputStream(
                samplerate=play_rate,
                channels=play_channels,
                device=dev_idx,
                dtype="int16",
            ) as stream:
                for start in range(0, len(output_array), block_frames):
                    if self._cancel_event.is_set() or (
                        should_continue is not None and not should_continue()
                    ):
                        interrupted = True
                        abort_fn = getattr(stream, "abort", None)
                        if callable(abort_fn):
                            abort_fn()
                        break

                    chunk = np.ascontiguousarray(
                        output_array[start : start + block_frames], dtype=np.int16
                    )
                    block_rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
                    rms_envelope = max(block_rms, rms_envelope * 0.85)
                    self._current_playback_rms = rms_envelope
                    if started_at_perf is None:
                        started_at_perf = time.perf_counter()
                    underflowed = stream.write(chunk)
                    if underflowed:
                        underflows += 1
                    played_frames += len(chunk)
            completed_at_perf = time.perf_counter()
        except sd.PortAudioError as exc:
            self._resolved_config_cache.clear()
            raise SpeakerPlaybackError(
                f"Failed during speaker playback on device [{dev_idx}]: {exc}"
            ) from exc
        finally:
            self._current_playback_rms = 0.0
            self._is_playing = False

        if underflows > 0:
            logger.warning(
                "Speaker playback underflow detected (%d block(s)) on device [%d].",
                underflows,
                dev_idx,
            )

        wall_ms = (
            round(max(0.0, (completed_at_perf - started_at_perf) * 1000.0), 2)
            if started_at_perf is not None and completed_at_perf is not None
            else 0.0
        )
        return PlaybackResult(
            duration_seconds=played_frames / float(play_rate),
            interrupted=interrupted,
            underflow_count=underflows,
            started_at_perf=started_at_perf,
            completed_at_perf=completed_at_perf,
            playback_wall_ms=wall_ms,
        )

    async def play(
        self,
        samples: np.ndarray,
        sample_rate: int,
        channels: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        """Play audio sequentially through the default speaker without blocking asyncio."""
        if sample_rate <= 0 or channels <= 0:
            raise SpeakerPlaybackError("sample_rate and channels must be > 0.")

        turn_label = f"TURN {turn_id:03d}" if turn_id is not None else "TURN ---"
        async with self._play_lock:
            if should_continue is not None and not should_continue():
                logger.info(
                    "[%s] Cancelled before speaker playback started.",
                    turn_label,
                )
                return PlaybackResult(
                    duration_seconds=0.0, interrupted=True, underflow_count=0
                )
            self._cancel_event.clear()
            logger.info(
                "[%s] Starting speaker playback (rate=%d Hz, channels=%d).",
                turn_label,
                sample_rate,
                channels,
            )
            try:
                result = await asyncio.to_thread(
                    self._play_blocking,
                    samples,
                    sample_rate,
                    channels,
                    should_continue=should_continue,
                )
            except asyncio.CancelledError:
                self.stop()
                raise

            logger.info(
                "[%s] Finished speaker playback (duration=%.2fs, interrupted=%s, underflows=%d).",
                turn_label,
                result.duration_seconds,
                result.interrupted,
                result.underflow_count,
            )
            return result

    def _play_stream_blocking(
        self,
        chunk_queue: "queue.Queue[tuple[np.ndarray, int, int] | None]",
        initial_rate: int,
        initial_channels: int,
        *,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        """Consume PCM audio chunks from `chunk_queue` into one continuous OutputStream."""
        dev_idx, play_rate, play_channels = self._resolve_output_config(
            initial_rate, initial_channels
        )
        block_frames = max(1, (play_rate * PLAYBACK_BLOCK_MS) // 1000)
        played_frames = 0
        underflows = 0
        interrupted = False
        rms_envelope = 0.0
        started_at_perf: float | None = None
        completed_at_perf: float | None = None

        self._is_playing = True
        try:
            with sd.OutputStream(
                samplerate=play_rate,
                channels=play_channels,
                device=dev_idx,
                dtype="int16",
            ) as stream:
                while True:
                    if self._cancel_event.is_set() or (
                        should_continue is not None and not should_continue()
                    ):
                        interrupted = True
                        abort_fn = getattr(stream, "abort", None)
                        if callable(abort_fn):
                            abort_fn()
                        break
                    try:
                        item = chunk_queue.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if item is None:
                        break
                    samples, src_rate, src_channels = item
                    output_array = _prepare_output_array(
                        samples,
                        source_rate=src_rate,
                        target_rate=play_rate,
                        source_channels=src_channels,
                        target_channels=play_channels,
                    )
                    for start in range(0, len(output_array), block_frames):
                        if self._cancel_event.is_set() or (
                            should_continue is not None and not should_continue()
                        ):
                            interrupted = True
                            abort_fn = getattr(stream, "abort", None)
                            if callable(abort_fn):
                                abort_fn()
                            break
                        chunk = np.ascontiguousarray(
                            output_array[start : start + block_frames], dtype=np.int16
                        )
                        block_rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
                        rms_envelope = max(block_rms, rms_envelope * 0.85)
                        self._current_playback_rms = rms_envelope
                        if started_at_perf is None:
                            started_at_perf = time.perf_counter()
                        if stream.write(chunk):
                            underflows += 1
                        played_frames += len(chunk)
                    if interrupted:
                        break
            completed_at_perf = time.perf_counter()
        except sd.PortAudioError as exc:
            self._resolved_config_cache.clear()
            raise SpeakerPlaybackError(
                f"Failed during streamed speaker playback on device [{dev_idx}]: {exc}"
            ) from exc
        finally:
            self._current_playback_rms = 0.0
            self._is_playing = False

        if underflows > 0:
            logger.warning(
                "Speaker streamed playback underflow detected (%d block(s)) on device [%d].",
                underflows,
                dev_idx,
            )

        wall_ms = (
            round(max(0.0, (completed_at_perf - started_at_perf) * 1000.0), 2)
            if started_at_perf is not None and completed_at_perf is not None
            else 0.0
        )
        return PlaybackResult(
            duration_seconds=played_frames / float(play_rate),
            interrupted=interrupted,
            underflow_count=underflows,
            started_at_perf=started_at_perf,
            completed_at_perf=completed_at_perf,
            playback_wall_ms=wall_ms,
        )

    async def play_stream(
        self,
        chunks: AsyncIterator[Any],
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        """Stream multiple audio chunks smoothly through a single continuous PortAudio stream."""
        turn_label = f"TURN {turn_id:03d}" if turn_id is not None else "TURN ---"
        chunk_iter = chunks.__aiter__()
        first_chunk: Any | None = None
        while True:
            if should_continue is not None and not should_continue():
                return PlaybackResult(duration_seconds=0.0, interrupted=True, underflow_count=0)
            try:
                candidate = await chunk_iter.__anext__()
            except StopAsyncIteration:
                return PlaybackResult(duration_seconds=0.0, interrupted=False, underflow_count=0)
            if candidate is not None and getattr(candidate, "samples", None) is not None and len(candidate.samples) > 0:
                first_chunk = candidate
                break

        first_rate = int(getattr(first_chunk, "sample_rate", 22050))
        first_channels = int(getattr(first_chunk, "channels", 1))
        if first_rate <= 0 or first_channels <= 0:
            raise SpeakerPlaybackError("sample_rate and channels must be > 0.")

        async with self._play_lock:
            if should_continue is not None and not should_continue():
                return PlaybackResult(duration_seconds=0.0, interrupted=True, underflow_count=0)
            self._cancel_event.clear()
            chunk_queue: "queue.Queue[tuple[np.ndarray, int, int] | None]" = queue.Queue()
            chunk_queue.put((first_chunk.samples, first_rate, first_channels))

            async def _pump_remaining() -> None:
                try:
                    async for nxt in chunk_iter:
                        if should_continue is not None and not should_continue():
                            break
                        if nxt is not None and getattr(nxt, "samples", None) is not None and len(nxt.samples) > 0:
                            chunk_queue.put(
                                (
                                    nxt.samples,
                                    int(getattr(nxt, "sample_rate", first_rate)),
                                    int(getattr(nxt, "channels", first_channels)),
                                )
                            )
                finally:
                    chunk_queue.put(None)

            logger.info(
                "[%s] Starting streamed speaker playback (rate=%d Hz, channels=%d).",
                turn_label,
                first_rate,
                first_channels,
            )
            pump_task = asyncio.create_task(_pump_remaining())
            try:
                result = await asyncio.to_thread(
                    self._play_stream_blocking,
                    chunk_queue,
                    first_rate,
                    first_channels,
                    should_continue=should_continue,
                )
            except asyncio.CancelledError:
                self.stop()
                raise
            finally:
                if not pump_task.done():
                    pump_task.cancel()
                await asyncio.gather(pump_task, return_exceptions=True)
                aclose_fn = getattr(chunk_iter, "aclose", None)
                if callable(aclose_fn):
                    try:
                        await aclose_fn()
                    except Exception:  # noqa: BLE001
                        pass

            logger.info(
                "[%s] Finished streamed speaker playback (duration=%.2fs, interrupted=%s, underflows=%d).",
                turn_label,
                result.duration_seconds,
                result.interrupted,
                result.underflow_count,
            )
            return result
