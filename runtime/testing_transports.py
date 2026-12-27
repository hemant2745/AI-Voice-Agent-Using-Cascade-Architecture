"""Test-only synthetic audio transports and event sink for headless Cascade E2E tests.

Never touches `sounddevice` or physical audio hardware and must never be used
as the default production transport.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SyntheticPlaybackResult:
    """Playback result matching `PlaybackResult` attributes without importing `sounddevice`."""

    duration_seconds: float
    interrupted: bool = False
    underflow_count: int = 0
    started_at_perf: float | None = None
    completed_at_perf: float | None = None
    playback_wall_ms: float | None = None


@dataclass(frozen=True)
class CapturedAudioClip:
    """Single audio clip or stream captured by `SyntheticAudioOutput`."""

    turn_id: int | None
    sample_rate: int
    channels: int
    sample_count: int
    interrupted: bool
    pcm_bytes: bytes


class SyntheticAudioInput:
    """Deterministic in-memory `AudioInputSource` yielding injected PCM frames without a mic."""

    def __init__(
        self,
        *,
        frames: Sequence[bytes] = (),
        frame_interval_seconds: float = 0.0,
        device_name: str = "SyntheticAudioInput",
        max_queue_size: int = 64,
        fail_error: str | None = None,
        auto_eof: bool = False,
    ) -> None:
        self._initial_frames = list(frames)
        self._frame_interval_seconds = max(0.0, float(frame_interval_seconds))
        self._device_name = device_name
        self._max_queue_size = max(4, int(max_queue_size))
        self._fail_error = fail_error
        self._auto_eof = auto_eof
        self._active = False
        self._closed = False
        self._eof_pushed = False
        self._queue: asyncio.Queue[bytes | None] | None = None
        self._feeder_task: asyncio.Task[None] | None = None
        self.frames_pushed: list[bytes] = []
        self.stop_calls = 0
        self.close_calls = 0

    def start(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
        """Initialize the asyncio PCM queue and emit any pre-configured synthetic frames."""
        if self._queue is None:
            self._queue = asyncio.Queue(maxsize=self._max_queue_size)
        self._active = self._fail_error is None
        if self._initial_frames or self._auto_eof:
            frames_to_send = list(self._initial_frames)
            self._initial_frames.clear()

            async def _feed() -> None:
                for pcm in frames_to_send:
                    if not self._active or self._closed:
                        return
                    await self.push_frame(pcm)
                    if self._frame_interval_seconds > 0:
                        await asyncio.sleep(self._frame_interval_seconds)
                if self._auto_eof and not self._eof_pushed:
                    self.push_eof()

            self._feeder_task = loop.create_task(_feed(), name="synthetic-audio-feeder")
        return self._queue

    async def push_frame(self, pcm_bytes: bytes) -> None:
        """Push one PCM16 audio frame into the active queue."""
        if self._queue is not None and not self._closed:
            self.frames_pushed.append(pcm_bytes)
            await self._queue.put(pcm_bytes)

    def push_eof(self) -> None:
        """Signal end-of-stream (`None`) to consumers without marking stream errored."""
        if self._queue is not None and not self._eof_pushed:
            self._eof_pushed = True
            try:
                self._queue.put_nowait(None)
            except asyncio.QueueFull:
                pass

    def stop(self) -> None:
        """Stop capturing and push end-of-stream sentinel cleanly."""
        self.stop_calls += 1
        self._active = False
        if self._feeder_task is not None and not self._feeder_task.done():
            self._feeder_task.cancel()
        self.push_eof()

    def close(self) -> None:
        """Release resources cleanly on session shutdown."""
        self.close_calls += 1
        self._closed = True
        self.stop()

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def stream_error(self) -> str | None:
        return self._fail_error

    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def closed(self) -> bool:
        return self._closed


class SyntheticAudioOutput:
    """Deterministic in-memory `AudioOutputSink` capturing synthesized PCM without a speaker."""

    def __init__(
        self,
        *,
        simulated_playback_delay_seconds: float = 0.005,
        hold_turn_ids: set[int] | None = None,
    ) -> None:
        self._delay_s = max(0.0, float(simulated_playback_delay_seconds))
        self._hold_turn_ids = set(hold_turn_ids or ())
        self._is_playing = False
        self._rms = 0.0
        self._stop_signal = asyncio.Event()
        self._release_hold = asyncio.Event()
        self.playback_started_event = asyncio.Event()
        self.stop_calls = 0
        self.played_turn_ids: list[int | None] = []
        self.interrupted_turns: list[int | None] = []
        self.captured_clips: list[CapturedAudioClip] = []

    def release_hold(self) -> None:
        self._release_hold.set()

    async def play_audio(
        self,
        samples: Any,
        sample_rate: int,
        channels: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> SyntheticPlaybackResult:
        arr = np.asarray(samples, dtype=np.int16)
        pcm_bytes = arr.tobytes()
        sample_count = int(arr.size)
        duration_s = (
            float(sample_count) / float(max(1, sample_rate) * max(1, channels))
            if sample_count > 0
            else 0.0
        )

        self._stop_signal.clear()
        self._is_playing = True
        self._rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2))) if arr.size else 0.0
        self.played_turn_ids.append(turn_id)
        self.playback_started_event.set()
        interrupted = False
        try:
            if turn_id is not None and turn_id in self._hold_turn_ids:
                while not self._release_hold.is_set() and not self._stop_signal.is_set():
                    if should_continue is not None and not should_continue():
                        interrupted = True
                        break
                    await asyncio.sleep(0.01)
                if self._stop_signal.is_set():
                    interrupted = True
            else:
                if self._delay_s > 0:
                    await asyncio.sleep(self._delay_s)
                if self._stop_signal.is_set() or (
                    should_continue is not None and not should_continue()
                ):
                    interrupted = True
        finally:
            self._is_playing = False
            self._rms = 0.0

        self.captured_clips.append(
            CapturedAudioClip(
                turn_id=turn_id,
                sample_rate=int(sample_rate),
                channels=int(channels),
                sample_count=sample_count,
                interrupted=interrupted,
                pcm_bytes=pcm_bytes,
            )
        )
        if interrupted:
            self.interrupted_turns.append(turn_id)
        return SyntheticPlaybackResult(
            duration_seconds=max(duration_s, 0.01),
            interrupted=interrupted,
            underflow_count=0,
            playback_wall_ms=round(self._delay_s * 1000.0, 2),
        )

    async def play(
        self,
        samples: Any,
        sample_rate: int,
        channels: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> SyntheticPlaybackResult:
        return await self.play_audio(
            samples,
            sample_rate,
            channels,
            turn_id=turn_id,
            should_continue=should_continue,
        )

    async def play_stream(
        self,
        chunks: AsyncIterator[Any],
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> SyntheticPlaybackResult:
        self._stop_signal.clear()
        self._is_playing = True
        self._rms = 400.0
        self.played_turn_ids.append(turn_id)
        self.playback_started_event.set()
        buf = bytearray()
        total_samples = 0
        sr = 22050
        ch = 1
        interrupted = False
        try:
            async for chunk in chunks:
                if self._stop_signal.is_set() or (
                    should_continue is not None and not should_continue()
                ):
                    interrupted = True
                    break
                raw = getattr(chunk, "samples", None)
                if raw is None:
                    continue
                arr = np.asarray(raw, dtype=np.int16)
                buf.extend(arr.tobytes())
                total_samples += int(arr.size)
                sr = int(getattr(chunk, "sample_rate", sr))
                ch = int(getattr(chunk, "channels", ch))
        finally:
            self._is_playing = False
            self._rms = 0.0

        self.captured_clips.append(
            CapturedAudioClip(
                turn_id=turn_id,
                sample_rate=sr,
                channels=ch,
                sample_count=total_samples,
                interrupted=interrupted,
                pcm_bytes=bytes(buf),
            )
        )
        if interrupted:
            self.interrupted_turns.append(turn_id)
        duration_s = float(total_samples) / float(max(1, sr) * max(1, ch))
        return SyntheticPlaybackResult(
            duration_seconds=max(duration_s, 0.01),
            interrupted=interrupted,
            underflow_count=0,
            playback_wall_ms=round(self._delay_s * 1000.0, 2),
        )

    def stop(self) -> None:
        self.stop_calls += 1
        self._is_playing = False
        self._rms = 0.0
        self._stop_signal.set()

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    @property
    def current_playback_rms(self) -> float:
        return self._rms

    @property
    def total_samples_captured(self) -> int:
        return sum(clip.sample_count for clip in self.captured_clips)

    def all_captured_bytes(self) -> bytes:
        return b"".join(clip.pcm_bytes for clip in self.captured_clips)


class SyntheticCallEventSink:
    """Pure in-memory `CallEventSink` for isolated runner tests without PostgreSQL/SQLite."""

    def __init__(self) -> None:
        self.started_events: list[dict[str, Any]] = []
        self.transcript_turns: list[dict[str, Any]] = []
        self.latency_turns: list[dict[str, Any]] = []
        self.completed_events: list[dict[str, Any]] = []

    async def on_call_started(self, *, session_id: str, agent_id: str, mode: str) -> None:
        self.started_events.append(
            {"session_id": session_id, "agent_id": agent_id, "mode": mode}
        )

    async def on_transcript_turn(
        self,
        *,
        session_id: str,
        turn_number: int,
        speaker: str,
        message_text: str,
        workflow_stage: str | None,
        response_source: str,
        interrupted: bool = False,
        privacy_blocked: bool = False,
    ) -> None:
        self.transcript_turns.append(
            {
                "session_id": session_id,
                "turn_number": turn_number,
                "speaker": speaker,
                "message_text": message_text,
                "workflow_stage": workflow_stage,
                "response_source": response_source,
                "interrupted": interrupted,
                "privacy_blocked": privacy_blocked,
            }
        )

    async def on_latency_turn(self, *, session_id: str, metrics: dict[str, Any]) -> None:
        self.latency_turns.append({"session_id": session_id, "metrics": dict(metrics)})

    async def on_call_completed(
        self,
        *,
        session_id: str,
        outcome: str,
        duration_seconds: float,
        completed_normally: bool,
        student_id: str | None = None,
        student_name: str | None = None,
        identity_verified: bool = False,
        wrong_person_detected: bool = False,
        final_stage: str | None = None,
        workflow_progress: dict[str, Any] | None = None,
        error_message: str | None = None,
        call_telemetry: dict[str, Any] | None = None,
    ) -> Path | None:
        self.completed_events.append(
            {
                "session_id": session_id,
                "outcome": outcome,
                "duration_seconds": duration_seconds,
                "completed_normally": completed_normally,
                "student_id": student_id,
                "student_name": student_name,
                "identity_verified": identity_verified,
                "wrong_person_detected": wrong_person_detected,
                "final_stage": final_stage,
                "workflow_progress": workflow_progress,
                "error_message": error_message,
                "call_telemetry": call_telemetry,
            }
        )
        return None
