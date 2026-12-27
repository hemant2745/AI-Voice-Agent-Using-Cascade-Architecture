"""Headless browser WebSocket AudioInputSource, AudioOutputSink, and CallEventSink.

Used exclusively by the Agent Playground to stream live 16 kHz mono Int16 PCM
between a browser client and `CascadeCallRunner` without touching Vobiz
telephony, local sound hardware, or production Call/Student/Usage DB tables.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any

from audio.audio_utils import calculate_pcm_rms
from audio.speaker import PlaybackResult, SpeakerPlaybackError
from telephony.audio_codecs import prepare_outbound_vobiz_frames

DEFAULT_BROWSER_SAMPLE_RATE_HZ = 16000
DEFAULT_BROWSER_FRAME_MS = 40
MAX_BROWSER_BINARY_FRAME_BYTES = 65536


def prepare_outbound_browser_pcm_frames(
    samples: Any,
    *,
    source_sample_rate: int,
    channels: int = 1,
    target_sample_rate: int = DEFAULT_BROWSER_SAMPLE_RATE_HZ,
    frame_duration_ms: int = DEFAULT_BROWSER_FRAME_MS,
) -> list[bytes]:
    """Resample synthesized TTS samples to target mono PCM16 frames for WS streaming."""
    return prepare_outbound_vobiz_frames(
        samples,
        source_sample_rate=source_sample_rate,
        channels=channels,
        target_content_type="audio/x-l16",
        target_sample_rate=target_sample_rate,
        frame_duration_ms=frame_duration_ms,
        output_endianness="little",
        pad_final_frame=False,
    )


class BrowserAudioInputSource:
    """Bounded `AudioInputSource` receiving raw 16 kHz mono Int16 PCM from browser WS."""

    def __init__(
        self,
        *,
        sample_rate_hz: int = DEFAULT_BROWSER_SAMPLE_RATE_HZ,
        max_queue_size: int = 250,
        device_label: str = "Browser Microphone (WebAudio)",
    ) -> None:
        self._sample_rate_hz = max(8000, int(sample_rate_hz))
        self._max_queue_size = max(10, int(max_queue_size))
        self._device_label = device_label

        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=self._max_queue_size)
        self._active: bool = False
        self._closed: bool = False
        self._remote_hangup: bool = False
        self._muted: bool = False
        self._stream_error: str | None = None

        self.frames_received: int = 0
        self.bytes_delivered: int = 0
        self.dropped_frames: int = 0

    def start(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
        self._loop = loop
        if not self._closed:
            self._active = True
        return self._queue

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)

    @property
    def muted(self) -> bool:
        return self._muted

    def push_pcm16_bytes(self, pcm_bytes: bytes) -> None:
        """Accept raw little-endian Int16 PCM bytes from the browser microphone stream."""
        if self._closed or not pcm_bytes:
            return
        usable_len = min(len(pcm_bytes), MAX_BROWSER_BINARY_FRAME_BYTES)
        usable_len -= usable_len % 2
        if usable_len <= 0:
            return
        frame = pcm_bytes[:usable_len]
        if self._muted:
            frame = b"\x00" * usable_len

        self.frames_received += 1
        self._enqueue_bounded(frame)

    def _enqueue_bounded(self, frame: bytes | None) -> None:
        if frame is None:
            while self._queue.full():
                try:
                    self._queue.get_nowait()
                    self.dropped_frames += 1
                except asyncio.QueueEmpty:
                    break
            try:
                self._queue.put_nowait(None)
            except asyncio.QueueFull:
                pass
            return

        if self._queue.full():
            try:
                self._queue.get_nowait()
                self.dropped_frames += 1
            except asyncio.QueueEmpty:
                pass
        try:
            self._queue.put_nowait(frame)
            self.bytes_delivered += len(frame)
        except asyncio.QueueFull:
            self.dropped_frames += 1

    def fail(self, reason: str) -> None:
        self._remote_hangup = False
        self._stream_error = reason
        self.stop()

    def mark_remote_hangup(self) -> None:
        if not self._stream_error:
            self._remote_hangup = True

    def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._active = False
        self._enqueue_bounded(None)

    def close(self) -> None:
        self.stop()

    @property
    def is_active(self) -> bool:
        return self._active and not self._closed

    @property
    def remote_hangup(self) -> bool:
        return self._remote_hangup

    @property
    def stream_error(self) -> str | None:
        return self._stream_error

    @property
    def device_name(self) -> str:
        return self._device_label


class BrowserAudioOutputSink:
    """Real-time paced `AudioOutputSink` streaming PCM16 binary frames + clear_audio events."""

    def __init__(
        self,
        *,
        target_sample_rate: int = DEFAULT_BROWSER_SAMPLE_RATE_HZ,
        frame_duration_ms: int = DEFAULT_BROWSER_FRAME_MS,
        prebuffer_frames: int = 2,
        realtime_pacing: bool = True,
    ) -> None:
        self._target_sample_rate = max(8000, int(target_sample_rate))
        self._frame_duration_ms = max(10, int(frame_duration_ms))
        self._prebuffer_frames = max(0, int(prebuffer_frames))
        self._realtime_pacing = bool(realtime_pacing)

        self._send_bytes: Callable[[bytes], bool] | None = None
        self._send_json: Callable[[dict[str, Any]], bool] | None = None
        self._play_lock = asyncio.Lock()
        self._is_playing = False
        self._stop_requested = False
        self._closed = False
        self._current_rms = 0.0

        self.frames_sent: int = 0
        self.clear_events_sent: int = 0

    def attach_transport(
        self,
        *,
        send_bytes: Callable[[bytes], bool],
        send_json: Callable[[dict[str, Any]], bool],
    ) -> None:
        self._send_bytes = send_bytes
        self._send_json = send_json

    def _emit_json(self, payload: dict[str, Any]) -> bool:
        if self._send_json is None or self._closed:
            return False
        return bool(self._send_json(payload))

    def _emit_bytes(self, frame: bytes) -> bool:
        if self._send_bytes is None or self._closed:
            return False
        return bool(self._send_bytes(frame))

    async def _emit_paced_frames(
        self,
        frames: list[bytes],
        *,
        turn_id: int | None,
        should_continue: Callable[[], bool] | None,
    ) -> tuple[float, bool, int, float | None, float | None]:
        if not frames:
            return 0.0, False, 0, None, None

        frame_sec = float(self._frame_duration_ms) / 1000.0
        started_perf = time.perf_counter()
        frames_dispatched = 0
        interrupted = False
        underflows = 0

        self._emit_json({"type": "agent_state", "state": "speaking", "turn_id": turn_id})

        for idx, frame in enumerate(frames):
            if self._stop_requested or self._closed:
                interrupted = True
                break
            if should_continue is not None and not should_continue():
                self.stop()
                interrupted = True
                break

            rms_val, _ = calculate_pcm_rms(frame)
            self._current_rms = float(rms_val)

            if not self._emit_bytes(frame):
                interrupted = True
                break
            frames_dispatched += 1
            self.frames_sent += 1

            if self._realtime_pacing and idx + 1 >= self._prebuffer_frames:
                target_elapsed = (idx + 1 - self._prebuffer_frames) * frame_sec
                actual_elapsed = time.perf_counter() - started_perf
                sleep_s = target_elapsed - actual_elapsed
                if sleep_s > 0.001:
                    await asyncio.sleep(sleep_s)
                elif sleep_s < -frame_sec:
                    underflows += 1

        completed_perf = time.perf_counter()
        self._current_rms = 0.0
        if not interrupted and not self._closed:
            self._emit_json({"type": "agent_state", "state": "listening", "turn_id": turn_id})
        return frames_dispatched * frame_sec, interrupted, underflows, started_perf, completed_perf

    async def play_audio(
        self,
        samples: Any,
        sample_rate: int,
        channels: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        if sample_rate <= 0 or channels <= 0:
            raise SpeakerPlaybackError("sample_rate and channels must be > 0.")

        frames = prepare_outbound_browser_pcm_frames(
            samples,
            source_sample_rate=sample_rate,
            channels=channels,
            target_sample_rate=self._target_sample_rate,
            frame_duration_ms=self._frame_duration_ms,
        )
        if not frames:
            raise SpeakerPlaybackError("Cannot play an empty audio buffer.")

        async with self._play_lock:
            self._stop_requested = False
            self._is_playing = True
            try:
                dur, interrupted, underflows, s_perf, c_perf = await self._emit_paced_frames(
                    frames,
                    turn_id=turn_id,
                    should_continue=should_continue,
                )
            finally:
                self._is_playing = False
                self._current_rms = 0.0

        wall_ms = (
            round(max(0.0, (c_perf - s_perf) * 1000.0), 2)
            if s_perf is not None and c_perf is not None
            else 0.0
        )
        return PlaybackResult(
            duration_seconds=dur,
            interrupted=interrupted,
            underflow_count=underflows,
            started_at_perf=s_perf,
            completed_at_perf=c_perf,
            playback_wall_ms=wall_ms,
        )

    async def play(
        self,
        samples: Any,
        sample_rate: int,
        channels: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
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
    ) -> PlaybackResult:
        async with self._play_lock:
            self._stop_requested = False
            self._is_playing = True
            total_dur = 0.0
            total_underflows = 0
            interrupted = False
            first_started: float | None = None
            last_completed: float | None = None

            try:
                async for chunk in chunks:
                    if self._stop_requested or self._closed:
                        interrupted = True
                        break
                    if should_continue is not None and not should_continue():
                        self.stop()
                        interrupted = True
                        break

                    samples = getattr(chunk, "samples", None)
                    if samples is None or len(samples) == 0:
                        continue
                    rate = int(getattr(chunk, "sample_rate", 22050))
                    ch = int(getattr(chunk, "channels", 1))
                    if rate <= 0 or ch <= 0:
                        raise SpeakerPlaybackError("sample_rate and channels must be > 0.")

                    frames = prepare_outbound_browser_pcm_frames(
                        samples,
                        source_sample_rate=rate,
                        channels=ch,
                        target_sample_rate=self._target_sample_rate,
                        frame_duration_ms=self._frame_duration_ms,
                    )
                    if not frames:
                        continue

                    dur, chunk_int, underflows, s_perf, c_perf = await self._emit_paced_frames(
                        frames,
                        turn_id=turn_id,
                        should_continue=should_continue,
                    )
                    total_dur += dur
                    total_underflows += underflows
                    if first_started is None:
                        first_started = s_perf
                    if c_perf is not None:
                        last_completed = c_perf
                    if chunk_int:
                        interrupted = True
                        break
            finally:
                self._is_playing = False
                self._current_rms = 0.0

        wall_ms = (
            round(max(0.0, (last_completed - first_started) * 1000.0), 2)
            if first_started is not None and last_completed is not None
            else 0.0
        )
        return PlaybackResult(
            duration_seconds=total_dur,
            interrupted=interrupted,
            underflow_count=total_underflows,
            started_at_perf=first_started,
            completed_at_perf=last_completed,
            playback_wall_ms=wall_ms,
        )

    def stop(self) -> None:
        self._stop_requested = True
        self._is_playing = False
        self._current_rms = 0.0
        if not self._closed:
            if self._emit_json({"type": "clear_audio"}):
                self.clear_events_sent += 1
            self._emit_json({"type": "agent_state", "state": "interrupted"})

    def close(self) -> None:
        if self._closed:
            return
        self._stop_requested = True
        self._is_playing = False
        self._current_rms = 0.0
        self._closed = True

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    @property
    def current_playback_rms(self) -> float:
        return self._current_rms


class BrowserPlaygroundEventSink:
    """In-memory `CallEventSink` forwarding live Playground events over WebSocket.

    Guarantees zero PostgreSQL/SQLite persistence (`Call`, `Student`, `UsageRecord`,
    `Campaign` are never touched by interactive Playground tests).
    """

    def __init__(self, *, send_json: Callable[[dict[str, Any]], bool]) -> None:
        self._send_json = send_json
        self.transcript_turns: list[dict[str, Any]] = []
        self.latency_turns: list[dict[str, Any]] = []
        self.storage = None
        self.storage_ready = False

    def set_runtime_context(
        self,
        *,
        active_role_adapter: Any = None,
        student_obj: Any = None,
    ) -> None:
        _ = active_role_adapter
        _ = student_obj

    def update_call_window(self, **_: Any) -> None:
        return None

    async def on_call_started(
        self,
        *,
        session_id: str,
        agent_id: str,
        mode: str,
    ) -> None:
        self._send_json(
            {
                "type": "session_started",
                "session_id": session_id,
                "agent_key": agent_id,
                "mode": mode,
            }
        )
        self._send_json({"type": "agent_state", "state": "listening"})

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
        entry = {
            "session_id": session_id,
            "turn_number": turn_number,
            "speaker": speaker,
            "text": message_text,
            "workflow_stage": workflow_stage,
            "response_source": response_source,
            "interrupted": interrupted,
            "privacy_blocked": privacy_blocked,
            "timestamp_ms": int(time.time() * 1000),
        }
        self.transcript_turns.append(entry)
        self._send_json({"type": "transcript", **entry})

    async def on_latency_turn(
        self,
        *,
        session_id: str,
        metrics: dict[str, Any],
    ) -> None:
        _ = session_id
        self.latency_turns.append(dict(metrics))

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
    ) -> None:
        _ = (student_id, student_name, workflow_progress, call_telemetry)
        self._send_json(
            {
                "type": "session_ended",
                "session_id": session_id,
                "outcome": outcome,
                "duration_seconds": round(float(duration_seconds), 2),
                "completed_normally": bool(completed_normally),
                "identity_verified": bool(identity_verified),
                "wrong_person_detected": bool(wrong_person_detected),
                "final_stage": final_stage,
                "error": error_message,
            }
        )
        return None


class BrowserCallSessionBridge:
    """Cohesive duplex bridge connecting browser WebSocket frames to Cascade adapters."""

    def __init__(
        self,
        *,
        session_id: str,
        sample_rate_hz: int = DEFAULT_BROWSER_SAMPLE_RATE_HZ,
        frame_duration_ms: int = DEFAULT_BROWSER_FRAME_MS,
        realtime_pacing: bool = True,
        max_outbound_queue: int = 300,
    ) -> None:
        self.session_id = session_id
        self.sample_rate_hz = sample_rate_hz
        self.frame_duration_ms = frame_duration_ms
        self._outbound_queue: asyncio.Queue[bytes | str | None] = asyncio.Queue(
            maxsize=max(32, int(max_outbound_queue))
        )
        self._closed = False
        self._end_requested = False

        self.audio_in = BrowserAudioInputSource(sample_rate_hz=sample_rate_hz)
        self.audio_out = BrowserAudioOutputSink(
            target_sample_rate=sample_rate_hz,
            frame_duration_ms=frame_duration_ms,
            realtime_pacing=realtime_pacing,
        )
        self.audio_out.attach_transport(
            send_bytes=self._enqueue_bytes,
            send_json=self._enqueue_json,
        )
        self.event_sink = BrowserPlaygroundEventSink(send_json=self._enqueue_json)

    @property
    def outbound_queue(self) -> asyncio.Queue[bytes | str | None]:
        return self._outbound_queue

    @property
    def end_requested(self) -> bool:
        return self._end_requested

    def _enqueue_item(self, item: bytes | str | None, *, priority_drop: bool) -> bool:
        if self._closed and item is not None:
            return False
        if item is None:
            while self._outbound_queue.full():
                try:
                    self._outbound_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            try:
                self._outbound_queue.put_nowait(None)
                return True
            except asyncio.QueueFull:
                return False

        if self._outbound_queue.full():
            if not priority_drop:
                return False
            try:
                self._outbound_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self._outbound_queue.put_nowait(item)
            return True
        except asyncio.QueueFull:
            return False

    def _enqueue_bytes(self, payload: bytes) -> bool:
        return self._enqueue_item(payload, priority_drop=True)

    def _enqueue_json(self, payload: Mapping[str, Any]) -> bool:
        return self._enqueue_item(json.dumps(dict(payload), ensure_ascii=False), priority_drop=True)

    def send_error(self, message: str) -> None:
        self._enqueue_json({"type": "error", "message": message})

    def handle_incoming_bytes(self, payload: bytes) -> None:
        self.audio_in.push_pcm16_bytes(payload)

    def handle_incoming_text(self, raw_text: str) -> None:
        if not raw_text:
            return
        try:
            msg = json.loads(raw_text)
        except json.JSONDecodeError:
            return
        if not isinstance(msg, Mapping):
            return

        msg_type = str(msg.get("type") or "").strip().lower()
        if msg_type == "mute":
            muted = bool(msg.get("muted", True))
            self.audio_in.set_muted(muted)
            self._enqueue_json({"type": "mute_ack", "muted": muted})
        elif msg_type == "interrupt":
            self.audio_out.stop()
        elif msg_type == "stop":
            self._end_requested = True
            self.audio_out.stop()
            self.audio_in.mark_remote_hangup()
            self.audio_in.stop()
        elif msg_type == "ping":
            self._enqueue_json({"type": "pong", "ts": msg.get("ts")})

    async def pump_outbound(
        self,
        *,
        send_bytes: Callable[[bytes], Awaitable[None]],
        send_text: Callable[[str], Awaitable[None]],
    ) -> None:
        """Drain queued binary audio frames and JSON control events to WebSocket."""
        while True:
            item = await self._outbound_queue.get()
            if item is None:
                break
            if isinstance(item, bytes):
                await send_bytes(item)
            else:
                await send_text(item)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.audio_out.close()
        self.audio_in.stop()
        self._enqueue_item(None, priority_drop=True)
