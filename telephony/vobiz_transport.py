"""Vobiz real-time bidirectional WebSocket audio transport for CascadeCallRunner.

Implements `AudioInputSource` and `AudioOutputSink` protocols cleanly so
`CascadeCallRunner` consumes 16 kHz mono PCM16 frames from Vobiz and streams
22.05 kHz TTS output resampled and paced into 20 ms Vobiz `playAudio` frames
with immediate `clearAudio` flushing on caller barge-in.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from audio.speaker import PlaybackResult, SpeakerPlaybackError
from telephony.audio_codecs import (
    compute_vobiz_frame_rms,
    convert_inbound_vobiz_audio,
    prepare_outbound_vobiz_frames,
)

logger = logging.getLogger("college_vidya_agent.telephony.vobiz_transport")


@runtime_checkable
class WebSocketTransportProtocol(Protocol):
    """Minimal WebSocket interface compatible with FastAPI/Starlette WebSocket and fakes."""

    async def send_text(self, data: str) -> None: ...
    async def receive_text(self) -> str: ...
    async def close(self, code: int = 1000) -> None: ...


def parse_vobiz_media_format(raw_format: Any) -> tuple[str, int]:
    """Extract `(content_type, sample_rate_hz)` from Vobiz `start.mediaFormat`."""
    if isinstance(raw_format, str):
        lower = raw_format.lower()
        rate = 8000 if ("8000" in lower or "mulaw" in lower or "pcmu" in lower) else 16000
        return ("audio/x-mulaw" if ("mulaw" in lower or "pcmu" in lower) else "audio/x-l16"), rate

    if isinstance(raw_format, Mapping):
        raw_enc = str(
            raw_format.get("encoding")
            or raw_format.get("contentType")
            or raw_format.get("codec")
            or "audio/x-l16"
        ).lower()
        raw_rate = raw_format.get("sampleRate") or raw_format.get("sample_rate")
        if "mulaw" in raw_enc or "pcmu" in raw_enc:
            content_type = "audio/x-mulaw"
            default_rate = 8000
        elif "alaw" in raw_enc or "pcma" in raw_enc:
            content_type = "audio/x-alaw"
            default_rate = 8000
        else:
            content_type = "audio/x-l16"
            default_rate = 16000
        try:
            rate = int(raw_rate) if raw_rate else default_rate
        except (TypeError, ValueError):
            rate = default_rate
        return content_type, max(8000, rate)

    return "audio/x-l16", 16000


@dataclass(frozen=True)
class VobizDTMFEvent:
    digit: str
    received_at: float


class VobizAudioInputSource:
    """Bounded `AudioInputSource` receiving decoded Vobiz WebSocket frames as 16 kHz PCM16."""

    def __init__(
        self,
        *,
        target_sample_rate: int = 16000,
        max_queue_size: int = 250,
        input_endianness: str = "little",
        device_label: str = "Vobiz PSTN Stream",
    ) -> None:
        self._target_sample_rate = max(8000, int(target_sample_rate))
        self._max_queue_size = max(10, int(max_queue_size))
        self._input_endianness = "big" if input_endianness == "big" else "little"
        self._device_label = device_label

        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=self._max_queue_size)
        self._active: bool = False
        self._closed: bool = False
        self._remote_hangup: bool = False
        self._stream_error: str | None = None
        self._content_type: str = "audio/x-l16"
        self._input_sample_rate: int = self._target_sample_rate

        self.frames_received: int = 0
        self.bytes_delivered: int = 0
        self.dropped_frames: int = 0
        self.dtmf_events: list[VobizDTMFEvent] = []

    def configure_inbound_format(
        self,
        *,
        content_type: str,
        sample_rate_hz: int,
    ) -> None:
        self._content_type = content_type
        self._input_sample_rate = max(8000, int(sample_rate_hz))

    def start(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
        self._loop = loop
        if not self._closed:
            self._active = True
        return self._queue

    def push_encoded_media(self, payload_b64: str) -> None:
        """Decode incoming Vobiz Base64 audio chunk and enqueue with bounded backpressure."""
        if self._closed or not payload_b64:
            return
        try:
            raw_bytes = base64.b64decode(payload_b64, validate=False)
        except (binascii.Error, ValueError) as exc:
            self._stream_error = f"Malformed Vobiz Base64 media payload: {exc}"
            return

        if not raw_bytes:
            return

        pcm16_bytes = convert_inbound_vobiz_audio(
            raw_bytes,
            content_type=self._content_type,
            input_sample_rate=self._input_sample_rate,
            target_sample_rate=self._target_sample_rate,
            input_endianness=self._input_endianness,
        )
        if not pcm16_bytes:
            return

        self.frames_received += 1
        self._enqueue_bounded(pcm16_bytes)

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
            # Drop oldest queued frame so latency never accumulates unboundedly on backpressure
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

    def record_dtmf(self, digit: str) -> None:
        cleaned = str(digit or "").strip()
        if cleaned:
            self.dtmf_events.append(VobizDTMFEvent(digit=cleaned, received_at=time.monotonic()))

    def fail(self, reason: str) -> None:
        self._remote_hangup = False
        self._stream_error = reason
        self.stop()

    def mark_remote_hangup(self) -> None:
        """Mark stream closure as a clean carrier-initiated hangup rather than mic failure."""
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


class VobizAudioOutputSink:
    """Real-time paced `AudioOutputSink` streaming 20 ms Vobiz `playAudio` + `clearAudio` events."""

    def __init__(
        self,
        *,
        target_content_type: str = "audio/x-l16",
        target_sample_rate: int = 16000,
        frame_duration_ms: int = 20,
        prebuffer_frames: int = 2,
        max_outbound_buffer_frames: int = 250,
        output_endianness: str = "little",
        checkpoint_ack_timeout_seconds: float = 0.75,
        realtime_pacing: bool = True,
    ) -> None:
        if target_sample_rate not in (8000, 16000, 24000):
            raise ValueError(
                f"Vobiz supports outbound sample rates 8000, 16000, or 24000 Hz (got {target_sample_rate})."
            )
        self._target_content_type = target_content_type
        self._target_sample_rate = int(target_sample_rate)
        self._frame_duration_ms = max(10, int(frame_duration_ms))
        self._prebuffer_frames = max(0, int(prebuffer_frames))
        self._max_outbound_buffer_frames = max(10, int(max_outbound_buffer_frames))
        self._output_endianness = "big" if output_endianness == "big" else "little"
        self._checkpoint_ack_timeout = max(0.05, float(checkpoint_ack_timeout_seconds))
        self._realtime_pacing = bool(realtime_pacing)

        self._ws: WebSocketTransportProtocol | None = None
        self._stream_id: str | None = None
        self._stream_ready = asyncio.Event()
        self._play_lock = asyncio.Lock()
        self._send_lock = asyncio.Lock()
        self._stop_requested = False
        self._is_playing = False
        self._current_rms = 0.0
        self._closed = False

        self._checkpoint_waiters: dict[str, asyncio.Event] = {}
        self._clear_ack_event = asyncio.Event()
        self._checkpoint_seq = 0
        self._pending_control_tasks: set[asyncio.Task[Any]] = set()

        self.frames_sent: int = 0
        self.clear_audio_count: int = 0
        self.checkpoints_sent: int = 0
        self.checkpoints_acked: int = 0
        self.dropped_outbound_frames: int = 0

    def bind_stream(
        self,
        *,
        websocket: WebSocketTransportProtocol,
        stream_id: str,
    ) -> None:
        self._ws = websocket
        self._stream_id = stream_id
        self._stream_ready.set()

    def mark_disconnected(self) -> None:
        self._closed = True
        self._stop_requested = True
        self._is_playing = False
        self._current_rms = 0.0
        self._stream_ready.set()
        for ev in self._checkpoint_waiters.values():
            ev.set()
        self._clear_ack_event.set()

    def handle_played_stream(self, checkpoint_name: str) -> None:
        ev = self._checkpoint_waiters.get(checkpoint_name)
        if ev is not None:
            self.checkpoints_acked += 1
            ev.set()

    def handle_cleared_audio(self) -> None:
        self._clear_ack_event.set()

    async def _send_json(self, payload: Mapping[str, Any]) -> bool:
        if self._closed or self._ws is None:
            return False
        try:
            async with self._send_lock:
                await self._ws.send_text(json.dumps(payload))
            return True
        except Exception as exc:  # noqa: BLE001
            logger.debug("Vobiz WS send failed: %s", type(exc).__name__)
            self.mark_disconnected()
            return False

    async def _send_clear_audio(self) -> None:
        if not self._stream_id or self._closed or self._ws is None:
            return
        self.clear_audio_count += 1
        await self._send_json(
            {
                "event": "clearAudio",
                "streamId": self._stream_id,
            }
        )

    def _on_control_task_done(self, task: asyncio.Task[Any]) -> None:
        self._pending_control_tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.debug("Vobiz control task ended with %s", type(exc).__name__)

    def stop(self) -> None:
        """Immediately halt active playback and enqueue Vobiz `clearAudio` flush."""
        self._stop_requested = True
        self._is_playing = False
        self._current_rms = 0.0
        for ev in self._checkpoint_waiters.values():
            ev.set()
        if self._closed or not self._stream_id or self._ws is None:
            return
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(self._send_clear_audio(), name="vobiz-clear-audio")
            self._pending_control_tasks.add(task)
            task.add_done_callback(self._on_control_task_done)
        except RuntimeError:
            pass

    async def close(self, *, drain_timeout_seconds: float = 0.25) -> None:
        """Stop playback, await or cancel tracked `clearAudio` tasks, and release waiters."""
        self.mark_disconnected()
        pending = [t for t in self._pending_control_tasks if not t.done()]
        if pending:
            done, still_pending = await asyncio.wait(
                pending,
                timeout=max(0.05, float(drain_timeout_seconds)),
            )
            for t in done:
                if not t.cancelled():
                    t.exception()
            for t in still_pending:
                t.cancel()
            if still_pending:
                await asyncio.gather(*still_pending, return_exceptions=True)
        self._pending_control_tasks.clear()

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    @property
    def current_playback_rms(self) -> float:
        return self._current_rms

    async def _emit_paced_frames(
        self,
        frames: list[bytes],
        *,
        turn_id: int | None,
        should_continue: Callable[[], bool] | None,
        send_checkpoint: bool = True,
    ) -> tuple[float, bool, int, float | None, float | None]:
        if self._closed:
            return 0.0, True, 0, None, None

        await self._stream_ready.wait()
        if self._closed or not self._stream_id:
            return 0.0, True, 0, None, None

        # Bound burst size to protect against unbounded memory growth
        if len(frames) > self._max_outbound_buffer_frames * 4:
            self.dropped_outbound_frames += len(frames) - (self._max_outbound_buffer_frames * 4)
            frames = frames[: self._max_outbound_buffer_frames * 4]

        frame_sec = self._frame_duration_ms / 1000.0
        started_perf = time.perf_counter()
        frames_dispatched = 0
        interrupted = False
        underflows = 0

        for idx, frame_bytes in enumerate(frames):
            if self._stop_requested or self._closed:
                interrupted = True
                break
            if should_continue is not None and not should_continue():
                self.stop()
                interrupted = True
                break

            self._current_rms = compute_vobiz_frame_rms(
                frame_bytes,
                content_type=self._target_content_type,
                endianness=self._output_endianness,
            )
            payload_b64 = base64.b64encode(frame_bytes).decode("ascii")
            ok = await self._send_json(
                {
                    "event": "playAudio",
                    "streamId": self._stream_id,
                    "media": {
                        "contentType": self._target_content_type,
                        "sampleRate": self._target_sample_rate,
                        "payload": payload_b64,
                    },
                }
            )
            if not ok:
                interrupted = True
                break
            frames_dispatched += 1
            self.frames_sent += 1

            # Pace outbound frames after brief prebuffer so barge-in & clearAudio remain instant
            if self._realtime_pacing and idx + 1 >= self._prebuffer_frames:
                target_elapsed = (idx + 1 - self._prebuffer_frames) * frame_sec
                actual_elapsed = time.perf_counter() - started_perf
                sleep_s = target_elapsed - actual_elapsed
                if sleep_s > 0.001:
                    await asyncio.sleep(sleep_s)
                elif sleep_s < -frame_sec:
                    underflows += 1

        if send_checkpoint and not interrupted and frames_dispatched > 0 and self._stream_id:
            self._checkpoint_seq += 1
            cp_name = f"turn_{turn_id or 0}_{self._checkpoint_seq}"
            cp_event = asyncio.Event()
            self._checkpoint_waiters[cp_name] = cp_event
            try:
                if await self._send_json(
                    {
                        "event": "checkpoint",
                        "streamId": self._stream_id,
                        "name": cp_name,
                    }
                ):
                    self.checkpoints_sent += 1
                    try:
                        await asyncio.wait_for(
                            cp_event.wait(),
                            timeout=self._checkpoint_ack_timeout,
                        )
                    except asyncio.TimeoutError:
                        # Cleanly tolerate missing playedStream ack without stalling turns
                        pass
            finally:
                self._checkpoint_waiters.pop(cp_name, None)

        completed_perf = time.perf_counter()
        self._current_rms = 0.0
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

        frames = prepare_outbound_vobiz_frames(
            samples,
            source_sample_rate=sample_rate,
            channels=channels,
            target_content_type=self._target_content_type,
            target_sample_rate=self._target_sample_rate,
            frame_duration_ms=self._frame_duration_ms,
            output_endianness=self._output_endianness,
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
                    send_checkpoint=True,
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

                    frames = prepare_outbound_vobiz_frames(
                        samples,
                        source_sample_rate=rate,
                        channels=ch,
                        target_content_type=self._target_content_type,
                        target_sample_rate=self._target_sample_rate,
                        frame_duration_ms=self._frame_duration_ms,
                        output_endianness=self._output_endianness,
                    )
                    if not frames:
                        continue

                    dur, chunk_int, underflows, s_perf, c_perf = await self._emit_paced_frames(
                        frames,
                        turn_id=turn_id,
                        should_continue=should_continue,
                        send_checkpoint=False,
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

                if not interrupted and total_dur > 0 and self._stream_id:
                    self._checkpoint_seq += 1
                    cp_name = f"turn_{turn_id or 0}_{self._checkpoint_seq}"
                    cp_event = asyncio.Event()
                    self._checkpoint_waiters[cp_name] = cp_event
                    try:
                        if await self._send_json(
                            {
                                "event": "checkpoint",
                                "streamId": self._stream_id,
                                "name": cp_name,
                            }
                        ):
                            self.checkpoints_sent += 1
                            try:
                                await asyncio.wait_for(
                                    cp_event.wait(),
                                    timeout=self._checkpoint_ack_timeout,
                                )
                            except asyncio.TimeoutError:
                                pass
                    finally:
                        self._checkpoint_waiters.pop(cp_name, None)
                    last_completed = time.perf_counter()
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


class VobizCallSessionBridge:
    """Connects one Vobiz WebSocket media stream to paired `AudioInputSource` / `AudioOutputSink`."""

    def __init__(
        self,
        *,
        call_id: str,
        target_sample_rate: int = 16000,
        frame_duration_ms: int = 20,
        max_input_queue_frames: int = 250,
        prebuffer_frames: int = 2,
        input_endianness: str = "little",
        output_endianness: str = "little",
        realtime_pacing: bool = True,
    ) -> None:
        self.call_id = call_id
        self.stream_id: str | None = None
        self.vobiz_call_id: str | None = None
        self.inbound_media_format: tuple[str, int] | None = None
        self.started_event = asyncio.Event()
        self.closed_event = asyncio.Event()
        self.terminal_reason: str | None = None

        self.audio_in = VobizAudioInputSource(
            target_sample_rate=target_sample_rate,
            max_queue_size=max_input_queue_frames,
            input_endianness=input_endianness,
            device_label=f"Vobiz WS ({call_id})",
        )
        self.audio_out = VobizAudioOutputSink(
            target_content_type="audio/x-l16",
            target_sample_rate=target_sample_rate,
            frame_duration_ms=frame_duration_ms,
            prebuffer_frames=prebuffer_frames,
            output_endianness=output_endianness,
            realtime_pacing=realtime_pacing,
        )

    async def handle_websocket(self, websocket: WebSocketTransportProtocol) -> None:
        """Pump inbound Vobiz WebSocket JSON events until stream stop or disconnect."""
        try:
            while not self.closed_event.is_set():
                try:
                    raw_msg = await websocket.receive_text()
                except Exception:  # noqa: BLE001
                    break

                if not raw_msg:
                    continue
                try:
                    msg = json.loads(raw_msg)
                except ValueError:
                    continue
                if not isinstance(msg, Mapping):
                    continue

                event = str(msg.get("event") or "").strip()
                if event == "start":
                    start_obj = msg.get("start") if isinstance(msg.get("start"), Mapping) else msg
                    stream_id = str(
                        start_obj.get("streamId")
                        or start_obj.get("stream_id")
                        or msg.get("streamId")
                        or ""
                    ).strip()
                    vobiz_call_id = str(
                        start_obj.get("callId")
                        or start_obj.get("call_id")
                        or msg.get("callId")
                        or ""
                    ).strip()
                    c_type, s_rate = parse_vobiz_media_format(
                        start_obj.get("mediaFormat") or start_obj.get("contentType")
                    )
                    self.stream_id = stream_id or self.call_id
                    self.vobiz_call_id = vobiz_call_id or None
                    self.inbound_media_format = (c_type, s_rate)
                    self.audio_in.configure_inbound_format(
                        content_type=c_type,
                        sample_rate_hz=s_rate,
                    )
                    self.audio_out.bind_stream(websocket=websocket, stream_id=self.stream_id)
                    self.started_event.set()
                elif event == "media":
                    media_obj = msg.get("media") if isinstance(msg.get("media"), Mapping) else msg
                    payload_b64 = str(media_obj.get("payload") or "").strip()
                    if payload_b64:
                        self.audio_in.push_encoded_media(payload_b64)
                elif event == "dtmf":
                    dtmf_obj = msg.get("dtmf") if isinstance(msg.get("dtmf"), Mapping) else msg
                    digit = str(dtmf_obj.get("digit") or "").strip()
                    if digit:
                        self.audio_in.record_dtmf(digit)
                elif event == "playedStream":
                    name = str(
                        msg.get("name")
                        or (msg.get("playedStream") or {}).get("name")
                        or ""
                    ).strip()
                    if name:
                        self.audio_out.handle_played_stream(name)
                elif event == "clearedAudio":
                    self.audio_out.handle_cleared_audio()
                elif event in ("stop", "stopped"):
                    self.terminal_reason = f"vobiz_{event}"
                    self.audio_in.mark_remote_hangup()
                    break
        finally:
            await self.close(websocket=websocket, remote_disconnect=True)

    async def close(
        self,
        *,
        websocket: WebSocketTransportProtocol | None = None,
        remote_disconnect: bool = False,
    ) -> None:
        if not self.terminal_reason:
            self.terminal_reason = "bridge_closed"
        if remote_disconnect or self.terminal_reason in ("vobiz_stop", "vobiz_stopped"):
            self.audio_in.mark_remote_hangup()
        await self.audio_out.close()
        self.audio_in.stop()
        self.started_event.set()
        self.closed_event.set()
        if websocket is not None and self.stream_id:
            try:
                await websocket.send_text(
                    json.dumps({"event": "stop", "streamId": self.stream_id})
                )
            except Exception:  # noqa: BLE001
                pass
            try:
                await websocket.close(code=1000)
            except Exception:  # noqa: BLE001
                pass
