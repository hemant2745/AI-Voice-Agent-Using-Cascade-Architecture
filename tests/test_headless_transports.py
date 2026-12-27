"""Stage 4A offline tests for protocol transports, desktop wrappers, and CascadeCallRunner."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from audio.speaker import PlaybackResult
from config.settings import Settings
from llm.models import LLMRouterResult
from runtime import (
    AudioInputSource,
    AudioOutputSink,
    CallEventSink,
    CallSessionContext,
    CascadeCallRunner,
    LocalDesktopAudioInput,
    LocalDesktopAudioOutput,
    LocalDesktopCallEventSink,
)
from services.sarvam_stt import TranscriptEvent
from services.sarvam_tts import TTSResult
from storage import SessionOutcome, SQLiteCallStorage
from workflows.models import StudentContext


def _pcm_chunk(amplitude: int, samples: int = 1600) -> bytes:
    return np.full(samples, amplitude, dtype="<i2").tobytes()


def _make_settings(tmp_path: Path, *, agent_id: str = "sara_post_admission") -> Settings:
    tmp_path.mkdir(parents=True, exist_ok=True)
    prompt_file = tmp_path / "sara_system_prompt.txt"
    if not prompt_file.exists():
        prompt_file.write_text("You are Sara.", encoding="utf-8")
    return Settings(
        sarvam_api_key="test-sarvam-secret",
        gemini_api_key="test-gemini-secret",
        gemini_model="gemini-3.5-flash-lite",
        sara_system_prompt_path=prompt_file,
        agent_id=agent_id,
        agent_name="Sara",
        agent_role_adapter="generic",
        agent_require_identity_verification=False,
        tts_post_playback_delay_seconds=0.01,
        audio_queue_size=16,
        vad_enabled=True,
        vad_rms_threshold=100.0,
        vad_min_speech_duration_ms=200,
        vad_silence_duration_ms=300,
        vad_preroll_chunks=2,
        barge_in_enabled=True,
        barge_in_rms_threshold=800.0,
        barge_in_echo_ratio=1.5,
        barge_in_min_consecutive_chunks=2,
        log_dir=tmp_path,
    )


class _DummyRawMic:
    def __init__(self) -> None:
        self.device_name = "Dummy Mic"
        self.is_active = True
        self.stream_error: str | None = None
        self.needs_resampling = False
        self.capture_sample_rate = 16000
        self.capture_channels = 1
        self.queue: asyncio.Queue[bytes | None] | None = None
        self.closed = False

    def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
        self.queue = asyncio.Queue(maxsize=16)
        return self.queue

    def close(self) -> None:
        self.closed = True
        self.is_active = False
        if self.queue is not None:
            try:
                self.queue.put_nowait(None)
            except asyncio.QueueFull:
                pass


class _DummyRawSpeaker:
    def __init__(self, *, with_stream: bool = True) -> None:
        self.is_playing = False
        self.current_playback_rms = 0.0
        self.stopped_calls = 0
        self.play_calls: list[tuple[int, int, int | None]] = []
        if with_stream:
            self.play_stream = self._native_play_stream  # type: ignore[method-assign]

    async def play(
        self,
        samples: Any,
        sample_rate: int,
        channels: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        del should_continue
        self.play_calls.append((len(samples), sample_rate, turn_id))
        return PlaybackResult(
            duration_seconds=0.05,
            interrupted=False,
            underflow_count=0,
            playback_wall_ms=5.0,
        )

    async def _native_play_stream(
        self,
        chunks: AsyncIterator[Any],
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        del should_continue, turn_id
        count = 0
        async for _chunk in chunks:
            count += 1
        return PlaybackResult(
            duration_seconds=0.05 * max(count, 1),
            interrupted=False,
            underflow_count=0,
            playback_wall_ms=5.0,
        )

    def stop(self) -> None:
        self.stopped_calls += 1
        self.is_playing = False


class _HeadlessAudioInput:
    """Pure in-memory AudioInputSource double requiring zero sounddevice hardware."""

    def __init__(self, name: str = "HeadlessWS") -> None:
        self._name = name
        self._active = False
        self._stream_error: str | None = None
        self.queue: asyncio.Queue[bytes | None] | None = None
        self.stop_calls = 0
        self.close_calls = 0
        self.eof_pushed = False

    def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
        self.queue = asyncio.Queue(maxsize=32)
        self._active = True
        return self.queue

    def stop(self) -> None:
        self.stop_calls += 1
        self._active = False
        if self.queue is not None and not self.eof_pushed:
            self.eof_pushed = True
            try:
                self.queue.put_nowait(None)
            except asyncio.QueueFull:
                pass

    def close(self) -> None:
        self.close_calls += 1
        self.stop()

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def stream_error(self) -> str | None:
        return self._stream_error

    @property
    def device_name(self) -> str:
        return self._name


class _HeadlessAudioOutput:
    """Pure in-memory AudioOutputSink double tracking playback, interruptions, and stops."""

    def __init__(self, *, hold_event: asyncio.Event | None = None) -> None:
        self._is_playing = False
        self._rms = 0.0
        self.stop_calls = 0
        self.played_turn_ids: list[int | None] = []
        self.played_sample_counts: list[int] = []
        self.interrupted_turns: list[int | None] = []
        self._stop_signal = asyncio.Event()
        self._hold_event = hold_event
        self.playback_started_event = asyncio.Event()

    async def play_audio(
        self,
        samples: Any,
        sample_rate: int,
        channels: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        del sample_rate, channels
        self._stop_signal.clear()
        self._is_playing = True
        self._rms = 500.0
        self.played_turn_ids.append(turn_id)
        self.played_sample_counts.append(len(samples))
        self.playback_started_event.set()
        interrupted = False
        try:
            if self._hold_event is not None and turn_id == 1:
                while not self._hold_event.is_set() and not self._stop_signal.is_set():
                    if should_continue is not None and not should_continue():
                        interrupted = True
                        break
                    await asyncio.sleep(0.01)
                if self._stop_signal.is_set():
                    interrupted = True
            else:
                await asyncio.sleep(0.01)
                if self._stop_signal.is_set() or (
                    should_continue is not None and not should_continue()
                ):
                    interrupted = True
        finally:
            self._is_playing = False
            self._rms = 0.0
        if interrupted:
            self.interrupted_turns.append(turn_id)
        return PlaybackResult(
            duration_seconds=0.05,
            interrupted=interrupted,
            underflow_count=0,
            playback_wall_ms=10.0,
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
        self._stop_signal.clear()
        self._is_playing = True
        self._rms = 500.0
        total_samples = 0
        interrupted = False
        self.played_turn_ids.append(turn_id)
        self.playback_started_event.set()
        try:
            async for chunk in chunks:
                if self._stop_signal.is_set() or (
                    should_continue is not None and not should_continue()
                ):
                    interrupted = True
                    break
                total_samples += len(getattr(chunk, "samples", ()))
        finally:
            self._is_playing = False
            self._rms = 0.0
        self.played_sample_counts.append(total_samples)
        if interrupted:
            self.interrupted_turns.append(turn_id)
        return PlaybackResult(
            duration_seconds=0.05,
            interrupted=interrupted,
            underflow_count=0,
            playback_wall_ms=10.0,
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


class _RecordingEventSink:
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


class _FakeLLMRouter:
    def __init__(self, reply_prefix: str = "Reply") -> None:
        self.reply_prefix = reply_prefix
        self.calls: list[str] = []
        self.reset_calls = 0
        self.closed = False
        self.last_turn_telemetry: dict[str, Any] = {
            "provider": "fake_llm",
            "model": "fake-model-v1",
            "used_fallback": False,
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            "timing": None,
        }

    def reset_conversation_history(self) -> None:
        self.reset_calls += 1

    async def generate_reply_result(
        self,
        user_text: str,
        *,
        turn_id: int | None = None,
        system_instruction: str | None = None,
        stream_tts_chunks: bool = True,
    ) -> LLMRouterResult:
        del turn_id, system_instruction, stream_tts_chunks
        self.calls.append(user_text)
        return LLMRouterResult(
            text=f"{self.reply_prefix}: {user_text}",
            provider="fake_llm",
            model="fake-model-v1",
            latency_seconds=0.012,
            used_fallback=False,
        )

    async def generate_reply(
        self,
        user_text: str,
        *,
        turn_id: int | None = None,
        system_instruction: str | None = None,
    ) -> str:
        res = await self.generate_reply_result(
            user_text,
            turn_id=turn_id,
            system_instruction=system_instruction,
        )
        return res.text

    async def close(self) -> None:
        self.closed = True


class _FakeTTS:
    def __init__(self) -> None:
        self.synthesized: list[str] = []
        self.closed = False

    async def synthesize(self, text: str, *, turn_id: int | None = None) -> TTSResult:
        del turn_id
        self.synthesized.append(text)
        return TTSResult(
            samples=np.full(320, 400, dtype=np.int16),
            sample_rate=16000,
            channels=1,
            language_code="en-IN",
            duration_seconds=0.04,
        )

    async def close(self) -> None:
        self.closed = True


def test_protocol_conformance_desktop_and_headless(tmp_path: Path) -> None:
    """Both desktop compatibility wrappers and pure headless doubles satisfy Protocols."""
    raw_mic = _DummyRawMic()
    raw_speaker = _DummyRawSpeaker()
    storage = SQLiteCallStorage(db_path=tmp_path / "proto.db")
    settings = _make_settings(tmp_path)

    desktop_in = LocalDesktopAudioInput(raw_mic)  # type: ignore[arg-type]
    desktop_out = LocalDesktopAudioOutput(raw_speaker)  # type: ignore[arg-type]
    desktop_sink = LocalDesktopCallEventSink(
        storage=storage,
        settings=settings,
        logger=logging.getLogger("test"),
    )
    headless_in = _HeadlessAudioInput()
    headless_out = _HeadlessAudioOutput()
    headless_sink = _RecordingEventSink()

    assert isinstance(desktop_in, AudioInputSource)
    assert isinstance(desktop_out, AudioOutputSink)
    assert isinstance(desktop_sink, CallEventSink)
    assert isinstance(headless_in, AudioInputSource)
    assert isinstance(headless_out, AudioOutputSink)
    assert isinstance(headless_sink, CallEventSink)


def test_call_session_context_immutability(tmp_path: Path) -> None:
    """CallSessionContext freezes metadata and prevents external mutation."""
    settings = _make_settings(tmp_path)
    raw_meta = {"campaign_id": "cmp-1", "extra": "alpha"}
    ctx = CallSessionContext(
        session_id="sess-immutable",
        agent_id="sara_post_admission",
        settings=settings,
        prompt_text="Prompt A",
        runtime_metadata=raw_meta,
    )
    raw_meta["campaign_id"] = "mutated"
    assert ctx.runtime_metadata["campaign_id"] == "cmp-1"
    assert isinstance(ctx.runtime_metadata, MappingProxyType)
    with pytest.raises(TypeError):
        ctx.runtime_metadata["campaign_id"] = "hacked"  # type: ignore[index]


def test_local_desktop_audio_input_and_output_adapters() -> None:
    """Desktop wrappers delegate queue lifecycle, playback, stream fallback, and stop."""

    async def _run() -> None:
        raw_mic = _DummyRawMic()
        desktop_in = LocalDesktopAudioInput(raw_mic)  # type: ignore[arg-type]
        loop = asyncio.get_running_loop()
        q = desktop_in.start(loop)
        assert desktop_in.is_active is True
        assert desktop_in.device_name == "Dummy Mic"
        assert desktop_in.stream_error is None
        desktop_in.stop()
        assert raw_mic.closed is True
        assert desktop_in.is_active is False
        assert await q.get() is None

        raw_speaker_no_stream = _DummyRawSpeaker(with_stream=False)
        desktop_out = LocalDesktopAudioOutput(raw_speaker_no_stream)  # type: ignore[arg-type]
        assert desktop_out.unwrapped is raw_speaker_no_stream

        async def _chunks() -> AsyncIterator[SimpleNamespace]:
            yield SimpleNamespace(
                samples=np.full(160, 200, dtype=np.int16),
                sample_rate=16000,
                channels=1,
            )

        res = await desktop_out.play_stream(_chunks(), turn_id=7)
        assert res.duration_seconds == pytest.approx(0.05)
        assert len(raw_speaker_no_stream.play_calls) == 1
        assert raw_speaker_no_stream.play_calls[0][2] == 7
        desktop_out.stop()
        assert raw_speaker_no_stream.stopped_calls == 1

    asyncio.run(_run())


def test_local_desktop_call_event_sink_persists_sqlite_lifecycle(tmp_path: Path) -> None:
    """LocalDesktopCallEventSink initializes, writes turns, and finalizes SQLite storage."""

    async def _run() -> None:
        settings = _make_settings(tmp_path)
        db = SQLiteCallStorage(db_path=tmp_path / "sink_test.db")
        sink = LocalDesktopCallEventSink(
            storage=db,
            settings=settings,
            logger=logging.getLogger("test"),
        )
        await sink.on_call_started(
            session_id="sess-db-1",
            agent_id="sara_post_admission",
            mode="general",
        )
        assert sink.storage_ready is True
        await sink.on_transcript_turn(
            session_id="sess-db-1",
            turn_number=1,
            speaker="student",
            message_text="Hello Sara",
            workflow_stage="greeting",
            response_source="stt",
        )
        await sink.on_transcript_turn(
            session_id="sess-db-1",
            turn_number=1,
            speaker="sara",
            message_text="Namaste!",
            workflow_stage="greeting",
            response_source="gemini",
        )
        sink.update_call_window(
            call_started_at="2026-01-01T00:00:00+00:00",
            call_ended_at="2026-01-01T00:00:10+00:00",
        )
        await sink.on_call_completed(
            session_id="sess-db-1",
            outcome=SessionOutcome.COMPLETED_VERIFIED.value,
            duration_seconds=10.0,
            completed_normally=True,
            final_stage="greeting",
        )
        assert sink.sqlite_finalized_ok is True

        # Re-open SQLite directly to verify persistence survived close().
        conn = sqlite3.connect(str(tmp_path / "sink_test.db"))
        conn.row_factory = sqlite3.Row
        sess_row = conn.execute(
            "SELECT * FROM call_sessions WHERE session_id = ?",
            ("sess-db-1",),
        ).fetchone()
        msg_rows = conn.execute(
            "SELECT * FROM transcript_messages WHERE session_id = ? ORDER BY turn_number ASC, rowid ASC",
            ("sess-db-1",),
        ).fetchall()
        conn.close()

        assert sess_row is not None
        assert sess_row["session_outcome"] == SessionOutcome.COMPLETED_VERIFIED.value
        assert len(msg_rows) == 2

    asyncio.run(_run())


def test_cascade_call_runner_headless_session_and_event_sink(tmp_path: Path) -> None:
    """CascadeCallRunner runs a complete isolated call without hardware mic/speaker."""

    async def _run() -> None:
        settings = _make_settings(tmp_path)
        audio_in = _HeadlessAudioInput("HeadlessTestIn")
        audio_out = _HeadlessAudioOutput()
        event_sink = _RecordingEventSink()
        llm = _FakeLLMRouter("HeadlessReply")
        tts = _FakeTTS()

        class _SingleTurnSTT:
            chunks_sent = 0
            events_received = 0

            async def connect(self) -> None:
                return None

            async def stream_audio(
                self,
                audio_queue: asyncio.Queue[bytes | None],
                stop_event: asyncio.Event | None = None,
                on_chunk_sent: Any = None,
            ) -> None:
                del on_chunk_sent
                while stop_event is None or not stop_event.is_set():
                    try:
                        chunk = await asyncio.wait_for(audio_queue.get(), timeout=0.05)
                    except asyncio.TimeoutError:
                        continue
                    if chunk is None:
                        break
                    self.chunks_sent += 1

            async def receive_transcripts(self, on_event: Any) -> None:
                self.events_received += 1
                on_event(
                    TranscriptEvent(
                        kind="final",
                        text="Tell me about my course details",
                        utterance_idx=0,
                    )
                )
                await asyncio.wait_for(audio_out.playback_started_event.wait(), timeout=2.0)
                await asyncio.sleep(0.08)
                audio_in.stop()
                raise asyncio.CancelledError

            async def close(self) -> None:
                return None

        ctx = CallSessionContext(
            session_id="sess-headless-1",
            agent_id="sara_post_admission",
            settings=settings,
            prompt_text="You are Sara.",
        )
        runner = CascadeCallRunner(
            ctx,
            audio_in=audio_in,
            audio_out=audio_out,
            event_sink=event_sink,
            logger=logging.getLogger("test"),
            llm_router=llm,  # type: ignore[arg-type]
            stt_client=_SingleTurnSTT(),
            tts_client=tts,
            show_terminal_output=False,
        )
        rc = await runner.run()
        assert rc == 0
        assert audio_in.close_calls >= 1
        assert audio_in.eof_pushed is True
        assert llm.closed is True
        assert tts.closed is True
        assert audio_out.stop_calls >= 1
        assert len(audio_out.played_turn_ids) == 1

        assert len(event_sink.started_events) == 1
        assert event_sink.started_events[0]["session_id"] == "sess-headless-1"
        assert len(event_sink.transcript_turns) == 2
        assert event_sink.transcript_turns[0]["speaker"] == "student"
        assert event_sink.transcript_turns[1]["speaker"] == "sara"
        assert "HeadlessReply: Tell me about my course details" in event_sink.transcript_turns[1]["message_text"]
        assert len(event_sink.latency_turns) == 1
        assert event_sink.latency_turns[0]["metrics"]["llm_provider"] == "fake_llm"
        assert len(event_sink.completed_events) == 1
        telemetry = event_sink.completed_events[0]["call_telemetry"]
        assert isinstance(telemetry, dict)
        assert telemetry["session_id"] == "sess-headless-1"
        assert telemetry["turns"] == 1
        assert telemetry["tts_chars"] > 0

    asyncio.run(_run())


def test_cascade_call_runner_headless_barge_in_stops_output_sink(tmp_path: Path) -> None:
    """Barge-in during active playback invokes AudioOutputSink.stop() and handles follow-up turn."""

    async def _run() -> None:
        settings = _make_settings(tmp_path)
        audio_in = _HeadlessAudioInput("HeadlessBargeIn")
        hold_turn1 = asyncio.Event()
        audio_out = _HeadlessAudioOutput(hold_event=hold_turn1)
        event_sink = _RecordingEventSink()
        llm = _FakeLLMRouter("Ack")
        tts = _FakeTTS()

        class _BargeInSTT:
            chunks_sent = 0
            events_received = 0

            async def connect(self) -> None:
                return None

            async def stream_audio(
                self,
                audio_queue: asyncio.Queue[bytes | None],
                stop_event: asyncio.Event | None = None,
                on_chunk_sent: Any = None,
            ) -> None:
                del on_chunk_sent
                while stop_event is None or not stop_event.is_set():
                    try:
                        chunk = await asyncio.wait_for(audio_queue.get(), timeout=0.05)
                    except asyncio.TimeoutError:
                        continue
                    if chunk is None:
                        break
                    self.chunks_sent += 1

            async def receive_transcripts(self, on_event: Any) -> None:
                on_event(TranscriptEvent(kind="final", text="First prompt", utterance_idx=0))
                await asyncio.wait_for(audio_out.playback_started_event.wait(), timeout=2.0)
                audio_out.playback_started_event.clear()

                # Trigger acoustic activity and a 7+ word barge-in utterance during playback.
                assert audio_in.queue is not None
                await audio_in.queue.put(_pcm_chunk(2600))
                await audio_in.queue.put(_pcm_chunk(2600))
                on_event(
                    TranscriptEvent(
                        kind="final",
                        text="Excuse me Sara please stop and answer my new question",
                        utterance_idx=1,
                    )
                )
                await asyncio.wait_for(audio_out.playback_started_event.wait(), timeout=2.0)
                await asyncio.sleep(0.06)
                audio_in.stop()
                raise asyncio.CancelledError

            async def close(self) -> None:
                return None

        ctx = CallSessionContext(
            session_id="sess-barge-1",
            agent_id="sara_post_admission",
            settings=settings,
            prompt_text="You are Sara.",
        )
        runner = CascadeCallRunner(
            ctx,
            audio_in=audio_in,
            audio_out=audio_out,
            event_sink=event_sink,
            logger=logging.getLogger("test"),
            llm_router=llm,  # type: ignore[arg-type]
            stt_client=_BargeInSTT(),
            tts_client=tts,
            show_terminal_output=False,
        )
        rc = await runner.run()
        assert rc == 0
        assert audio_out.stop_calls >= 2
        assert 1 in audio_out.interrupted_turns
        assert 2 in audio_out.played_turn_ids
        assert any("stop and answer" in c for c in llm.calls)

    asyncio.run(_run())


def test_cascade_call_runner_object_level_session_isolation(tmp_path: Path) -> None:
    """Concurrent CascadeCallRunner sessions stay strictly isolated with zero shared bleed."""

    async def _run() -> None:
        settings_a = _make_settings(tmp_path / "a", agent_id="agent_alpha")
        settings_b = _make_settings(tmp_path / "b", agent_id="agent_beta")
        student_a = StudentContext(student_id="STU-A", full_name="Aarav Sharma")
        student_b = StudentContext(student_id="STU-B", full_name="Priya Verma")

        in_a, in_b = _HeadlessAudioInput("In-A"), _HeadlessAudioInput("In-B")
        out_a, out_b = _HeadlessAudioOutput(), _HeadlessAudioOutput()
        sink_a, sink_b = _RecordingEventSink(), _RecordingEventSink()
        llm_a, llm_b = _FakeLLMRouter("ReplyA"), _FakeLLMRouter("ReplyB")
        tts_a, tts_b = _FakeTTS(), _FakeTTS()

        def _make_stt(text: str, sink_out: _HeadlessAudioOutput, sink_in: _HeadlessAudioInput) -> Any:
            class _STT:
                chunks_sent = 0
                events_received = 0

                async def connect(self) -> None:
                    return None

                async def stream_audio(
                    self,
                    audio_queue: asyncio.Queue[bytes | None],
                    stop_event: asyncio.Event | None = None,
                    on_chunk_sent: Any = None,
                ) -> None:
                    del on_chunk_sent
                    while stop_event is None or not stop_event.is_set():
                        try:
                            chunk = await asyncio.wait_for(audio_queue.get(), timeout=0.05)
                        except asyncio.TimeoutError:
                            continue
                        if chunk is None:
                            break
                        self.chunks_sent += 1

                async def receive_transcripts(self, on_event: Any) -> None:
                    on_event(TranscriptEvent(kind="final", text=text, utterance_idx=0))
                    await asyncio.wait_for(sink_out.playback_started_event.wait(), timeout=2.0)
                    await asyncio.sleep(0.06)
                    sink_in.stop()
                    raise asyncio.CancelledError

                async def close(self) -> None:
                    return None

            return _STT()

        ctx_a = CallSessionContext(
            session_id="sess-iso-a",
            agent_id="agent_alpha",
            settings=settings_a,
            prompt_text="Prompt Alpha",
            student_context=student_a,
            runtime_metadata={"student_name": "Aarav Sharma"},
        )
        ctx_b = CallSessionContext(
            session_id="sess-iso-b",
            agent_id="agent_beta",
            settings=settings_b,
            prompt_text="Prompt Beta",
            student_context=student_b,
            runtime_metadata={"student_name": "Priya Verma"},
        )
        runner_a = CascadeCallRunner(
            ctx_a,
            audio_in=in_a,
            audio_out=out_a,
            event_sink=sink_a,
            logger=logging.getLogger("test.a"),
            llm_router=llm_a,  # type: ignore[arg-type]
            stt_client=_make_stt("Hello from Alpha", out_a, in_a),
            tts_client=tts_a,
            show_terminal_output=False,
        )
        runner_b = CascadeCallRunner(
            ctx_b,
            audio_in=in_b,
            audio_out=out_b,
            event_sink=sink_b,
            logger=logging.getLogger("test.b"),
            llm_router=llm_b,  # type: ignore[arg-type]
            stt_client=_make_stt("Hello from Beta", out_b, in_b),
            tts_client=tts_b,
            show_terminal_output=False,
        )

        rc_a, rc_b = await asyncio.gather(runner_a.run(), runner_b.run())
        assert rc_a == 0
        assert rc_b == 0

        assert all(t["session_id"] == "sess-iso-a" for t in sink_a.transcript_turns)
        assert all(t["session_id"] == "sess-iso-b" for t in sink_b.transcript_turns)
        assert any("Alpha" in t["message_text"] for t in sink_a.transcript_turns)
        assert not any("Beta" in t["message_text"] for t in sink_a.transcript_turns)
        assert any("Beta" in t["message_text"] for t in sink_b.transcript_turns)
        assert not any("Alpha" in t["message_text"] for t in sink_b.transcript_turns)
        assert sink_a.completed_events[0]["call_telemetry"]["agent_id"] == "agent_alpha"
        assert sink_b.completed_events[0]["call_telemetry"]["agent_id"] == "agent_beta"

    asyncio.run(_run())
