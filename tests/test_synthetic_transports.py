"""Tests for test-only `SyntheticAudioInput`, `SyntheticAudioOutput`, and `SyntheticCallEventSink`."""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from config.settings import Settings
from llm import LLMRouterResult
from runtime import AudioInputSource, AudioOutputSink, CallEventSink, CallSessionContext, CascadeCallRunner
from runtime.testing_transports import (
    SyntheticAudioInput,
    SyntheticAudioOutput,
    SyntheticCallEventSink,
)
from services.sarvam_stt import TranscriptEvent
from services.sarvam_tts import TTSResult


def test_synthetic_transports_satisfy_protocols_without_sounddevice() -> None:
    audio_in = SyntheticAudioInput()
    audio_out = SyntheticAudioOutput()
    event_sink = SyntheticCallEventSink()

    assert isinstance(audio_in, AudioInputSource)
    assert isinstance(audio_out, AudioOutputSink)
    assert isinstance(event_sink, CallEventSink)
    assert "sounddevice" not in sys.modules or audio_in.device_name == "SyntheticAudioInput"


def test_synthetic_audio_input_frames_eof_and_output_capture() -> None:
    async def _run() -> None:
        pcm = np.full(1600, 300, dtype="<i2").tobytes()
        audio_in = SyntheticAudioInput(frames=[pcm, pcm], auto_eof=True)
        loop = asyncio.get_running_loop()
        q = audio_in.start(loop)
        assert audio_in.is_active is True
        c1 = await asyncio.wait_for(q.get(), timeout=1.0)
        c2 = await asyncio.wait_for(q.get(), timeout=1.0)
        eof = await asyncio.wait_for(q.get(), timeout=1.0)
        assert c1 == pcm and c2 == pcm and eof is None
        audio_in.close()
        assert audio_in.closed is True
        assert audio_in.is_active is False

        audio_out = SyntheticAudioOutput(simulated_playback_delay_seconds=0.005)
        samples = np.full(800, 450, dtype=np.int16)
        res = await audio_out.play_audio(samples, 16000, 1, turn_id=1)
        assert res.interrupted is False
        assert audio_out.total_samples_captured == 800
        assert len(audio_out.captured_clips) == 1
        assert audio_out.captured_clips[0].turn_id == 1

        # Verify stream playback & stop() interruption
        async def _chunks() -> AsyncIterator[SimpleNamespace]:
            yield SimpleNamespace(samples=np.full(200, 100, dtype=np.int16), sample_rate=16000, channels=1)
            audio_out.stop()
            yield SimpleNamespace(samples=np.full(200, 100, dtype=np.int16), sample_rate=16000, channels=1)

        res_stream = await audio_out.play_stream(_chunks(), turn_id=2)
        assert res_stream.interrupted is True
        assert 2 in audio_out.interrupted_turns
        assert audio_out.stop_calls >= 1

    asyncio.run(_run())


def test_cascade_runner_executes_with_synthetic_transports(tmp_path: Path) -> None:
    async def _run() -> None:
        prompt_path = tmp_path / "prompt.txt"
        prompt_path.write_text("You are Sara.", encoding="utf-8")
        settings = Settings(
            sarvam_api_key="test-sarvam",
            gemini_api_key="test-gemini",
            sara_system_prompt_path=prompt_path,
            agent_id="btech_qualification",
            agent_name="Sara",
            agent_role_adapter="generic",
            agent_require_identity_verification=False,
            tts_post_playback_delay_seconds=0.005,
            vad_enabled=False,
            log_dir=tmp_path,
        )
        pcm = np.full(1600, 400, dtype="<i2").tobytes()
        audio_in = SyntheticAudioInput(frames=[pcm, pcm])
        audio_out = SyntheticAudioOutput(simulated_playback_delay_seconds=0.005)
        sink = SyntheticCallEventSink()

        class _STT:
            chunks_sent = 0
            events_received = 0

            async def connect(self) -> None:
                return None

            async def stream_audio(self, q: asyncio.Queue[bytes | None], stop_event: Any = None, on_chunk_sent: Any = None) -> None:
                while stop_event is None or not stop_event.is_set():
                    try:
                        c = await asyncio.wait_for(q.get(), timeout=0.05)
                    except asyncio.TimeoutError:
                        continue
                    if c is None:
                        break
                    self.chunks_sent += 1
                    if on_chunk_sent is not None:
                        on_chunk_sent(c, self.chunks_sent)

            async def receive_transcripts(self, on_event: Any) -> None:
                on_event(TranscriptEvent(kind="final", text="Explain online B.Tech fees", utterance_idx=0))
                await asyncio.wait_for(audio_out.playback_started_event.wait(), timeout=2.0)
                await asyncio.sleep(0.05)
                raise asyncio.CancelledError

            async def close(self) -> None:
                return None

        class _LLM:
            last_turn_telemetry = {
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
                "used_fallback": False,
                "usage": {"input_tokens": 5, "output_tokens": 6, "total_tokens": 11},
                "timing": None,
            }

            def reset_conversation_history(self) -> None:
                return None

            async def generate_reply_result(self, text: str, **_kw: Any) -> LLMRouterResult:
                return LLMRouterResult(
                    text=f"Sure: {text}",
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    latency_seconds=0.01,
                    used_fallback=False,
                )

            async def generate_reply(self, text: str, **_kw: Any) -> str:
                return f"Sure: {text}"

            async def close(self) -> None:
                return None

        class _TTS:
            async def synthesize(self, _text: str, **_kw: Any) -> TTSResult:
                return TTSResult(
                    samples=np.full(320, 500, dtype=np.int16),
                    sample_rate=16000,
                    channels=1,
                    language_code="en-IN",
                    duration_seconds=0.02,
                )

            async def close(self) -> None:
                return None

        ctx = CallSessionContext(
            session_id="sess-syn-1",
            agent_id="btech_qualification",
            settings=settings,
            prompt_text="You are Sara.",
        )
        runner = CascadeCallRunner(
            ctx,
            audio_in=audio_in,
            audio_out=audio_out,
            event_sink=sink,
            logger=logging.getLogger("test_synthetic"),
            llm_router=_LLM(),  # type: ignore[arg-type]
            stt_client=_STT(),
            tts_client=_TTS(),
            show_terminal_output=False,
        )
        rc = await runner.run()
        assert rc == 0
        assert audio_out.total_samples_captured == 320
        assert len(sink.started_events) == 1
        assert len(sink.transcript_turns) == 2
        assert len(sink.completed_events) == 1

    asyncio.run(_run())
