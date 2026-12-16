"""Offline unit tests for latency optimizations across STT, Gemini, TTS, and speaker."""

from __future__ import annotations

import asyncio
import logging
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import sounddevice as sd

import main as app_main
from audio.speaker import SpeakerPlaybackError, SpeakerPlayer
from audio.vad import VoiceActivityDetector
from config.settings import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_THINKING_LEVEL,
    DEFAULT_TTS_POST_PLAYBACK_DELAY_SECONDS,
    DEFAULT_VAD_SILENCE_DURATION_MS,
    ConfigurationError,
    Settings,
    load_settings,
)
from conversation.barge_in import SentenceAwareBargeInController
from conversation.state import ConversationState, ConversationStateManager
from engine.conversation_engine import ConversationEngine
from services.gemini_llm import (
    DEFAULT_RETRY_BASE_DELAY_SECONDS,
    DEFAULT_RETRY_JITTER_SECONDS,
    GeminiLLM,
)
from services.sarvam_stt import SarvamSTT, TranscriptEvent
from services.sarvam_tts import TTSResult


def _pcm_chunk(rms_val: int, samples: int = 1600) -> bytes:
    return struct.pack(f"<{samples}h", *([rms_val] * samples))


def test_settings_latency_defaults_and_thinking_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default latency parameters and GEMINI_THINKING_LEVEL validation behave cleanly."""
    assert DEFAULT_VAD_SILENCE_DURATION_MS == 600
    assert DEFAULT_TTS_POST_PLAYBACK_DELAY_SECONDS == 0.15
    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert DEFAULT_GEMINI_THINKING_LEVEL == "minimal"
    assert DEFAULT_RETRY_BASE_DELAY_SECONDS == 0.4
    assert DEFAULT_RETRY_JITTER_SECONDS == 0.2

    for key in (
        "SARVAM_API_KEY",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_THINKING_LEVEL",
        "VAD_SILENCE_DURATION_MS",
        "TTS_POST_PLAYBACK_DELAY_SECONDS",
    ):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "SARVAM_API_KEY=test-s\nGEMINI_API_KEY=test-g\nGEMINI_MODEL=gemini-3.5-flash-lite\n",
        encoding="utf-8",
    )
    settings = load_settings(env_path=env_file, require_api_keys=True, override_env=True)
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.gemini_thinking_level == "minimal"
    assert settings.vad_silence_duration_ms == 600
    assert settings.tts_post_playback_delay_seconds == 0.15

    bad_env = tmp_path / ".bad.env"
    bad_env.write_text(
        "SARVAM_API_KEY=test-s\nGEMINI_API_KEY=test-g\nGEMINI_MODEL=gemini-4-hydrogen\nGEMINI_THINKING_LEVEL=ultra\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Invalid GEMINI_THINKING_LEVEL"):
        load_settings(env_path=bad_env, require_api_keys=True, override_env=True)


def test_gemini_thinking_level_passed_and_omitted_when_default(tmp_path: Path) -> None:
    """GeminiLLM passes generation_config.thinking_level unless configured as 'default'."""
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("You are Sara.", encoding="utf-8")

    calls: list[dict[str, Any]] = []

    class _FakeStream:
        def __init__(self) -> None:
            self._events = [
                SimpleNamespace(
                    event_type="step.delta",
                    index=0,
                    delta=SimpleNamespace(type="text", text="Namaste!"),
                ),
                SimpleNamespace(
                    event_type="interaction.completed",
                    interaction=SimpleNamespace(status="completed"),
                ),
            ]
            self._idx = 0

        def __aiter__(self) -> _FakeStream:
            return self

        async def __anext__(self) -> Any:
            if self._idx >= len(self._events):
                raise StopAsyncIteration
            ev = self._events[self._idx]
            self._idx += 1
            return ev

        async def aclose(self) -> None:
            pass

    class _FakeInteractions:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            if kwargs.get("stream"):
                return _FakeStream()
            return SimpleNamespace(status="completed", output_text="Hello!", errors=None)

    fake_client = SimpleNamespace(aio=SimpleNamespace(interactions=_FakeInteractions()))

    settings_min = Settings(
        sarvam_api_key="s",
        gemini_api_key="g",
        gemini_model="gemini-4-hydrogen",
        gemini_thinking_level="minimal",
        sara_system_prompt_path=prompt_file,
        log_dir=tmp_path,
    )
    llm_min = GeminiLLM(settings_min, client_factory=lambda _k: fake_client)

    async def _run_min() -> None:
        chunks = [c async for c in llm_min.generate_reply_stream("Hi")]
        assert chunks == ["Namaste!"]
        assert await llm_min.generate_reply("Hi") == "Hello!"

    asyncio.run(_run_min())
    assert calls[0]["generation_config"] == {"thinking_level": "minimal"}
    assert calls[1]["generation_config"] == {"thinking_level": "minimal"}

    calls.clear()
    settings_def = Settings(
        sarvam_api_key="s",
        gemini_api_key="g",
        gemini_model="gemini-4-hydrogen",
        gemini_thinking_level="default",
        sara_system_prompt_path=prompt_file,
        log_dir=tmp_path,
    )
    llm_def = GeminiLLM(settings_def, client_factory=lambda _k: fake_client)

    async def _run_def() -> None:
        _ = [c async for c in llm_def.generate_reply_stream("Hi")]
        await llm_def.generate_reply("Hi")

    asyncio.run(_run_def())
    assert "generation_config" not in calls[0]
    assert "generation_config" not in calls[1]


def test_gemini_thinking_level_downgrades_when_model_rejects_minimal_or_low(
    tmp_path: Path,
) -> None:
    """GeminiLLM automatically downgrades unsupported thinking_level ('minimal' -> 'low' -> default)."""
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("You are Sara.", encoding="utf-8")

    observed_cfgs: list[dict[str, Any] | None] = []

    class _CompatInteractions:
        async def create(self, **kwargs: Any) -> Any:
            cfg = kwargs.get("generation_config")
            observed_cfgs.append(cfg)
            if isinstance(cfg, dict) and cfg.get("thinking_level") in ("minimal", "low"):
                lvl = cfg["thinking_level"].upper()
                raise RuntimeError(
                    f"status=400 Thinking level THINKING_LEVEL_{lvl} is not supported for this model."
                )
            if kwargs.get("stream"):
                async def _gen() -> Any:
                    yield SimpleNamespace(
                        event_type="step.delta",
                        index=0,
                        delta=SimpleNamespace(type="text", text="Namaste!"),
                    )
                    yield SimpleNamespace(
                        event_type="interaction.completed",
                        interaction=SimpleNamespace(status="completed"),
                    )
                return _gen()
            return SimpleNamespace(status="completed", output_text="Hello!", errors=None)

    fake_client = SimpleNamespace(aio=SimpleNamespace(interactions=_CompatInteractions()))
    settings = Settings(
        sarvam_api_key="s",
        gemini_api_key="g",
        gemini_model="gemini-4-hydrogen",
        gemini_thinking_level="minimal",
        sara_system_prompt_path=prompt_file,
        log_dir=tmp_path,
    )
    llm = GeminiLLM(settings, client_factory=lambda _k: fake_client, max_503_retries=0)

    async def _run() -> None:
        assert await llm.generate_reply("Hi") == "Hello!"
        chunks = [c async for c in llm.generate_reply_stream("Hi again")]
        assert chunks == ["Namaste!"]

    asyncio.run(_run())
    # First call tries minimal -> low -> omitted; second call immediately omits generation_config.
    assert observed_cfgs == [
        {"thinking_level": "minimal"},
        {"thinking_level": "low"},
        None,
        None,
    ]


def test_sarvam_stt_manual_endpointing_signals() -> None:
    """SarvamSTT sends RealtimeSpeechStart, RealtimeSpeechEnd, and RealtimeFlush safely."""
    sent: list[Any] = []

    class _FakeSocket:
        async def send_realtime_speech_start(self, msg: Any) -> None:
            sent.append(("start", msg.event))

        async def send_realtime_speech_end(self, msg: Any) -> None:
            sent.append(("end", msg.event))

        async def send_realtime_flush(self, msg: Any) -> None:
            sent.append(("flush", msg.event))

        async def send_realtime_end(self, _msg: Any) -> None:
            pass

    class _FakeWS:
        async def __aenter__(self) -> _FakeSocket:
            return _FakeSocket()

        async def __aexit__(self, *_args: Any) -> None:
            pass

    fake_client = SimpleNamespace(
        speech_to_text_realtime_streaming=SimpleNamespace(connect=lambda **_kw: _FakeWS())
    )
    settings = Settings(
        sarvam_api_key="s",
        gemini_api_key="g",
        gemini_model="gemini-4-hydrogen",
        sarvam_stt_endpointing="manual",
        log_dir=Path("logs"),
    )
    stt = SarvamSTT(settings, client_factory=lambda _k: fake_client)

    async def _run() -> None:
        await stt.connect()
        await stt.send_speech_start()
        await stt.send_speech_end()
        await stt.send_flush()
        await stt.close()

    asyncio.run(_run())
    assert sent == [("start", "speech_start"), ("end", "speech_end"), ("flush", "flush")]


def test_gate_microphone_forwards_trailing_silence_until_sarvam_finalizes() -> None:
    """Post-VAD trailing silence keeps forwarding up to tail limit and stops early on final."""
    async def _run() -> list[bytes | None]:
        raw_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        stt_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        playback_active = asyncio.Event()
        stop_event = asyncio.Event()
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
            "Sara", logging.getLogger("test_tail")
        )
        vad = VoiceActivityDetector(
            enabled=True,
            rms_threshold=160.0,
            chunk_duration_ms=100,
            min_speech_duration_ms=100,
            silence_duration_ms=100,
            preroll_chunks=1,
        )
        events_log: list[str] = []

        gate = asyncio.create_task(
            app_main._gate_microphone_audio(  # noqa: SLF001
                raw_q,
                stt_q,
                playback_active,
                stop_event,
                logging.getLogger("test_tail"),
                vad=vad,
                state_manager=sm,
                display=display,
                post_speech_tail_chunks=5,
                on_vad_speech_start=lambda: events_log.append("start"),
                on_vad_speech_end=lambda: events_log.append("end"),
            )
        )

        # Speech start -> speech end -> 2 trailing silence chunks before Sarvam finalizes -> 2 more ignored
        await raw_q.put(_pcm_chunk(500))  # speech_started
        await raw_q.put(_pcm_chunk(10))   # speech_ended + tail chunk 1
        await raw_q.put(_pcm_chunk(10))   # tail chunk 2
        await asyncio.sleep(0.03)
        display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=0))
        await raw_q.put(_pcm_chunk(10))   # should NOT be forwarded after utterance_finalized
        await raw_q.put(_pcm_chunk(10))   # should NOT be forwarded
        await raw_q.put(None)
        await gate

        forwarded: list[bytes | None] = []
        while not stt_q.empty():
            forwarded.append(stt_q.get_nowait())
        assert events_log == ["start", "end"]
        return forwarded

    forwarded = asyncio.run(_run())
    # 1 speech chunk + 2 tail chunks (including end chunk) + None sentinel = 4 items
    assert len(forwarded) == 4
    assert forwarded[-1] is None


def test_streaming_tts_overlaps_next_sentence_synthesis_during_playback() -> None:
    """Sentence 2 TTS synthesis starts while Sentence 1 is playing, cutting inter-sentence gap."""
    synthesis_during_playback: list[int] = []
    currently_playing = False

    class _StreamingLLM:
        async def generate_stream(self, _u: str, **_kw: Any) -> Any:
            yield "First sentence plays right now. "
            yield "Second sentence should prefetch during playback."

        async def commit_streamed_turn(self, _u: str, _a: str, **_kw: Any) -> bool:
            return True

    class _OverlapTTS:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
            self.calls.append(text)
            await asyncio.sleep(0.02)
            if len(self.calls) == 2 and currently_playing:
                synthesis_during_playback.append(2)
            return TTSResult(
                samples=np.full(160, len(self.calls), dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.05,
            )

    class _SlowSpeaker:
        def __init__(self) -> None:
            self.played: list[int] = []

        def stop(self) -> None:
            pass

        async def play(self, samples: np.ndarray, *_a: Any, **_kw: Any) -> Any:
            nonlocal currently_playing
            currently_playing = True
            await asyncio.sleep(0.08)
            currently_playing = False
            self.played.append(int(samples[0]))
            return SimpleNamespace(duration_seconds=0.08, interrupted=False, underflow_count=0)

    async def _run() -> tuple[list[int], float | None]:
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        sm.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
        playback_active = asyncio.Event()
        ctrl = SentenceAwareBargeInController()
        tts = _OverlapTTS()
        speaker = _SlowSpeaker()
        engine = ConversationEngine(_StreamingLLM(), is_generation_current=sm.is_generation_current)
        prepared = engine.prepare_turn("Hello")
        metrics = app_main.TurnLatencyMetrics(turn_id=1, streaming_used=True, t_stt_final=0.0)
        display = app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test_overlap"))  # noqa: SLF001

        _gen, ok, interrupted = await app_main._speak_tts_stream(  # noqa: SLF001
            engine,
            prepared,
            turn_id=1,
            gen_id=sm.generation_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=display,
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_overlap"),
            latency_metrics=metrics,
            barge_in_controller=ctrl,
        )
        assert ok is True
        assert interrupted is False
        return speaker.played, metrics.inter_sentence_gap_ms

    played, gap_ms = asyncio.run(_run())
    assert played == [1, 2]
    assert synthesis_during_playback == [2]
    assert gap_ms is not None and gap_ms < 25.0


def test_speaker_output_config_cached_and_invalidated_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SpeakerPlayer caches resolved PortAudio output config and clears cache on PortAudioError."""
    query_calls = 0
    check_calls = 0

    def _fake_query_devices() -> list[dict[str, Any]]:
        nonlocal query_calls
        query_calls += 1
        return [{"name": "Test Speaker", "max_output_channels": 2, "default_samplerate": 22050}]

    def _fake_check_output_settings(**_kw: Any) -> None:
        nonlocal check_calls
        check_calls += 1

    monkeypatch.setattr(sd, "query_devices", _fake_query_devices)
    monkeypatch.setattr(sd, "check_output_settings", _fake_check_output_settings)
    monkeypatch.setattr(sd, "default", SimpleNamespace(device=(0, 0)))

    player = SpeakerPlayer()
    cfg1 = player._resolve_output_config(22050, 1)  # noqa: SLF001
    cfg2 = player._resolve_output_config(22050, 1)  # noqa: SLF001
    assert cfg1 == cfg2 == (0, 22050, 1)
    assert query_calls == 1
    assert check_calls == 1

    class _FailingStream:
        def __init__(self, **_kw: Any) -> None:
            raise sd.PortAudioError("device lost")

    monkeypatch.setattr(sd, "OutputStream", _FailingStream)
    with pytest.raises(SpeakerPlaybackError):
        asyncio.run(player.play(np.zeros(100, dtype=np.int16), 22050, 1))

    # Cache must be invalidated after PortAudioError so next lookup re-probes hardware.
    _ = player._resolve_output_config(22050, 1)  # noqa: SLF001
    assert query_calls == 2


def test_speak_tts_text_overlaps_next_sentence_synthesis_during_playback() -> None:
    """Non-streaming multi-sentence replies prefetch Sentence 2 while Sentence 1 plays."""
    synthesis_during_playback: list[int] = []
    currently_playing = False

    class _OverlapTTS:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
            self.calls.append(text)
            await asyncio.sleep(0.02)
            if len(self.calls) == 2 and currently_playing:
                synthesis_during_playback.append(2)
            return TTSResult(
                samples=np.full(160, len(self.calls), dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.05,
            )

    class _SlowSpeaker:
        def __init__(self) -> None:
            self.played: list[int] = []

        def stop(self) -> None:
            pass

        async def play(self, samples: np.ndarray, *_a: Any, **_kw: Any) -> Any:
            nonlocal currently_playing
            currently_playing = True
            await asyncio.sleep(0.08)
            currently_playing = False
            self.played.append(int(samples[0]))
            return SimpleNamespace(duration_seconds=0.08, interrupted=False, underflow_count=0)

    async def _run() -> tuple[list[int], float | None]:
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        sm.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
        playback_active = asyncio.Event()
        ctrl = SentenceAwareBargeInController()
        tts = _OverlapTTS()
        speaker = _SlowSpeaker()
        metrics = app_main.TurnLatencyMetrics(turn_id=1, streaming_used=False, t_stt_final=0.0)
        display = app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test_text_overlap"))  # noqa: SLF001

        ok, interrupted = await app_main._speak_tts_text(  # noqa: SLF001
            "First sentence plays right now. Second sentence should prefetch during playback.",
            turn_id=1,
            gen_id=sm.generation_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=display,
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_text_overlap"),
            latency_metrics=metrics,
            barge_in_controller=ctrl,
        )
        assert ok is True
        assert interrupted is False
        return speaker.played, metrics.inter_sentence_gap_ms

    played, gap_ms = asyncio.run(_run())
    assert played == [1, 2]
    assert synthesis_during_playback == [2]
    assert gap_ms is not None and gap_ms < 25.0
