"""Phase 9.5d.5 deterministic offline tests for silence-detection activity tracking."""

from __future__ import annotations

import asyncio
import logging
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

import main as app_main
from audio.vad import VoiceActivityDetector
from config.settings import BASE_DIR, Settings
from conversation.state import ConversationState, ConversationStateManager
from engine import (
    ConversationEngine,
    PostAdmissionContextAdapter,
    PreCounsellingAdapter,
    load_agent_profile_from_file,
)
from llm import FallbackLLMRouter, LLMRequest, LLMResponse
from services.sarvam_stt import TranscriptEvent
from services.sarvam_tts import TTSResult
from workflows import StudentContext


class _FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now_value = initial

    def __call__(self) -> float:
        return self.now_value

    def advance(self, seconds: float) -> float:
        self.now_value += seconds
        return self.now_value


class _RecordingProvider:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.requests: list[LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return "gemini-base"

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def close(self) -> None:
        return None


def _pcm_chunk(amplitude: int, samples: int = 1600) -> bytes:
    return struct.pack(f"<{samples}h", *([amplitude] * samples))


def _base_settings(tmp_path: Path) -> Settings:
    return Settings(
        sarvam_api_key="dummy-sarvam-key",
        gemini_api_key="dummy-gemini-key",
        gemini_model="gemini-base",
        primary_llm_model="gemini-base",
        agent_name="Sara",
        agent_prompt_path=Path("prompts/sara_system_prompt.txt"),
        sara_system_prompt_path=Path("prompts/sara_system_prompt.txt"),
        tts_post_playback_delay_seconds=0.0,
        log_dir=tmp_path / "logs",
    )


def test_stt_partial_and_vad_speech_start_refresh_tracker_and_block_stale_gen() -> None:
    clock = _FakeClock(10.0)
    sm = ConversationStateManager()
    tracker = app_main._SpeechActivityTracker(sm, clock=clock)
    display = app_main._TerminalPipelineDisplay(
        "Sara",
        logging.getLogger("test_partial_activity"),
        on_speech_activity=tracker.mark_activity,
    )

    assert tracker.last_activity() == 10.0

    # 1. Partial STT event refreshes activity timestamp
    clock.advance(5.0)
    display.handle_event(TranscriptEvent(kind="partial", text="मैं अभी", language="hi-IN"))
    assert tracker.last_activity() == 15.0

    # 2. vad_speech_start refreshes activity timestamp
    clock.advance(4.0)
    display.handle_event(TranscriptEvent(kind="vad_speech_start", text="", utterance_idx=1))
    assert tracker.last_activity() == 19.0

    # Stale generation_id cannot reset timer after generation advances
    sm.start_new_generation(turn_id=1)  # gen=1
    clock.advance(6.0)
    tracker.mark_activity(generation_id=0)  # stale gen=0
    assert tracker.last_activity() == 19.0
    tracker.mark_activity(generation_id=1)  # current gen=1
    assert tracker.last_activity() == 25.0


def test_local_mic_vad_speech_activity_refreshes_tracker() -> None:
    clock = _FakeClock(50.0)
    sm = ConversationStateManager()
    sm.transition(ConversationState.LISTENING, reason="test")
    tracker = app_main._SpeechActivityTracker(sm, clock=clock)
    vad = VoiceActivityDetector(
        enabled=True,
        rms_threshold=160.0,
        chunk_duration_ms=100,
        min_speech_duration_ms=200,
        silence_duration_ms=900,
        preroll_chunks=2,
    )

    async def _run() -> None:
        raw_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        stt_q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=10)
        stop_ev = asyncio.Event()
        playback_ev = asyncio.Event()

        clock.advance(7.0)
        # 2 loud chunks trigger min_speech_duration_ms=200ms -> speech_started
        raw_q.put_nowait(_pcm_chunk(1000))
        raw_q.put_nowait(_pcm_chunk(1000))
        raw_q.put_nowait(None)

        await app_main._gate_microphone_audio(
            raw_q,
            stt_q,
            playback_ev,
            stop_ev,
            logging.getLogger("test_vad_activity"),
            vad=vad,
            state_manager=sm,
            on_speech_activity=tracker.mark_activity,
        )

    asyncio.run(_run())
    assert tracker.last_activity() == 57.0
    assert sm.state == ConversationState.USER_SPEAKING


def test_active_speech_suppresses_silence_prompt_while_genuine_silence_triggers_reminder_and_closure(
    tmp_path: Path,
) -> None:
    loaded = load_agent_profile_from_file(
        "agents/pre_admission_profile.json",
        base_settings=_base_settings(tmp_path),
        base_dir=BASE_DIR,
    )
    meta = dict(loaded.settings.agent_runtime_metadata)
    meta["proactive_opening"] = False  # isolate worker silence loop
    meta.pop("opening_greeting", None)
    meta.pop("fallback_opening_greeting", None)

    class _FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    # Part A: Active speech/partials keep refreshing tracker -> no silence prompt
    clock_a = _FakeClock(0.0)
    sm_a = ConversationStateManager()
    tracker_a = app_main._SpeechActivityTracker(sm_a, clock=clock_a)
    spoken_a: list[str] = []

    class _RecordingTTS_A:
        async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
            spoken_a.append(text)
            return TTSResult(
                samples=np.full(50, 10, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="hi-IN",
                duration_seconds=0.01,
            )

    adapter_a = PreCounsellingAdapter(
        base_runtime_context=app_main._build_general_mode_runtime_context(meta)
    )
    router_a = FallbackLLMRouter(
        primary=_RecordingProvider([]),
        system_prompt=loaded.loaded_prompt.text,
    )
    engine_a = ConversationEngine(router_a, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter_a)

    async def _run_active_speech() -> None:
        q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
        stop_ev = asyncio.Event()
        worker = asyncio.create_task(
            app_main._llm_tts_worker(
                q,
                router_a,  # type: ignore[arg-type]
                _RecordingTTS_A(),  # type: ignore[arg-type]
                _FakeSpeaker(),  # type: ignore[arg-type]
                SimpleNamespace(print_line=lambda _l: None),  # type: ignore[arg-type]
                asyncio.Event(),
                0.0,
                "Sara",
                logging.getLogger("test_suppress"),
                stop_ev,
                state_manager=sm_a,
                silence_timeout_seconds=12.0,
                engine=engine_a,
                runtime_metadata=meta,
                activity_tracker=tracker_a,
            )
        )
        # Advance 10s, emit partial activity -> resets baseline to 10.0; advance 10s more (total 20s)
        clock_a.advance(10.0)
        tracker_a.mark_activity()
        await asyncio.sleep(0.3)
        clock_a.advance(10.0)
        await asyncio.sleep(0.3)
        assert spoken_a == []
        assert stop_ev.is_set() is False
        await q.put(None)
        await worker

    asyncio.run(_run_active_speech())

    # Part B: Genuine silence triggers reminder first, then closure on continued silence
    clock_b = _FakeClock(0.0)
    sm_b = ConversationStateManager()
    tracker_b = app_main._SpeechActivityTracker(sm_b, clock=clock_b)
    spoken_b: list[str] = []

    class _RecordingTTS_B:
        async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
            spoken_b.append(text)
            return TTSResult(
                samples=np.full(50, 10, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="hi-IN",
                duration_seconds=0.01,
            )

    adapter_b = PreCounsellingAdapter(
        base_runtime_context=app_main._build_general_mode_runtime_context(meta)
    )
    router_b = FallbackLLMRouter(
        primary=_RecordingProvider([]),
        system_prompt=loaded.loaded_prompt.text,
    )
    engine_b = ConversationEngine(router_b, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter_b)

    async def _run_genuine_silence() -> bool:
        q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
        stop_ev = asyncio.Event()
        worker = asyncio.create_task(
            app_main._llm_tts_worker(
                q,
                router_b,  # type: ignore[arg-type]
                _RecordingTTS_B(),  # type: ignore[arg-type]
                _FakeSpeaker(),  # type: ignore[arg-type]
                SimpleNamespace(print_line=lambda _l: None),  # type: ignore[arg-type]
                asyncio.Event(),
                0.0,
                "Sara",
                logging.getLogger("test_genuine_silence"),
                stop_ev,
                state_manager=sm_b,
                silence_timeout_seconds=12.0,
                engine=engine_b,
                runtime_metadata=meta,
                activity_tracker=tracker_b,
            )
        )
        await asyncio.sleep(0.05)
        clock_b.advance(12.5)  # 1st silence window -> reminder
        await asyncio.sleep(0.35)
        assert len(spoken_b) == 1
        assert "क्या आप अभी कॉल पर हैं?" in spoken_b[0]
        assert stop_ev.is_set() is False

        clock_b.advance(12.5)  # 2nd silence window -> closure
        await asyncio.wait_for(worker, timeout=2.0)
        assert len(spoken_b) == 2
        assert "आवाज़ नहीं आ रही है" in spoken_b[1]
        return stop_ev.is_set()

    assert asyncio.run(_run_genuine_silence()) is True


def test_tts_playback_completion_resets_timer_and_interrupted_tts_does_not_close(
    tmp_path: Path,
) -> None:
    loaded = load_agent_profile_from_file(
        "agents/pre_admission_profile.json",
        base_settings=_base_settings(tmp_path),
        base_dir=BASE_DIR,
    )
    meta = dict(loaded.settings.agent_runtime_metadata)
    meta["proactive_opening"] = False
    meta.pop("opening_greeting", None)
    meta.pop("fallback_opening_greeting", None)

    clock = _FakeClock(0.0)
    sm = ConversationStateManager()
    tracker = app_main._SpeechActivityTracker(sm, clock=clock)
    spoken: list[str] = []

    class _SlowPlaybackSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            # Simulate 15s TTS playback (> 12s silence window)
            clock.advance(15.0)
            return SimpleNamespace(duration_seconds=15.0, interrupted=False, underflow_count=0)

    class _OkTTS:
        async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
            spoken.append(text)
            return TTSResult(
                samples=np.full(50, 10, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="hi-IN",
                duration_seconds=0.01,
            )

    adapter = PreCounsellingAdapter(
        base_runtime_context=app_main._build_general_mode_runtime_context(meta)
    )
    router = FallbackLLMRouter(
        primary=_RecordingProvider(
            [LLMResponse(text="नमस्ते शुभम जी।", provider="gemini", model="gemini-base", latency_seconds=0.01)]
        ),
        system_prompt=loaded.loaded_prompt.text,
    )
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)

    async def _run() -> None:
        q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
        q.put_nowait((1, 0, "हाँ"))
        stop_ev = asyncio.Event()
        worker = asyncio.create_task(
            app_main._llm_tts_worker(
                q,
                router,  # type: ignore[arg-type]
                _OkTTS(),  # type: ignore[arg-type]
                _SlowPlaybackSpeaker(),  # type: ignore[arg-type]
                SimpleNamespace(print_line=lambda _l: None),  # type: ignore[arg-type]
                asyncio.Event(),
                0.0,
                "Sara",
                logging.getLogger("test_tts_reset"),
                stop_ev,
                state_manager=sm,
                silence_timeout_seconds=12.0,
                engine=engine,
                runtime_metadata=meta,
                activity_tracker=tracker,
            )
        )
        await asyncio.sleep(0.05)
        # TTS took 15s -> baseline reset to 15.0; advancing 5s (total 20s) must NOT trigger silence check
        clock.advance(5.0)
        await asyncio.sleep(0.3)
        assert spoken == ["नमस्ते शुभम जी।"]
        assert stop_ev.is_set() is False
        await q.put(None)
        await worker

    asyncio.run(_run())

    # Interrupted TTS farewell does NOT close Pre-Counselling or Post-Admission
    adapter_int = PreCounsellingAdapter(
        base_runtime_context=app_main._build_general_mode_runtime_context(meta)
    )
    adapter_int.prepare_turn("I am not interested.")
    adapter_int.finalize_turn(interrupted=True)
    assert adapter_int.is_call_closed is False

    pa_adapter = PostAdmissionContextAdapter(
        StudentContext(student_id="CV-SIL-1", full_name="Aarav Sharma")
    )
    assert pa_adapter.is_call_closed is False
