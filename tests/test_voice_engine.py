"""Phase 5 automated tests for state management, VAD, barge-in, echo guard, and recovery."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import sounddevice as sd

import main as app_main
from audio.speaker import SpeakerPlayer
from audio.vad import BargeInDetector, VoiceActivityDetector
from config.settings import Settings
from conversation.filters import (
    is_meaningless_filler,
    is_punctuation_only,
    sanitize_partial_transcript,
)
from conversation.state import (
    ConversationState,
    ConversationStateManager,
    InvalidStateTransitionError,
)
from services.gemini_llm import GeminiRateLimitError, GeminiServiceError
from services.sarvam_stt import TranscriptEvent
from services.sarvam_tts import SarvamTTSRateLimitError, TTSResult


def _pcm_chunk(amplitude: int, samples: int = 1600) -> bytes:
    return np.full(samples, amplitude, dtype="<i2").tobytes()


def _make_settings(
    tmp_path: Path,
    *,
    vad_enabled: bool = True,
    barge_in_enabled: bool = True,
) -> Settings:
    prompt_file = tmp_path / "sara_system_prompt.txt"
    if not prompt_file.exists():
        prompt_file.write_text("You are Sara.", encoding="utf-8")
    return Settings(
        sarvam_api_key="test-sarvam-secret",
        gemini_api_key="test-gemini-secret",
        gemini_model="gemini-3.5-flash-lite",
        sara_system_prompt_path=prompt_file,
        tts_post_playback_delay_seconds=0.01,
        audio_queue_size=10,
        vad_enabled=vad_enabled,
        vad_rms_threshold=100.0,
        vad_min_speech_duration_ms=200,
        vad_silence_duration_ms=300,
        vad_preroll_chunks=2,
        barge_in_enabled=barge_in_enabled,
        barge_in_rms_threshold=800.0,
        barge_in_echo_ratio=1.5,
        barge_in_min_consecutive_chunks=2,
        log_dir=tmp_path,
    )


def test_conversation_state_transitions_and_invalid_guard() -> None:
    """State manager enforces valid transitions, rejects invalid ones, and bumps generation on interrupt."""
    sm = ConversationStateManager()
    assert sm.state == ConversationState.IDLE

    with pytest.raises(InvalidStateTransitionError):
        sm.transition(ConversationState.SPEAKING)

    sm.transition(ConversationState.LISTENING, reason="init")
    sm.transition(ConversationState.USER_SPEAKING, reason="vad")
    sm.transition(ConversationState.PROCESSING, turn_id=1, reason="final")
    sm.transition(ConversationState.GENERATING_SPEECH, turn_id=1, reason="tts")
    sm.transition(ConversationState.SPEAKING, turn_id=1, reason="play")
    gen = sm.interrupt(reason="barge-in")
    assert gen == 1
    assert sm.state == ConversationState.INTERRUPTED
    assert sm.is_generation_current(0) is False
    assert sm.is_generation_current(1) is True

    sm.transition(ConversationState.SHUTTING_DOWN, reason="ctrl-c")
    assert sm.is_generation_current(1) is False
    with pytest.raises(InvalidStateTransitionError):
        sm.transition(ConversationState.LISTENING)


def test_vad_speech_start_end_silence_timeout_and_noise_rejection() -> None:
    """VAD ignores brief clicks, preserves preroll on speech start, and ends after silence timeout."""
    vad = VoiceActivityDetector(
        enabled=True,
        rms_threshold=100.0,
        chunk_duration_ms=100,
        min_speech_duration_ms=200,
        silence_duration_ms=300,
        preroll_chunks=2,
    )

    quiet = _pcm_chunk(10)
    loud_1 = _pcm_chunk(500)
    loud_2 = _pcm_chunk(600)
    noise = _pcm_chunk(400)

    # 1. Pre-speech silence goes into preroll only.
    d1 = vad.process_chunk(quiet)
    assert d1.chunks_to_forward == ()
    assert d1.in_speech is False

    # 2. Single 100 ms noise spike (< 200 ms min speech) is rejected.
    d_spike = vad.process_chunk(noise)
    assert d_spike.chunks_to_forward == ()
    d_after_spike = vad.process_chunk(quiet)
    assert d_after_spike.noise_rejected is True
    assert d_after_spike.in_speech is False

    # 3. Sustained speech >= 200 ms triggers speech_started and flushes preroll + speech chunks.
    d_s1 = vad.process_chunk(loud_1)
    assert d_s1.speech_started is False
    d_s2 = vad.process_chunk(loud_2)
    assert d_s2.speech_started is True
    assert d_s2.in_speech is True
    assert len(d_s2.chunks_to_forward) == 4  # 2 preroll + 2 active speech chunks

    # 4. Brief pause (< 300 ms) stays in speech; 300 ms silence ends speech cleanly.
    assert vad.process_chunk(quiet).speech_ended is False
    assert vad.process_chunk(quiet).speech_ended is False
    d_end = vad.process_chunk(quiet)
    assert d_end.speech_ended is True
    assert d_end.in_speech is False


@pytest.mark.parametrize("word", ["Yes", "No", "Haan", "Nahi", "Ji", "हाँ", "नहीं", "जी"])
def test_short_meaningful_answers_preserved(word: str) -> None:
    """Short meaningful answers pass filler filtering cleanly."""
    assert is_meaningless_filler(word) is False


def test_barge_in_detector_ignores_echo_and_preserves_interruption_words() -> None:
    """Barge-in ignores playback echo below dynamic threshold and captures user onset."""
    detector = BargeInDetector(
        enabled=True,
        rms_threshold=800.0,
        echo_ratio=1.5,
        min_consecutive_chunks=2,
        preroll_chunks=3,
    )

    # Speaker playing at digital RMS 6000 -> scaled acoustic echo floor is 6000*0.08*1.5 = 720,
    # dynamic threshold is 800. Acoustic echo at RMS 250 is rejected.
    echo_chunk = _pcm_chunk(250)
    triggered, _ = detector.process_chunk_during_playback(echo_chunk, playback_rms=6000.0)
    assert triggered is False
    triggered, _ = detector.process_chunk_during_playback(echo_chunk, playback_rms=6000.0)
    assert triggered is False

    # User speaks loudly (RMS 2500) for 2 consecutive chunks -> triggers and preserves onset.
    user_1 = _pcm_chunk(2500)
    user_2 = _pcm_chunk(2600)
    t1, _ = detector.process_chunk_during_playback(user_1, playback_rms=6000.0)
    assert t1 is False
    t2, preserved = detector.process_chunk_during_playback(user_2, playback_rms=6000.0)
    assert t2 is True
    assert len(preserved) == 3  # echo_chunk + user_1 + user_2


def _speech_like_chunk(rms_target: float, peak_target: int, samples: int = 1600) -> bytes:
    """Build a 16-bit PCM chunk whose actual RMS matches `rms_target` and max equals `peak_target`."""
    target_energy = (rms_target**2) * samples
    peak_energy = float(peak_target**2)
    max_pulses = max(1, samples // 16)
    if peak_energy <= 0.0:
        return np.zeros(samples, dtype=np.int16).tobytes()
    pulse_count = min(max_pulses, max(1, int((target_energy * 0.5) // peak_energy)))
    rem_samples = max(1, samples - pulse_count)
    rem_energy = max(0.0, target_energy - pulse_count * peak_energy)
    base_val = int(round((rem_energy / rem_samples) ** 0.5))
    arr = np.full(samples, base_val, dtype=np.int16)
    arr[:pulse_count] = peak_target
    return arr.tobytes()


def test_barge_in_calibrated_peak_assisted_detects_normal_speech_and_rejects_echo() -> None:
    """Sustained peak-assisted speech (rms ~480, peak ~1450) triggers in 4 chunks; echo & spikes are rejected."""
    detector = BargeInDetector(
        enabled=True,
        rms_threshold=800.0,
        echo_ratio=1.5,
        min_consecutive_chunks=3,
        preroll_chunks=5,
    )
    detector.update_background_noise(200.0)

    # 1. Quiet-room speaker echo (rms ~150, peak ~500) at digital playback_rms=6000 -> rejected.
    quiet_echo = _speech_like_chunk(150.0, 500)
    for _ in range(4):
        trig, _ = detector.process_chunk_during_playback(quiet_echo, playback_rms=6000.0)
        assert trig is False

    # 2. Isolated high-peak echo spike (1 frame peak=1600) followed by echo -> rejected.
    spike = _speech_like_chunk(480.0, 1600)
    t_spike, _ = detector.process_chunk_during_playback(spike, playback_rms=6000.0)
    assert t_spike is False
    t_after, _ = detector.process_chunk_during_playback(quiet_echo, playback_rms=6000.0)
    assert t_after is False

    # 3. Sustained low-RMS echo (rms=120 < min_assisted_rms, peak=1400) -> rejected.
    low_rms_echo = _speech_like_chunk(120.0, 1400)
    for _ in range(4):
        assert detector.process_chunk_during_playback(low_rms_echo, playback_rms=6000.0)[0] is False

    # 4. Sustained peak-assisted speech (rms ~480, peak ~1450) for 4 consecutive chunks -> triggers.
    for _ in range(3):
        assert (
            detector.process_chunk_during_playback(
                _speech_like_chunk(480.0, 1450), playback_rms=6000.0
            )[0]
            is False
        )
    triggered, preserved = detector.process_chunk_during_playback(
        _speech_like_chunk(490.0, 1480), playback_rms=6000.0
    )
    assert triggered is True
    assert len(preserved) >= 4


def test_barge_in_preserves_pre_playback_speech_onset_via_seed_preroll() -> None:
    """Speech starting immediately before playback is preserved in barge-in preroll."""
    detector = BargeInDetector(enabled=True, min_consecutive_chunks=2, preroll_chunks=4)
    onset_chunk = _speech_like_chunk(280.0, 950)
    detector.seed_preroll(onset_chunk)

    s1 = _speech_like_chunk(900.0, 2200)
    s2 = _speech_like_chunk(950.0, 2400)
    assert detector.process_chunk_during_playback(s1, playback_rms=5500.0)[0] is False
    triggered, preserved = detector.process_chunk_during_playback(s2, playback_rms=5500.0)
    assert triggered is True
    assert onset_chunk in preserved


def test_speaker_playback_cancellation_underflow_and_no_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SpeakerPlayer stops rapidly on stop(), tracks underflows, and never overlaps."""
    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda: [{"name": "Speaker", "max_output_channels": 1, "default_samplerate": 16000.0}],
    )
    monkeypatch.setattr(sd, "default", SimpleNamespace(device=(None, 0)))
    monkeypatch.setattr(sd, "check_output_settings", lambda **_kw: None)

    active_streams = 0
    max_concurrent_streams = 0
    aborted = False

    class FakeStream:
        def __init__(self, **_kw: Any) -> None:
            self.write_calls = 0

        def __enter__(self) -> FakeStream:
            nonlocal active_streams, max_concurrent_streams
            active_streams += 1
            max_concurrent_streams = max(max_concurrent_streams, active_streams)
            return self

        def __exit__(self, *_args: Any) -> None:
            nonlocal active_streams
            active_streams -= 1

        def write(self, _data: np.ndarray) -> bool:
            self.write_calls += 1
            time.sleep(0.03)
            return self.write_calls == 1  # simulate 1 underflow on first block

        def abort(self) -> None:
            nonlocal aborted
            aborted = True

    monkeypatch.setattr(sd, "OutputStream", FakeStream)

    player = SpeakerPlayer()
    long_audio = np.ones(16000, dtype=np.int16)  # 1.0s @ 16 kHz = 20 blocks of 50 ms

    async def test_cancel() -> None:
        task = asyncio.create_task(player.play(long_audio, 16000, 1, turn_id=1))
        await asyncio.sleep(0.06)
        player.stop()
        res = await task
        assert res.interrupted is True
        assert res.underflow_count == 1
        assert res.duration_seconds < 0.5
        assert aborted is True

    asyncio.run(test_cancel())

    # Two concurrent play() calls must serialize under SpeakerPlayer's lock.
    short_audio = np.ones(1600, dtype=np.int16)

    async def test_no_overlap() -> None:
        await asyncio.gather(
            player.play(short_audio, 16000, 1, turn_id=2),
            player.play(short_audio, 16000, 1, turn_id=3),
        )
        assert max_concurrent_streams == 1

    asyncio.run(test_no_overlap())


def test_audio_queue_overflow_drops_oldest_safely() -> None:
    """Bounded queue helper drops oldest frame cleanly on overflow."""
    q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=2)
    assert app_main._push_bounded(q, b"1") == 0  # noqa: SLF001
    assert app_main._push_bounded(q, b"2") == 0  # noqa: SLF001
    assert app_main._push_bounded(q, b"3") == 1  # noqa: SLF001
    assert [q.get_nowait(), q.get_nowait()] == [b"2", b"3"]


def test_stale_response_prevention_and_barge_in_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sentence-aware barge-in finishes current sentence, skips stale remainder, and processes new turn."""
    playback_turns: list[int | None] = []
    played_texts: list[tuple[int | None, str]] = []
    synthesized_texts: list[tuple[int | None, str]] = []
    sample_text_map: dict[int, tuple[int | None, str]] = {}
    gemini_turns: list[tuple[int | None, str]] = []
    overlap_detected = False
    turn1_playback_started: asyncio.Event | None = None
    turn2_playback_started: asyncio.Event | None = None

    class SlowGemini:
        def __init__(self, _settings: Settings) -> None:
            return None

        async def generate_reply(
            self, user_text: str, *, turn_id: int | None = None
        ) -> str:
            gemini_turns.append((turn_id, user_text))
            if turn_id == 1:
                return f"Sentence one for {user_text}. Sentence two should be skipped."
            return "Response to Wait, Sara. New question."

        async def close(self) -> None:
            return None

    class FakeTTS:
        def __init__(self, _settings: Settings) -> None:
            return None

        async def synthesize(
            self, text: str, *, turn_id: int | None = None, language_code: str | None = None
        ) -> TTSResult:
            synthesized_texts.append((turn_id, text))
            samples = np.full(16000, 500, dtype=np.int16)
            sample_text_map[id(samples)] = (turn_id, text)
            return TTSResult(
                samples=samples,
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=1.0,
            )

        async def close(self) -> None:
            return None

    class InterruptibleFakeSpeaker:
        def __init__(self) -> None:
            self.is_playing = False
            self.current_playback_rms = 0.0
            self._stopped = False

        def stop(self) -> None:
            self._stopped = True

        async def play(
            self,
            samples: np.ndarray,
            sample_rate: int,
            channels: int = 1,
            *,
            turn_id: int | None = None,
            **_kwargs: Any,
        ) -> Any:
            nonlocal overlap_detected
            if self.is_playing:
                overlap_detected = True
            playback_turns.append(turn_id)
            if id(samples) in sample_text_map:
                played_texts.append(sample_text_map[id(samples)])
            self._stopped = False
            self.is_playing = True
            self.current_playback_rms = 500.0
            if turn_id == 1 and turn1_playback_started is not None:
                turn1_playback_started.set()
            try:
                for _ in range(5):
                    if self._stopped:
                        return SimpleNamespace(
                            duration_seconds=0.05, interrupted=True, underflow_count=0
                        )
                    await asyncio.sleep(0.02)
                return SimpleNamespace(
                    duration_seconds=0.1, interrupted=False, underflow_count=0
                )
            finally:
                self.is_playing = False
                self.current_playback_rms = 0.0
                if (
                    turn_id == 2
                    and playback_turns.count(2) >= 2
                    and turn2_playback_started is not None
                ):
                    turn2_playback_started.set()

    class FakeMic:
        def __init__(self, **_kwargs: Any) -> None:
            self.needs_resampling = False
            self.capture_sample_rate = 16000
            self.capture_channels = 1
            self.device_name = "Fake Mic"
            self.is_active = True
            self.stream_error = None
            self.max_queue_size = 20
            self._q: asyncio.Queue[bytes | None] | None = None

        def resolve_device(self) -> Any:
            return SimpleNamespace(name="Fake Mic", index=9, is_default=False)

        def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
            self._q = asyncio.Queue(maxsize=20)
            return self._q

        def close(self) -> None:
            if self._q is not None:
                app_main._push_bounded(self._q, None)  # noqa: SLF001

    class FakeSTT:
        def __init__(self, _settings: Settings) -> None:
            self.chunks_sent = 0
            self.events_received = 0

        async def connect(self) -> None:
            return None

        async def stream_audio(
            self,
            audio_queue: asyncio.Queue[bytes | None],
            stop_event: asyncio.Event | None = None,
            on_chunk_sent: Any = None,
        ) -> None:
            while stop_event is None or not stop_event.is_set():
                try:
                    c = await asyncio.wait_for(audio_queue.get(), timeout=0.05)
                except asyncio.TimeoutError:
                    continue
                if c is None:
                    break
                self.chunks_sent += 1

        async def receive_transcripts(self, on_event: Any) -> None:
            nonlocal turn1_playback_started, turn2_playback_started
            turn1_playback_started = asyncio.Event()
            turn2_playback_started = asyncio.Event()
            # Turn 1 arrives -> Sara starts speaking Sentence 1.
            on_event(TranscriptEvent(kind="final", text="First question", utterance_idx=0))
            await asyncio.wait_for(turn1_playback_started.wait(), timeout=2.0)
            # Simulate user loud speech triggering acoustic candidate + complete sentence during playback.
            mic_inst = created_mics[0]
            assert mic_inst._q is not None
            await mic_inst._q.put(_pcm_chunk(2500))
            await mic_inst._q.put(_pcm_chunk(2600))
            on_event(
                TranscriptEvent(
                    kind="final",
                    text="Wait, Sara, I have a brand new question.",
                    utterance_idx=1,
                )
            )
            await asyncio.wait_for(turn2_playback_started.wait(), timeout=2.0)
            raise asyncio.CancelledError

        async def close(self) -> None:
            return None

    created_mics: list[FakeMic] = []

    def mic_factory(**kwargs: Any) -> FakeMic:
        m = FakeMic(**kwargs)
        created_mics.append(m)
        return m

    monkeypatch.setattr(app_main, "GeminiLLM", SlowGemini)
    monkeypatch.setattr(app_main, "SarvamTTS", FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", InterruptibleFakeSpeaker)
    monkeypatch.setattr(app_main, "MicrophoneInput", mic_factory)
    monkeypatch.setattr(app_main, "SarvamSTT", FakeSTT)

    rc = asyncio.run(
        app_main.run_realtime_stt(_make_settings(tmp_path), logging.getLogger("test"))
    )
    assert rc == 0
    assert gemini_turns == [
        (1, "First question"),
        (2, "Wait, Sara, I have a brand new question."),
    ]
    assert (1, "Sentence one for First question.") in synthesized_texts
    assert (2, "Response to Wait, Sara.") in synthesized_texts
    assert (2, "New question.") in synthesized_texts
    assert played_texts == [
        (1, "Sentence one for First question."),
        (2, "Response to Wait, Sara."),
        (2, "New question."),
    ]
    assert (1, "Sentence two should be skipped.") not in played_texts
    assert all("Sentence two should be skipped" not in text for _, text in played_texts)
    assert playback_turns == [1, 2, 2]
    assert overlap_detected is False


def test_worker_discards_stale_generation_and_recovers_from_errors(
    tmp_path: Path,
) -> None:
    """Stale generation IDs are discarded before Gemini/TTS; Gemini & TTS errors recover to LISTENING."""
    sm = ConversationStateManager()
    sm.transition(ConversationState.LISTENING, reason="init")
    stop_event = asyncio.Event()
    playback_active = asyncio.Event()
    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    display = app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test"))  # noqa: SLF001

    gemini_calls: list[str] = []

    class MixedGemini:
        async def generate_reply(
            self,
            user_text: str,
            *,
            turn_id: int | None = None,
            system_instruction: str | None = None,
        ) -> str:
            gemini_calls.append(user_text)
            if user_text == "fail_gemini":
                raise GeminiRateLimitError("429")
            return f"ok:{user_text}"

    class MixedTTS:
        async def synthesize(self, text: str, *, turn_id: int | None = None) -> TTSResult:
            if "fail_tts" in text:
                raise SarvamTTSRateLimitError("429")
            return TTSResult(
                samples=np.ones(160, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.01,
            )

    class QuickSpeaker:
        def stop(self) -> None:
            return None

        async def play(self, *_args: Any, **_kwargs: Any) -> Any:
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    # Bump generation to 1, then queue a stale gen=0 item + failing items + healthy item!
    sm.start_new_generation(turn_id=1)
    q.put_nowait((1, 0, "stale_turn"))
    q.put_nowait((2, 1, "fail_gemini"))
    q.put_nowait((3, 1, "fail_tts"))
    q.put_nowait((4, 1, "healthy_turn"))
    q.put_nowait(None)

    asyncio.run(
        app_main._llm_tts_worker(  # noqa: SLF001
            q,
            MixedGemini(),  # type: ignore[arg-type]
            MixedTTS(),  # type: ignore[arg-type]
            QuickSpeaker(),  # type: ignore[arg-type]
            display,
            playback_active,
            0.0,
            "Sara",
            logging.getLogger("test"),
            stop_event,
            state_manager=sm,
        )
    )

    assert "stale_turn" not in gemini_calls
    assert gemini_calls == ["fail_gemini", "fail_tts", "healthy_turn"]
    assert sm.state == ConversationState.LISTENING


def test_gemini_503_exhausted_speaks_friendly_fallback_and_continues_listening(
    tmp_path: Path,
) -> None:
    """When Gemini 503 retries fail, Sara speaks a friendly fallback via TTS and keeps STT alive."""
    sm = ConversationStateManager()
    sm.transition(ConversationState.LISTENING, reason="init")
    stop_event = asyncio.Event()
    playback_active = asyncio.Event()
    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    display = app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test"))  # noqa: SLF001

    spoken_texts: list[str] = []
    played_turns: list[int | None] = []

    class FlakyGemini:
        async def generate_reply(
            self,
            user_text: str,
            *,
            turn_id: int | None = None,
            system_instruction: str | None = None,
        ) -> str:
            if user_text == "trigger_503":
                raise GeminiServiceError("503 high demand", status_code=503)
            return "Following answer works!"

    class RecordingTTS:
        async def synthesize(self, text: str, *, turn_id: int | None = None) -> TTSResult:
            spoken_texts.append(text)
            return TTSResult(
                samples=np.ones(160, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.01,
            )

    class QuickSpeaker:
        def stop(self) -> None:
            return None

        async def play(self, *_args: Any, turn_id: int | None = None, **_kwargs: Any) -> Any:
            played_turns.append(turn_id)
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    q.put_nowait((1, 0, "trigger_503"))
    q.put_nowait((2, 0, "next question"))
    q.put_nowait(None)

    asyncio.run(
        app_main._llm_tts_worker(  # noqa: SLF001
            q,
            FlakyGemini(),  # type: ignore[arg-type]
            RecordingTTS(),  # type: ignore[arg-type]
            QuickSpeaker(),  # type: ignore[arg-type]
            display,
            playback_active,
            0.0,
            "Sara",
            logging.getLogger("test"),
            stop_event,
            state_manager=sm,
        )
    )

    assert spoken_texts == [app_main.GEMINI_503_FALLBACK_TEXT, "Following answer works!"]
    assert played_turns == [1, 2]
    assert sm.state == ConversationState.LISTENING


def test_transcript_filtering_deduplicates_utterances_and_preserves_valid_speech(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Sanitizes punctuation partials, prevents duplicate finals, and preserves valid/repeated speech."""
    submitted: list[tuple[int, str]] = []
    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logging.getLogger("test"),
        on_final_transcript=lambda tid, txt: submitted.append((tid, txt)),
    )

    assert sanitize_partial_transcript("... ... ???") == ""
    assert sanitize_partial_transcript("... ... Hello") == "Hello"
    assert is_punctuation_only("???, ...") is True
    assert is_punctuation_only("हाँ") is False

    # Partials never trigger submissions; pure punctuation partials/finals ignored.
    display.handle_event(TranscriptEvent(kind="partial", text="... ..."))
    display.handle_event(TranscriptEvent(kind="partial", text="... ... Hello"))
    display.handle_event(TranscriptEvent(kind="final", text="???", utterance_idx=0))

    # Same utterance_idx finalized again (even non-adjacently) is processed only once.
    display.handle_event(TranscriptEvent(kind="final", text="Yes", utterance_idx=1, language="en-IN"))
    display.handle_event(TranscriptEvent(kind="final", text="No no", utterance_idx=2, language="en-IN"))
    display.handle_event(TranscriptEvent(kind="final", text="Yes", utterance_idx=1, language="en-IN"))
    display.handle_event(TranscriptEvent(kind="final", text="हाँ हाँ", utterance_idx=3, language="hi-IN"))

    out = capsys.readouterr().out
    assert "[PARTIAL] Hello" in out
    assert "..." not in out.split("[TURN")[0]
    assert submitted == [(1, "Yes"), (2, "No no"), (3, "हाँ हाँ")]


def test_vad_hysteresis_ignores_ambient_noise_and_preserves_sentence_endings() -> None:
    """Hysteresis rejects 140 RMS noise bursts while keeping quiet speech endings intact."""
    vad = VoiceActivityDetector(
        enabled=True,
        rms_threshold=160.0,
        chunk_duration_ms=100,
        min_speech_duration_ms=200,
        silence_duration_ms=300,
        preroll_chunks=2,
    )
    ambient = _pcm_chunk(140)
    speech = _pcm_chunk(350)
    soft_ending = _pcm_chunk(100)  # above continue_threshold (~88)
    quiet = _pcm_chunk(30)

    # Ambient hum < 160 never starts speech.
    for _ in range(5):
        dec = vad.process_chunk(ambient)
        assert dec.in_speech is False
        assert dec.chunks_to_forward == ()

    # Speech >= 160 for 200 ms starts speech; soft trailing syllables (>= 88) stay in speech.
    assert vad.process_chunk(speech).speech_started is False
    assert vad.process_chunk(speech).speech_started is True
    assert vad.process_chunk(soft_ending).speech_ended is False

    # Quiet < 88 for 300 ms finishes speech cleanly.
    assert vad.process_chunk(quiet).speech_ended is False
    assert vad.process_chunk(quiet).speech_ended is False
    assert vad.process_chunk(quiet).speech_ended is True


def test_vad_gate_does_not_clobber_worker_processing_or_speaking_states() -> None:
    """VAD silence timeout must never overwrite PROCESSING, GENERATING_SPEECH, or SPEAKING."""
    sm = ConversationStateManager()
    sm.transition(ConversationState.LISTENING, reason="init")
    sm.transition(ConversationState.USER_SPEAKING, reason="user started")
    # Worker advances to PROCESSING before VAD silence timer expires.
    sm.transition(ConversationState.PROCESSING, turn_id=1, reason="final received")

    raw_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    stt_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    playback_active = asyncio.Event()
    stop_event = asyncio.Event()
    vad = VoiceActivityDetector(
        enabled=True,
        rms_threshold=160.0,
        chunk_duration_ms=100,
        min_speech_duration_ms=100,
        silence_duration_ms=100,
        preroll_chunks=1,
    )
    vad.seed_speech()

    async def exercise() -> None:
        gate = asyncio.create_task(
            app_main._gate_microphone_audio(  # noqa: SLF001
                raw_q,
                stt_q,
                playback_active,
                stop_event,
                logging.getLogger("test"),
                vad=vad,
                state_manager=sm,
            )
        )
        # Silence triggers VAD speech_ended while worker is still PROCESSING!
        await raw_q.put(_pcm_chunk(10))
        await asyncio.sleep(0.05)
        assert sm.state == ConversationState.PROCESSING
        await raw_q.put(None)
        await gate

    asyncio.run(exercise())


def test_barge_in_logs_clear_reason_and_interrupts_playback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Barge-in logs why it triggered and rejects brief clicks or speaker echo."""
    detector = BargeInDetector(
        enabled=True,
        rms_threshold=800.0,
        echo_ratio=1.5,
        min_consecutive_chunks=2,
        preroll_chunks=3,
    )
    with caplog.at_level(logging.DEBUG):
        # Single loud impulse followed by echo does NOT trigger.
        t1, _ = detector.process_chunk_during_playback(_pcm_chunk(2000), playback_rms=400.0)
        assert t1 is False
        t2, _ = detector.process_chunk_during_playback(_pcm_chunk(500), playback_rms=400.0)
        assert t2 is False

        # Two consecutive loud user chunks exceed threshold cleanly.
        assert detector.process_chunk_during_playback(_pcm_chunk(2200), playback_rms=400.0)[0] is False
        triggered, preserved = detector.process_chunk_during_playback(
            _pcm_chunk(2400), playback_rms=400.0
        )
        assert triggered is True
        assert len(preserved) == 3

    assert (
        "Barge-in triggered: playback_active=True, state=SPEAKING" in caplog.text
    )
    assert "decision=trigger, reason=sustained speech exceeded active threshold" in caplog.text
    assert "decision=reject, reason=" in caplog.text


def test_rapid_finals_fifo_stt_continues_no_overlap_and_incomplete_utterance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rapid finals run strictly FIFO without dropping; STT streams while Gemini works; TTS never overlaps."""
    timeline: list[str] = []
    gemini_inputs: list[str] = []
    active_playbacks = 0
    max_concurrent_playbacks = 0
    stt_chunks_during_gemini = 0

    class TrackingGemini:
        def __init__(self, _s: Settings) -> None:
            self.in_call = False
            self.closed = False

        async def generate_reply(
            self,
            user_text: str,
            *,
            turn_id: int | None = None,
            system_instruction: str | None = None,
        ) -> str:
            self.in_call = True
            gemini_inputs.append(user_text)
            timeline.append(f"gemini:{turn_id}:{user_text}")
            await asyncio.sleep(0.05)
            self.in_call = False
            return f"Reply:{user_text}"

        async def close(self) -> None:
            self.closed = True

    class TrackingTTS:
        def __init__(self, _s: Settings) -> None:
            self.closed = False

        async def synthesize(self, text: str, *, turn_id: int | None = None) -> TTSResult:
            timeline.append(f"tts:{turn_id}")
            if turn_id == 1:
                await asyncio.sleep(0.05)
            return TTSResult(
                samples=np.full(320, 400, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.03,
            )

        async def close(self) -> None:
            self.closed = True

    class NonOverlappingSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, turn_id: int | None = None, **_kwargs: Any) -> Any:
            nonlocal active_playbacks, max_concurrent_playbacks
            active_playbacks += 1
            max_concurrent_playbacks = max(max_concurrent_playbacks, active_playbacks)
            timeline.append(f"play_start:{turn_id}")
            await asyncio.sleep(0.05)
            timeline.append(f"play_end:{turn_id}")
            active_playbacks -= 1
            return SimpleNamespace(duration_seconds=0.03, interrupted=False, underflow_count=0)

    class FakeMic:
        def __init__(self, **_kwargs: Any) -> None:
            self.needs_resampling = False
            self.capture_sample_rate = 16000
            self.capture_channels = 1
            self.device_name = "Fake Mic"
            self.is_active = True
            self.stream_error = None
            self._q: asyncio.Queue[bytes | None] | None = None

        def resolve_device(self) -> Any:
            return SimpleNamespace(name="Fake Mic", index=9, is_default=False)

        def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
            self._q = asyncio.Queue(maxsize=20)
            return self._q

        def close(self) -> None:
            if self._q is not None:
                app_main._push_bounded(self._q, None)  # noqa: SLF001

    created_mics: list[FakeMic] = []
    created_geminis: list[TrackingGemini] = []

    def mic_factory(**kwargs: Any) -> FakeMic:
        m = FakeMic(**kwargs)
        created_mics.append(m)
        return m

    def gemini_factory(settings: Settings) -> TrackingGemini:
        g = TrackingGemini(settings)
        created_geminis.append(g)
        return g

    class FakeSTT:
        chunks_sent = 0
        events_received = 0

        def __init__(self, _s: Settings) -> None:
            return None

        async def connect(self) -> None:
            return None

        async def stream_audio(self, audio_q: Any, stop_event: Any = None, on_chunk_sent: Any = None) -> None:
            nonlocal stt_chunks_during_gemini
            while stop_event is None or not stop_event.is_set():
                try:
                    c = await asyncio.wait_for(audio_q.get(), timeout=0.02)
                except asyncio.TimeoutError:
                    continue
                if c is None:
                    break
                self.chunks_sent += 1
                if created_geminis and created_geminis[0].in_call:
                    stt_chunks_during_gemini += 1

        async def receive_transcripts(self, on_event: Any) -> None:
            mic_q = created_mics[0]._q
            assert mic_q is not None
            on_event(TranscriptEvent(kind="final", text="What about MCA?", utterance_idx=0))
            await asyncio.sleep(0.01)
            # Push mic chunks while Gemini processes Turn 1 -> STT continues uninterrupted.
            await mic_q.put(_pcm_chunk(300))
            await mic_q.put(_pcm_chunk(300))
            # Second incomplete final arrives during Turn 1 playback (after reply audio started) -> queued after Turn 1.
            while "play_start:1" not in timeline:
                await asyncio.sleep(0.005)
            on_event(TranscriptEvent(kind="final", text="However,", utterance_idx=1))
            await asyncio.sleep(0.25)
            raise asyncio.CancelledError

        async def close(self) -> None:
            return None

    monkeypatch.setattr(app_main, "GeminiLLM", gemini_factory)
    monkeypatch.setattr(app_main, "SarvamTTS", TrackingTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", NonOverlappingSpeaker)
    monkeypatch.setattr(app_main, "MicrophoneInput", mic_factory)
    monkeypatch.setattr(app_main, "SarvamSTT", FakeSTT)

    settings = _make_settings(tmp_path, vad_enabled=False)
    rc = asyncio.run(app_main.run_realtime_stt(settings, logging.getLogger("test")))
    assert rc == 0
    assert stt_chunks_during_gemini >= 1
    assert max_concurrent_playbacks == 1
    assert gemini_inputs == ["What about MCA?", "However,"]
    assert timeline == [
        "gemini:1:What about MCA?",
        "tts:1",
        "play_start:1",
        "play_end:1",
        "gemini:2:However,",
        "tts:2",
        "play_start:2",
        "play_end:2",
    ]
    real_prompt = (Path(__file__).resolve().parent.parent / "prompts" / "sara_system_prompt.txt").read_text(encoding="utf-8")
    assert "incomplete fragment" in real_prompt


def test_graceful_shutdown_cancels_pending_gemini_turn_and_closes_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl+C during in-flight processing cancels pending worker tasks and closes resources."""
    closed_flags = {"mic": False, "stt": False, "gemini": False, "tts": False}

    class SlowGemini:
        def __init__(self, _s: Settings) -> None:
            return None

        async def generate_reply(
            self,
            user_text: str,
            *,
            turn_id: int | None = None,
            system_instruction: str | None = None,
        ) -> str:
            await asyncio.sleep(2.0)
            return "late"

        async def close(self) -> None:
            closed_flags["gemini"] = True

    class DummyTTS:
        def __init__(self, _s: Settings) -> None:
            return None

        async def synthesize(self, *_a: Any, **_kw: Any) -> Any:
            return None

        async def close(self) -> None:
            closed_flags["tts"] = True

    class FakeMic:
        needs_resampling = False
        capture_sample_rate = 16000
        capture_channels = 1
        device_name = "Fake Mic"
        is_active = True
        stream_error = None

        def __init__(self, **_kwargs: Any) -> None:
            self._q: asyncio.Queue[bytes | None] = asyncio.Queue()

        def resolve_device(self) -> Any:
            return SimpleNamespace(name="Fake Mic", index=1, is_default=False)

        def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
            return self._q

        def close(self) -> None:
            closed_flags["mic"] = True

    class FakeSTT:
        chunks_sent = 0
        events_received = 0

        def __init__(self, _s: Settings) -> None:
            return None

        async def connect(self) -> None:
            return None

        async def stream_audio(self, _q: Any, stop_event: Any = None, on_chunk_sent: Any = None) -> None:
            while stop_event is None or not stop_event.is_set():
                await asyncio.sleep(0.01)

        async def receive_transcripts(self, on_event: Any) -> None:
            on_event(TranscriptEvent(kind="final", text="Queued first", utterance_idx=0))
            on_event(TranscriptEvent(kind="final", text="Queued second", utterance_idx=1))
            await asyncio.sleep(0.04)
            raise asyncio.CancelledError

        async def close(self) -> None:
            closed_flags["stt"] = True

    monkeypatch.setattr(app_main, "GeminiLLM", SlowGemini)
    monkeypatch.setattr(app_main, "SarvamTTS", DummyTTS)
    monkeypatch.setattr(app_main, "MicrophoneInput", FakeMic)
    monkeypatch.setattr(app_main, "SarvamSTT", FakeSTT)

    rc = asyncio.run(
        app_main.run_realtime_stt(_make_settings(tmp_path), logging.getLogger("test"))
    )
    assert rc == 0
    assert closed_flags == {"mic": True, "stt": True, "gemini": True, "tts": True}


def test_barge_in_noise_estimate_playback_diagnostics_and_no_duplicate_interrupts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Adaptive noise estimate suppresses elevated noise; duplicate interrupts for same turn blocked."""
    sm = ConversationStateManager()
    sm.transition(ConversationState.LISTENING, reason="init")
    sm.transition(ConversationState.PROCESSING, turn_id=1, reason="final")
    sm.transition(ConversationState.GENERATING_SPEECH, turn_id=1, reason="tts")
    sm.transition(ConversationState.SPEAKING, turn_id=1, reason="play")

    raw_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    stt_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    playback_active = asyncio.Event()
    stop_event = asyncio.Event()
    vad = VoiceActivityDetector(
        enabled=True,
        rms_threshold=160.0,
        chunk_duration_ms=100,
        min_speech_duration_ms=200,
        silence_duration_ms=900,
        preroll_chunks=2,
    )
    barge_in = BargeInDetector(
        enabled=True,
        rms_threshold=800.0,
        echo_ratio=1.5,
        min_consecutive_chunks=2,
        preroll_chunks=3,
    )

    # Seed elevated ambient room noise (~400 RMS -> noise threshold ~1000 RMS).
    for _ in range(15):
        barge_in.update_background_noise(400.0)
    assert barge_in.background_noise_rms > 300.0

    class MockSpeaker:
        def __init__(self) -> None:
            self.is_playing = True
            self.current_playback_rms = 200.0
            self.stop_calls = 0

        def stop(self) -> None:
            self.stop_calls += 1

    speaker = MockSpeaker()
    playback_active.set()

    # Keep playback_active re-set around interruption to ensure no duplicate interrupt triggers.
    async def exercise() -> list[bytes]:
        gate = asyncio.create_task(
            app_main._gate_microphone_audio(  # noqa: SLF001
                raw_q,
                stt_q,
                playback_active,
                stop_event,
                logging.getLogger("test"),
                vad=vad,
                barge_in=barge_in,
                speaker=speaker,  # type: ignore[arg-type]
                state_manager=sm,
            )
        )
        noise_chunk = _pcm_chunk(850)  # above base 800, below 400*2.5 noise threshold
        user_1 = _pcm_chunk(2200)
        user_2 = _pcm_chunk(2300)
        user_3 = _pcm_chunk(2400)

        await raw_q.put(noise_chunk)
        await raw_q.put(noise_chunk)
        await raw_q.put(user_1)
        await raw_q.put(user_2)
        # Subsequent speech chunks continue cleanly into STT without duplicate interrupts.
        await raw_q.put(user_3)
        await asyncio.sleep(0.05)
        await raw_q.put(None)
        await gate

        forwarded: list[bytes] = []
        while not stt_q.empty():
            item = stt_q.get_nowait()
            if item is not None:
                forwarded.append(item)
        return forwarded

    with caplog.at_level(logging.DEBUG):
        forwarded = asyncio.run(exercise())

    assert speaker.stop_calls == 1
    assert sm.generation_id == 1
    assert sm.state == ConversationState.USER_SPEAKING
    # Preserved onset chunks (noise_chunk, user_1, user_2) + user_3 arrived once in exact order.
    assert forwarded == [_pcm_chunk(850), _pcm_chunk(2200), _pcm_chunk(2300), _pcm_chunk(2400)]
    assert "Playback monitor: playback_active=True, state=SPEAKING" in caplog.text
    assert "peak=" in caplog.text
    assert "noise_est=" in caplog.text
    assert "class=noise" in caplog.text
    assert "class=user_speech" in caplog.text
    assert "decision=reject, reason=" in caplog.text
    assert "decision=trigger, reason=" in caplog.text


def test_cancelled_tts_cannot_start_or_resume_playback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SpeakerPlayer refuses to open OutputStream if should_continue is False or stop() raced before play()."""
    opened_streams = 0

    class TrackingStream:
        def __init__(self, **_kw: Any) -> None:
            return None

        def __enter__(self) -> TrackingStream:
            nonlocal opened_streams
            opened_streams += 1
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def write(self, _data: np.ndarray) -> bool:
            time.sleep(0.02)
            return False

        def abort(self) -> None:
            return None

    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda: [{"name": "Speaker", "max_output_channels": 1, "default_samplerate": 16000.0}],
    )
    monkeypatch.setattr(sd, "default", SimpleNamespace(device=(None, 0)))
    monkeypatch.setattr(sd, "check_output_settings", lambda **_kw: None)
    monkeypatch.setattr(sd, "OutputStream", TrackingStream)

    player = SpeakerPlayer()
    audio = np.ones(8000, dtype=np.int16)

    # 1. Pre-cancelled generation guard must not open OutputStream at all.
    res = asyncio.run(
        player.play(audio, 16000, 1, turn_id=1, should_continue=lambda: False)
    )
    assert res.interrupted is True
    assert res.duration_seconds == 0.0
    assert opened_streams == 0

    # 2. If generation becomes stale mid-playback, stream aborts and cannot resume.
    allow = True

    async def cancel_mid_play() -> None:
        nonlocal allow
        task = asyncio.create_task(
            player.play(audio, 16000, 1, turn_id=2, should_continue=lambda: allow)
        )
        await asyncio.sleep(0.03)
        allow = False
        res2 = await task
        assert res2.interrupted is True
        assert opened_streams == 1

    asyncio.run(cancel_mid_play())



def test_barge_in_triggers_during_high_digital_playback_rms_while_rejecting_echo() -> None:
    """Capped speaker_echo_floor rejects low acoustic echo yet triggers on real user speech."""
    detector = BargeInDetector(
        enabled=True,
        rms_threshold=800.0,
        echo_ratio=1.5,
        min_consecutive_chunks=2,
        preroll_chunks=3,
    )

    # High digital TTS output (8000 RMS) with low mic echo (100 RMS) must NOT trigger.
    t_echo, _ = detector.process_chunk_during_playback(_pcm_chunk(100), playback_rms=8000.0)
    assert t_echo is False

    # User speech (2500 RMS, well above capped 1600 echo floor) triggers in 2 chunks.
    t1, _ = detector.process_chunk_during_playback(_pcm_chunk(2500), playback_rms=8000.0)
    assert t1 is False
    t2, preserved = detector.process_chunk_during_playback(_pcm_chunk(4500), playback_rms=8000.0)
    assert t2 is True
    assert len(preserved) == 3


# ===========================================================================
# Phase 9.6e.6d.3 — Bounded STT utterance lifecycle & playback recovery tests
# ===========================================================================


def _make_display_with_capture(
    monkeypatch: pytest.MonkeyPatch | None = None,
) -> tuple[app_main._TerminalPipelineDisplay, list[tuple[int, str]]]:
    del monkeypatch
    forwarded: list[tuple[int, str]] = []
    display = app_main._TerminalPipelineDisplay(
        "Sara",
        logging.getLogger("test_utterance_lifecycle"),
        on_final_transcript=lambda tid, txt: forwarded.append((tid, txt)),
    )
    return display, forwarded


def test_pre_playback_utterance_finalized_after_playback_is_discarded() -> None:
    display, forwarded = _make_display_with_capture()
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=1))
    display.handle_event(TranscriptEvent(kind="partial", text="I mean", utterance_idx=1))
    display.mark_open_utterances_stale()
    display.handle_event(TranscriptEvent(kind="final", text="I mean,", language="en-IN", utterance_idx=1))
    assert forwarded == []


def test_vad_speech_end_before_final_preserves_stale_tracking() -> None:
    display, forwarded = _make_display_with_capture()
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=1))
    display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=1))
    assert display._utterance_states.get(1) == "ended_pending_final"  # noqa: SLF001

    display.mark_open_utterances_stale()
    assert display._utterance_states.get(1) == "stale"  # noqa: SLF001

    display.handle_event(TranscriptEvent(kind="final", text="I mean,", language="en-IN", utterance_idx=1))
    assert forwarded == []


def test_delayed_stale_final_rejected_after_exceeding_tracker_capacity() -> None:
    display, forwarded = _make_display_with_capture()
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=1))
    display.mark_open_utterances_stale()

    # Track more than MAX_TRACKED_UTTERANCES newer utterances without finals so ID 1 is evicted.
    limit = display.MAX_TRACKED_UTTERANCES
    for uid in range(2, limit + 15):
        display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=uid))

    assert 1 not in display._utterance_states  # noqa: SLF001
    display.handle_event(TranscriptEvent(kind="final", text="I mean,", language="en-IN", utterance_idx=1))
    assert forwarded == []


def test_reconnect_resets_watermark_and_allows_fresh_low_utterance_id() -> None:
    display, forwarded = _make_display_with_capture()
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=5))
    display.mark_open_utterances_stale()
    assert display._stale_watermark_idx == 5  # noqa: SLF001

    display.reset_for_reconnect()
    assert display._stale_watermark_idx is None  # noqa: SLF001
    assert display._utterance_states == {}  # noqa: SLF001

    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=0))
    display.handle_event(TranscriptEvent(kind="final", text="Haan ji, main Aarav Sharma hoon.", language="hi-IN", utterance_idx=0))
    assert forwarded == [(1, "Haan ji, main Aarav Sharma hoon.")]


def test_new_post_playback_utterance_forwarded_while_older_final_pending() -> None:
    display, forwarded = _make_display_with_capture()
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=1))
    display.handle_event(TranscriptEvent(kind="vad_speech_end", utterance_idx=1))
    display.mark_open_utterances_stale()

    # Post-playback utterance 2 starts and finalizes before delayed final 1 arrives.
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=2))
    display.handle_event(TranscriptEvent(kind="final", text="Yes, I am Aarav Sharma.", language="en-IN", utterance_idx=2))
    display.handle_event(TranscriptEvent(kind="final", text="I mean,", language="en-IN", utterance_idx=1))

    assert forwarded == [(1, "Yes, I am Aarav Sharma.")]


def test_final_without_start_event_respects_stale_watermark() -> None:
    display, forwarded = _make_display_with_capture()
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=4))
    display.mark_open_utterances_stale()

    # ID 3 <= watermark 4 without start is rejected; ID 5 > watermark 4 without start is allowed.
    display.handle_event(TranscriptEvent(kind="final", text="Stale orphan.", language="en-IN", utterance_idx=3))
    display.handle_event(TranscriptEvent(kind="final", text="Valid orphan.", language="en-IN", utterance_idx=5))
    assert forwarded == [(1, "Valid orphan.")]


def test_missing_utterance_idx_none_handled_normally() -> None:
    display, forwarded = _make_display_with_capture()
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=2))
    display.mark_open_utterances_stale()

    display.handle_event(TranscriptEvent(kind="final", text="Hello Sara.", language="en-IN", utterance_idx=None))
    assert forwarded == [(1, "Hello Sara.")]


def test_barge_in_does_not_mark_utterance_stale() -> None:
    display, forwarded = _make_display_with_capture()
    state = ConversationStateManager()
    state.transition(ConversationState.LISTENING, reason="init")
    playback_active = asyncio.Event()

    class FakeTTS:
        async def synthesize(self, _text: str, **_kw: Any) -> TTSResult:
            return TTSResult(
                samples=np.full(400, 300, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.025,
            )

    class InterruptingSpeaker:
        is_playing = True
        current_playback_rms = 500.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=7))
            return SimpleNamespace(duration_seconds=0.01, interrupted=True, underflow_count=0)

    ok, interrupted = asyncio.run(
        app_main._speak_tts_text(  # noqa: SLF001
            "Hello there.",
            turn_id=1,
            gen_id=state.generation_id,
            tts=FakeTTS(),  # type: ignore[arg-type]
            speaker=InterruptingSpeaker(),  # type: ignore[arg-type]
            display=display,
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=state,
            logger=logging.getLogger("test_barge_in_stale"),
        )
    )
    assert ok is True
    assert interrupted is True
    assert playback_active.is_set() is False

    display.handle_event(TranscriptEvent(kind="final", text="Wait, yes speaking.", language="en-IN", utterance_idx=7))
    assert forwarded == [(1, "Wait, yes speaking.")]


def test_duplicate_finals_remain_deduplicated() -> None:
    display, forwarded = _make_display_with_capture()
    display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=1))
    display.handle_event(TranscriptEvent(kind="final", text="Haan ji.", language="hi-IN", utterance_idx=1))
    display.handle_event(TranscriptEvent(kind="final", text="Haan ji.", language="hi-IN", utterance_idx=1))
    assert forwarded == [(1, "Haan ji.")]


def test_playback_error_clears_playback_active_and_restores_listening() -> None:
    from audio.speaker import SpeakerPlaybackError

    display, _ = _make_display_with_capture()
    state = ConversationStateManager()
    state.transition(ConversationState.LISTENING, reason="init")
    playback_active = asyncio.Event()

    class FakeTTS:
        async def synthesize(self, _text: str, **_kw: Any) -> TTSResult:
            return TTSResult(
                samples=np.full(400, 300, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.025,
            )

    class FailingSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            raise SpeakerPlaybackError("Device disconnected during playback")

    ok, interrupted = asyncio.run(
        app_main._speak_tts_text(  # noqa: SLF001
            "Hello there.",
            turn_id=1,
            gen_id=state.generation_id,
            tts=FakeTTS(),  # type: ignore[arg-type]
            speaker=FailingSpeaker(),  # type: ignore[arg-type]
            display=display,
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=state,
            logger=logging.getLogger("test_playback_err"),
        )
    )
    assert ok is False
    assert interrupted is False
    assert playback_active.is_set() is False
    assert state.state == ConversationState.LISTENING


def test_utterance_tracker_and_dedup_structures_remain_bounded() -> None:
    display, _ = _make_display_with_capture()
    limit = display.MAX_TRACKED_UTTERANCES

    for uid in range(1, limit + 50):
        display.handle_event(TranscriptEvent(kind="vad_speech_start", utterance_idx=uid))
        assert len(display._utterance_states) <= limit  # noqa: SLF001

    for uid in range(limit + 50, (limit * 2) + 80):
        display.handle_event(TranscriptEvent(kind="final", text=f"Turn {uid}", language="en-IN", utterance_idx=uid))
        assert len(display._seen_utterance_ids) <= limit  # noqa: SLF001
        assert len(display._seen_utterance_set) == len(display._seen_utterance_ids)  # noqa: SLF001


def test_speak_tts_text_supports_legacy_display_without_mark_open_utterances_stale() -> None:
    """Legacy/mock displays lacking mark_open_utterances_stale must complete playback cleanly."""

    class LegacyDisplay:
        def __init__(self) -> None:
            self.lines: list[str] = []

        def print_line(self, message: str) -> None:
            self.lines.append(message)

    class FakeTTS:
        async def synthesize(self, _text: str, **_kw: Any) -> TTSResult:
            return TTSResult(
                samples=np.full(400, 300, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.025,
            )

    class FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(duration_seconds=0.025, interrupted=False, underflow_count=0)

    legacy_display = LegacyDisplay()
    state = ConversationStateManager()
    state.transition(ConversationState.LISTENING, reason="init")
    playback_active = asyncio.Event()

    ok, interrupted = asyncio.run(
        app_main._speak_tts_text(  # noqa: SLF001
            "Hello there.",
            turn_id=1,
            gen_id=state.generation_id,
            tts=FakeTTS(),  # type: ignore[arg-type]
            speaker=FakeSpeaker(),  # type: ignore[arg-type]
            display=legacy_display,  # type: ignore[arg-type]
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=state,
            logger=logging.getLogger("test_legacy_display"),
        )
    )
    assert ok is True
    assert interrupted is False
    assert playback_active.is_set() is False
    assert state.state == ConversationState.LISTENING
    assert any("Playback completed." in line for line in legacy_display.lines)
