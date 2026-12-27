"""Offline regression tests for sentence-aware intelligent barge-in."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

import main as app_main
from audio.vad import BargeInDetector, VoiceActivityDetector
from config.settings import load_settings
from conversation.barge_in import (
    SentenceAwareBargeInController,
    evaluate_barge_in_transcript,
    is_probable_agent_echo,
)
from conversation.state import ConversationState, ConversationStateManager
from services.sarvam_stt import TranscriptEvent
from services.sarvam_tts import TTSResult


def test_transcript_rules_word_count_and_sentence_completion() -> None:
    """Short acks never interrupt; short stop/question phrases and >=7 words interrupt by default."""
    # Short acknowledgements / fillers -> do NOT interrupt.
    assert evaluate_barge_in_transcript("Haan", is_final=False).should_interrupt is False
    assert evaluate_barge_in_transcript("Haan", is_final=True).should_interrupt is False
    assert evaluate_barge_in_transcript("ok", is_final=True).should_interrupt is False
    assert evaluate_barge_in_transcript("Ji, okay", is_final=True).should_interrupt is False
    assert evaluate_barge_in_transcript("Haan ji theek hai", is_final=True).should_interrupt is False
    assert evaluate_barge_in_transcript("hmm umm uhh", is_final=True).should_interrupt is False

    # Short stop phrases and short questions -> interrupt under default config.
    assert evaluate_barge_in_transcript("wait", is_final=False).should_interrupt is True
    assert evaluate_barge_in_transcript("ruko", is_final=False).should_interrupt is True
    assert evaluate_barge_in_transcript("ek minute", is_final=False).should_interrupt is True
    assert evaluate_barge_in_transcript("Rukiye", is_final=False).should_interrupt is True
    assert evaluate_barge_in_transcript("Rukiye", is_final=True).should_interrupt is True
    assert evaluate_barge_in_transcript("Fees kitni hai?", is_final=False).should_interrupt is True
    assert evaluate_barge_in_transcript("Fees kitni hai?", is_final=True).should_interrupt is True

    # With short stop/question barge-in disabled -> strict >6 meaningful word threshold applies.
    assert (
        evaluate_barge_in_transcript(
            "Rukiye",
            is_final=True,
            allow_short_stop_phrases=False,
            allow_short_questions=False,
        ).should_interrupt
        is False
    )
    assert (
        evaluate_barge_in_transcript(
            "Fees kitni hai?",
            is_final=True,
            allow_short_stop_phrases=False,
            allow_short_questions=False,
        ).should_interrupt
        is False
    )
    # Exactly 6 meaningful words with short phrases off -> still NOT > 6 words.
    assert (
        evaluate_barge_in_transcript(
            "Actually, mujhe ek baat poochni hai",
            is_final=True,
            allow_short_stop_phrases=False,
            allow_short_questions=False,
        ).should_interrupt
        is False
    )

    # > 6 meaningful words (>= 7) -> interrupt immediately even on partial.
    d1 = evaluate_barge_in_transcript(
        "Actually, mujhe apne documents ke baare mein poochna hai", is_final=False
    )
    assert d1.should_interrupt is True
    assert d1.meaningful_word_count > 6

    d2 = evaluate_barge_in_transcript(
        "I have one question about my documents", is_final=False
    )
    assert d2.should_interrupt is True
    assert d2.meaningful_word_count == 7

    d_final = evaluate_barge_in_transcript(
        "Excuse me Sara when do my online classes start?", is_final=True
    )
    assert d_final.should_interrupt is True
    assert d_final.meaningful_word_count > 6


def test_repeated_partials_do_not_accumulate_word_count() -> None:
    """Repeated or revised partial snapshots for one utterance never double-count words."""
    ctrl = SentenceAwareBargeInController()
    for _ in range(10):
        dec = ctrl.on_transcript_event(
            kind="partial",
            text="Haan",
            utterance_idx=3,
            playback_active=True,
        )
        assert dec.should_interrupt is False
        assert ctrl.is_interruption_pending is False

    # Revised partial that stays <= 6 meaningful words still does not interrupt.
    dec2 = ctrl.on_transcript_event(
        kind="partial",
        text="Ji, okay mujhe ek baat poochni",
        utterance_idx=3,
        playback_active=True,
    )
    assert dec2.should_interrupt is False
    assert ctrl.is_interruption_pending is False


def test_immediate_barge_in_stops_playback_on_more_than_six_words_and_ignores_short_speech() -> None:
    """1-3 words do not stop playback; > 6 meaningful words stop current playback immediately."""
    class _FakeTTS:
        def __init__(self) -> None:
            self.synthesized: list[str] = []

        async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
            self.synthesized.append(text)
            return TTSResult(
                samples=np.zeros(160, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="hi-IN",
                duration_seconds=0.05,
                request_id="req-1",
            )

    class _FakeSpeaker:
        def __init__(
            self,
            ctrl: SentenceAwareBargeInController,
            display: app_main._TerminalPipelineDisplay,
        ) -> None:
            self.played_count = 0
            self.stop_calls = 0
            self._ctrl = ctrl
            self._display = display

        def stop(self) -> None:
            self.stop_calls += 1

        async def play(self, *_a: Any, should_continue: Any = None, **_kw: Any) -> Any:
            self.played_count += 1
            if self.played_count == 1:
                # 1-3 words must NOT stop playback.
                self._display.handle_event(
                    TranscriptEvent(
                        kind="partial",
                        text="Haan ji okay",
                        utterance_idx=8,
                        language="hi-IN",
                    )
                )
                assert self._ctrl.is_interruption_pending is False
                assert should_continue() is True

                # Student speaks > 6 meaningful words during Sentence 1 -> immediate stop.
                self._display.handle_event(
                    TranscriptEvent(
                        kind="partial",
                        text="Actually, mujhe apne admission documents ke baare mein poochna hai",
                        utterance_idx=9,
                        language="hi-IN",
                    )
                )
                assert self._ctrl.is_interruption_pending is True
                assert should_continue() is False
                self._display.handle_event(
                    TranscriptEvent(kind="vad_speech_end", utterance_idx=9)
                )
                self._display.handle_event(
                    TranscriptEvent(
                        kind="final",
                        text="Actually, mujhe apne admission documents ke baare mein poochna hai.",
                        utterance_idx=9,
                        language="hi-IN",
                    )
                )
                return SimpleNamespace(interrupted=True)
            return SimpleNamespace(interrupted=False)

    async def _run() -> None:
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        playback_active = asyncio.Event()
        forwarded: list[tuple[int, str]] = []
        speaker_holder: dict[str, _FakeSpeaker] = {}

        def _on_interrupt(_dec: Any) -> None:
            speaker_holder["s"].stop()
            playback_active.clear()
            sm.interrupt(reason="immediate >6 word barge-in")

        ctrl = SentenceAwareBargeInController(on_interrupt=_on_interrupt)
        display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
            "Sara",
            logging.getLogger("test_immediate_barge_in"),
            on_final_transcript=lambda tid, txt: forwarded.append((tid, txt)),
            is_playback_active=playback_active.is_set,
            barge_in_controller=ctrl,
        )
        tts = _FakeTTS()
        speaker = _FakeSpeaker(ctrl, display)
        speaker_holder["s"] = speaker

        ok, was_interrupted = await app_main._speak_tts_text(  # noqa: SLF001
            "First sentence stops mid-playback. Second sentence must not play.",
            turn_id=1,
            gen_id=sm.generation_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=display,
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_immediate_barge_in"),
            barge_in_controller=ctrl,
        )

        assert ok is True
        assert was_interrupted is True
        assert speaker.played_count == 1
        assert speaker.stop_calls == 1
        assert len(tts.synthesized) == 1
        assert sm.generation_id == 1
        assert ctrl.is_interruption_pending is False
        assert forwarded == [
            (1, "Actually, mujhe apne admission documents ke baare mein poochna hai.")
        ]

        # Duplicate final for same utterance_idx must be ignored.
        display.handle_event(
            TranscriptEvent(
                kind="final",
                text="Actually, mujhe apne admission documents ke baare mein poochna hai.",
                utterance_idx=9,
                language="hi-IN",
            )
        )
        assert len(forwarded) == 1

    asyncio.run(_run())


def test_end_to_end_immediate_barge_in_listens_and_answers_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Short 1-3 word utterance does not stop playback; >6 word question stops immediately and gets answered."""
    from config.settings import Settings

    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("You are Sara.", encoding="utf-8")
    settings = Settings(
        sarvam_api_key="dummy-sarvam",
        gemini_api_key="dummy-gemini",
        gemini_model="gemini-3.5-flash-lite",
        agent_prompt_path=prompt_file,
        tts_post_playback_delay_seconds=0.0,
        vad_enabled=False,
        barge_in_enabled=True,
        barge_in_min_consecutive_chunks=1,
        log_dir=tmp_path,
    )

    gemini_prompts: list[str] = []
    spoken_replies: list[str] = []
    played_turn_counts: list[int] = []
    speaker_stop_calls = 0

    class _FakeGemini:
        def __init__(self, _s: Settings) -> None:
            return None

        async def generate_reply(self, user_text: str, **_kw: Any) -> str:
            gemini_prompts.append(user_text)
            if "explain onboarding" in user_text.lower():
                return "Let me explain onboarding in detail. Second sentence continues."
            return "Your classes start next Monday."

        def reset_conversation_history(self) -> None:
            return None

        async def close(self) -> None:
            return None

    class _FakeTTS:
        def __init__(self, _s: Settings) -> None:
            return None

        async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
            spoken_replies.append(text)
            return TTSResult(
                samples=np.zeros(400, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.05,
            )

        async def close(self) -> None:
            return None

    class _InteractiveSpeaker:
        def __init__(self) -> None:
            self.is_playing = False
            self.current_playback_rms = 0.0
            self.play_started = asyncio.Event()
            self._stop_event = asyncio.Event()
            self.turn_plays = 0

        def stop(self) -> None:
            nonlocal speaker_stop_calls
            speaker_stop_calls += 1
            self.is_playing = False
            self._stop_event.set()

        async def play(self, *_a: Any, turn_id: int | None = None, should_continue: Any = None, **_kw: Any) -> Any:
            self.turn_plays += 1
            played_turn_counts.append(turn_id or 0)
            self.is_playing = True
            self._stop_event.clear()
            self.play_started.set()
            try:
                if self.turn_plays == 1:
                    # Wait until interrupted cleanly (or timeout if un-interrupted).
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=1.5)
                    except asyncio.TimeoutError:
                        pass
                    if self._stop_event.is_set() or (
                        should_continue is not None and not should_continue()
                    ):
                        return SimpleNamespace(
                            interrupted=True, duration_seconds=0.02, underflow_count=0
                        )
                return SimpleNamespace(interrupted=False, duration_seconds=0.05, underflow_count=0)
            finally:
                self.is_playing = False

    class _FakeMic:
        capture_sample_rate = 16000
        capture_channels = 1
        needs_resampling = False

        def resolve_device(self) -> Any:
            return SimpleNamespace(index=0, name="DummyMic", is_default=False)

        def close(self) -> None:
            return None

    speaker_ref: dict[str, _InteractiveSpeaker] = {}
    orig_speaker_cls = _InteractiveSpeaker

    def _speaker_factory() -> _InteractiveSpeaker:
        sp = orig_speaker_cls()
        speaker_ref["sp"] = sp
        return sp

    async def _fake_stream(
        _settings: Settings,
        _mic: Any,
        _logger: Any,
        stop_event: asyncio.Event,
        *,
        display: Any,
        stream_ready_event: asyncio.Event,
        **_kw: Any,
    ) -> None:
        stream_ready_event.set()
        display.handle_event(
            TranscriptEvent(kind="final", text="Please explain onboarding", utterance_idx=0, language="en-IN")
        )
        await asyncio.wait_for(speaker_ref["sp"].play_started.wait(), timeout=2.0)
        # Step 1: 2 words during playback must NOT stop playback.
        display.handle_event(
            TranscriptEvent(kind="partial", text="Haan ji", utterance_idx=1, language="en-IN")
        )
        await asyncio.sleep(0.03)
        assert speaker_stop_calls == 0

        # Step 2: > 6 words during playback MUST stop playback immediately!
        display.handle_event(
            TranscriptEvent(
                kind="partial",
                text="Excuse me Sara I have one quick question about",
                utterance_idx=2,
                language="en-IN",
            )
        )
        await asyncio.sleep(0.03)
        assert speaker_stop_calls >= 1

        # Step 3: User completes their question -> agent listens and answers it.
        display.handle_event(
            TranscriptEvent(
                kind="final",
                text="Excuse me Sara I have one quick question about my classes.",
                utterance_idx=2,
                language="en-IN",
            )
        )
        await asyncio.sleep(0.15)
        stop_event.set()

    monkeypatch.setattr(app_main, "GeminiLLM", _FakeGemini)
    monkeypatch.setattr(app_main, "SarvamTTS", _FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", _speaker_factory)
    monkeypatch.setattr(app_main, "MicrophoneInput", lambda **_kw: _FakeMic())
    monkeypatch.setattr(app_main, "_run_streaming_session", _fake_stream)

    from storage import SQLiteCallStorage

    rc = asyncio.run(
        app_main.run_realtime_stt(
            settings,
            logging.getLogger("test_e2e_barge_in"),
            storage=SQLiteCallStorage(tmp_path / "barge_in.db"),
        )
    )
    assert rc == 0
    assert gemini_prompts == [
        "Please explain onboarding",
        "Excuse me Sara I have one quick question about my classes.",
    ]
    assert "Your classes start next Monday." in spoken_replies
    assert played_turn_counts == [1, 2]  # Sentence 2 of Turn 1 never started playback


def test_acoustic_energy_alone_forwards_to_stt_without_stopping_speaker() -> None:
    """With SentenceAwareBargeInController, acoustic speech forwards to STT without immediate speaker.stop()."""
    async def _run() -> None:
        raw_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        stt_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        playback_active = asyncio.Event()
        playback_active.set()
        stop_event = asyncio.Event()
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        sm.transition(ConversationState.PROCESSING, reason="test")
        sm.transition(ConversationState.GENERATING_SPEECH, reason="test")
        sm.transition(ConversationState.SPEAKING, reason="test")
        ctrl = SentenceAwareBargeInController()

        class _MockSpeaker:
            is_playing = True
            current_playback_rms = 500.0
            stop_calls = 0

            def stop(self) -> None:
                self.stop_calls += 1

        speaker = _MockSpeaker()
        barge_in = BargeInDetector(enabled=True, min_consecutive_chunks=2, preroll_chunks=3)
        vad = VoiceActivityDetector(enabled=True)

        gate = asyncio.create_task(
            app_main._gate_microphone_audio(  # noqa: SLF001
                raw_q,
                stt_q,
                playback_active,
                stop_event,
                logging.getLogger("test_gate"),
                vad=vad,
                barge_in=barge_in,
                speaker=speaker,  # type: ignore[arg-type]
                state_manager=sm,
                barge_in_controller=ctrl,
            )
        )
        loud = b"\xe8\x03" * 1600
        await raw_q.put(loud)
        await raw_q.put(loud)
        await raw_q.put(loud)
        await asyncio.sleep(0.05)
        await raw_q.put(None)
        await gate

        assert speaker.stop_calls == 0
        assert sm.generation_id == 0
        assert ctrl.is_acoustic_candidate_active is True
        assert not stt_q.empty()

    asyncio.run(_run())


def test_phase_a_settings_defaults_and_short_question_policy(tmp_path: Path) -> None:
    """Phase A settings default BARGE_IN_ALLOW_SHORT_QUESTIONS=false while keeping stop phrases & 7-word rule."""
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")
    settings = load_settings(
        env_path=env_file,
        require_api_keys=False,
        require_gemini=False,
        override_env=True,
    )
    assert settings.barge_in_allow_short_questions is False
    assert settings.barge_in_short_reply_end_window_seconds == 1.5
    assert settings.barge_in_candidate_silence_timeout_ms == 600
    assert settings.barge_in_min_meaningful_words == 7
    assert settings.barge_in_allow_short_stop_phrases is True

    # 4-word side/background question must NOT interrupt under Phase A settings.
    q_res = evaluate_barge_in_transcript(
        "क्या हो गया भाई?",
        is_final=True,
        min_meaningful_words=settings.barge_in_min_meaningful_words,
        allow_short_stop_phrases=settings.barge_in_allow_short_stop_phrases,
        allow_short_questions=settings.barge_in_allow_short_questions,
    )
    assert q_res.should_interrupt is False

    # Clear stop phrases still interrupt.
    assert evaluate_barge_in_transcript(
        "ruko",
        is_final=False,
        min_meaningful_words=settings.barge_in_min_meaningful_words,
        allow_short_stop_phrases=settings.barge_in_allow_short_stop_phrases,
        allow_short_questions=settings.barge_in_allow_short_questions,
    ).should_interrupt is True
    assert evaluate_barge_in_transcript(
        "wait",
        is_final=False,
        min_meaningful_words=settings.barge_in_min_meaningful_words,
        allow_short_stop_phrases=settings.barge_in_allow_short_stop_phrases,
        allow_short_questions=settings.barge_in_allow_short_questions,
    ).should_interrupt is True

    # >=7 meaningful words (>6) still interrupt.
    long_res = evaluate_barge_in_transcript(
        "Mujhe apna admission process aur fees samajhna hai abhi",
        is_final=True,
        min_meaningful_words=settings.barge_in_min_meaningful_words,
        allow_short_stop_phrases=settings.barge_in_allow_short_stop_phrases,
        allow_short_questions=settings.barge_in_allow_short_questions,
    )
    assert long_res.should_interrupt is True
    assert long_res.meaningful_word_count >= 7


def test_phase_a_acoustic_gate_closes_on_empty_final_vad_end_and_silence_timeout(
    caplog: Any,
) -> None:
    """Acoustic candidate closes on empty final, vad_speech_end, and sustained silence timeout."""
    caplog.set_level(logging.INFO)
    logger = logging.getLogger("test_phase_a_gate")

    ctrl = SentenceAwareBargeInController(allow_short_questions=False)
    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logger,
        is_playback_active=lambda: True,
        barge_in_controller=ctrl,
        short_reply_end_window_seconds=1.5,
    )

    reset_calls = 0

    def _on_close() -> None:
        nonlocal reset_calls
        reset_calls += 1

    display.bind_acoustic_close_callback(_on_close)

    # 1. Empty final during playback closes acoustic candidate.
    ctrl.mark_acoustic_candidate()
    display.record_acoustic_candidate_opened(ts_perf=10.0)
    display.handle_event(TranscriptEvent(kind="final", text="   ", utterance_idx=1, language="hi-IN"))
    assert ctrl.is_acoustic_candidate_active is False
    assert reset_calls == 1
    assert any("empty_final" in rec.message for rec in caplog.records)

    # 2. vad_speech_end closes acoustic candidate.
    ctrl.mark_acoustic_candidate()
    display.record_acoustic_candidate_opened(ts_perf=12.0)
    display.handle_event(TranscriptEvent(kind="vad_speech_end", text="", utterance_idx=2))
    assert ctrl.is_acoustic_candidate_active is False
    assert reset_calls == 2
    assert any("vad_speech_end" in rec.message for rec in caplog.records)

    # 3. Sustained quiet chunks close acoustic candidate via candidate_silence_timeout_ms.
    async def _run_silence_timeout() -> None:
        class _LocalMockSpeaker:
            is_playing = True
            current_playback_rms = 10.0
            stop_calls = 0

            def stop(self) -> None:
                self.stop_calls += 1

        raw_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        stt_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        playback_active = asyncio.Event()
        playback_active.set()
        stop_event = asyncio.Event()
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="init")
        sm.transition(ConversationState.PROCESSING, reason="test")
        sm.transition(ConversationState.GENERATING_SPEECH, reason="test")
        sm.transition(ConversationState.SPEAKING, reason="test")
        speaker = _LocalMockSpeaker()
        barge_in = BargeInDetector(enabled=True, min_consecutive_chunks=2, preroll_chunks=2)
        vad = VoiceActivityDetector(enabled=True)

        gate = asyncio.create_task(
            app_main._gate_microphone_audio(  # noqa: SLF001
                raw_q,
                stt_q,
                playback_active,
                stop_event,
                logger,
                vad=vad,
                barge_in=barge_in,
                speaker=speaker,  # type: ignore[arg-type]
                state_manager=sm,
                display=display,
                barge_in_controller=ctrl,
                candidate_silence_timeout_ms=200,
                chunk_duration_ms=100,
            )
        )
        loud = b"\xe8\x03" * 1600
        quiet = b"\x00\x00" * 1600
        await raw_q.put(loud)
        await raw_q.put(loud)
        await raw_q.put(quiet)
        await raw_q.put(quiet)
        await raw_q.put(quiet)
        await asyncio.sleep(0.05)
        await raw_q.put(None)
        await gate

        assert ctrl.is_acoustic_candidate_active is False

    asyncio.run(_run_silence_timeout())
    assert any("after silence timeout" in rec.message for rec in caplog.records)


def test_phase_a_echo_rejection_and_exemptions(caplog: Any) -> None:
    """Short transcripts matching agent speech are rejected as echo; names/courses/acks are exempt."""
    agent_line = (
        "मैं सारा बात कर रही हूँ College Vidya से। आपका Post Admission verification complete हो गया है, "
        "क्या आपने Diploma complete कर लिया है?"
    )
    assert is_probable_agent_echo("आपका verification complete हो गया है", [agent_line]).is_echo is True
    assert is_probable_agent_echo("Diploma complete कर लिया", [agent_line]).is_echo is True
    # Single-word answers, short acks, and caller names must never be treated as echo.
    assert is_probable_agent_echo("Haan", [agent_line]).is_echo is False
    assert is_probable_agent_echo("MBA", [agent_line]).is_echo is False
    assert (
        is_probable_agent_echo(
            "Vikram Patel",
            ["Hi, क्या मेरी बात Vikram Patel जी से हो रही है?"],
            exempt_phrases=("Vikram Patel",),
        ).is_echo
        is False
    )

    caplog.set_level(logging.INFO)
    logger = logging.getLogger("test_phase_a_echo")
    forwarded: list[str] = []
    playback_flag = False
    ctrl = SentenceAwareBargeInController(allow_short_questions=False)
    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logger,
        on_final_transcript=lambda _tid, text: forwarded.append(text),
        is_playback_active=lambda: playback_flag,
        barge_in_controller=ctrl,
        sensitive_values=("Aarav Sharma",),
        short_reply_end_window_seconds=1.5,
        exempt_echo_phrases=("Aarav Sharma",),
    )
    display.set_active_agent_speech(agent_line)

    # 1. Echo during playback is rejected before deferring.
    playback_flag = True
    now = time.perf_counter()
    display.record_acoustic_candidate_opened(ts_perf=now - 0.3)
    display.handle_event(
        TranscriptEvent(kind="final", text="आपका verification complete हो गया है", utterance_idx=10, language="hi-IN")
    )
    display.flush_deferred_finals(playback_end_ts=now, was_interrupted=False)
    assert forwarded == []

    # 2. Immediate post-playback echo is rejected before LLM.
    playback_flag = False
    display._playback_ended_at = now  # noqa: SLF001
    display.handle_event(
        TranscriptEvent(kind="final", text="Diploma complete कर लिया", utterance_idx=11, language="hi-IN")
    )
    assert forwarded == []
    assert any("rejected_playback_echo" in rec.message for rec in caplog.records)
    assert any("rejected_post_playback_echo" in rec.message for rec in caplog.records)


def test_phase_a_noise_vs_genuine_short_answer_near_end_of_playback(caplog: Any) -> None:
    """Mid-playback noise (>1.5s before end) is dropped; genuine short answer within 1.5s of end is delivered without stopping playback."""
    caplog.set_level(logging.INFO)
    logger = logging.getLogger("test_phase_a_window")
    forwarded: list[str] = []
    stop_calls = 0
    playback_flag = True

    def _on_interrupt(_res: Any) -> None:
        nonlocal stop_calls
        stop_calls += 1

    ctrl = SentenceAwareBargeInController(
        on_interrupt=_on_interrupt,
        allow_short_questions=False,
    )
    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logger,
        on_final_transcript=lambda _tid, text: forwarded.append(text),
        is_playback_active=lambda: playback_flag,
        barge_in_controller=ctrl,
        sensitive_values=("Vikram",),
        short_reply_end_window_seconds=1.5,
        exempt_echo_phrases=("Vikram",),
    )
    display.set_active_agent_speech("Hi, क्या मेरी बात Vikram जी से हो रही है?")

    playback_end_ts = 100.0

    # 1. Mid-playback noise / 4-word background side chatter started 4.0s before playback end -> dropped.
    display.record_acoustic_candidate_opened(ts_perf=playback_end_ts - 4.0)
    display.handle_event(TranscriptEvent(kind="final", text="क्या हो गया भाई?", utterance_idx=20, language="hi-IN"))
    display.flush_deferred_finals(playback_end_ts=playback_end_ts, was_interrupted=False)
    assert forwarded == []
    assert stop_calls == 0

    # 2. Genuine 1-word name ("Vikram") started 0.8s before playback ends -> does NOT stop playback, DOES flush after playback.
    display.record_acoustic_candidate_opened(ts_perf=playback_end_ts - 0.8)
    display.handle_event(TranscriptEvent(kind="final", text="Vikram", utterance_idx=21, language="en-IN"))
    assert stop_calls == 0
    assert forwarded == []
    playback_flag = False
    display.flush_deferred_finals(playback_end_ts=playback_end_ts, was_interrupted=False)
    assert forwarded == ["Vikram"]
    # Sensitive caller name must be masked in logs.
    joined_logs = "\n".join(rec.message for rec in caplog.records)
    assert "Vikram" not in joined_logs
    assert "source=deferred_playback" in joined_logs

    # 3. Genuine short course name ("Mechanical Engineering") or ack ("Haan") starting <=1.5s before playback end
    # and finalized right after playback finishes -> accepted as post-playback answer.
    forwarded.clear()
    playback_flag = True
    display.record_acoustic_candidate_opened(ts_perf=playback_end_ts - 0.4)
    display.handle_event(TranscriptEvent(kind="partial", text="Mechanical", utterance_idx=22, language="en-IN"))
    playback_flag = False
    display.mark_open_utterances_stale(playback_end_ts=playback_end_ts)
    display.handle_event(TranscriptEvent(kind="partial", text="Mechanical Engineering", utterance_idx=22, language="en-IN"))
    display.handle_event(TranscriptEvent(kind="final", text="Mechanical Engineering", utterance_idx=22, language="en-IN"))
    display.handle_event(TranscriptEvent(kind="final", text="Haan", utterance_idx=23, language="hi-IN"))
    assert stop_calls == 0
    assert forwarded == ["Mechanical Engineering", "Haan"]

    # 4. Stale mid-playback background speech (>1.5s before playback end) with NO post-playback partial -> rejected as noise.
    forwarded.clear()
    playback_flag = True
    display.record_acoustic_candidate_opened(ts_perf=playback_end_ts - 3.5)
    display.handle_event(TranscriptEvent(kind="partial", text="अरे सुन", utterance_idx=24, language="hi-IN"))
    playback_flag = False
    display.mark_open_utterances_stale(playback_end_ts=playback_end_ts)
    display.handle_event(TranscriptEvent(kind="final", text="अरे सुन भाई", utterance_idx=24, language="hi-IN"))
    assert forwarded == []


def test_phase_a_real_interruption_stops_playback_and_masks_logs(caplog: Any) -> None:
    """Real interruption (>6 meaningful words or stop phrase) stops playback and emits masked logs."""
    caplog.set_level(logging.INFO)
    logger = logging.getLogger("test_phase_a_real")
    interrupts: list[str] = []
    playback_flag = True

    display_holder: dict[str, Any] = {}
    ctrl = SentenceAwareBargeInController(
        on_interrupt=lambda res: interrupts.append(res.reason),
        allow_short_questions=False,
        safe_text_fn=lambda text: display_holder["d"]._safe_log_text(text),  # noqa: SLF001
    )
    display = app_main._TerminalPipelineDisplay(  # noqa: SLF001
        "Sara",
        logger,
        is_playback_active=lambda: playback_flag,
        barge_in_controller=ctrl,
        sensitive_values=("Vikram Patel",),
    )
    display_holder["d"] = display

    display.record_acoustic_candidate_opened(ts_perf=50.0)
    display.handle_event(
        TranscriptEvent(
            kind="partial",
            text="Vikram Patel bol raha hoon please ek minute rukiye mujhe question puchna hai",
            utterance_idx=30,
            language="hi-IN",
        )
    )
    assert len(interrupts) == 1
    assert interrupts[0] in {"short_stop_phrase", "min_meaningful_words_reached"}
    joined_logs = "\n".join(rec.message for rec in caplog.records)
    assert "Immediate barge-in triggered" in joined_logs
    assert "Vikram Patel" not in joined_logs
