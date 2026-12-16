"""Phase 8.2.4A tests for Hindi-first opening and dynamic Hindi/English/Hinglish switching."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import main as app_main
from config.settings import Settings
from services.sarvam_stt import TranscriptEvent
from services.sarvam_tts import TTSResult
from storage import SQLiteCallStorage
from workflows.models import PostAdmissionStage, StudentContext
from workflows.post_admission import PostAdmissionWorkflow
from workflows.stages import resolve_turn_language


def _make_student(preferred_language: str = "auto") -> StudentContext:
    return StudentContext.from_dict(
        {
            "student_id": "CV-STU-1042",
            "full_name": "Aarav Sharma",
            "full_name_devanagari": "आरव शर्मा",
            "preferred_language": preferred_language,
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
            "counselor_name": "Priya Verma",
            "mentor": {
                "name": "Rohan Mehta",
                "contact": "+91-9800011223",
                "is_verified": True,
            },
        }
    )


def _make_settings(tmp_path: Path) -> Settings:
    prompt_file = tmp_path / "sara_system_prompt.txt"
    prompt_file.write_text("You are Sara.", encoding="utf-8")
    return Settings(
        sarvam_api_key="sarvam_test_key_123",
        gemini_api_key="gemini_test_key_456",
        gemini_model="gemini-3.5-flash-lite",
        sara_system_prompt_path=prompt_file,
        tts_post_playback_delay_seconds=0.01,
        audio_queue_size=10,
        log_dir=tmp_path,
    )


def test_hindi_first_opening_and_explicit_english_preference() -> None:
    """Test 1: Default opening is natural Hindi; explicit en-IN preference stays English."""
    wf_default = PostAdmissionWorkflow(_make_student("auto"))
    greeting_hi = wf_default.get_opening_greeting()
    assert "मैं कॉलेज विद्या से सारा बात कर रही हूँ" in greeting_hi
    assert "क्या मेरी बात Aarav Sharma जी से हो रही है?" in greeting_hi
    assert "Amity" not in greeting_hi
    assert wf_default.state.active_language == "hi-IN"

    wf_en = PostAdmissionWorkflow(_make_student("en-IN"))
    greeting_en = wf_en.get_opening_greeting()
    assert "this is sara calling from college vidya." in greeting_en.lower()
    assert "am i speaking with aarav sharma?" in greeting_en.lower()
    assert wf_en.state.active_language == "en-IN"


def test_hindi_english_and_hinglish_language_directives() -> None:
    """Tests 2-4: Hindi -> hi-IN, English -> en-IN, Hinglish -> natural hi-IN."""
    # 2. Hindi student -> Hindi directive
    wf_hi = PostAdmissionWorkflow(_make_student())
    wf_hi.get_opening_greeting()
    wf_hi.prepare_turn("Haan")
    wf_hi.finalize_turn()
    d_hi = wf_hi.prepare_turn(
        "हाँ, मैं Aarav Sharma बोल रहा हूँ।",
        detected_language="hi-IN",
        language_confidence=0.95,
    )
    assert d_hi.active_language == "hi-IN"
    assert "ACTIVE RESPONSE LANGUAGE (hi-IN)" in d_hi.system_instruction

    # 3. English student -> English directive
    wf_en = PostAdmissionWorkflow(_make_student())
    wf_en.get_opening_greeting()
    wf_en.prepare_turn("Yes")
    wf_en.finalize_turn()
    d_en = wf_en.prepare_turn(
        "Yes, I am Aarav Sharma speaking right now.",
        detected_language="en-IN",
        language_confidence=0.93,
    )
    assert d_en.active_language == "en-IN"
    assert "ACTIVE RESPONSE LANGUAGE (en-IN)" in d_en.system_instruction

    # 4. Hinglish student -> hi-IN with natural Hinglish guidance
    wf_mix = PostAdmissionWorkflow(_make_student())
    wf_mix.get_opening_greeting()
    wf_mix.prepare_turn("Haan")
    wf_mix.finalize_turn()
    d_mix = wf_mix.prepare_turn(
        "Haan main Aarav Sharma bol raha hoon, admission confirm hai.",
        detected_language="hi-IN",
        language_confidence=0.88,
    )
    assert d_mix.active_language == "hi-IN"
    assert "Hinglish" in d_mix.system_instruction


def test_mid_conversation_dynamic_switching() -> None:
    """Tests 5-6: Dynamic Hindi -> English and English -> Hindi mid-conversation switching."""
    wf = PostAdmissionWorkflow(_make_student())
    wf.get_opening_greeting()
    wf.prepare_turn("Haan")
    wf.finalize_turn()

    # Start in Hindi
    d1 = wf.prepare_turn(
        "हाँ, मैं Aarav Sharma बोल रहा हूँ।",
        detected_language="hi-IN",
        language_confidence=0.92,
    )
    assert d1.active_language == "hi-IN"
    wf.finalize_turn()

    # 5. Switch Hindi -> English mid-conversation
    d2 = wf.prepare_turn(
        "She was very helpful and answered all my admission questions clearly.",
        detected_language="en-IN",
        language_confidence=0.91,
    )
    assert d2.active_language == "en-IN"
    assert "ACTIVE RESPONSE LANGUAGE (en-IN)" in d2.system_instruction
    wf.finalize_turn()

    # 6. Switch English -> Hindi mid-conversation
    d3 = wf.prepare_turn(
        "मेरा overall experience बहुत अच्छा रहा कॉलेज विद्या के साथ।",
        detected_language="hi-IN",
        language_confidence=0.94,
    )
    assert d3.active_language == "hi-IN"
    assert "ACTIVE RESPONSE LANGUAGE (hi-IN)" in d3.system_instruction


def test_hysteresis_ignores_one_word_low_confidence_and_duplicates() -> None:
    """Tests 7-9: One-word acks, low-confidence metadata, and duplicates do not flip language."""
    # 7. One-word / neutral acknowledgements & names alone stay sticky
    for neutral in ("Okay", "Yes", "Ji", "Haan", "Aarav Sharma", "Ok"):
        assert (
            resolve_turn_language(
                neutral,
                current_language="hi-IN",
                detected_language="en-IN",
                language_confidence=0.95,
                student_name="Aarav Sharma",
            )
            == "hi-IN"
        )
        assert (
            resolve_turn_language(
                neutral,
                current_language="en-IN",
                detected_language="hi-IN",
                language_confidence=0.95,
                student_name="Aarav Sharma",
            )
            == "en-IN"
        )

    # 8. Low-confidence STT language metadata does not trigger a switch
    assert (
        resolve_turn_language(
            "Maybe later",
            current_language="hi-IN",
            detected_language="en-IN",
            language_confidence=0.40,
        )
        == "hi-IN"
    )
    assert (
        resolve_turn_language(
            "Confirm",
            current_language="en-IN",
            detected_language="hi-IN",
            language_confidence=0.45,
        )
        == "en-IN"
    )


def test_wrong_person_and_privacy_revocation_in_active_language() -> None:
    """Tests 10-11: Wrong-person reply uses active language; contradiction revokes privacy."""
    reset_calls: list[bool] = []
    wf_hi = PostAdmissionWorkflow(
        _make_student(), on_history_reset=lambda: reset_calls.append(True)
    )
    wf_hi.get_opening_greeting()
    d_wp = wf_hi.prepare_turn("नहीं, मैं Aarav नहीं हूँ।")
    assert d_wp.forced_reply == "कोई बात नहीं। असुविधा के लिए क्षमा कीजिए। धन्यवाद।"
    assert "Amity" not in d_wp.forced_reply
    assert wf_hi.state.wrong_person_detected is True
    assert len(reset_calls) == 1

    # 11. Contradiction after verification in English revokes identity & locks down
    reset_calls2: list[bool] = []
    wf2 = PostAdmissionWorkflow(
        _make_student("en-IN"), on_history_reset=lambda: reset_calls2.append(True)
    )
    wf2.get_opening_greeting()
    wf2.prepare_turn("Yes", detected_language="en-IN", language_confidence=0.95)
    wf2.finalize_turn()
    wf2.prepare_turn(
        "Yes, I am Aarav Sharma.", detected_language="en-IN", language_confidence=0.95
    )
    assert wf2.state.identity_verified is True
    wf2.finalize_turn()

    d_contra = wf2.prepare_turn(
        "I am not Aarav Sharma. You have the wrong person.",
        detected_language="en-IN",
        language_confidence=0.95,
    )
    assert wf2.state.identity_verified is False
    assert wf2.state.wrong_person_detected is True
    assert wf2.stage == PostAdmissionStage.WRONG_PERSON
    assert d_contra.forced_reply is not None
    assert "Amity" not in d_contra.forced_reply
    assert len(reset_calls2) == 1


def test_main_forwards_stt_language_and_passes_tts_language_with_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests 9 & end-to-end orchestration: duplicate STT ignored, STT language forwarded to TTS."""
    tts_langs: list[tuple[int | None, str | None]] = []

    class FakeGemini:
        def __init__(self, _s: Settings) -> None:
            return None

        def seed_opening_greeting(self, _t: str) -> None:
            return None

        async def generate_reply(self, user_text: str, **_kw: Any) -> str:
            return f"Reply to {user_text}"

        def reset_conversation_history(self) -> None:
            return None

        async def close(self) -> None:
            return None

    class FakeTTS:
        def __init__(self, _s: Settings) -> None:
            return None

        async def synthesize(
            self,
            _text: str,
            *,
            turn_id: int | None = None,
            language_code: str | None = None,
        ) -> TTSResult:
            tts_langs.append((turn_id, language_code))
            return TTSResult(
                samples=np.full(400, 200, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code=language_code or "hi-IN",
                duration_seconds=0.025,
            )

        async def close(self) -> None:
            return None

    class FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            await asyncio.sleep(0.01)
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    class FakeMic:
        needs_resampling = False
        capture_sample_rate = 16000
        capture_channels = 1
        device_name = "Fake Mic"
        is_active = True
        stream_error = None

        def __init__(self, **_kw: Any) -> None:
            self._q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=20)

        def resolve_device(self) -> Any:
            return SimpleNamespace(name="Fake Mic", index=1, is_default=False)

        def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
            return self._q

        def close(self) -> None:
            app_main._push_bounded(self._q, None)

    class FakeSTT:
        chunks_sent = 0
        events_received = 0

        def __init__(self, _s: Settings) -> None:
            return None

        async def connect(self) -> None:
            return None

        async def stream_audio(self, _q: Any, stop_event: Any = None, **_kw: Any) -> None:
            while stop_event is None or not stop_event.is_set():
                await asyncio.sleep(0.01)

        async def receive_transcripts(self, on_event: Any) -> None:
            await asyncio.sleep(0.04)
            on_event(
                TranscriptEvent(
                    kind="final",
                    text="Haan",
                    language="hi-IN",
                    language_confidence=0.95,
                    utterance_idx=0,
                )
            )
            await asyncio.sleep(0.04)
            # English verification + duplicate utterance_idx=1 that must be ignored
            ev = TranscriptEvent(
                kind="final",
                text="Yes, I am Aarav Sharma speaking right now.",
                language="en-IN",
                language_confidence=0.95,
                utterance_idx=1,
            )
            on_event(ev)
            on_event(ev)
            await asyncio.sleep(0.15)
            raise asyncio.CancelledError

        async def close(self) -> None:
            return None

    monkeypatch.setattr(app_main, "GeminiLLM", FakeGemini)
    monkeypatch.setattr(app_main, "SarvamTTS", FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", FakeSpeaker)
    monkeypatch.setattr(app_main, "MicrophoneInput", FakeMic)
    monkeypatch.setattr(app_main, "SarvamSTT", FakeSTT)

    storage = SQLiteCallStorage(tmp_path / "lang.db")
    wf = PostAdmissionWorkflow(_make_student("auto"))
    rc = asyncio.run(
        app_main.run_realtime_stt(
            _make_settings(tmp_path),
            logging.getLogger("test_lang"),
            workflow=wf,
            storage=storage,
        )
    )
    assert rc == 0
    # Opening greeting spoken in hi-IN, Turn 1 disclosure in hi-IN, then Turn 2 switched to en-IN (duplicate skipped)
    assert tts_langs == [(None, "hi-IN"), (1, "hi-IN"), (2, "en-IN")]


def test_worker_cleans_up_turn_language_meta_on_stale_and_post_closure(
    tmp_path: Path,
) -> None:
    """Worker pops turn_language_meta for normal, stale, and post-closure turns."""
    from conversation.state import ConversationState, ConversationStateManager

    prepare_calls: list[tuple[str, str | None, float | None]] = []
    wf = PostAdmissionWorkflow(_make_student("auto"))
    orig_prepare = wf.prepare_turn

    def _spy_prepare(
        user_text: str,
        *,
        detected_language: str | None = None,
        language_confidence: float | None = None,
    ) -> Any:
        prepare_calls.append((user_text, detected_language, language_confidence))
        return orig_prepare(
            user_text,
            detected_language=detected_language,
            language_confidence=language_confidence,
        )

    wf.prepare_turn = _spy_prepare  # type: ignore[method-assign]

    class StubGemini:
        def seed_opening_greeting(self, _t: str) -> None:
            return None

        async def generate_reply(self, user_text: str, **_kw: Any) -> str:
            return f"Reply: {user_text}"

        def reset_conversation_history(self) -> None:
            return None

    async def _run() -> None:
        state_mgr = ConversationStateManager()
        state_mgr.transition(ConversationState.LISTENING, reason="test")
        stop_event = asyncio.Event()
        playback_active = asyncio.Event()
        q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
        display = app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test_meta"))
        turn_meta: dict[int, tuple[str | None, float | None]] = {
            1: ("en-IN", 0.91),
            2: ("hi-IN", 0.87),
            3: ("en-IN", 0.95),
        }

        # Turn 1: current gen=0 (processed normally)
        await q.put((1, 0, "Yes, I am Aarav Sharma speaking right now."))
        # Turn 2: gen=0 (made stale only after Turn 1 is processed)
        await q.put((2, 0, "Stale turn text"))
        # Turn 3: gen=1 (remains queued and discarded after Turn 1 closes the workflow)
        await q.put((3, 1, "Trailing turn after closure"))
        await q.put(None)

        orig_finalize = wf.finalize_turn

        def _close_after_first(*, interrupted: bool = False) -> Any:
            res = orig_finalize(interrupted=interrupted)
            state_mgr.start_new_generation(turn_id=2)
            wf.state.call_closed = True
            return res

        wf.finalize_turn = _close_after_first  # type: ignore[method-assign]

        await app_main._llm_tts_worker(
            q,
            StubGemini(),  # type: ignore[arg-type]
            None,
            None,
            display,
            playback_active,
            0.0,
            "Sara",
            logging.getLogger("test_meta"),
            stop_event,
            state_manager=state_mgr,
            workflow=wf,
            turn_language_meta=turn_meta,
        )
        assert turn_meta == {}
        assert prepare_calls == [
            ("Yes, I am Aarav Sharma speaking right now.", "en-IN", 0.91)
        ]

    asyncio.run(_run())


def test_enqueue_final_transcript_cleans_meta_on_reject_and_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_enqueue_final_transcript removes turn_language_meta on overflow drop and post-closure reject."""
    captured_meta_refs: list[dict[int, tuple[str | None, float | None]]] = []
    orig_worker = app_main._llm_tts_worker

    async def _wrapped_worker(*args: Any, **kwargs: Any) -> None:
        meta = kwargs.get("turn_language_meta")
        if meta is not None:
            captured_meta_refs.append(meta)
        await orig_worker(*args, **kwargs)

    monkeypatch.setattr(app_main, "_llm_tts_worker", _wrapped_worker)

    wf = PostAdmissionWorkflow(_make_student("auto"))
    prepare_calls: list[tuple[str, str | None, float | None]] = []
    orig_prepare = wf.prepare_turn

    def _spy_prepare(
        user_text: str,
        *,
        detected_language: str | None = None,
        language_confidence: float | None = None,
    ) -> Any:
        prepare_calls.append((user_text, detected_language, language_confidence))
        return orig_prepare(
            user_text,
            detected_language=detected_language,
            language_confidence=language_confidence,
        )

    wf.prepare_turn = _spy_prepare  # type: ignore[method-assign]

    gate_turn1 = asyncio.Event()
    turn1_started = asyncio.Event()

    class FakeGemini:
        def __init__(self, _s: Settings) -> None:
            return None

        def seed_opening_greeting(self, _t: str) -> None:
            return None

        async def generate_reply(self, user_text: str, *, turn_id: int | None = None, **_kw: Any) -> str:
            if turn_id == 2:
                turn1_started.set()
                await gate_turn1.wait()
            return f"Reply to {user_text}"

        def reset_conversation_history(self) -> None:
            return None

        async def close(self) -> None:
            return None

    class FakeTTS:
        def __init__(self, _s: Settings) -> None:
            return None

        async def synthesize(
            self, _text: str, *, turn_id: int | None = None, language_code: str | None = None
        ) -> TTSResult:
            return TTSResult(
                samples=np.full(200, 100, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code=language_code or "hi-IN",
                duration_seconds=0.0125,
            )

        async def close(self) -> None:
            return None

    class FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    class FakeMic:
        needs_resampling = False
        capture_sample_rate = 16000
        capture_channels = 1
        device_name = "Fake Mic"
        is_active = True
        stream_error = None

        def __init__(self, **_kw: Any) -> None:
            self._q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=20)

        def resolve_device(self) -> Any:
            return SimpleNamespace(name="Fake Mic", index=1, is_default=False)

        def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
            return self._q

        def close(self) -> None:
            app_main._push_bounded(self._q, None)

    class FakeSTT:
        chunks_sent = 0
        events_received = 0

        def __init__(self, _s: Settings) -> None:
            return None

        async def connect(self) -> None:
            return None

        async def stream_audio(self, _q: Any, stop_event: Any = None, **_kw: Any) -> None:
            while stop_event is None or not stop_event.is_set():
                await asyncio.sleep(0.01)

        async def receive_transcripts(self, on_event: Any) -> None:
            on_event(
                TranscriptEvent(
                    kind="final",
                    text="Haan",
                    language="hi-IN",
                    language_confidence=0.95,
                    utterance_idx=0,
                )
            )
            await asyncio.sleep(0.04)
            # Turn 2 starts Gemini and pauses on gate_turn1
            on_event(
                TranscriptEvent(
                    kind="final",
                    text="Yes, I am Aarav Sharma speaking right now.",
                    language="en-IN",
                    language_confidence=0.95,
                    utterance_idx=1,
                )
            )
            await turn1_started.wait()
            # Emit 21 more finals while worker is blocked -> queue (maxsize=20) drops turn 2
            for idx in range(2, 23):
                on_event(
                    TranscriptEvent(
                        kind="final",
                        text=f"Queued message number {idx}",
                        language="hi-IN" if idx % 2 == 0 else "en-IN",
                        language_confidence=0.80 + (idx % 10) * 0.01,
                        utterance_idx=idx,
                    )
                )
            # Mark workflow closed and emit one more final -> rejected in _enqueue_final_transcript
            wf.state.call_closed = True
            on_event(
                TranscriptEvent(
                    kind="final",
                    text="Post closure rejected utterance",
                    language="en-IN",
                    language_confidence=0.99,
                    utterance_idx=23,
                )
            )
            gate_turn1.set()
            await asyncio.sleep(0.1)
            raise asyncio.CancelledError

        async def close(self) -> None:
            return None

    monkeypatch.setattr(app_main, "GeminiLLM", FakeGemini)
    monkeypatch.setattr(app_main, "SarvamTTS", FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", FakeSpeaker)
    monkeypatch.setattr(app_main, "MicrophoneInput", FakeMic)
    monkeypatch.setattr(app_main, "SarvamSTT", FakeSTT)

    rc = asyncio.run(
        app_main.run_realtime_stt(
            _make_settings(tmp_path),
            logging.getLogger("test_overflow"),
            workflow=wf,
            storage=SQLiteCallStorage(tmp_path / "overflow.db"),
        )
    )
    assert rc == 0
    assert len(captured_meta_refs) == 1
    assert captured_meta_refs[0] == {}
    # Turn 1 was availability ("Haan"); Turn 2 ran before closure; Turn 3 was overflow-dropped
    assert prepare_calls[0] == ("Haan", "hi-IN", 0.95)
    assert prepare_calls[1] == (
        "Yes, I am Aarav Sharma speaking right now.",
        "en-IN",
        0.95,
    )


@pytest.mark.parametrize(
    "utterance",
    [
        "हाँ, मैं आरव शर्मा हूँ।",
        "जी, मैं आरव शर्मा बोल रहा हूँ।",
        "हाँ, मैं Aarav Sharma बोल रहा हूँ।",
        "हाँ, मैं आरव शर्मा बोल रही हूँ।",
        "हाँ, मैं आरव हूँ।",
    ],
)
def test_hindi_devanagari_full_name_verifies(utterance: str) -> None:
    """Explicit Devanagari or English full-name self-confirmations verify."""
    from workflows.stages import classify_identity_response

    assert classify_identity_response(utterance, _make_student()) == "verified"


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        # Negations must never verify
        ("मैं आरव शर्मा नहीं हूँ।", "wrong_person"),
        ("नहीं, मैं आरव शर्मा नहीं हूँ।", "wrong_person"),
        # Third-party relationships must never verify
        ("मैं आरव शर्मा का भाई हूँ।", "wrong_person"),
        ("मैं आरव शर्मा के पिता हूँ।", "wrong_person"),
        # Surname-only must remain ambiguous
        ("हाँ, मैं शर्मा हूँ।", "ambiguous"),
        # Similar or incorrect names must remain ambiguous (no fuzzy matching)
        ("हाँ, मैं आरब शर्मा हूँ।", "ambiguous"),
        ("हाँ, मैं Arab Sharma हूँ।", "ambiguous"),
        ("हाँ, मैं Rajesh Sharma हूँ।", "ambiguous"),
        # Bare ambiguous tokens must remain ambiguous
        ("हाँ", "ambiguous"),
        ("जी", "ambiguous"),
        ("मैं हूँ", "ambiguous"),
        ("बिल्कुल", "ambiguous"),
    ],
)
def test_hindi_denials_third_party_mismatches_and_bare_tokens(
    utterance: str, expected: str
) -> None:
    """Hindi denials, third-party claims, similar names, and bare tokens never verify."""
    from workflows.stages import classify_identity_response

    result = classify_identity_response(utterance, _make_student())
    assert result == expected
    assert result != "verified"


def test_hindi_workflow_verification_and_privacy_isolation() -> None:
    """Workflow advances to CONGRATULATIONS on Hindi verification, never on denial/mismatch."""
    # 1. Successful Hindi verification advances to CONGRATULATIONS
    wf_ok = PostAdmissionWorkflow(_make_student())
    wf_ok.get_opening_greeting()
    wf_ok.prepare_turn("Haan")
    wf_ok.finalize_turn()
    d_ok = wf_ok.prepare_turn(
        "हाँ, मैं आरव शर्मा बोल रहा हूँ।",
        detected_language="hi-IN",
        language_confidence=0.95,
    )
    assert wf_ok.state.identity_verified is True
    assert wf_ok.stage == PostAdmissionStage.CONGRATULATIONS
    assert d_ok.privacy_restricted is False
    assert "Amity University Online" in d_ok.system_instruction

    # 2. Denied / third-party / mismatched names never advance or leak private data
    for bad_input in (
        "मैं आरव शर्मा नहीं हूँ।",
        "मैं आरव शर्मा का भाई हूँ।",
        "हाँ, मैं आरब शर्मा हूँ।",
        "मैं हूँ",
    ):
        wf_bad = PostAdmissionWorkflow(_make_student())
        wf_bad.get_opening_greeting()
        d_bad = wf_bad.prepare_turn(
            bad_input,
            detected_language="hi-IN",
            language_confidence=0.95,
        )
        assert wf_bad.state.identity_verified is False
        assert wf_bad.stage != PostAdmissionStage.CONGRATULATIONS
        assert d_bad.privacy_restricted is True
        for secret in ("Amity University Online", "Online MBA", "Priya Verma", "Rohan Mehta"):
            assert secret not in d_bad.system_instruction
            if d_bad.forced_reply:
                assert secret not in d_bad.forced_reply


def test_clear_english_overrides_contradictory_hi_in_metadata() -> None:
    """Clear English sentences switch to en-IN even when Saaras codemix tags hi-IN."""
    assert (
        resolve_turn_language(
            "I am happy with the support.",
            current_language="hi-IN",
            detected_language="hi-IN",
            language_confidence=0.90,
            student_name="Aarav Sharma",
        )
        == "en-IN"
    )
    assert (
        resolve_turn_language(
            "Could you tell me about my mentor?",
            current_language="hi-IN",
            detected_language="hi-IN",
            language_confidence=0.92,
            student_name="Aarav Sharma",
        )
        == "en-IN"
    )
    # Hinglish with Hindi markers stays hi-IN
    assert (
        resolve_turn_language(
            "Mera support experience bahut acha tha",
            current_language="hi-IN",
            detected_language="hi-IN",
            language_confidence=0.90,
            student_name="Aarav Sharma",
        )
        == "hi-IN"
    )
    # Short 1-word English utterance stays sticky
    assert (
        resolve_turn_language(
            "Good",
            current_language="hi-IN",
            detected_language="hi-IN",
            language_confidence=0.90,
            student_name="Aarav Sharma",
        )
        == "hi-IN"
    )


def test_workflow_switches_hindi_to_english_on_contradictory_stt_metadata() -> None:
    """Full workflow: Hindi opening -> Hindi verification -> English feedback tagged hi-IN."""
    wf = PostAdmissionWorkflow(_make_student("auto"))
    wf.get_opening_greeting()
    wf.prepare_turn("Haan")
    wf.finalize_turn()

    d1 = wf.prepare_turn(
        "हाँ, मैं आरव शर्मा बोल रहा हूँ।",
        detected_language="hi-IN",
        language_confidence=0.95,
    )
    assert wf.state.identity_verified is True
    assert d1.active_language == "hi-IN"
    wf.finalize_turn()

    d2 = wf.prepare_turn(
        "I am happy with the support.",
        detected_language="hi-IN",
        language_confidence=0.90,
    )
    assert d2.active_language == "en-IN"
    assert "ACTIVE RESPONSE LANGUAGE (en-IN)" in d2.system_instruction
