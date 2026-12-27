"""Unit tests for SarvamTTS, SpeakerPlayer, language selection, and Phase 4 pipeline."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import sounddevice as sd
from sarvamai.errors import RequestTimeoutError, TooManyRequestsError, UnauthorizedError

import main as app_main
from audio.speaker import PlaybackResult, SpeakerPlaybackError, SpeakerPlayer
from config.settings import Settings
from services.sarvam_stt import TranscriptEvent
from services.sarvam_tts import (
    SarvamTTS,
    SarvamTTSAudioError,
    SarvamTTSAuthenticationError,
    SarvamTTSRateLimitError,
    SarvamTTSTimeoutError,
    TTSResult,
    decode_tts_audio,
    select_tts_language,
)


def _make_wav_base64(
    sample_rate: int = 22050, channels: int = 1, frames: int = 441
) -> str:
    pcm = (np.arange(frames * channels, dtype=np.int16) % 500).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_settings(
    tmp_path: Path,
    *,
    sarvam_api_key: str = "test-sarvam-secret",
    language_mode: str = "auto",
) -> Settings:
    prompt_file = tmp_path / "sara_system_prompt.txt"
    if not prompt_file.exists():
        prompt_file.write_text("You are Sara.", encoding="utf-8")
    return Settings(
        sarvam_api_key=sarvam_api_key,
        gemini_api_key="test-gemini-secret",
        gemini_model="gemini-3.5-flash-lite",
        sara_system_prompt_path=prompt_file,
        sarvam_tts_model="bulbul:v4-flash",
        sarvam_tts_speaker="aparna_hi_customer",
        sarvam_tts_timeout_seconds=10.0,
        sarvam_tts_language_mode=language_mode,
        sarvam_tts_output_codec="wav",
        tts_post_playback_delay_seconds=0.01,
        vad_enabled=False,
        barge_in_enabled=False,
        log_dir=tmp_path,
    )


class _FakeTextToSpeech:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    async def convert(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self._outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class _FakeSarvamClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.text_to_speech = _FakeTextToSpeech(outcomes)


def test_tts_client_initialization_and_missing_key(tmp_path: Path) -> None:
    """Initializes cleanly with SARVAM_API_KEY and raises clearly when missing."""
    seen_keys: list[str] = []
    fake_client = _FakeSarvamClient([])

    tts = SarvamTTS(
        _make_settings(tmp_path),
        client_factory=lambda k: (seen_keys.append(k), fake_client)[1],
    )
    assert seen_keys == ["test-sarvam-secret"]
    assert tts is not None

    with pytest.raises(SarvamTTSAuthenticationError, match="SARVAM_API_KEY"):
        SarvamTTS(_make_settings(tmp_path, sarvam_api_key=""))


def test_tts_successful_response_and_empty_text_handling(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Empty text skips API call; valid text sends Bulbul v4 Flash parameters and decodes WAV."""
    wav_b64 = _make_wav_base64(sample_rate=22050, channels=1, frames=441)
    fake_client = _FakeSarvamClient(
        [SimpleNamespace(request_id="req-tts-1", audios=[wav_b64])]
    )
    tts = SarvamTTS(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    assert asyncio.run(tts.synthesize("   ", turn_id=1)) is None
    assert len(fake_client.text_to_speech.calls) == 0

    with caplog.at_level(logging.INFO):
        result = asyncio.run(tts.synthesize("Hello Sara!", turn_id=1))

    assert result is not None
    assert result.sample_rate == 22050
    assert result.channels == 1
    assert result.language_code == "en-IN"
    assert len(result.samples) == 441
    assert result.request_id == "req-tts-1"

    call = fake_client.text_to_speech.calls[0]
    assert call["model"] == "bulbul:v4-flash"
    assert call["speaker"] == "aparna_hi_customer"
    assert call["output_audio_codec"] == "wav"
    assert "[TURN 001] Sarvam TTS succeeded in" in caplog.text


def test_tts_error_handling_auth_timeout_rate_limit(tmp_path: Path) -> None:
    """Auth, timeout, and rate-limit errors map cleanly without leaking API key."""
    secret = "secret-sarvam-tts-key-999"
    settings = _make_settings(tmp_path, sarvam_api_key=secret)

    cases: list[tuple[BaseException, type[Exception]]] = [
        (
            UnauthorizedError(
                headers={"Api-Subscription-Key": secret},
                body="Invalid key",
            ),
            SarvamTTSAuthenticationError,
        ),
        (
            TooManyRequestsError(headers={}, body="Rate limit exceeded"),
            SarvamTTSRateLimitError,
        ),
        (
            RequestTimeoutError(headers={}, body="Timed out"),
            SarvamTTSTimeoutError,
        ),
        (
            asyncio.TimeoutError("client timeout"),
            SarvamTTSTimeoutError,
        ),
    ]

    for err, expected_cls in cases:
        fake_client = _FakeSarvamClient([err])
        tts = SarvamTTS(settings, client_factory=lambda _k, fc=fake_client: fc)
        with pytest.raises(expected_cls) as exc_info:
            asyncio.run(tts.synthesize("Test speech", turn_id=2))
        assert secret not in str(exc_info.value)


def test_tts_audio_decoding_valid_and_invalid() -> None:
    """WAV decoding handles multi-chunk concatenation and rejects corrupt payloads."""
    chunk_b64 = _make_wav_base64(sample_rate=22050, channels=1, frames=220)
    samples, rate, ch, dur = decode_tts_audio([chunk_b64, chunk_b64], codec="wav")
    assert rate == 22050
    assert ch == 1
    assert len(samples) == 440
    assert dur == pytest.approx(440 / 22050.0)

    with pytest.raises(SarvamTTSAudioError, match="no audio clips"):
        decode_tts_audio([])

    with pytest.raises(SarvamTTSAudioError, match="invalid Base64"):
        decode_tts_audio(["not-valid-base64!!!"])

    bad_wav = base64.b64encode(b"NOT_A_WAV_HEADER").decode("ascii")
    with pytest.raises(SarvamTTSAudioError, match="Invalid WAV"):
        decode_tts_audio([bad_wav])


@pytest.mark.parametrize(
    ("text", "mode", "expected_lang"),
    [
        ("Hello! How can I help you today?", "auto", "en-IN"),
        ("नमस्ते! मैं बिल्कुल ठीक हूँ।", "auto", "hi-IN"),
        ("नमस्ते! College Vidya में आपका स्वागत है।", "auto", "hi-IN"),
        ("Hello! Main bilkul theek hoon.", "hi-IN", "hi-IN"),
        ("नमस्ते!", "en-IN", "en-IN"),
    ],
)
def test_tts_language_selection(text: str, mode: str, expected_lang: str) -> None:
    """Language selection chooses hi-IN for Devanagari, en-IN for English, or respects override."""
    assert select_tts_language(text, language_mode=mode) == expected_lang


def test_speaker_playback_with_mocked_sounddevice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SpeakerPlayer writes full frames, adapts rate/channels, and handles PortAudio errors."""
    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda: [
            {
                "name": "Laptop Speakers",
                "max_output_channels": 2,
                "default_samplerate": 44100.0,
            }
        ],
    )
    monkeypatch.setattr(sd, "default", SimpleNamespace(device=(None, 0)))

    def fake_check_output(**kwargs: Any) -> None:
        if kwargs["samplerate"] != 44100 or kwargs["channels"] != 2:
            raise sd.PortAudioError("Unsupported rate/channels")

    monkeypatch.setattr(sd, "check_output_settings", fake_check_output)

    written_arrays: list[np.ndarray] = []

    class FakeOutputStream:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def __enter__(self) -> FakeOutputStream:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def write(self, data: np.ndarray) -> None:
            written_arrays.append(data)

    monkeypatch.setattr(sd, "OutputStream", FakeOutputStream)

    player = SpeakerPlayer()
    mono_samples = np.full(2205, 1000, dtype=np.int16)  # 0.1s @ 22050 Hz
    result = asyncio.run(player.play(mono_samples, sample_rate=22050, channels=1, turn_id=1))

    assert len(written_arrays) >= 1
    assert sum(len(chunk) for chunk in written_arrays) == 4410
    assert written_arrays[0].shape[1] == 2
    assert result.duration_seconds == pytest.approx(0.1)
    assert result.interrupted is False

    def failing_stream(**_kwargs: Any) -> Any:
        raise sd.PortAudioError("Audio output busy")

    monkeypatch.setattr(sd, "OutputStream", failing_stream)
    with pytest.raises(SpeakerPlaybackError, match="Failed during speaker playback"):
        asyncio.run(player.play(mono_samples, sample_rate=22050, channels=1, turn_id=2))


def test_half_duplex_echo_gate_suppresses_and_resumes() -> None:
    """Half-duplex gate drops mic chunks while playback_active is set and resumes afterward."""
    async def exercise() -> list[bytes | None]:
        raw_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        stt_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        playback_active = asyncio.Event()
        stop_event = asyncio.Event()
        logger = logging.getLogger("test.echo")

        gate_task = asyncio.create_task(
            app_main._gate_microphone_audio(  # noqa: SLF001
                raw_q, stt_q, playback_active, stop_event, logger
            )
        )

        await raw_q.put(b"chunk-before")
        await asyncio.sleep(0.02)

        playback_active.set()
        await raw_q.put(b"echo-during-playback-1")
        await raw_q.put(b"echo-during-playback-2")
        await asyncio.sleep(0.02)

        playback_active.clear()
        await raw_q.put(b"chunk-after")
        await raw_q.put(None)
        await asyncio.wait_for(gate_task, timeout=1.0)

        forwarded: list[bytes | None] = []
        while not stt_q.empty():
            forwarded.append(stt_q.get_nowait())
        return forwarded

    assert asyncio.run(exercise()) == [b"chunk-before", b"chunk-after", None]


def test_pipeline_gemini_tts_sequential_turns_and_error_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Multi-turn Gemini -> TTS -> Speaker runs sequentially, prevents echo, and survives TTS failures."""
    timeline: list[str] = []

    class FakeGemini:
        def __init__(self, _settings: Settings) -> None:
            return None

        async def generate_reply(
            self, user_text: str, *, turn_id: int | None = None
        ) -> str:
            timeline.append(f"gemini:{turn_id}:{user_text}")
            return f"Answer for {user_text}"

        async def close(self) -> None:
            return None

    class FakeTTS:
        def __init__(self, _settings: Settings) -> None:
            return None

        async def synthesize(
            self, text: str, *, turn_id: int | None = None, language_code: str | None = None
        ) -> TTSResult:
            timeline.append(f"tts:{turn_id}")
            if turn_id == 2:
                raise SarvamTTSRateLimitError("429 quota exceeded")
            return TTSResult(
                samples=np.zeros(441, dtype=np.int16),
                sample_rate=22050,
                channels=1,
                language_code=language_code or "en-IN",
                duration_seconds=0.02,
            )

        async def close(self) -> None:
            return None

    class FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(
            self,
            samples: np.ndarray,
            sample_rate: int,
            channels: int = 1,
            *,
            turn_id: int | None = None,
            **_kwargs: Any,
        ) -> PlaybackResult:
            timeline.append(f"play_start:{turn_id}")
            await asyncio.sleep(0.04)
            timeline.append(f"play_end:{turn_id}")
            return PlaybackResult(duration_seconds=0.04, interrupted=False)

    forwarded_to_stt: list[bytes] = []

    class FakeMic:
        def __init__(self, **_kwargs: Any) -> None:
            self.needs_resampling = False
            self.capture_sample_rate = 16000
            self.capture_channels = 1
            self.device_name = "Fake Mic"
            self.is_active = True
            self.stream_error = None

        def resolve_device(self) -> Any:
            return SimpleNamespace(name="Fake Mic", index=9, is_default=False)

        def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
            q: asyncio.Queue[bytes | None] = asyncio.Queue()
            q.put_nowait(b"\x01\x00" * 1600)
            return q

        def close(self) -> None:
            return None

    stt_events = [
        TranscriptEvent(kind="final", text="Hello Sara", utterance_idx=0, language="en-IN"),
        TranscriptEvent(kind="final", text="Fail TTS turn", utterance_idx=1, language="en-IN"),
        TranscriptEvent(kind="final", text="Third turn", utterance_idx=2, language="en-IN"),
    ]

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
                    chunk = await asyncio.wait_for(audio_queue.get(), timeout=0.05)
                except asyncio.TimeoutError:
                    continue
                if chunk is None:
                    break
                forwarded_to_stt.append(chunk)

        async def receive_transcripts(self, on_event: Any) -> None:
            on_event(stt_events[0])
            while "play_end:1" not in timeline:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.02)
            on_event(stt_events[1])
            while "tts:2" not in timeline:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.02)
            on_event(stt_events[2])
            while "play_end:3" not in timeline:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            raise asyncio.CancelledError

        async def close(self) -> None:
            return None

    monkeypatch.setattr(app_main, "GeminiLLM", FakeGemini)
    monkeypatch.setattr(app_main, "SarvamTTS", FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", FakeSpeaker)
    monkeypatch.setattr(app_main, "MicrophoneInput", FakeMic)
    monkeypatch.setattr(app_main, "SarvamSTT", FakeSTT)

    rc = asyncio.run(
        app_main.run_realtime_stt(_make_settings(tmp_path), logging.getLogger("test"))
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert timeline == [
        "gemini:1:Hello Sara",
        "tts:1",
        "play_start:1",
        "play_end:1",
        "gemini:2:Fail TTS turn",
        "tts:2",
        "gemini:3:Third turn",
        "tts:3",
        "play_start:3",
        "play_end:3",
    ]
    assert "[TURN 001] TTS generating audio..." in out
    assert "[TURN 001] TTS audio generated successfully." in out
    assert "[TURN 001] Playing Sara's voice..." in out
    assert "[TURN 001] Playback completed." in out
    assert "[TURN 002] TTS failed: 429 quota exceeded" in out
    assert "[TURN 003] Playback completed." in out
    assert len(forwarded_to_stt) >= 1


def test_expand_weekday_abbreviations_for_tts() -> None:
    """Weekday abbreviations expand cleanly for TTS without altering ordinary words."""
    from services.sarvam_tts import expand_weekday_abbreviations_for_tts

    assert (
        expand_weekday_abbreviations_for_tts("Available Mon-Sat 10 AM - 7 PM.")
        == "Available Monday to Saturday 10 AM - 7 PM."
    )
    assert (
        expand_weekday_abbreviations_for_tts("आप MON से SAT सुबह 10 से 7 संपर्क कर सकते हैं।")
        == "आप Monday से Saturday सुबह 10 से 7 संपर्क कर सकते हैं।"
    )
    assert (
        expand_weekday_abbreviations_for_tts("Tue, Wed, Thu, Fri, and Sun.")
        == "Tuesday, Wednesday, Thursday, Friday, and Sunday."
    )
    assert (
        expand_weekday_abbreviations_for_tts("Monday to Saturday; he sat under the sun.")
        == "Monday to Saturday; he sat under the sun."
    )


def test_tts_synthesize_expands_weekday_abbreviations(tmp_path: Path) -> None:
    """SarvamTTS.synthesize sends expanded weekday names to Sarvam."""
    sent_texts: list[str] = []

    class _FakeTextToSpeech:
        async def convert(self, **kwargs: Any) -> Any:
            sent_texts.append(kwargs["text"])
            return SimpleNamespace(audios=[_make_wav_base64()], request_id="req-weekday")

    tts = SarvamTTS(
        _make_settings(tmp_path),
        client_factory=lambda _k: SimpleNamespace(text_to_speech=_FakeTextToSpeech()),
    )
    res = asyncio.run(tts.synthesize("Mentor available Mon-Sat 10 AM - 7 PM.", turn_id=1))
    assert res is not None
    assert sent_texts == ["Mentor available Monday to Saturday 10 AM - 7 PM."]


_TURN_5_REPLY = "Haan ji Aarav ji, પૂછીye, aapka kya question hai?"
_TURN_6_REPLY = (
    "Haan ji, Aarav ji, aapka jo bhi question hai, aap bina kisi hesitate ke pooch sakte hain!"
)


@pytest.mark.parametrize(
    ("raw_text", "expected_lang", "expected_text"),
    [
        (
            _TURN_5_REPLY,
            "hi-IN",
            "हाँ जी Aarav जी, पूछीये, आपका क्या question है?",
        ),
        (
            _TURN_6_REPLY,
            "hi-IN",
            "हाँ जी, Aarav जी, आपका जो भी question है, आप बिना किसी hesitate के पूछ सकते हैं!",
        ),
    ],
)
def test_tts_converts_romanized_hindi_and_gujarati_leak_in_turns_5_and_6(
    tmp_path: Path,
    raw_text: str,
    expected_lang: str,
    expected_text: str,
) -> None:
    """Turn 5 and Turn 6 replies normalize romanized Hindi/Gujarati glitch to Devanagari + hi-IN."""
    wav_b64 = _make_wav_base64()
    fake_client = _FakeSarvamClient(
        [
            SimpleNamespace(request_id="req-turn-auto", audios=[wav_b64]),
            SimpleNamespace(request_id="req-turn-en-override", audios=[wav_b64]),
        ]
    )
    tts = SarvamTTS(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    assert select_tts_language(raw_text, language_mode="auto") == expected_lang

    res_auto = asyncio.run(tts.synthesize(raw_text, turn_id=5))
    assert res_auto is not None
    assert res_auto.language_code == expected_lang

    # Even if active_language mistakenly started as en-IN, Devanagari output forces hi-IN
    res_from_en = asyncio.run(tts.synthesize(raw_text, turn_id=6, language_code="en-IN"))
    assert res_from_en is not None
    assert res_from_en.language_code == expected_lang

    assert len(fake_client.text_to_speech.calls) == 2
    for call in fake_client.text_to_speech.calls:
        assert call["text"] == expected_text
        assert call["language_code"] == expected_lang
        assert not any("\u0a80" <= ch <= "\u0aff" for ch in call["text"])


@pytest.mark.parametrize(
    "english_text",
    [
        "Yes, your admission at Amity University Online is confirmed.",
        "Could you tell me the main reason or do you have any question?",
        "No problem, please upload your documents so we can proceed.",
        "Sure, your mentor Rohan Mehta is available Monday to Saturday from 10 AM to 7 PM.",
        "Thank you for your time. Goodbye!",
    ],
)
def test_tts_keeps_pure_english_replies_untouched_in_en_in(
    tmp_path: Path,
    english_text: str,
) -> None:
    """Pure English replies stay in Latin script and use en-IN."""
    wav_b64 = _make_wav_base64()
    fake_client = _FakeSarvamClient([SimpleNamespace(request_id="req-en", audios=[wav_b64])])
    tts = SarvamTTS(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    assert select_tts_language(english_text, language_mode="auto") == "en-IN"
    res = asyncio.run(tts.synthesize(english_text, turn_id=1))
    assert res is not None
    assert res.language_code == "en-IN"
    assert fake_client.text_to_speech.calls[0]["text"] == english_text
    assert fake_client.text_to_speech.calls[0]["language_code"] == "en-IN"


def test_tts_handles_unexpected_indic_scripts_in_hindi_vs_deliberate_other_languages(
    tmp_path: Path,
) -> None:
    """Unexpected Indic scripts convert in Hindi mode without breaking deliberate other languages."""
    wav_b64 = _make_wav_base64()
    fake_client = _FakeSarvamClient(
        [
            SimpleNamespace(request_id="req-hi-guj", audios=[wav_b64]),
            SimpleNamespace(request_id="req-hi-ben", audios=[wav_b64]),
            SimpleNamespace(request_id="req-delib-gu", audios=[wav_b64]),
            SimpleNamespace(request_id="req-delib-ta", audios=[wav_b64]),
            SimpleNamespace(request_id="req-auto-gu", audios=[wav_b64]),
        ]
    )
    tts = SarvamTTS(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    # Unexpected Gujarati/Bengali inside Hindi conversation -> normalized to Devanagari + hi-IN
    res_hi_guj = asyncio.run(
        tts.synthesize("आप मुझे બતાવો", turn_id=1, language_code="hi-IN")
    )
    assert res_hi_guj is not None
    assert res_hi_guj.language_code == "hi-IN"
    assert fake_client.text_to_speech.calls[0]["text"] == "आप मुझे बतावो"

    res_hi_ben = asyncio.run(
        tts.synthesize("আপনার question पूछिए", turn_id=2, language_code="hi-IN")
    )
    assert res_hi_ben is not None
    assert res_hi_ben.language_code == "hi-IN"
    assert fake_client.text_to_speech.calls[1]["text"] == "आपनार question पूछिए"

    # Deliberate Gujarati and Tamil replies stay untouched with their own language codes
    deliberate_gu = "નમસ્તે, તમારો પ્રશ્ન શું છે?"
    res_gu = asyncio.run(tts.synthesize(deliberate_gu, turn_id=3, language_code="gu-IN"))
    assert res_gu is not None
    assert res_gu.language_code == "gu-IN"
    assert fake_client.text_to_speech.calls[2]["text"] == deliberate_gu
    assert fake_client.text_to_speech.calls[2]["language_code"] == "gu-IN"

    deliberate_ta = "வணக்கம், நான் எப்படி உதவ முடியும்?"
    res_ta = asyncio.run(tts.synthesize(deliberate_ta, turn_id=4, language_code="ta-IN"))
    assert res_ta is not None
    assert res_ta.language_code == "ta-IN"
    assert fake_client.text_to_speech.calls[3]["text"] == deliberate_ta
    assert fake_client.text_to_speech.calls[3]["language_code"] == "ta-IN"

    # Pure Gujarati in auto mode is detected as gu-IN and not mangled into Devanagari
    res_auto_gu = asyncio.run(tts.synthesize(deliberate_gu, turn_id=5))
    assert res_auto_gu is not None
    assert res_auto_gu.language_code == "gu-IN"
    assert fake_client.text_to_speech.calls[4]["text"] == deliberate_gu


def test_sentence_streaming_normalizes_turns_5_and_6_and_preserves_english_with_zero_extra_llm_calls(
    tmp_path: Path,
) -> None:
    """Streaming TTS normalizes each sentence chunk with zero extra LLM calls."""
    from collections.abc import AsyncIterator
    from conversation.state import ConversationState, ConversationStateManager
    from engine import ConversationEngine
    from llm import FallbackLLMRouter, GeminiProvider

    del tmp_path

    class _LocalStreamingLLM:
        def __init__(self, chunks: list[str]) -> None:
            self._chunks = list(chunks)
            self.stream_calls = 0
            self.generate_calls = 0

        def reset_conversation_history(self) -> None:
            return None

        async def generate_reply(self, *_a: Any, **_kw: Any) -> str:
            self.generate_calls += 1
            return ""

        async def generate_reply_stream(
            self,
            _user_text: str,
            **_kwargs: Any,
        ) -> AsyncIterator[str]:
            self.stream_calls += 1
            for item in self._chunks:
                yield item

        async def commit_streamed_turn(
            self,
            _user_text: str,
            _assistant_text: str,
            *,
            generation_id: int | None = None,
        ) -> bool:
            del generation_id
            return True

    class _LocalSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    class _CapturingTTS:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str | None]] = []

        async def synthesize(
            self,
            text: str,
            *,
            turn_id: int | None = None,
            language_code: str | None = None,
        ) -> TTSResult:
            del turn_id
            self.calls.append((text, language_code))
            return TTSResult(
                samples=np.full(200, 100, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code=language_code or "en-IN",
                duration_seconds=0.01,
            )

    turn5_chunks = [
        "Haan ji Aarav ji, ",
        "પૂછીye, ",
        "aapka kya question hai?",
    ]
    turn6_chunks = [
        "Haan ji, Aarav ji, ",
        "aapka jo bhi question hai, ",
        "aap bina kisi hesitate ke pooch sakte hain!",
    ]
    multi_sentence_hindi_then_gujarati = [
        "Haan ji Aarav ji aapka स्वागत hai. ",
        "કૃપયા પોતાનો question પૂછીye?",
    ]
    english_chunks = [
        "Yes, your documents are verified. ",
        "Could you tell me the main reason or your question?",
    ]

    async def _run_streamed(
        chunks: list[str], initial_lang: str
    ) -> tuple[list[tuple[str, str | None]], int, int]:
        client = _LocalStreamingLLM(chunks)
        provider = GeminiProvider(client, provider_name="gemini", model_name="gemini-3.5-flash-lite")
        router = FallbackLLMRouter(primary=provider, system_prompt="You are Sara.")
        engine = ConversationEngine(router)
        tts = _CapturingTTS()
        speaker = _LocalSpeaker()
        sm = ConversationStateManager()
        sm.transition(ConversationState.LISTENING, reason="ready")
        sm.transition(ConversationState.PROCESSING, turn_id=1, reason="streaming")
        playback_active = asyncio.Event()
        metrics = app_main.TurnLatencyMetrics(turn_id=1, streaming_used=True, t_stt_final=0.0)
        display = app_main._TerminalPipelineDisplay("Sara", logging.getLogger("test_stream_tts"))
        prep = engine.prepare_turn("test")

        await app_main._speak_tts_stream(
            prepared=prep,
            turn_id=1,
            gen_id=sm.generation_id,
            active_engine=engine,
            tts=tts,
            speaker=speaker,
            display=display,
            playback_active=playback_active,
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test_stream_tts"),
            latency_metrics=metrics,
            language_code=initial_lang,
        )
        return tts.calls, client.stream_calls, client.generate_calls

    calls_5, stream_5, gen_5 = asyncio.run(_run_streamed(turn5_chunks, "en-IN"))
    assert (stream_5, gen_5) == (1, 0)
    assert calls_5
    combined_5 = " ".join(text for text, _ in calls_5)
    assert "हाँ जी" in combined_5
    assert "पूछीये" in combined_5
    assert "आपका क्या question है?" in combined_5
    assert not any("\u0a80" <= ch <= "\u0aff" for ch in combined_5)
    assert all(lang == "hi-IN" for _, lang in calls_5)

    calls_6, stream_6, gen_6 = asyncio.run(_run_streamed(turn6_chunks, "en-IN"))
    assert (stream_6, gen_6) == (1, 0)
    assert calls_6
    combined_6 = " ".join(text for text, _ in calls_6)
    assert "हाँ जी" in combined_6
    assert "पूछ सकते हैं!" in combined_6
    assert all(lang == "hi-IN" for _, lang in calls_6)

    calls_multi, stream_multi, gen_multi = asyncio.run(
        _run_streamed(multi_sentence_hindi_then_gujarati, "en-IN")
    )
    assert (stream_multi, gen_multi) == (1, 0)
    assert len(calls_multi) == 2
    assert not any("\u0a80" <= ch <= "\u0aff" for text, _ in calls_multi for ch in text)
    assert all(lang == "hi-IN" for _, lang in calls_multi)

    calls_en, stream_en, gen_en = asyncio.run(_run_streamed(english_chunks, "en-IN"))
    assert (stream_en, gen_en) == (1, 0)
    assert calls_en == [
        ("Yes, your documents are verified.", "en-IN"),
        ("Could you tell me the main reason or your question?", "en-IN"),
    ]


def test_tts_prewarm_cache_and_websocket_streaming_with_rest_fallback(
    tmp_path: Path,
) -> None:
    """Prewarm populates 0 ms backchannel cache and WebSocket streaming yields PCM chunks cleanly."""
    import base64 as _b64

    wav_b64 = _make_wav_base64(sample_rate=22050, channels=1, frames=220)
    pcm_chunk_b64 = _b64.b64encode(np.full(220, 42, dtype="<i2").tobytes()).decode("ascii")

    ws_events = [
        SimpleNamespace(
            type="audio",
            data=SimpleNamespace(audio=pcm_chunk_b64, request_id="ws-req-1"),
        ),
        SimpleNamespace(
            type="event",
            data=SimpleNamespace(event_type="final"),
        ),
    ]
    ws_configured: list[dict[str, Any]] = []
    ws_converted: list[str] = []

    class _FakeWSSock:
        async def configure(self, **kwargs: Any) -> None:
            ws_configured.append(kwargs)

        async def convert(self, text: str) -> None:
            ws_converted.append(text)

        async def flush(self) -> None:
            return None

        async def recv(self) -> Any:
            return ws_events.pop(0)

    class _FakeWSConnect:
        def __init__(self, **_kw: Any) -> None:
            return None

        async def __aenter__(self) -> _FakeWSSock:
            return _FakeWSSock()

        async def __aexit__(self, *_args: Any) -> None:
            return None

    fake_rest = _FakeTextToSpeech([SimpleNamespace(request_id="req-warm", audios=[wav_b64])])
    fake_client = SimpleNamespace(
        text_to_speech=fake_rest,
        text_to_speech_streaming=SimpleNamespace(connect=lambda **kw: _FakeWSConnect(**kw)),
    )
    tts = SarvamTTS(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    async def _run() -> None:
        warmed = await tts.prewarm(["ठीक है।"])
        assert warmed == 1
        assert tts.get_cached_backchannel() is not None
        assert len(fake_rest.calls) == 1

        # Cache hit avoids duplicate API call
        cached_res = await tts.synthesize("ठीक है।", turn_id=1)
        assert cached_res is not None
        assert len(fake_rest.calls) == 1

        # Uncached text streams via Sarvam WebSocket TTS
        streamed = [
            chunk async for chunk in tts.synthesize_stream("नमस्ते विक्रम जी!", turn_id=2)
        ]
        assert len(streamed) == 1
        assert streamed[0].language_code == "hi-IN"
        assert streamed[0].sample_rate == 22050
        assert ws_configured[0]["enable_preprocessing"] is True
        assert ws_converted == ["नमस्ते विक्रम जी!"]
        await tts.close()

    asyncio.run(_run())


def test_prepare_tts_normalizes_indian_currency_and_grouped_numbers() -> None:
    """Currency and comma/round-thousand amounts expand to spoken words instead of digit-by-digit zeroes."""
    from services.sarvam_tts import prepare_tts_text_and_language

    # Exact post-admission Referral Program Hindi/Hinglish sentence that previously sounded like "10 rupay 0 0 0".
    hi_text, hi_lang = prepare_tts_text_and_language(
        "तो आपको up to ₹10,000 तक का referral reward मिल सकता है।",
        language_mode="auto",
    )
    assert hi_lang == "hi-IN"
    assert "दस हज़ार रुपये" in hi_text
    assert "₹" not in hi_text and ",000" not in hi_text and "000" not in hi_text

    # Uncomma'd ₹10000, Rs 14,000, explicit suffix, and standalone 10000 in Hindi context.
    t1, _ = prepare_tts_text_and_language("आपको ₹10000 तक मिल सकता है।")
    assert "दस हज़ार रुपये" in t1

    t2, _ = prepare_tts_text_and_language("धन्यवाद Meera जी, आपकी pending fee Rs 14,000 है।")
    assert "चौदह हज़ार रुपये" in t2

    t3, _ = prepare_tts_text_and_language("आपको 10,000 रुपये तक मिलेंगे।")
    assert "दस हज़ार रुपये" in t3
    assert "रुपये रुपये" not in t3

    t4, _ = prepare_tts_text_and_language("10000 तक का reward है।")
    assert "दस हज़ार तक" in t4

    # English currency expands cleanly in en-IN without comma-digit reading.
    en_text, en_lang = prepare_tts_text_and_language("You can earn up to ₹10,000 as a reward.")
    assert en_lang == "en-IN"
    assert "ten thousand rupees" in en_text

    # Phone numbers, toll-free numbers, years, clock times, and student IDs stay untouched.
    preserved, _ = prepare_tts_text_and_language(
        "Aap 2026 batch ke 10 AM - 7 PM support +91-9800011223 ya 1800-420-5757 aur CV-1042 par check karein."
    )
    assert "2026" in preserved
    assert "+91-9800011223" in preserved
    assert "1800-420-5757" in preserved
    assert "CV-1042" in preserved
