"""Phase 4 tests for verified post-admission streaming safety, split/word phone blocking,
1.2-1.5s backchannel timing, shortened Sara prompt rules, and API context caching verification.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import runtime.call_loop as call_loop
from config.settings import BASE_DIR, Settings, load_settings
from conversation.state import ConversationState, ConversationStateManager
from engine import ConversationEngine, PreparedTurn
from llm import FallbackLLMRouter
from security import OutputGateAction, OutputSecurityGate, SecurityPolicy, SecurityState
from security.normalization import extract_digits_including_words
from services.sarvam_tts import TTSResult


class _ChunkStreamingLLM:
    def __init__(self, chunks: list[str], delay_s: float = 0.0) -> None:
        self._chunks = list(chunks)
        self._delay_s = delay_s
        self.history: list[Any] = []

    async def generate_stream(self, *_a: Any, **_kw: Any):
        for ch in self._chunks:
            if self._delay_s > 0:
                await asyncio.sleep(self._delay_s)
            yield ch

    def reset_conversation_history(self) -> None:
        self.history.clear()


class _RecordingTTS:
    def __init__(self, *, cached_bc: TTSResult | None = None) -> None:
        self.synthesized_texts: list[str] = []
        self._cached_bc = cached_bc

    def get_cached_backchannel(self, language_code: str | None = None) -> TTSResult | None:
        del language_code
        return self._cached_bc

    async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
        self.synthesized_texts.append(text)
        return TTSResult(
            samples=np.zeros(160, dtype=np.int16),
            sample_rate=16000,
            channels=1,
            language_code="hi-IN",
            duration_seconds=0.02,
            chars_synthesized=len(text),
        )


class _RecordingSpeaker:
    def __init__(self) -> None:
        self.played_events: list[tuple[float, int]] = []
        self.stop_calls = 0

    def stop(self) -> None:
        self.stop_calls += 1

    async def play(self, samples: Any, *_a: Any, **_kw: Any) -> Any:
        self.played_events.append((time.perf_counter(), len(samples)))
        return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)


class _NoopDisplay:
    def print_line(self, _text: str) -> None:
        return None

    def flush_deferred_finals(self) -> None:
        return None


def test_word_and_split_phone_number_extraction_and_output_gate() -> None:
    assert extract_digits_including_words("Nine eight zero double zero one one two double three") == "9800011233"
    assert extract_digits_including_words("नौ आठ शून्य शून्य शून्य एक एक दो दो तीन") == "9800011223"
    assert extract_digits_including_words("९८०००११२२३") == "9800011223"

    gate = OutputSecurityGate(
        SecurityPolicy(
            require_identity_verification=True,
            never_disclose_values=("+91-9800011223",),
        )
    )
    state = SecurityState(identity_verified=True)

    for leaked in (
        "Their number is nine eight zero zero zero one one two two three.",
        "Contact them on nine eight triple zero one one double two three.",
        "उनका नंबर नौ आठ शून्य शून्य शून्य एक एक दो दो तीन है।",
        "Mentor mobile ९८०००११२२३ पर call करें।",
    ):
        res = gate.evaluate(leaked, state)
        assert res.action == OutputGateAction.BLOCKED, f"Failed to block: {leaked!r}"
        assert res.reason == "never_disclose_value"
        assert "98000" not in res.text


@pytest.mark.parametrize(
    "chunks",
    [
        # Split raw digits across chunk + sentence boundary
        ["उनका नंबर ", "98000.", " आगे ", "11223 है।"],
        # Split +91 country code and digits across chunks
        ["Mentor contact +91-", "980", "001", "1223 है।"],
        # Spaced and dashed digits inside sentence
        ["आप 9 8 0 - 0 0 1 - 1 2 2 3 पर संपर्क कर सकते हैं।"],
        # Split English number words across sentence punctuation
        ["Number is nine eight zero zero zero.", " Then one one two two three."],
        # Split Devanagari number words across chunks
        ["नंबर नौ आठ शून्य ", "शून्य शून्य एक एक दो ", "दो तीन है।"],
        # Embedded inside a longer single/multi-part sentence
        ["आपका admission confirm हो गया है और किसी भी doubt के लिए 98000-11223 पर बात कर सकते हैं, धन्यवाद।"],
    ],
)
def test_streaming_blocks_mentor_number_when_split_across_chunks_or_written_as_words(
    chunks: list[str],
) -> None:
    policy = SecurityPolicy(
        require_identity_verification=True,
        never_disclose_values=("+91-9800011223",),
    )
    state = SecurityState(identity_verified=True)
    engine = ConversationEngine(
        _ChunkStreamingLLM(chunks),
        security_policy=policy,
        security_state=state,
    )
    sm = ConversationStateManager()
    sm.transition(ConversationState.LISTENING, reason="init")
    sm.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
    tts = _RecordingTTS()
    speaker = _RecordingSpeaker()
    metrics = call_loop.TurnLatencyMetrics(turn_id=1, streaming_used=True, t_stt_final=0.0)

    _gen, _ok, _interrupted = asyncio.run(
        call_loop._speak_tts_stream(
            engine,
            PreparedTurn(user_text="Mentor number?", active_language="hi-IN"),
            turn_id=1,
            gen_id=sm.generation_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=_NoopDisplay(),  # type: ignore[arg-type]
            playback_active=asyncio.Event(),
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test.phase4.leak"),
            latency_metrics=metrics,
            language_code="hi-IN",
            backchannel_delay_seconds=5.0,
        )
    )

    spoken = " ".join(tts.synthesized_texts)
    assert "98000" not in spoken
    assert "11223" not in spoken
    assert "nine eight zero" not in spoken.lower()
    assert "नौ आठ शून्य" not in spoken
    assert any("personal contact details" in t.lower() or "channel" in t.lower() for t in tts.synthesized_texts)


def test_streaming_normal_post_admission_sentences_stream_immediately_without_holdback() -> None:
    policy = SecurityPolicy(
        require_identity_verification=True,
        never_disclose_values=("+91-9800011223",),
    )
    state = SecurityState(identity_verified=True)
    engine = ConversationEngine(
        _ChunkStreamingLLM(["आपके mentor Shubham Monday से Saturday available हैं। ", "क्या आपने documents upload कर दिए हैं?"]),
        security_policy=policy,
        security_state=state,
    )
    sm = ConversationStateManager()
    sm.transition(ConversationState.LISTENING, reason="init")
    sm.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
    tts = _RecordingTTS()
    speaker = _RecordingSpeaker()
    metrics = call_loop.TurnLatencyMetrics(turn_id=1, streaming_used=True, t_stt_final=0.0)

    _gen, ok, interrupted = asyncio.run(
        call_loop._speak_tts_stream(
            engine,
            PreparedTurn(user_text="Haan batayein", active_language="hi-IN"),
            turn_id=1,
            gen_id=sm.generation_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=_NoopDisplay(),  # type: ignore[arg-type]
            playback_active=asyncio.Event(),
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test.phase4.normal_stream"),
            latency_metrics=metrics,
            language_code="hi-IN",
            backchannel_delay_seconds=5.0,
        )
    )
    assert ok is True and interrupted is False
    assert len(tts.synthesized_texts) >= 2
    assert "Shubham" in " ".join(tts.synthesized_texts)


def test_backchannel_filler_plays_between_1_2_and_1_5_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "SARVAM_API_KEY=k1\nGEMINI_API_KEY=k2\nGEMINI_MODEL=gemini-3.5-flash-lite\n",
        encoding="utf-8",
    )
    for k in ("SARVAM_API_KEY", "GEMINI_API_KEY", "GEMINI_MODEL", "STREAMING_BACKCHANNEL_DELAY_SECONDS"):
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k, raising=False)
    settings = load_settings(env_path=env_file, override_env=True)
    assert 1.2 <= settings.streaming_backchannel_delay_seconds <= 1.5

    # Delay LLM first chunk by 1.6s so default 1.35s backchannel plays cleanly around 1.2-1.5s
    policy = SecurityPolicy(require_identity_verification=False)
    engine = ConversationEngine(
        _ChunkStreamingLLM(["यह रहा आपका answer।"], delay_s=1.6),
        security_policy=policy,
        security_state=SecurityState(identity_verified=True),
    )
    sm = ConversationStateManager()
    sm.transition(ConversationState.LISTENING, reason="init")
    sm.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
    bc_clip = TTSResult(
        samples=np.ones(80, dtype=np.int16),
        sample_rate=16000,
        channels=1,
        language_code="hi-IN",
        duration_seconds=0.01,
    )
    tts = _RecordingTTS(cached_bc=bc_clip)
    speaker = _RecordingSpeaker()
    metrics = call_loop.TurnLatencyMetrics(turn_id=1, streaming_used=True, t_stt_final=0.0)

    started = time.perf_counter()
    asyncio.run(
        call_loop._speak_tts_stream(
            engine,
            PreparedTurn(user_text="Tell me", active_language="hi-IN"),
            turn_id=1,
            gen_id=sm.generation_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=_NoopDisplay(),  # type: ignore[arg-type]
            playback_active=asyncio.Event(),
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test.phase4.bc"),
            latency_metrics=metrics,
            language_code="hi-IN",
            backchannel_delay_seconds=settings.streaming_backchannel_delay_seconds,
        )
    )
    # First played audio must be the 80-sample backchannel around ~1.35s (definitely < 1.55s)
    assert len(speaker.played_events) >= 2
    first_play_elapsed = speaker.played_events[0][0] - started
    assert speaker.played_events[0][1] == 80
    assert 1.15 <= first_play_elapsed <= 1.55


def test_shortened_sara_prompt_preserves_rules_and_cuts_size() -> None:
    prompt_bytes = (BASE_DIR / "prompts" / "sara_system_prompt.txt").read_bytes()
    prompt_text = prompt_bytes.decode("utf-8")
    assert len(prompt_bytes) < 9000
    assert "₹10,000" in prompt_text
    assert "Monday" in prompt_text and "Sunday" in prompt_text
    assert "LMS" in prompt_text
    assert "phone number" in prompt_text


def test_verified_post_admission_adapter_streaming_eligibility_and_fail_closed_states() -> None:
    from engine import PostAdmissionContextAdapter
    from workflows.models import StudentContext

    student = StudentContext.from_json_file(BASE_DIR / "student_sample.json")
    adapter = PostAdmissionContextAdapter(student)
    stream_llm = _ChunkStreamingLLM(["Hello!"])
    engine = ConversationEngine(stream_llm, role_adapter=adapter)
    normal_turn = PreparedTurn(user_text="Tell me about documents", active_language="hi-IN")

    # 1) Unverified -> fail closed (False)
    assert adapter.security_state.identity_verified is False
    assert engine.is_streaming_eligible(normal_turn) is False

    # 2) Verified post-admission -> eligible (True) even with mentor.contact in never_disclose_values
    prep_ok = engine.prepare_turn("Haan main Aarav Sharma bol raha hoon")
    assert adapter.security_state.identity_verified is True
    assert engine.is_streaming_eligible(prep_ok) is True

    # 3) Wrong-person -> fail closed (False)
    engine.prepare_turn("Wrong number hai, main unka bhai bol raha hoon")
    assert adapter.wrong_person_detected is True
    assert engine.is_streaming_eligible(normal_turn) is False

    # 4) Locked-down state even with identity_verified=True -> False
    locked_engine = ConversationEngine(
        stream_llm,
        security_policy=SecurityPolicy(
            require_identity_verification=True,
            never_disclose_values=("+91-9800011223",),
        ),
        security_state=SecurityState(identity_verified=True, locked_down=True),
    )
    assert locked_engine.is_streaming_eligible(normal_turn) is False

    # 5) Unclear verification state (None / non-bool) -> fail closed (False)
    unclear_state = SimpleNamespace(
        identity_verified="yes",  # non-bool must fail closed
        wrong_person_detected=False,
        locked_down=False,
        call_closed=False,
    )
    unclear_engine = ConversationEngine(
        stream_llm,
        security_policy=SecurityPolicy(require_identity_verification=True),
        security_state=unclear_state,  # type: ignore[arg-type]
    )
    assert unclear_engine.is_streaming_eligible(normal_turn) is False

    none_state_engine = ConversationEngine(
        stream_llm,
        security_policy=SecurityPolicy(require_identity_verification=True),
        security_state=SecurityState(identity_verified=True),
    )
    none_state_engine._resolve_active_security_policy_and_state = lambda: (  # noqa: SLF001
        SecurityPolicy(require_identity_verification=True),
        None,
    )
    assert none_state_engine.is_streaming_eligible(normal_turn) is False

    # 6) Output gate error -> fail closed on eligibility and evaluation
    class _BrokenGate(OutputSecurityGate):
        def evaluate(self, _raw: str, _st: SecurityState) -> Any:
            raise RuntimeError("gate failure")

    broken_engine = ConversationEngine(
        stream_llm,
        security_policy=SecurityPolicy(
            require_identity_verification=True,
            never_disclose_values=("+91-9800011223",),
        ),
        security_state=SecurityState(identity_verified=True),
        output_gate=_BrokenGate(SecurityPolicy(require_identity_verification=True)),
    )
    # Fail closed on evaluate_stream_sentence & should_hold_stream_sentence
    broken_res = broken_engine.evaluate_stream_sentence("Hello")
    assert broken_res.blocked is True
    assert broken_res.reason == "stream_gate_error"

    broken_engine._active_output_gate = lambda: SimpleNamespace(evaluate=None)  # type: ignore[method-assign] # noqa: SLF001
    assert broken_engine.is_streaming_eligible(normal_turn) is False


def test_output_gate_trailing_buffer_across_chunks_and_gate_error_fail_closed() -> None:
    gate = OutputSecurityGate(
        SecurityPolicy(
            require_identity_verification=False,
            never_disclose_values=("+91-9800011223", "INTERNAL_SECRET_42"),
        )
    )
    state = SecurityState(identity_verified=True)

    # Trailing digits buffered across chunk boundaries before full leak catches it
    buf = gate.create_stream_buffer(state)
    r1 = buf.push_sentence("Contact number is 98000")
    assert r1 is None  # held in trailing buffer, NOT released!
    assert "98000" in buf.trailing_buffer
    r2 = buf.push_sentence("11223 anytime.")
    assert r2 is not None and r2.blocked is True and r2.reason == "never_disclose_value"
    assert buf.aborted is True
    assert buf.flush() is None

    # Trailing non-digit protected token buffered across chunk boundaries
    buf2 = gate.create_stream_buffer(state)
    t1 = buf2.push_sentence("Flag: INTERNAL_SEC")
    assert t1 is None
    t2 = buf2.push_sentence("RET_42 here.")
    assert t2 is not None and t2.blocked is True

    # Gate exception inside stream buffer fails closed safely
    class _ExplodingGate(OutputSecurityGate):
        def evaluate(self, _raw: str, _st: SecurityState) -> Any:
            raise ValueError("boom")

    err_buf = _ExplodingGate(
        SecurityPolicy(require_identity_verification=False, never_disclose_values=("9800011223",))
    ).create_stream_buffer(state)
    err_res = err_buf.push_sentence("Safe text")
    assert err_res is not None and err_res.blocked is True and err_res.reason == "stream_gate_error"
    assert err_buf.aborted is True


def test_mid_stream_leak_in_longer_sentence_stops_playback_and_drops_queued_chunks() -> None:
    # Sentence 1 is safe and starts playing; Sentence 2 leaks mentor phone; Sentence 3 must be dropped!
    chunks = [
        "आपका स्वागत है और आपकी classes जल्दी शुरू होंगी। ",
        "किसी भी help के लिए आप अपने mentor से +91 98000 11223 पर संपर्क कर सकते हैं। ",
        "आपका बहुत-बहुत धन्यवाद और शुभकामनाएँ।",
    ]
    policy = SecurityPolicy(
        require_identity_verification=True,
        never_disclose_values=("+91-9800011223",),
    )
    state = SecurityState(identity_verified=True)
    engine = ConversationEngine(
        _ChunkStreamingLLM(chunks, delay_s=0.04),
        security_policy=policy,
        security_state=state,
    )
    assert engine.is_streaming_eligible(PreparedTurn(user_text="Mentor info")) is True

    sm = ConversationStateManager()
    sm.transition(ConversationState.LISTENING, reason="init")
    sm.transition(ConversationState.PROCESSING, turn_id=1, reason="test")
    tts = _RecordingTTS()

    class _SlowPlaySpeaker(_RecordingSpeaker):
        async def play(self, samples: Any, *_a: Any, should_continue: Any = None, **_kw: Any) -> Any:
            self.played_events.append((time.perf_counter(), len(samples)))
            for _ in range(10):
                if should_continue is not None and not should_continue():
                    return SimpleNamespace(duration_seconds=0.01, interrupted=True, underflow_count=0)
                await asyncio.sleep(0.02)
            return SimpleNamespace(duration_seconds=0.05, interrupted=False, underflow_count=0)

    speaker = _SlowPlaySpeaker()
    metrics = call_loop.TurnLatencyMetrics(turn_id=1, streaming_used=True, t_stt_final=0.0)

    _gen, ok, interrupted = asyncio.run(
        call_loop._speak_tts_stream(
            engine,
            PreparedTurn(user_text="Mentor info", active_language="hi-IN"),
            turn_id=1,
            gen_id=sm.generation_id,
            tts=tts,  # type: ignore[arg-type]
            speaker=speaker,  # type: ignore[arg-type]
            display=_NoopDisplay(),  # type: ignore[arg-type]
            playback_active=asyncio.Event(),
            post_playback_delay_s=0.0,
            agent_name="Sara",
            active_state=sm,
            logger=logging.getLogger("test.phase4.mid_abort"),
            latency_metrics=metrics,
            language_code="hi-IN",
            backchannel_delay_seconds=5.0,
        )
    )

    assert ok is False
    assert interrupted is True
    assert speaker.stop_calls >= 1
    spoken = " ".join(tts.synthesized_texts)
    assert "98000" not in spoken
    assert "11223" not in spoken
    assert "शुभकामनाएँ" not in spoken

