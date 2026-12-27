"""Unit tests for GeminiLLM Interactions API integration and STT-to-LLM pipeline."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import _interactions as interactions_errors

import main as app_main
from config.settings import Settings
from conversation.filters import is_meaningless_filler
from services.gemini_llm import (
    GeminiAuthenticationError,
    GeminiConfigurationError,
    GeminiEmptyResponseError,
    GeminiLLM,
    GeminiModelNotFoundError,
    GeminiNetworkError,
    GeminiRateLimitError,
    GeminiServiceError,
    GeminiTimeoutError,
)
from services.sarvam_stt import TranscriptEvent


def _make_settings(
    tmp_path: Path,
    *,
    gemini_api_key: str = "test-gemini-secret",
    gemini_model: str = "gemini-4-hydrogen",
    max_history_turns: int = 10,
) -> Settings:
    prompt_file = tmp_path / "sara_system_prompt.txt"
    if not prompt_file.exists():
        prompt_file.write_text(
            "You are Sara, a friendly assistant for College Vidya.",
            encoding="utf-8",
        )
    return Settings(
        sarvam_api_key="test-sarvam-secret",
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        gemini_timeout_seconds=15.0,
        gemini_max_history_turns=max_history_turns,
        sara_system_prompt_path=prompt_file,
        log_dir=tmp_path,
    )


class _FakeAsyncInteractions:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        next_item = self._responses.pop(0)
        if isinstance(next_item, BaseException):
            raise next_item
        return next_item


class _FakeClient:
    def __init__(self, responses: list[Any]) -> None:
        self.interactions_resource = _FakeAsyncInteractions(responses)
        self.aio = SimpleNamespace(interactions=self.interactions_resource)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_gemini_client_initialization_and_missing_key(tmp_path: Path) -> None:
    """Initializes cleanly with prompt file and fails clearly on missing key/model/prompt."""
    settings = _make_settings(tmp_path)
    fake_client = _FakeClient([])
    seen_keys: list[str] = []

    def factory(api_key: str) -> _FakeClient:
        seen_keys.append(api_key)
        return fake_client

    llm = GeminiLLM(settings, client_factory=factory)
    assert seen_keys == ["test-gemini-secret"]
    assert llm.model == "gemini-4-hydrogen"
    assert "College Vidya" in llm.system_prompt

    with pytest.raises(GeminiAuthenticationError, match="GEMINI_API_KEY"):
        GeminiLLM(_make_settings(tmp_path, gemini_api_key=""))

    with pytest.raises(GeminiConfigurationError, match="GEMINI_MODEL"):
        GeminiLLM(_make_settings(tmp_path, gemini_model=""))

    missing_prompt_settings = Settings(
        sarvam_api_key="s",
        gemini_api_key="g",
        gemini_model="gemini-4-hydrogen",
        sara_system_prompt_path=tmp_path / "does_not_exist.txt",
        log_dir=tmp_path,
    )
    with pytest.raises(GeminiConfigurationError, match="System prompt file not found"):
        GeminiLLM(missing_prompt_settings, client_factory=factory)


def test_gemini_successful_stateless_response(tmp_path: Path) -> None:
    """Sends stateless store=False Interactions request with system_instruction."""
    fake_client = _FakeClient(
        [SimpleNamespace(status="completed", output_text="Hello! How can I help you?", errors=None)]
    )
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    reply = asyncio.run(llm.generate_reply("Hello Sara, how are you?"))

    assert reply == "Hello! How can I help you?"
    assert len(fake_client.interactions_resource.calls) == 1
    call = fake_client.interactions_resource.calls[0]
    assert call["model"] == "gemini-4-hydrogen"
    assert call["store"] is False
    assert "previous_interaction_id" not in call
    assert "College Vidya" in call["system_instruction"]
    assert call["input"] == [
        {
            "type": "user_input",
            "content": [{"type": "text", "text": "Hello Sara, how are you?"}],
        }
    ]


def test_gemini_empty_and_malformed_response_handling(tmp_path: Path) -> None:
    """Empty transcripts do not call Gemini; empty/failed responses raise clearly."""
    fake_client = _FakeClient(
        [
            SimpleNamespace(status="completed", output_text="   ", errors=None, steps=[]),
            SimpleNamespace(status="failed", output_text=None, errors=["bad_state"]),
        ]
    )
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    assert asyncio.run(llm.generate_reply("   ")) is None
    assert len(fake_client.interactions_resource.calls) == 0

    with pytest.raises(GeminiEmptyResponseError):
        asyncio.run(llm.generate_reply("Hello"))

    with pytest.raises(GeminiServiceError):
        asyncio.run(llm.generate_reply("Hello again"))

    # Failed calls must not pollute conversation history.
    assert len(llm.history) == 0


def test_gemini_error_classification_and_key_safety(tmp_path: Path) -> None:
    """SDK and transport errors map cleanly without exposing GEMINI_API_KEY."""
    secret = "super-secret-gemini-key-xyz"
    settings = _make_settings(tmp_path, gemini_api_key=secret)

    cases: list[tuple[Exception, type[Exception]]] = [
        (
            interactions_errors.AuthenticationError(
                "Invalid API key",
                response=SimpleNamespace(status_code=401, headers={}, request=None),
                body=None,
            ),
            GeminiAuthenticationError,
        ),
        (
            interactions_errors.NotFoundError(
                "Model not found",
                response=SimpleNamespace(status_code=404, headers={}, request=None),
                body=None,
            ),
            GeminiModelNotFoundError,
        ),
        (
            interactions_errors.RateLimitError(
                "Rate limit exceeded",
                response=SimpleNamespace(status_code=429, headers={}, request=None),
                body=None,
            ),
            GeminiRateLimitError,
        ),
        (
            interactions_errors.InternalServerError(
                "Service unavailable",
                response=SimpleNamespace(status_code=503, headers={}, request=None),
                body=None,
            ),
            GeminiServiceError,
        ),
        (
            interactions_errors.APITimeoutError(request=None),  # type: ignore[arg-type]
            GeminiTimeoutError,
        ),
        (
            interactions_errors.APIConnectionError(request=None),  # type: ignore[arg-type]
            GeminiNetworkError,
        ),
    ]

    for raised_exc, expected_cls in cases:
        fake_client = _FakeClient([raised_exc, raised_exc, raised_exc])
        llm = GeminiLLM(
            settings,
            client_factory=lambda _k, fc=fake_client: fc,
            retry_base_delay_seconds=0.0,
            retry_jitter_seconds=0.0,
        )
        with pytest.raises(expected_cls) as exc_info:
            asyncio.run(llm.generate_reply("Test"))
        assert secret not in str(exc_info.value)


def test_gemini_conversation_continuity_bounds_and_reset(tmp_path: Path) -> None:
    """Maintains multi-turn history across requests, bounds growth, and resets cleanly."""
    fake_client = _FakeClient(
        [
            SimpleNamespace(status="completed", output_text="Nice to meet you, Hemant!", errors=None),
            SimpleNamespace(status="completed", output_text="Your name is Hemant.", errors=None),
            SimpleNamespace(status="completed", output_text="Got it!", errors=None),
        ]
    )
    llm = GeminiLLM(
        _make_settings(tmp_path, max_history_turns=2),
        client_factory=lambda _k: fake_client,
    )

    async def exercise() -> None:
        r1 = await llm.generate_reply("My name is Hemant.")
        assert r1 == "Nice to meet you, Hemant!"

        r2 = await llm.generate_reply("What is my name?")
        assert r2 == "Your name is Hemant."

        # Turn 2 request must include Turn 1 user + model steps and reapply system prompt.
        second_call = fake_client.interactions_resource.calls[1]
        assert second_call["store"] is False
        assert second_call["system_instruction"] == llm.system_prompt
        assert second_call["input"] == [
            {"type": "user_input", "content": [{"type": "text", "text": "My name is Hemant."}]},
            {"type": "model_output", "content": [{"type": "text", "text": "Nice to meet you, Hemant!"}]},
            {"type": "user_input", "content": [{"type": "text", "text": "What is my name?"}]},
        ]

        # Turn 3 keeps bounded history (max_history_turns=2 -> 4 entries max).
        await llm.generate_reply("Thanks Sara!")
        assert len(llm.history) == 4
        assert llm.history[0].text == "What is my name?"

        await llm.close()
        assert len(llm.history) == 0

    asyncio.run(exercise())


def test_pipeline_sends_only_unique_finals_and_continues_listening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Partials never hit Gemini; duplicate finals deduplicate; errors/replies keep STT alive."""
    gemini_calls: list[str] = []

    class FakeGemini:
        def __init__(self, _settings: Settings) -> None:
            self.closed = False

        async def generate_reply(
            self, user_text: str, *, turn_id: int | None = None
        ) -> str:
            gemini_calls.append(user_text)
            if user_text == "Cause error":
                raise GeminiRateLimitError("Rate limit hit")
            return f"Reply to: {user_text}"

        async def close(self) -> None:
            self.closed = True

    class FakeMic:
        def __init__(self, **_kwargs: Any) -> None:
            self.needs_resampling = False
            self.capture_sample_rate = 16000
            self.capture_channels = 1
            self.device_name = "Fake Mic"
            self.is_active = True
            self.stream_error = None
            self.closed = False

        def resolve_device(self) -> Any:
            return SimpleNamespace(name="Fake Mic", index=0, is_default=False)

        def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
            return asyncio.Queue()

        def close(self) -> None:
            self.closed = True

    stt_events = [
        TranscriptEvent(kind="partial", text="Hello", utterance_idx=0),
        TranscriptEvent(kind="partial", text="Hello Sara", utterance_idx=0),
        TranscriptEvent(kind="final", text="Hello Sara", utterance_idx=0, language="en-IN"),
        # Duplicate final for utterance 0 must be ignored.
        TranscriptEvent(kind="final", text="Hello Sara", utterance_idx=0, language="en-IN"),
        # Meaningless filler final transcripts must be ignored without calling Gemini.
        TranscriptEvent(kind="final", text="hmm", utterance_idx=1, language="en-IN"),
        TranscriptEvent(kind="final", text="हम्म", utterance_idx=2, language="hi-IN"),
        # Error in Gemini on turn 2 must not stop turn 3!
        TranscriptEvent(kind="final", text="Cause error", utterance_idx=3, language="en-IN"),
        TranscriptEvent(kind="final", text="Still listening?", utterance_idx=4, language="en-IN"),
    ]

    class FakeSTT:
        def __init__(self, _settings: Settings) -> None:
            self.chunks_sent = 0
            self.events_received = 0

        async def connect(self) -> None:
            return None

        async def stream_audio(
            self,
            _q: asyncio.Queue[bytes | None],
            stop_event: asyncio.Event | None = None,
            on_chunk_sent: Any = None,
        ) -> None:
            while stop_event is None or not stop_event.is_set():
                await asyncio.sleep(0.01)

        async def receive_transcripts(self, on_event: Any) -> None:
            for ev in stt_events:
                on_event(ev)
                await asyncio.sleep(0.02)
            # Wait long enough for LLM worker to process all queued final turns.
            await asyncio.sleep(0.1)
            raise asyncio.CancelledError

        async def close(self) -> None:
            return None

    monkeypatch.setattr(app_main, "GeminiLLM", FakeGemini)
    monkeypatch.setattr(
        app_main,
        "SarvamTTS",
        lambda _s: SimpleNamespace(
            synthesize=lambda *_a, **_kw: asyncio.sleep(0, result=None),
            close=lambda: asyncio.sleep(0),
        ),
    )
    monkeypatch.setattr(app_main, "MicrophoneInput", FakeMic)
    monkeypatch.setattr(app_main, "SarvamSTT", FakeSTT)

    rc = asyncio.run(
        app_main.run_realtime_stt(_make_settings(tmp_path), logging.getLogger("test"))
    )
    out = capsys.readouterr().out

    assert rc == 0
    # Partials, duplicate finals, and fillers never sent; 3 unique meaningful finals sent in order.
    assert gemini_calls == ["Hello Sara", "Cause error", "Still listening?"]
    assert "[TURN 001] Final transcript: [en-IN] Hello Sara" in out
    assert "[TURN 001] Gemini processing..." in out
    assert "[TURN 001] Gemini response: Reply to: Hello Sara" in out
    assert "[TURN 002] Gemini failed:" in out
    assert "[TURN 003] Gemini response: Reply to: Still listening?" in out
    assert "Sara is listening..." in out


@pytest.mark.parametrize(
    "filler_text",
    ["", "   ", "hmm", "Hmm...", "umm", "hmm hmm", "हम्म", "हम्म्म", "हम्म हम्म"],
)
def test_filler_filter_ignores_meaningless_fillers(filler_text: str) -> None:
    """Pure hesitation filler sounds are filtered conservatively."""
    assert is_meaningless_filler(filler_text) is True


@pytest.mark.parametrize(
    "meaningful_text",
    ["हाँ", "नहीं", "जी", "Okay", "Yes", "No", "Hello", "Hello Sara", "hmm okay"],
)
def test_filler_filter_preserves_short_meaningful_answers(meaningful_text: str) -> None:
    """Short meaningful answers in English, Hindi, or Hinglish are never discarded."""
    assert is_meaningless_filler(meaningful_text) is False


def test_gemini_request_serialization_and_timeout_duration_logging(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Concurrent calls serialize in FIFO order; timeouts log duration and never look like quota errors."""
    in_flight = 0
    max_concurrent = 0
    call_order: list[str] = []

    class SerializingInteractions:
        async def create(self, **kwargs: Any) -> Any:
            nonlocal in_flight, max_concurrent
            in_flight += 1
            max_concurrent = max(max_concurrent, in_flight)
            text = kwargs["input"][-1]["content"][0]["text"]
            call_order.append(text)
            try:
                await asyncio.sleep(0.03)
                if text == "slow":
                    raise asyncio.TimeoutError("simulated timeout")
                return SimpleNamespace(
                    status="completed", output_text=f"ok:{text}", errors=None
                )
            finally:
                in_flight -= 1

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(interactions=SerializingInteractions())
    )
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    async def exercise() -> tuple[str | None, BaseException | None, str | None]:
        t1 = asyncio.create_task(llm.generate_reply("first", turn_id=1))
        t2 = asyncio.create_task(llm.generate_reply("slow", turn_id=2))
        t3 = asyncio.create_task(llm.generate_reply("third", turn_id=3))
        r1 = await t1
        err2: BaseException | None = None
        try:
            await t2
        except BaseException as exc:  # noqa: BLE001
            err2 = exc
        r3 = await t3
        return r1, err2, r3

    with caplog.at_level(logging.INFO):
        r1, err2, r3 = asyncio.run(exercise())

    assert max_concurrent == 1
    assert call_order == ["first", "slow", "slow", "third"]
    assert r1 == "ok:first"
    assert isinstance(err2, GeminiTimeoutError)
    assert not isinstance(err2, GeminiRateLimitError)
    assert r3 == "ok:third"
    assert "[TURN 001] Received Gemini response in" in caplog.text
    assert "[TURN 002] Gemini request failed after" in caplog.text


def test_gemini_503_retries_with_backoff_and_skips_429_and_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Temporary 503 retries up to 2 times with exponential backoff+jitter; 429 and 401 never retry."""
    settings = _make_settings(tmp_path)
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr("services.gemini_llm.asyncio.sleep", fake_sleep)
    monkeypatch.setattr("services.gemini_llm.random.uniform", lambda _a, _b: 0.15)

    def make_503() -> interactions_errors.InternalServerError:
        return interactions_errors.InternalServerError(
            "Model experiencing high demand",
            response=SimpleNamespace(status_code=503, headers={}, request=None),
            body=None,
        )

    # 1. Two 503 errors followed by success -> recovers on 3rd attempt (2 retries).
    client_recover = _FakeClient(
        [
            make_503(),
            make_503(),
            SimpleNamespace(status="completed", output_text="Recovered reply!", errors=None),
        ]
    )
    llm_recover = GeminiLLM(
        settings,
        client_factory=lambda _k: client_recover,
        max_503_retries=2,
        retry_base_delay_seconds=1.0,
        retry_jitter_seconds=0.4,
    )
    assert asyncio.run(llm_recover.generate_reply("Hello", turn_id=1)) == "Recovered reply!"
    assert len(client_recover.interactions_resource.calls) == 3
    assert sleep_delays == [pytest.approx(1.15), pytest.approx(2.15)]

    # 2. Three consecutive 503 errors -> stops after max 2 retries (3 attempts total).
    sleep_delays.clear()
    client_fail = _FakeClient([make_503(), make_503(), make_503(), make_503()])
    llm_fail = GeminiLLM(
        settings,
        client_factory=lambda _k: client_fail,
        max_503_retries=2,
        retry_base_delay_seconds=0.5,
        retry_jitter_seconds=0.1,
    )
    with pytest.raises(GeminiServiceError) as exc_info:
        asyncio.run(llm_fail.generate_reply("Hello", turn_id=2))
    assert exc_info.value.status_code == 503
    assert len(client_fail.interactions_resource.calls) == 3
    assert len(sleep_delays) == 2

    # 3. 429 rate-limit and 401 auth errors NEVER retry.
    sleep_delays.clear()
    for err, err_cls in [
        (
            interactions_errors.RateLimitError(
                "Quota exceeded",
                response=SimpleNamespace(status_code=429, headers={}, request=None),
                body=None,
            ),
            GeminiRateLimitError,
        ),
        (
            interactions_errors.AuthenticationError(
                "Invalid key",
                response=SimpleNamespace(status_code=401, headers={}, request=None),
                body=None,
            ),
            GeminiAuthenticationError,
        ),
    ]:
        client_no_retry = _FakeClient([err, err])
        llm_no_retry = GeminiLLM(
            settings,
            client_factory=lambda _k, c=client_no_retry: c,
            max_503_retries=2,
        )
        with pytest.raises(err_cls):
            asyncio.run(llm_no_retry.generate_reply("Test", turn_id=3))
        assert len(client_no_retry.interactions_resource.calls) == 1
        assert sleep_delays == []


def test_gemini_per_turn_system_instruction_and_opening_greeting_history(
    tmp_path: Path,
) -> None:
    """seed_opening_greeting keeps paired history and system_instruction overrides per turn."""
    fake_client = _FakeClient(
        [
            SimpleNamespace(status="completed", output_text="Reply 1", errors=None),
            SimpleNamespace(status="completed", output_text="Reply 2", errors=None),
        ]
    )
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)
    llm.seed_opening_greeting("Hello! This is Sara calling from College Vidya.")

    reply_1 = asyncio.run(
        llm.generate_reply(
            "Yes, this is Aarav speaking.",
            turn_id=1,
            system_instruction="Stage 2 instruction",
        )
    )
    reply_2 = asyncio.run(llm.generate_reply("Counselor was good.", turn_id=2))

    assert reply_1 == "Reply 1"
    assert reply_2 == "Reply 2"
    first_call = fake_client.interactions_resource.calls[0]
    second_call = fake_client.interactions_resource.calls[1]
    assert first_call["system_instruction"] == "Stage 2 instruction"
    assert second_call["system_instruction"] == llm.system_prompt
    assert first_call["input"][0]["type"] == "user_input"
    assert first_call["input"][1] == {
        "type": "model_output",
        "content": [{"type": "text", "text": "Hello! This is Sara calling from College Vidya."}],
    }
    assert first_call["input"][2]["content"][0]["text"] == "Yes, this is Aarav speaking."
