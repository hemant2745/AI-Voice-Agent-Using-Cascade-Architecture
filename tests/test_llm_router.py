"""Phase 9.1 unit tests for LLM provider abstraction, sequential fallback router, and config."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import main as app_main
from config.settings import ConfigurationError, Settings, load_settings
from llm import (
    FallbackLLMRouter,
    GeminiProvider,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMEmptyResponseError,
    LLMMalformedResponseError,
    LLMModelNotFoundError,
    LLMNetworkError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMServiceError,
    LLMTimeoutError,
    LLMUnexpectedError,
)
from services.gemini_llm import ConversationTurn
from services.sarvam_stt import TranscriptEvent
from services.sarvam_tts import TTSResult
from workflows import PostAdmissionWorkflow, StudentContext


class FakeProvider:
    """Deterministic fake LLMProvider for testing sequential fallback behavior."""

    def __init__(
        self,
        provider_name: str,
        model_name: str,
        outcomes: list[Any],
    ) -> None:
        self._provider_name = provider_name
        self._model_name = model_name
        self._outcomes = list(outcomes)
        self.calls: list[LLMRequest] = []
        self.closed = False

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        if not self._outcomes:
            return LLMResponse(
                text="Default fake reply.",
                provider=self._provider_name,
                model=self._model_name,
                latency_seconds=0.01,
            )
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        if callable(outcome):
            return await outcome(request)
        return outcome

    async def close(self) -> None:
        self.closed = True


def test_primary_succeeds_fallback_not_called() -> None:
    """Case 1: Primary succeeds -> fallback is never called and history commits once."""
    primary = FakeProvider(
        "gemini",
        "gemini-4-hydrogen",
        [LLMResponse(text="Primary hello!", provider="gemini", model="gemini-4-hydrogen", latency_seconds=0.05)],
    )
    fallback = FakeProvider("backup", "backup-mini", [])
    router = FallbackLLMRouter(primary=primary, fallback=fallback, fallback_enabled=True)

    result = asyncio.run(router.generate_response("Hi Sara", turn_id=1))
    assert result is not None
    assert result.text == "Primary hello!"
    assert result.provider == "gemini"
    assert result.used_fallback is False
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 0
    assert [(m.role, m.text) for m in router.history] == [
        ("user", "Hi Sara"),
        ("assistant", "Primary hello!"),
    ]


@pytest.mark.parametrize(
    ("exc", "expected_cat"),
    [
        (LLMTimeoutError("timed out", provider="gemini"), "timeout"),
        (LLMNetworkError("connection reset", provider="gemini"), "network"),
        (LLMServiceError("503 unavailable", provider="gemini", status_code=503, retryable=False), "service_unavailable"),
        (LLMEmptyResponseError("empty", provider="gemini"), "empty_response"),
        (LLMMalformedResponseError("malformed", provider="gemini"), "malformed_response"),
    ],
)
def test_primary_eligible_failures_trigger_fallback(exc: Exception, expected_cat: str) -> None:
    """Cases 2, 4, 5, 6: Timeout, service failure, empty, malformed -> fallback succeeds."""
    primary = FakeProvider("gemini", "gemini-4-hydrogen", [exc])
    fallback = FakeProvider(
        "backup",
        "backup-mini",
        [LLMResponse(text="Fallback reply!", provider="backup", model="backup-mini", latency_seconds=0.04)],
    )
    router = FallbackLLMRouter(
        primary=primary,
        fallback=fallback,
        fallback_enabled=True,
        system_prompt="Be concise.",
    )
    router.seed_opening_greeting("Hello student!")

    result = asyncio.run(router.generate_response("What is my status?", turn_id=2))
    assert result is not None
    assert result.text == "Fallback reply!"
    assert result.provider == "backup"
    assert result.used_fallback is True
    assert result.primary_error_category == expected_cat
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 1
    # Cases 12, 13, 14: Equivalent prompt & history, no duplicate user msg, single assistant commit
    assert primary.calls[0].system_instruction == fallback.calls[0].system_instruction == "Be concise."
    assert primary.calls[0].history == fallback.calls[0].history
    assert primary.calls[0].user_text == fallback.calls[0].user_text == "What is my status?"
    assert [m.text for m in router.history] == [
        "[Outbound post-admission call connected]",
        "Hello student!",
        "What is my status?",
        "Fallback reply!",
    ]


def test_primary_rate_limit_retries_bounded_then_falls_back() -> None:
    """Case 3: Rate limit retries up to primary_retry_limit, then falls back cleanly."""
    primary = FakeProvider(
        "gemini",
        "gemini-4-hydrogen",
        [
            LLMRateLimitError("429 #1", provider="gemini"),
            LLMRateLimitError("429 #2", provider="gemini"),
        ],
    )
    fallback = FakeProvider(
        "backup",
        "backup-mini",
        [LLMResponse(text="Recovered via fallback", provider="backup", model="backup-mini", latency_seconds=0.02)],
    )
    router = FallbackLLMRouter(
        primary=primary,
        fallback=fallback,
        fallback_enabled=True,
        primary_retry_limit=1,
        retry_base_delay_seconds=0.0,
        retry_jitter_seconds=0.0,
    )

    result = asyncio.run(router.generate_response("Hello", turn_id=3))
    assert result is not None
    assert result.used_fallback is True
    assert len(primary.calls) == 2
    assert len(fallback.calls) == 1


@pytest.mark.parametrize(
    "exc_cls",
    [LLMAuthenticationError, LLMModelNotFoundError, LLMConfigurationError],
)
def test_non_eligible_errors_do_not_retry_or_fallback(exc_cls: type[Exception]) -> None:
    """Cases 7 & 8: Auth, model-not-found, and config errors fail immediately without fallback."""
    primary = FakeProvider("gemini", "gemini-4-hydrogen", [exc_cls("bad config", provider="gemini")])  # type: ignore[call-arg]
    fallback = FakeProvider("backup", "backup-mini", [])
    router = FallbackLLMRouter(
        primary=primary,
        fallback=fallback,
        fallback_enabled=True,
        primary_retry_limit=2,
    )

    with pytest.raises(exc_cls):
        asyncio.run(router.generate_response("Hello", turn_id=4))
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 0
    assert len(router.history) == 0


def test_fallback_disabled_propagates_primary_error() -> None:
    """Case 9: When fallback is disabled, primary failure propagates and history stays clean."""
    primary = FakeProvider(
        "gemini",
        "gemini-4-hydrogen",
        [LLMServiceError("503", provider="gemini", status_code=503, retryable=False)],
    )
    fallback = FakeProvider("backup", "backup-mini", [])
    router = FallbackLLMRouter(primary=primary, fallback=fallback, fallback_enabled=False)

    with pytest.raises(LLMServiceError):
        asyncio.run(router.generate_response("Hello", turn_id=5))
    assert len(fallback.calls) == 0
    assert len(router.history) == 0


def test_fallback_enabled_but_unconfigured_raises_configuration_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 10: Enabling fallback without provider/model raises clear configuration error."""
    primary = FakeProvider("gemini", "gemini-4-hydrogen", [])
    with pytest.raises(LLMConfigurationError):
        FallbackLLMRouter(primary=primary, fallback=None, fallback_enabled=True)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "SARVAM_API_KEY=k1\nGEMINI_API_KEY=k2\nFALLBACK_LLM_ENABLED=true\n",
        encoding="utf-8",
    )
    for key in (
        "SARVAM_API_KEY",
        "GEMINI_API_KEY",
        "FALLBACK_LLM_ENABLED",
        "FALLBACK_LLM_PROVIDER",
        "FALLBACK_LLM_MODEL",
        "FALLBACK_LLM_TIMEOUT_SECONDS",
        "FALLBACK_LLM_RETRY_LIMIT",
        "FALLBACK_LLM_API_KEY",
    ):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ConfigurationError):
        load_settings(env_path=env_file, override_env=True)


def test_dual_failure_raises_controlled_error_without_history_commit() -> None:
    """Case 11: When both primary and fallback fail, controlled error is raised and history unchanged."""
    primary = FakeProvider("gemini", "gemini-4-hydrogen", [LLMTimeoutError("p timeout")])
    fallback = FakeProvider("backup", "backup-mini", [LLMTimeoutError("f timeout")])
    router = FallbackLLMRouter(primary=primary, fallback=fallback, fallback_enabled=True)

    with pytest.raises(LLMTimeoutError):
        asyncio.run(router.generate_response("Hello", turn_id=6))
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 1
    assert len(router.history) == 0


def test_cancellation_and_stale_generation_prevent_fallback() -> None:
    """Cases 15 & 16: Cancellation and stale generation prevent fallback execution and speech."""
    # 15. Cancellation from primary propagates and never invokes fallback
    primary_cancel = FakeProvider(
        "gemini", "gemini-4-hydrogen", [asyncio.CancelledError("user barge-in")]
    )
    fallback_cancel = FakeProvider("backup", "backup-mini", [])
    router_cancel = FallbackLLMRouter(
        primary=primary_cancel, fallback=fallback_cancel, fallback_enabled=True
    )
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(router_cancel.generate_response("Hello", turn_id=7))
    assert len(fallback_cancel.calls) == 0

    # 16. Stale generation mid-primary failure prevents fallback
    current_gen = [1]

    async def _slow_fail(_req: LLMRequest) -> LLMResponse:
        current_gen[0] = 2  # User barged in while primary was running
        raise LLMTimeoutError("late timeout", provider="gemini")

    primary_stale = FakeProvider("gemini", "gemini-4-hydrogen", [_slow_fail])
    fallback_stale = FakeProvider("backup", "backup-mini", [])
    router_stale = FallbackLLMRouter(
        primary=primary_stale,
        fallback=fallback_stale,
        fallback_enabled=True,
        is_generation_current=lambda gid: gid == current_gen[0],
    )
    res = asyncio.run(router_stale.generate_response("Hello", turn_id=8, generation_id=1))
    assert res is None
    assert len(fallback_stale.calls) == 0
    assert len(router_stale.history) == 0


def test_gemini_provider_compatibility_and_history_reset() -> None:
    """Cases 17, 18, 19: GeminiProvider + FallbackLLMRouter preserve seed, reset, and generate_reply."""
    class LegacyGeminiFake:
        model = "gemini-4-hydrogen"
        system_prompt = "Base prompt"

        def __init__(self) -> None:
            self._history: list[ConversationTurn] = []
            self.seeded: list[str] = []
            self.resets = 0

        def seed_opening_greeting(self, text: str, *, anchor_text: str = "") -> None:
            self.seeded.append(text)
            self._history.append(ConversationTurn(role="user", text=anchor_text))
            self._history.append(ConversationTurn(role="assistant", text=text))

        def reset_conversation_history(self) -> None:
            self._history.clear()
            self.resets += 1

        async def generate_reply(
            self, user_text: str, *, turn_id: int | None = None, system_instruction: str | None = None
        ) -> str:
            return f"Ack: {user_text}"

        async def close(self) -> None:
            return None

    legacy = LegacyGeminiFake()
    provider = GeminiProvider(legacy)
    router = FallbackLLMRouter(primary=provider, system_prompt=provider.system_prompt)
    router.seed_opening_greeting("Hello good morning!")
    assert legacy.seeded == ["Hello good morning!"]

    reply = asyncio.run(router.generate_reply("Yes", turn_id=1))
    assert reply == "Ack: Yes"
    assert len(router.history) == 4

    router.reset_conversation_history()
    assert len(router.history) == 0
    assert legacy.resets == 1


def test_main_loop_with_router_fallback_and_privacy_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 20: Full main loop speaks single fallback reply and preserves workflow privacy gate."""
    spoken: list[str] = []

    class FakeTTS:
        def __init__(self, _s: Settings) -> None:
            return None

        async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
            spoken.append(text)
            return TTSResult(
                samples=np.full(800, 300, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="hi-IN",
                duration_seconds=0.05,
            )

        async def close(self) -> None:
            return None

    class FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(duration_seconds=0.02, interrupted=False, underflow_count=0)

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    class FakeMic:
        def __init__(self, **_kw: Any) -> None:
            self.needs_resampling = False
            self.capture_sample_rate = 16000
            self.capture_channels = 1
            self.device_name = "Fake Mic"
            self.is_active = True
            self.stream_error = None
            self.closed = False
            self._q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=10)

        def resolve_device(self) -> Any:
            return SimpleNamespace(name="Fake Mic", index=0, is_default=False)

        def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
            return self._q

        def close(self) -> None:
            self.closed = True
            app_main._push_bounded(self._q, None)

    class FakeSTT:
        chunks_sent = 0
        events_received = 0

        def __init__(self, _s: Settings) -> None:
            return None

        async def connect(self) -> None:
            return None

        async def stream_audio(self, _q: object, stop_event: object = None, **_kw: object) -> None:
            while stop_event is None or not getattr(stop_event, "is_set")():
                await asyncio.sleep(0.01)

        async def receive_transcripts(self, on_event: object) -> None:
            await asyncio.sleep(0.05)
            on_event(TranscriptEvent(kind="final", text="Yes", utterance_idx=0))  # type: ignore[operator]
            await asyncio.sleep(0.20)
            on_event(TranscriptEvent(kind="final", text="Yes, I am Aarav Sharma.", utterance_idx=1))  # type: ignore[operator]
            await asyncio.sleep(0.25)
            raise asyncio.CancelledError

        async def close(self) -> None:
            return None

    monkeypatch.setattr(app_main, "SarvamTTS", FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", FakeSpeaker)
    monkeypatch.setattr(app_main, "MicrophoneInput", FakeMic)
    monkeypatch.setattr(app_main, "SarvamSTT", FakeSTT)

    primary = FakeProvider("gemini", "gemini-4-hydrogen", [LLMTimeoutError("primary down")])
    fallback = FakeProvider(
        "backup",
        "backup-mini",
        [LLMResponse(text="बधाई हो आरव जी!", provider="backup", model="backup-mini", latency_seconds=0.02)],
    )
    router = FallbackLLMRouter(primary=primary, fallback=fallback, fallback_enabled=True)

    student = StudentContext.from_dict(
        {
            "student_id": "CV-91-TEST",
            "full_name": "Aarav Sharma",
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
        }
    )
    wf = PostAdmissionWorkflow(student)
    settings = Settings(
        sarvam_api_key="k1",
        gemini_api_key="k2",
        log_dir=tmp_path / "logs",
        tts_post_playback_delay_seconds=0.0,
        vad_enabled=False,
        barge_in_enabled=False,
    )

    rc = asyncio.run(
        app_main.run_realtime_stt(
            settings,
            logging.getLogger("test_91_router"),
            workflow=wf,
            llm_router=router,
        )
    )
    assert rc == 0
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 1
    # Opening + identity prompt (no private info) + single fallback congratulations reply
    assert len(spoken) == 3
    for pre_ver in spoken[:2]:
        assert "Amity University Online" not in pre_ver
        assert "Online MBA" not in pre_ver
    assert spoken[2] == "बधाई हो आरव जी!"


@pytest.mark.parametrize(
    "bug_exc",
    [TypeError("bad argument type"), AttributeError("missing attribute")],
)
def test_unexpected_programming_errors_do_not_trigger_fallback(bug_exc: Exception) -> None:
    """Unexpected TypeError/AttributeError must not silently trigger fallback or commit history."""
    primary = FakeProvider("gemini", "gemini-4-hydrogen", [bug_exc])
    fallback = FakeProvider("backup", "backup-mini", [])
    router = FallbackLLMRouter(
        primary=primary,
        fallback=fallback,
        fallback_enabled=True,
        primary_retry_limit=2,
    )

    with pytest.raises(LLMUnexpectedError):
        asyncio.run(router.generate_response("Hello", turn_id=9))
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 0
    assert len(router.history) == 0


def test_router_and_gemini_history_stay_synchronized_after_fallback() -> None:
    """Router and wrapped Gemini client history stay synchronized after fallback without duplicate commits."""
    class StatefulGeminiFake:
        model = "gemini-4-hydrogen"
        system_prompt = "Base prompt"

        def __init__(self) -> None:
            self._history: list[ConversationTurn] = []

        def seed_opening_greeting(self, text: str, *, anchor_text: str = "") -> None:
            self._history.append(ConversationTurn(role="user", text=anchor_text))
            self._history.append(ConversationTurn(role="assistant", text=text))

        def reset_conversation_history(self) -> None:
            self._history.clear()

        async def generate_reply(
            self, user_text: str, *, turn_id: int | None = None
        ) -> str:
            raise LLMTimeoutError("primary timed out", provider="gemini")

        async def close(self) -> None:
            return None

    legacy = StatefulGeminiFake()
    primary = GeminiProvider(legacy)
    fallback = FakeProvider(
        "backup",
        "backup-mini",
        [LLMResponse(text="Fallback answer", provider="backup", model="backup-mini", latency_seconds=0.01)],
    )
    router = FallbackLLMRouter(primary=primary, fallback=fallback, fallback_enabled=True)
    router.seed_opening_greeting("Hello!")

    res = asyncio.run(router.generate_response("How are you?", turn_id=1))
    assert res is not None
    assert res.used_fallback is True
    assert [(m.role, m.text) for m in router.history] == [
        ("user", "[Outbound post-admission call connected]"),
        ("assistant", "Hello!"),
        ("user", "How are you?"),
        ("assistant", "Fallback answer"),
    ]
    assert [(t.role, t.text) for t in legacy._history] == [
        ("user", "[Outbound post-admission call connected]"),
        ("assistant", "Hello!"),
        ("user", "How are you?"),
        ("assistant", "Fallback answer"),
    ]


def test_seed_opening_greeting_signature_compatibility() -> None:
    """seed_opening_greeting adapts cleanly to legacy, keyword-accepting, and **kwargs clients."""
    # 1. Legacy client: seed_opening_greeting(self, text)
    class LegacySeedClient:
        model = "gemini-4-hydrogen"
        system_prompt = ""

        def __init__(self) -> None:
            self.calls: list[str] = []

        def seed_opening_greeting(self, text: str) -> None:
            self.calls.append(text)

    legacy_client = LegacySeedClient()
    router_legacy = FallbackLLMRouter(primary=GeminiProvider(legacy_client))
    router_legacy.seed_opening_greeting("  Hello ji!  ", anchor_text="[Anchor]")
    assert legacy_client.calls == ["Hello ji!"]
    assert [(m.role, m.text) for m in router_legacy.history] == [
        ("user", "[Anchor]"),
        ("assistant", "Hello ji!"),
    ]

    # 2. Client accepting anchor_text keyword
    class AnchorSeedClient:
        model = "gemini-4-hydrogen"
        system_prompt = ""

        def __init__(self) -> None:
            self.calls: list[tuple[str, str | None]] = []

        def seed_opening_greeting(self, text: str, *, anchor_text: str | None = None) -> None:
            self.calls.append((text, anchor_text))

    anchor_client = AnchorSeedClient()
    router_anchor = FallbackLLMRouter(primary=GeminiProvider(anchor_client))
    router_anchor.seed_opening_greeting("Namaste!", anchor_text="[Connected]")
    assert anchor_client.calls == [("Namaste!", "[Connected]")]

    # 3. Client accepting **kwargs
    class KwargsSeedClient:
        model = "gemini-4-hydrogen"
        system_prompt = ""

        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def seed_opening_greeting(self, text: str, **kwargs: Any) -> None:
            self.calls.append((text, kwargs))

    kwargs_client = KwargsSeedClient()
    router_kwargs = FallbackLLMRouter(primary=GeminiProvider(kwargs_client))
    router_kwargs.seed_opening_greeting("Good morning!", anchor_text="[Call]")
    assert kwargs_client.calls == [("Good morning!", {"anchor_text": "[Call]"})]
