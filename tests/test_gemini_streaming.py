"""Offline unit tests for GeminiLLM.generate_reply_stream() using mocked SSE streams."""

from __future__ import annotations

import asyncio
import warnings
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from config.settings import Settings
from services.gemini_llm import (
    GeminiEmptyResponseError,
    GeminiLLM,
    GeminiServiceError,
)


def _make_settings(tmp_path: Path, *, max_history_turns: int = 10) -> Settings:
    prompt_file = tmp_path / "sara_system_prompt.txt"
    if not prompt_file.exists():
        prompt_file.write_text(
            "You are Sara, a helpful assistant for College Vidya.",
            encoding="utf-8",
        )
    return Settings(
        sarvam_api_key="test-sarvam-secret",
        gemini_api_key="test-gemini-secret",
        gemini_model="gemini-4-hydrogen",
        gemini_timeout_seconds=10.0,
        gemini_max_history_turns=max_history_turns,
        sara_system_prompt_path=prompt_file,
        log_dir=tmp_path,
    )


def _sse_created() -> SimpleNamespace:
    return SimpleNamespace(event_type="interaction.created", interaction=SimpleNamespace(status="in_progress"))


def _sse_step_start(index: int = 0) -> SimpleNamespace:
    return SimpleNamespace(event_type="step.start", index=index)


def _sse_text_delta(text: str, index: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        event_type="step.delta",
        index=index,
        delta=SimpleNamespace(type="text", text=text),
    )


def _sse_non_text_delta(delta_type: str = "thought_summary", index: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        event_type="step.delta",
        index=index,
        delta=SimpleNamespace(type=delta_type, summary="internal thought"),
    )


def _sse_step_stop(index: int = 0) -> SimpleNamespace:
    return SimpleNamespace(event_type="step.stop", index=index)


def _sse_completed(status: str = "completed") -> SimpleNamespace:
    return SimpleNamespace(
        event_type="interaction.completed",
        interaction=SimpleNamespace(status=status),
    )


def _sse_error(message: str = "Upstream stream failure") -> SimpleNamespace:
    return SimpleNamespace(
        event_type="error",
        error=SimpleNamespace(message=message),
    )


class _FakeAsyncSSEStream:
    """Mocked AsyncStream[InteractionSSEEvent] supporting async iteration and aclose()."""

    def __init__(
        self,
        events: list[Any],
        *,
        delay_per_event_s: float = 0.0,
    ) -> None:
        self._events = list(events)
        self._delay = delay_per_event_s
        self._idx = 0
        self.closed = False

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if self._idx >= len(self._events):
            raise StopAsyncIteration
        item = self._events[self._idx]
        self._idx += 1
        if isinstance(item, BaseException):
            raise item
        return item

    async def aclose(self) -> None:
        self.closed = True


class _FakeInteractionsResource:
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
        self.interactions_resource = _FakeInteractionsResource(responses)
        self.aio = SimpleNamespace(interactions=self.interactions_resource)

    def close(self) -> None:
        pass


def test_stream_multiple_chunks_empty_and_non_text_events(tmp_path: Path) -> None:
    """Streams text deltas while ignoring empty chunks and non-text SSE events."""
    stream = _FakeAsyncSSEStream(
        [
            _sse_created(),
            _sse_step_start(0),
            _sse_non_text_delta("thought_summary"),
            _sse_text_delta("Hello! "),
            _sse_text_delta(""),  # empty chunk ignored
            SimpleNamespace(event_type="UNKNOWN"),
            _sse_text_delta("Your admission "),
            _sse_non_text_delta("thought_signature"),
            _sse_text_delta("is confirmed."),
            _sse_step_stop(0),
            _sse_completed("completed"),
        ]
    )
    fake_client = _FakeClient([stream])
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    async def run() -> list[str]:
        return [c async for c in llm.generate_reply_stream("Check status")]

    chunks = asyncio.run(run())
    assert chunks == ["Hello! ", "Your admission ", "is confirmed."]
    assert stream.closed is True

    call = fake_client.interactions_resource.calls[0]
    assert call["stream"] is True
    assert call["store"] is False
    assert len(llm.history) == 2
    assert llm.history[0].role == "user"
    assert llm.history[0].text == "Check status"
    assert llm.history[1].role == "assistant"
    assert llm.history[1].text == "Hello! Your admission is confirmed."


def test_stream_handles_single_and_multiple_continuation_hops(tmp_path: Path) -> None:
    """Does not stop on `requires_continuation` events across multiple hops."""
    stream = _FakeAsyncSSEStream(
        [
            _sse_created(),
            _sse_text_delta("Part one. "),
            _sse_completed("requires_continuation"),
            _sse_created(),
            _sse_text_delta("Part two. "),
            _sse_completed("requires_continuation"),
            _sse_created(),
            _sse_text_delta("Part three."),
            _sse_completed("completed"),
        ]
    )
    fake_client = _FakeClient([stream])
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    async def run() -> list[str]:
        return [c async for c in llm.generate_reply_stream("Explain process")]

    chunks = asyncio.run(run())
    assert chunks == ["Part one. ", "Part two. ", "Part three."]
    assert len(llm.history) == 2
    assert llm.history[1].text == "Part one. Part two. Part three."


def test_stream_provider_error_event_raises_and_skips_history(tmp_path: Path) -> None:
    """Provider error event mid-stream raises GeminiServiceError without committing history."""
    stream = _FakeAsyncSSEStream(
        [
            _sse_created(),
            _sse_text_delta("Partial text "),
            _sse_error("Upstream model overload"),
        ]
    )
    fake_client = _FakeClient([stream])
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    collected: list[str] = []

    async def run() -> None:
        async for chunk in llm.generate_reply_stream("Hello"):
            collected.append(chunk)

    with pytest.raises(GeminiServiceError, match="Upstream model overload"):
        asyncio.run(run())

    assert collected == ["Partial text "]
    assert len(llm.history) == 0
    assert stream.closed is True
    assert not llm._request_lock.locked()  # noqa: SLF001


def test_stream_failed_status_raises_and_skips_history(tmp_path: Path) -> None:
    """`interaction.completed` with `status='failed'` raises and does not commit history."""
    stream = _FakeAsyncSSEStream(
        [
            _sse_text_delta("Halfway "),
            _sse_completed("failed"),
        ]
    )
    fake_client = _FakeClient([stream])
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    async def run() -> None:
        async for _chunk in llm.generate_reply_stream("Hello"):
            pass

    with pytest.raises(GeminiServiceError, match="failed"):
        asyncio.run(run())

    assert len(llm.history) == 0
    assert not llm._request_lock.locked()  # noqa: SLF001


def test_stream_empty_completion_raises_and_skips_history(tmp_path: Path) -> None:
    """Stream yielding no text raises GeminiEmptyResponseError without committing history."""
    stream = _FakeAsyncSSEStream([_sse_created(), _sse_completed("completed")])
    fake_client = _FakeClient([stream])
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    async def run() -> None:
        async for _chunk in llm.generate_reply_stream("Hello"):
            pass

    with pytest.raises(GeminiEmptyResponseError):
        asyncio.run(run())

    assert len(llm.history) == 0


def test_stream_cancellation_releases_lock_and_never_commits_partial_history(
    tmp_path: Path,
) -> None:
    """Cancelling mid-stream closes the stream, releases `_request_lock`, and skips history."""
    slow_stream = _FakeAsyncSSEStream(
        [
            _sse_text_delta("First chunk. "),
            _sse_text_delta("Second chunk. "),
            _sse_completed("completed"),
        ],
        delay_per_event_s=0.05,
    )
    next_stream = _FakeAsyncSSEStream(
        [
            _sse_text_delta("Recovered cleanly."),
            _sse_completed("completed"),
        ]
    )
    fake_client = _FakeClient([slow_stream, next_stream])
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    async def exercise() -> list[str]:
        got_first = asyncio.Event()
        received: list[str] = []

        async def consume() -> None:
            async for chunk in llm.generate_reply_stream("First turn"):
                received.append(chunk)
                got_first.set()

        task = asyncio.create_task(consume())
        await got_first.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert received == ["First chunk. "]
        assert slow_stream.closed is True
        assert not llm._request_lock.locked()  # noqa: SLF001
        assert len(llm.history) == 0

        # Subsequent stream must acquire lock cleanly and have no polluted history.
        return [c async for c in llm.generate_reply_stream("Second turn")]

    second_chunks = asyncio.run(exercise())
    assert second_chunks == ["Recovered cleanly."]
    assert len(llm.history) == 2
    assert llm.history[0].text == "Second turn"
    assert llm.history[1].text == "Recovered cleanly."


def test_stream_no_duplicate_history_and_non_streaming_compat(tmp_path: Path) -> None:
    """Streaming and non-streaming `generate_reply()` interoperate without duplicate history."""
    stream = _FakeAsyncSSEStream(
        [_sse_text_delta("Streamed reply."), _sse_completed("completed")]
    )
    non_stream_resp = SimpleNamespace(
        status="completed", output_text="Non-streamed reply.", errors=None
    )
    fake_client = _FakeClient([stream, non_stream_resp])
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    async def exercise() -> None:
        chunks = [c async for c in llm.generate_reply_stream("Turn 1")]
        assert chunks == ["Streamed reply."]
        reply = await llm.generate_reply("Turn 2")
        assert reply == "Non-streamed reply."

    asyncio.run(exercise())
    assert len(llm.history) == 4
    assert [(t.role, t.text) for t in llm.history] == [
        ("user", "Turn 1"),
        ("assistant", "Streamed reply."),
        ("user", "Turn 2"),
        ("assistant", "Non-streamed reply."),
    ]


class _AsyncCloseOnlyStream:
    """Mocked SDK stream exposing `async def close()` (no `aclose()`), like google-genai."""

    def __init__(self, events: list[Any], *, delay_s: float = 0.0) -> None:
        self._events = list(events)
        self._delay_s = delay_s
        self._idx = 0
        self.close_awaited = False

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        if self._idx >= len(self._events):
            raise StopAsyncIteration
        item = self._events[self._idx]
        self._idx += 1
        return item

    async def close(self) -> None:
        await asyncio.sleep(0)
        self.close_awaited = True


class _SyncCloseOnlyStream:
    """Mocked stream exposing synchronous `def close()` (no `aclose()`)."""

    def __init__(self, events: list[Any]) -> None:
        self._events = list(events)
        self._idx = 0
        self.close_called = False

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        if self._idx >= len(self._events):
            raise StopAsyncIteration
        item = self._events[self._idx]
        self._idx += 1
        return item

    def close(self) -> None:
        self.close_called = True


def test_stream_awaits_async_close_method_without_runtime_warning(tmp_path: Path) -> None:
    """Async `.close()` on SDK stream is awaited with zero unawaited-coroutine warnings."""
    stream = _AsyncCloseOnlyStream(
        [_sse_text_delta("Hello!"), _sse_completed("completed")]
    )
    fake_client = _FakeClient([stream])
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    async def run() -> list[str]:
        return [c async for c in llm.generate_reply_stream("Hi")]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        chunks = asyncio.run(run())

    assert chunks == ["Hello!"]
    assert stream.close_awaited is True
    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []


def test_stream_preserves_sync_close_method_compatibility(tmp_path: Path) -> None:
    """Synchronous `.close()` on a stream remains supported without error."""
    stream = _SyncCloseOnlyStream(
        [_sse_text_delta("Sync close ok."), _sse_completed("completed")]
    )
    fake_client = _FakeClient([stream])
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    async def run() -> list[str]:
        return [c async for c in llm.generate_reply_stream("Hi")]

    chunks = asyncio.run(run())
    assert chunks == ["Sync close ok."]
    assert stream.close_called is True


def test_stream_cancellation_while_suspended_in_async_generator(tmp_path: Path) -> None:
    """Cancelling while an underlying async-generator stream is suspended avoids concurrent aclose."""
    async def _raw_async_gen() -> AsyncIterator[Any]:
        yield _sse_text_delta("First ")
        await asyncio.sleep(0.2)
        yield _sse_text_delta("Second")
        yield _sse_completed("completed")

    fake_client = _FakeClient([_raw_async_gen()])
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)

    async def exercise() -> None:
        got_first = asyncio.Event()
        received: list[str] = []

        async def consume() -> None:
            async for chunk in llm.generate_reply_stream("Cancel test"):
                received.append(chunk)
                got_first.set()

        task = asyncio.create_task(consume())
        await got_first.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert received == ["First "]
        assert not llm._request_lock.locked()  # noqa: SLF001
        assert len(llm.history) == 0

    asyncio.run(exercise())


def test_nested_cleanup_across_provider_router_and_conversation_engine(
    tmp_path: Path,
) -> None:
    """Cancelling nested stream_llm_deltas -> router -> provider -> GeminiLLM raises no aclose RuntimeError."""
    from engine.conversation_engine import ConversationEngine
    from llm import FallbackLLMRouter, GeminiProvider

    slow_stream = _AsyncCloseOnlyStream(
        [
            _sse_text_delta("Part 1. "),
            _sse_text_delta("Part 2."),
            _sse_completed("completed"),
        ],
        delay_s=0.05,
    )
    recovery_stream = _AsyncCloseOnlyStream(
        [_sse_text_delta("Clean recovery."), _sse_completed("completed")]
    )
    fake_client = _FakeClient([slow_stream, recovery_stream])
    llm = GeminiLLM(_make_settings(tmp_path), client_factory=lambda _k: fake_client)
    provider = GeminiProvider(llm)
    router = FallbackLLMRouter(primary=provider, system_prompt="Be helpful.")
    engine = ConversationEngine(router)

    async def exercise() -> list[str]:
        prepared = engine.prepare_turn("Turn 1")
        got_first = asyncio.Event()
        seen: list[str] = []

        async def consume() -> None:
            async for delta in engine.stream_llm_deltas(
                prepared, turn_id=1, generation_id=0
            ):
                seen.append(delta)
                got_first.set()

        task = asyncio.create_task(consume())
        await got_first.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert seen == ["Part 1. "]
        assert slow_stream.close_awaited is True
        assert len(router.history) == 0
        assert len(llm.history) == 0

        # Subsequent turn must work cleanly with no lock stuck.
        prepared_2 = engine.prepare_turn("Turn 2")
        return [
            c
            async for c in engine.stream_llm_deltas(
                prepared_2, turn_id=2, generation_id=1
            )
        ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        recovered = asyncio.run(exercise())

    assert recovered == ["Clean recovery."]
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []


def test_provider_cleanup_skips_aclose_when_inner_generator_already_closed(
    tmp_path: Path,
) -> None:
    """Provider `generate_stream` handles an already-closed inner async generator without error."""
    from llm import GeminiProvider, LLMRequest

    class _AlreadyClosedClient:
        _history: list[Any] = []

        async def generate_reply_stream(self, *_a: Any, **_kw: Any) -> AsyncIterator[str]:
            yield "Done."

    provider = GeminiProvider(_AlreadyClosedClient())

    async def run() -> list[str]:
        req = LLMRequest(user_text="Hi", system_instruction="Be helpful.")
        return [c async for c in provider.generate_stream(req)]

    assert asyncio.run(run()) == ["Done."]
