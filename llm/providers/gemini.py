"""Gemini provider adapter wrapping the existing `GeminiLLM` client."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import AsyncIterator
from typing import Any

from llm.errors import (
    LLMEmptyResponseError,
    LLMMalformedResponseError,
    classify_llm_exception,
)
from llm.models import LLMRequest, LLMResponse
from services.gemini_llm import ConversationTurn, GeminiLLM


class GeminiProvider:
    """Adapter exposing `GeminiLLM` through the provider-independent `LLMProvider` contract."""

    def __init__(
        self,
        client: Any,
        *,
        provider_name: str = "gemini",
        model_name: str | None = None,
    ) -> None:
        self._client = client
        self._provider_name = provider_name
        self._model_name = model_name or getattr(client, "model", "gemini")
        self._reply_accepts_system_instruction = self._probe_param(
            getattr(client, "generate_reply", None),
            "system_instruction",
            default=True,
        )
        stream_fn = getattr(client, "generate_reply_stream", None)
        self._stream_accepts_system_instruction = self._probe_param(
            stream_fn,
            "system_instruction",
            default=True,
        )
        self._stream_accepts_commit_history = self._probe_param(
            stream_fn,
            "commit_history",
            default=True,
        )
        self._reply_accepts_timeout_seconds = self._probe_param(
            getattr(client, "generate_reply", None),
            "timeout_seconds",
            default=False,
        )
        self._stream_accepts_timeout_seconds = self._probe_param(
            stream_fn,
            "timeout_seconds",
            default=False,
        )
        self._last_usage: dict[str, int] | None = None

    @staticmethod
    def _probe_param(fn: Any, param_name: str, *, default: bool) -> bool:
        """Inspect whether `fn` accepts `param_name` or `**kwargs` once at init."""
        if not callable(fn):
            return default
        try:
            sig = inspect.signature(fn)
            return param_name in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            return default

    @property
    def provider_name(self) -> str:
        """Canonical provider identifier."""
        return self._provider_name

    @property
    def model_name(self) -> str:
        """Configured Gemini model identifier."""
        return self._model_name

    @property
    def system_prompt(self) -> str:
        """Return base system prompt from the wrapped Gemini client, if available."""
        return str(getattr(self._client, "system_prompt", "") or "")

    @property
    def client(self) -> Any:
        """Underlying `GeminiLLM` (or test fake) instance."""
        return self._client

    @property
    def last_usage(self) -> dict[str, int] | None:
        """Token usage captured from the most recent completed call."""
        return dict(self._last_usage) if self._last_usage is not None else None

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute one turn against the wrapped `GeminiLLM` without corrupting its history on error."""
        self._last_usage = None
        started_at = time.perf_counter()
        has_real_history = isinstance(getattr(self._client, "_history", None), list)
        prior_history: list[Any] | None = None
        if has_real_history:
            prior_history = list(self._client._history)
            self._client._history = [
                ConversationTurn(role=msg.role, text=msg.text)
                for msg in request.history
            ]

        try:
            kwargs: dict[str, Any] = {"turn_id": request.turn_id}
            if self._reply_accepts_system_instruction and request.system_instruction:
                kwargs["system_instruction"] = request.system_instruction
            if (
                self._reply_accepts_timeout_seconds
                and request.timeout_seconds is not None
                and request.timeout_seconds > 0
            ):
                kwargs["timeout_seconds"] = request.timeout_seconds

            coro = self._client.generate_reply(
                request.user_text,
                **kwargs,
            )
            if request.timeout_seconds is not None and request.timeout_seconds > 0:
                raw_reply = await asyncio.wait_for(coro, timeout=request.timeout_seconds + 2.5)
            else:
                raw_reply = await coro
        except asyncio.CancelledError:
            if prior_history is not None:
                self._client._history = prior_history
            raise
        except Exception as exc:
            if prior_history is not None:
                self._client._history = prior_history
            raise classify_llm_exception(exc, provider=self._provider_name) from exc

        latency_s = time.perf_counter() - started_at
        if raw_reply is None:
            if prior_history is not None:
                self._client._history = prior_history
            raise LLMEmptyResponseError(
                "Gemini provider returned no response text.",
                provider=self._provider_name,
            )
        if not isinstance(raw_reply, str):
            if prior_history is not None:
                self._client._history = prior_history
            raise LLMMalformedResponseError(
                f"Gemini provider returned non-string payload ({type(raw_reply).__name__}).",
                provider=self._provider_name,
            )
        cleaned = raw_reply.strip()
        if not cleaned:
            if prior_history is not None:
                self._client._history = prior_history
            raise LLMEmptyResponseError(
                "Gemini provider returned empty whitespace text.",
                provider=self._provider_name,
            )

        raw_usage = getattr(self._client, "last_usage", None)
        self._last_usage = dict(raw_usage) if isinstance(raw_usage, dict) else None
        resp_meta: dict[str, Any] = {"turn_id": request.turn_id}
        if self._last_usage is not None:
            resp_meta["usage"] = dict(self._last_usage)

        return LLMResponse(
            text=cleaned,
            provider=self._provider_name,
            model=self._model_name,
            latency_seconds=latency_s,
            metadata=resp_meta,
        )

    async def generate_stream(
        self,
        request: LLMRequest,
        *,
        commit_history: bool = False,
    ) -> AsyncIterator[str]:
        """Stream text deltas from the wrapped `GeminiLLM` without corrupting history."""
        self._last_usage = None
        stream_fn = getattr(self._client, "generate_reply_stream", None)
        if not callable(stream_fn):
            response = await self.generate(request)
            if response.text:
                yield response.text
            return

        has_real_history = isinstance(getattr(self._client, "_history", None), list)
        prior_history: list[Any] | None = None
        if has_real_history:
            prior_history = list(self._client._history)
            self._client._history = [
                ConversationTurn(role=msg.role, text=msg.text)
                for msg in request.history
            ]

        stream_gen: Any = None
        try:
            kwargs: dict[str, Any] = {"turn_id": request.turn_id}
            if self._stream_accepts_system_instruction and request.system_instruction:
                kwargs["system_instruction"] = request.system_instruction
            if self._stream_accepts_commit_history:
                kwargs["commit_history"] = commit_history
            if (
                self._stream_accepts_timeout_seconds
                and request.timeout_seconds is not None
                and request.timeout_seconds > 0
            ):
                kwargs["timeout_seconds"] = request.timeout_seconds

            stream_gen = stream_fn(request.user_text, **kwargs)
            timeout_s = (
                float(request.timeout_seconds)
                if request.timeout_seconds is not None and request.timeout_seconds > 0
                else None
            )
            if timeout_s is not None:
                async with asyncio.timeout(timeout_s + 2.5):
                    stream_iter = stream_gen.__aiter__()
                    first_timeout_applied = False
                    while True:
                        try:
                            if not first_timeout_applied:
                                first_timeout_applied = True
                                chunk = await asyncio.wait_for(
                                    stream_iter.__anext__(), timeout=timeout_s
                                )
                            else:
                                chunk = await stream_iter.__anext__()
                        except StopAsyncIteration:
                            break
                        if isinstance(chunk, str) and chunk:
                            yield chunk
            else:
                async for chunk in stream_gen:
                    if isinstance(chunk, str) and chunk:
                        yield chunk
            raw_usage = getattr(self._client, "last_usage", None)
            self._last_usage = dict(raw_usage) if isinstance(raw_usage, dict) else None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise classify_llm_exception(exc, provider=self._provider_name) from exc
        finally:
            if stream_gen is not None:
                try:
                    if inspect.isasyncgen(stream_gen):
                        if inspect.getasyncgenstate(stream_gen) in (
                            inspect.AGEN_CREATED,
                            inspect.AGEN_SUSPENDED,
                        ):
                            await stream_gen.aclose()
                    else:
                        aclose_fn = getattr(stream_gen, "aclose", None)
                        if callable(aclose_fn):
                            await aclose_fn()
                except Exception:  # noqa: BLE001
                    pass
            if prior_history is not None and not commit_history:
                self._client._history = prior_history

    async def close(self) -> None:
        """Close the wrapped Gemini client."""
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            await close_fn()
