"""Anthropic Messages API async HTTP LLM provider with SSE streaming."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx

from llm.errors import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMEmptyResponseError,
    LLMMalformedResponseError,
    LLMModelNotFoundError,
    LLMNetworkError,
    LLMRateLimitError,
    LLMServiceError,
    LLMTimeoutError,
)
from llm.models import LLMRequest, LLMResponse

DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_ANTHROPIC_MAX_TOKENS = 1024


def _classify_anthropic_status(status_code: int, detail: str) -> Exception:
    if status_code in (401, 403):
        return LLMAuthenticationError(
            f"anthropic authentication failed (HTTP {status_code}): {detail}",
            provider="anthropic",
            status_code=status_code,
        )
    if status_code == 404:
        return LLMModelNotFoundError(
            f"anthropic model or endpoint not found (HTTP 404): {detail}",
            provider="anthropic",
            status_code=status_code,
        )
    if status_code == 429:
        return LLMRateLimitError(
            f"anthropic rate limit exceeded (HTTP 429): {detail}",
            provider="anthropic",
            status_code=status_code,
        )
    if status_code >= 500 or status_code in (408, 529):
        return LLMServiceError(
            f"anthropic service error (HTTP {status_code}): {detail}",
            provider="anthropic",
            status_code=status_code,
            retryable=True,
        )
    return LLMServiceError(
        f"anthropic request rejected (HTTP {status_code}): {detail}",
        provider="anthropic",
        status_code=status_code,
        retryable=False,
    )


def _extract_anthropic_usage(usage_obj: Any, *, existing: dict[str, int] | None = None) -> dict[str, int] | None:
    if not isinstance(usage_obj, dict):
        return existing
    merged = dict(existing) if existing else {}
    in_tok = usage_obj.get("input_tokens")
    out_tok = usage_obj.get("output_tokens")
    if isinstance(in_tok, int) and not isinstance(in_tok, bool) and in_tok >= 0:
        merged["input_tokens"] = in_tok
    if isinstance(out_tok, int) and not isinstance(out_tok, bool) and out_tok >= 0:
        merged["output_tokens"] = out_tok
    if "input_tokens" in merged and "output_tokens" in merged:
        merged["total_tokens"] = merged["input_tokens"] + merged["output_tokens"]
    return merged or None


class AnthropicProvider:
    """Async Anthropic Messages API adapter implementing `LLMProvider` + streaming."""

    def __init__(
        self,
        *,
        model_name: str,
        api_key: str,
        base_url: str = "",
        timeout_seconds: float = 30.0,
        max_output_tokens: int | None = None,
        anthropic_version: str = DEFAULT_ANTHROPIC_VERSION,
        client_factory: Callable[[float], httpx.AsyncClient] | None = None,
    ) -> None:
        cleaned_model = (model_name or "").strip()
        cleaned_key = (api_key or "").strip()
        if not cleaned_model:
            raise LLMConfigurationError(
                "Model name is required for provider 'anthropic'.",
                provider="anthropic",
            )
        if not cleaned_key:
            raise LLMConfigurationError(
                "API key is required for provider 'anthropic'.",
                provider="anthropic",
            )
        self._provider_name = "anthropic"
        self._model_name = cleaned_model
        self._api_key = cleaned_key
        self._base_url = (base_url or "").strip().rstrip("/") or DEFAULT_ANTHROPIC_BASE_URL
        self._timeout_seconds = max(0.5, float(timeout_seconds))
        self._max_output_tokens = (
            max_output_tokens
            if isinstance(max_output_tokens, int) and max_output_tokens > 0
            else DEFAULT_ANTHROPIC_MAX_TOKENS
        )
        self._anthropic_version = anthropic_version
        self._client_factory = client_factory or (
            lambda timeout: httpx.AsyncClient(timeout=timeout)
        )
        self._client: httpx.AsyncClient | None = None
        self._last_usage: dict[str, int] | None = None
        self._last_timing: dict[str, float | None] | None = None

    @property
    def provider_name(self) -> str:
        """Canonical provider identifier."""
        return self._provider_name

    @property
    def model_name(self) -> str:
        """Configured Anthropic model identifier."""
        return self._model_name

    @property
    def last_usage(self) -> dict[str, int] | None:
        """Token usage captured from the most recent completed call."""
        return dict(self._last_usage) if self._last_usage is not None else None

    @property
    def last_timing(self) -> dict[str, float | None] | None:
        """Sub-stage timestamps captured from the most recent request."""
        return dict(self._last_timing) if self._last_timing is not None else None

    def _get_client(self, timeout_seconds: float) -> httpx.AsyncClient:
        if self._client is None or getattr(self._client, "is_closed", False):
            self._client = self._client_factory(timeout_seconds)
        return self._client

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._api_key,
            "anthropic-version": self._anthropic_version,
            "Content-Type": "application/json",
        }

    def _build_payload(self, request: LLMRequest, *, stream: bool) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        for turn in request.history:
            if turn.text:
                messages.append({"role": turn.role, "content": turn.text})
        messages.append({"role": "user", "content": request.user_text})

        payload: dict[str, Any] = {
            "model": self._model_name,
            "max_tokens": self._max_output_tokens,
            "messages": messages,
            "stream": stream,
        }
        if request.system_instruction and request.system_instruction.strip():
            payload["system"] = request.system_instruction.strip()
        return payload

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute one non-streaming Anthropic Messages request."""
        self._last_usage = None
        self._last_timing = None
        timeout_s = float(
            request.timeout_seconds
            if request.timeout_seconds is not None and request.timeout_seconds > 0
            else self._timeout_seconds
        )
        client = self._get_client(timeout_s)
        started_at = time.perf_counter()
        url = f"{self._base_url}/messages"
        try:
            async with asyncio.timeout(timeout_s + 1.0):
                response = await client.post(
                    url,
                    headers=self._headers(),
                    json=self._build_payload(request, stream=False),
                    timeout=timeout_s,
                )
        except asyncio.CancelledError:
            raise
        except (httpx.TimeoutException, asyncio.TimeoutError, TimeoutError) as exc:
            raise LLMTimeoutError(
                f"anthropic request timed out after {timeout_s:.1f}s.",
                provider="anthropic",
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMNetworkError(
                f"anthropic HTTP transport error: {exc}",
                provider="anthropic",
            ) from exc

        self._last_timing = {
            "t_llm_http_headers": time.perf_counter(),
            "t_llm_first_sse": None,
        }

        if response.status_code >= 400:
            raise _classify_anthropic_status(
                response.status_code,
                response.text[:300],
            )

        try:
            data = response.json()
        except Exception as exc:  # noqa: BLE001
            raise LLMMalformedResponseError(
                f"anthropic returned invalid JSON: {exc}",
                provider="anthropic",
            ) from exc

        usage = _extract_anthropic_usage(data.get("usage") if isinstance(data, dict) else None)
        self._last_usage = usage

        blocks = data.get("content") if isinstance(data, dict) else None
        text_parts: list[str] = []
        if isinstance(blocks, list):
            for block in blocks:
                if isinstance(block, dict) and block.get("type") == "text":
                    txt = block.get("text")
                    if isinstance(txt, str) and txt:
                        text_parts.append(txt)
        content = "".join(text_parts).strip()
        if not content:
            raise LLMEmptyResponseError(
                "anthropic returned empty assistant content.",
                provider="anthropic",
            )

        latency_s = time.perf_counter() - started_at
        metadata: dict[str, Any] = {"turn_id": request.turn_id, "timing": dict(self._last_timing)}
        if usage is not None:
            metadata["usage"] = usage
        return LLMResponse(
            text=content,
            provider="anthropic",
            model=self._model_name,
            latency_seconds=latency_s,
            metadata=metadata,
        )

    async def generate_stream(
        self,
        request: LLMRequest,
        *,
        commit_history: bool = False,
    ) -> AsyncIterator[str]:
        """Stream SSE text deltas from Anthropic `/v1/messages`."""
        del commit_history
        self._last_usage = None
        self._last_timing = None
        timeout_s = float(
            request.timeout_seconds
            if request.timeout_seconds is not None and request.timeout_seconds > 0
            else self._timeout_seconds
        )
        client = self._get_client(timeout_s)
        url = f"{self._base_url}/messages"
        yielded_any = False
        t_headers: float | None = None
        t_first_sse: float | None = None

        try:
            async with asyncio.timeout(timeout_s + 2.0):
                async with client.stream(
                    "POST",
                    url,
                    headers=self._headers(),
                    json=self._build_payload(request, stream=True),
                    timeout=timeout_s,
                ) as response:
                    t_headers = time.perf_counter()
                    self._last_timing = {
                        "t_llm_http_headers": t_headers,
                        "t_llm_first_sse": None,
                    }
                    if response.status_code >= 400:
                        body = await response.aread()
                        raise _classify_anthropic_status(
                            response.status_code,
                            body.decode("utf-8", errors="replace")[:300],
                        )
                    async for raw_line in response.aiter_lines():
                        line = raw_line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        payload_str = line[5:].strip()
                        if payload_str == "[DONE]":
                            break
                        if t_first_sse is None:
                            t_first_sse = time.perf_counter()
                            self._last_timing = {
                                "t_llm_http_headers": t_headers,
                                "t_llm_first_sse": t_first_sse,
                            }
                        try:
                            event_obj = json.loads(payload_str)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(event_obj, dict):
                            continue
                        ev_type = event_obj.get("type")
                        if ev_type == "error":
                            err = event_obj.get("error") or {}
                            msg = str(err.get("message") or "Anthropic stream error")
                            raise LLMServiceError(msg, provider="anthropic", retryable=True)
                        if ev_type == "message_start":
                            msg_obj = event_obj.get("message") or {}
                            self._last_usage = _extract_anthropic_usage(
                                msg_obj.get("usage"),
                                existing=self._last_usage,
                            )
                        elif ev_type == "message_delta":
                            self._last_usage = _extract_anthropic_usage(
                                event_obj.get("usage"),
                                existing=self._last_usage,
                            )
                        elif ev_type == "content_block_delta":
                            delta = event_obj.get("delta") or {}
                            if isinstance(delta, dict) and delta.get("type") == "text_delta":
                                text = delta.get("text")
                                if isinstance(text, str) and text:
                                    yielded_any = True
                                    yield text
        except asyncio.CancelledError:
            raise
        except (httpx.TimeoutException, asyncio.TimeoutError, TimeoutError) as exc:
            raise LLMTimeoutError(
                f"anthropic stream timed out after {timeout_s:.1f}s.",
                provider="anthropic",
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMNetworkError(
                f"anthropic stream HTTP error: {exc}",
                provider="anthropic",
            ) from exc

        if not yielded_any:
            raise LLMEmptyResponseError(
                "anthropic stream yielded no text.",
                provider="anthropic",
            )

    async def prewarm(self) -> bool:
        """Warm TCP/TLS connection pool to Anthropic endpoint without burning tokens."""
        client = self._get_client(self._timeout_seconds)
        try:
            await asyncio.wait_for(
                client.head(f"{self._base_url}/models", timeout=2.5),
                timeout=3.0,
            )
            return True
        except Exception:  # noqa: BLE001
            return False

    async def close(self) -> None:
        """Close underlying async HTTP transport if initialized."""
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:  # noqa: BLE001
                pass
            self._client = None
