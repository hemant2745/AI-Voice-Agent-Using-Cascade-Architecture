"""OpenAI-compatible async HTTP LLM provider (OpenAI, Groq, and compatible endpoints)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Mapping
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

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GNANI_LLM_BASE_URL = "https://api.vachana.ai/v1"

_DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": DEFAULT_OPENAI_BASE_URL,
    "groq": DEFAULT_GROQ_BASE_URL,
    "gnani": DEFAULT_GNANI_LLM_BASE_URL,
}


def resolve_openai_compat_base_url(provider_name: str, base_url: str = "") -> str:
    """Resolve and validate API base URL for an OpenAI-compatible provider."""
    cleaned_url = (base_url or "").strip().rstrip("/")
    if cleaned_url:
        return cleaned_url
    key = (provider_name or "").strip().lower()
    if key in _DEFAULT_BASE_URLS:
        return _DEFAULT_BASE_URLS[key]
    raise LLMConfigurationError(
        f"Provider '{provider_name}' requires FALLBACK_LLM_BASE_URL to be configured.",
        provider=provider_name,
    )


def _extract_openai_usage(payload: Any) -> dict[str, int] | None:
    if not isinstance(payload, dict):
        return None
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    prompt_tok = usage.get("prompt_tokens")
    comp_tok = usage.get("completion_tokens")
    total_tok = usage.get("total_tokens")
    result: dict[str, int] = {}
    if isinstance(prompt_tok, int) and not isinstance(prompt_tok, bool) and prompt_tok >= 0:
        result["input_tokens"] = prompt_tok
    if isinstance(comp_tok, int) and not isinstance(comp_tok, bool) and comp_tok >= 0:
        result["output_tokens"] = comp_tok
    if isinstance(total_tok, int) and not isinstance(total_tok, bool) and total_tok >= 0:
        result["total_tokens"] = total_tok
    elif "input_tokens" in result and "output_tokens" in result:
        result["total_tokens"] = result["input_tokens"] + result["output_tokens"]
    return result or None


def _classify_http_status(status_code: int, detail: str, *, provider: str) -> Exception:
    if status_code in (401, 403):
        return LLMAuthenticationError(
            f"{provider} authentication failed (HTTP {status_code}): {detail}",
            provider=provider,
            status_code=status_code,
        )
    if status_code == 404:
        return LLMModelNotFoundError(
            f"{provider} model or endpoint not found (HTTP 404): {detail}",
            provider=provider,
            status_code=status_code,
        )
    if status_code == 429:
        return LLMRateLimitError(
            f"{provider} rate limit exceeded (HTTP 429): {detail}",
            provider=provider,
            status_code=status_code,
        )
    if status_code >= 500 or status_code == 408:
        return LLMServiceError(
            f"{provider} service error (HTTP {status_code}): {detail}",
            provider=provider,
            status_code=status_code,
            retryable=True,
        )
    return LLMServiceError(
        f"{provider} request rejected (HTTP {status_code}): {detail}",
        provider=provider,
        status_code=status_code,
        retryable=False,
    )


class OpenAICompatibleProvider:
    """Async Chat Completions adapter supporting OpenAI, Groq, and compatible APIs."""

    def __init__(
        self,
        *,
        provider_name: str,
        model_name: str,
        api_key: str,
        base_url: str = "",
        timeout_seconds: float = 30.0,
        max_output_tokens: int | None = None,
        extra_headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        include_stream_usage: bool | None = None,
        client_factory: Callable[[float], httpx.AsyncClient] | None = None,
    ) -> None:
        cleaned_provider = (provider_name or "").strip().lower()
        cleaned_model = (model_name or "").strip()
        cleaned_key = (api_key or "").strip()
        if not cleaned_provider:
            raise LLMConfigurationError("Fallback provider name must not be empty.")
        if not cleaned_model:
            raise LLMConfigurationError(
                f"Fallback model name is required for provider '{cleaned_provider}'.",
                provider=cleaned_provider,
            )
        if not cleaned_key:
            raise LLMConfigurationError(
                f"FALLBACK_LLM_API_KEY is required for provider '{cleaned_provider}'.",
                provider=cleaned_provider,
            )

        self._provider_name = cleaned_provider
        self._model_name = cleaned_model
        self._api_key = cleaned_key
        self._base_url = resolve_openai_compat_base_url(cleaned_provider, base_url)
        self._timeout_seconds = max(0.5, float(timeout_seconds))
        self._max_output_tokens = max_output_tokens
        self._extra_headers = dict(extra_headers) if extra_headers else {}
        self._extra_body = dict(extra_body) if extra_body else {}
        self._include_stream_usage = (
            bool(include_stream_usage)
            if include_stream_usage is not None
            else (cleaned_provider in ("openai", "groq"))
        )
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
        """Configured model identifier."""
        return self._model_name

    @property
    def last_usage(self) -> dict[str, int] | None:
        """Token usage captured from the most recent completed request."""
        return dict(self._last_usage) if self._last_usage is not None else None

    @property
    def last_timing(self) -> dict[str, float | None] | None:
        """Sub-stage timestamps captured from the most recent request."""
        return dict(self._last_timing) if self._last_timing is not None else None

    def _get_client(self, timeout_seconds: float) -> httpx.AsyncClient:
        if self._client is None or getattr(self._client, "is_closed", False):
            self._client = self._client_factory(timeout_seconds)
        return self._client

    def _build_payload(self, request: LLMRequest, *, stream: bool) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if request.system_instruction and request.system_instruction.strip():
            messages.append({"role": "system", "content": request.system_instruction.strip()})
        for turn in request.history:
            messages.append({"role": turn.role, "content": turn.text})
        messages.append({"role": "user", "content": request.user_text})

        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": messages,
            "stream": stream,
        }
        if stream and self._include_stream_usage:
            payload["stream_options"] = {"include_usage": True}
        if (
            isinstance(self._max_output_tokens, int)
            and not isinstance(self._max_output_tokens, bool)
            and self._max_output_tokens > 0
        ):
            payload["max_tokens"] = self._max_output_tokens
        if self._extra_body:
            for k, v in self._extra_body.items():
                if v is not None:
                    payload.setdefault(k, v)
        return payload

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._extra_headers:
            headers.update(self._extra_headers)
        return headers

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute one non-streaming chat completion request."""
        self._last_usage = None
        self._last_timing = None
        timeout_s = float(
            request.timeout_seconds
            if request.timeout_seconds is not None and request.timeout_seconds > 0
            else self._timeout_seconds
        )
        client = self._get_client(timeout_s)
        started_at = time.perf_counter()
        url = f"{self._base_url}/chat/completions"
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
                f"{self._provider_name} request timed out after {timeout_s:.1f}s.",
                provider=self._provider_name,
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMNetworkError(
                f"{self._provider_name} HTTP transport error: {exc}",
                provider=self._provider_name,
            ) from exc

        self._last_timing = {
            "t_llm_http_headers": time.perf_counter(),
            "t_llm_first_sse": None,
        }

        if response.status_code >= 400:
            raise _classify_http_status(
                response.status_code,
                response.text[:300],
                provider=self._provider_name,
            )

        try:
            data = response.json()
        except Exception as exc:  # noqa: BLE001
            raise LLMMalformedResponseError(
                f"{self._provider_name} returned invalid JSON: {exc}",
                provider=self._provider_name,
            ) from exc

        usage = _extract_openai_usage(data)
        self._last_usage = usage

        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            raise LLMEmptyResponseError(
                f"{self._provider_name} returned no choices.",
                provider=self._provider_name,
            )
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise LLMEmptyResponseError(
                f"{self._provider_name} returned empty assistant content.",
                provider=self._provider_name,
            )

        latency_s = time.perf_counter() - started_at
        metadata: dict[str, Any] = {"turn_id": request.turn_id}
        if self._last_timing is not None:
            metadata["timing"] = dict(self._last_timing)
        if usage is not None:
            metadata["usage"] = usage
        return LLMResponse(
            text=content.strip(),
            provider=self._provider_name,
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
        """Stream SSE text deltas from Chat Completions without mutating external history."""
        del commit_history
        self._last_usage = None
        self._last_timing = None
        timeout_s = float(
            request.timeout_seconds
            if request.timeout_seconds is not None and request.timeout_seconds > 0
            else self._timeout_seconds
        )
        client = self._get_client(timeout_s)
        url = f"{self._base_url}/chat/completions"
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
                        raise _classify_http_status(
                            response.status_code,
                            body.decode("utf-8", errors="replace")[:300],
                            provider=self._provider_name,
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
                            chunk_obj = json.loads(payload_str)
                        except json.JSONDecodeError:
                            continue
                        usage = _extract_openai_usage(chunk_obj)
                        if usage is not None:
                            self._last_usage = usage
                        choices = chunk_obj.get("choices") if isinstance(chunk_obj, dict) else None
                        if not isinstance(choices, list) or not choices:
                            continue
                        delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
                        text = delta.get("content") if isinstance(delta, dict) else None
                        if isinstance(text, str) and text:
                            yielded_any = True
                            yield text
        except asyncio.CancelledError:
            raise
        except (httpx.TimeoutException, asyncio.TimeoutError, TimeoutError) as exc:
            raise LLMTimeoutError(
                f"{self._provider_name} stream timed out after {timeout_s:.1f}s.",
                provider=self._provider_name,
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMNetworkError(
                f"{self._provider_name} stream HTTP error: {exc}",
                provider=self._provider_name,
            ) from exc

        if not yielded_any:
            raise LLMEmptyResponseError(
                f"{self._provider_name} stream yielded no text.",
                provider=self._provider_name,
            )

    async def prewarm(self) -> bool:
        """Warm TCP/TLS connection pool without burning completion tokens."""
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
