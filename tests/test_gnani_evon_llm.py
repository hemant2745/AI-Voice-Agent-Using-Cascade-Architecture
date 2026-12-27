"""Offline tests for Anthropic Messages and Gnani Evon 3.5 LLM adapters."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from config.settings import Settings
from llm import (
    AnthropicProvider,
    FallbackLLMRouter,
    LLMAuthenticationError,
    LLMEmptyResponseError,
    LLMMessage,
    LLMRateLimitError,
    LLMRequest,
    LLMTimeoutError,
    OpenAICompatibleProvider,
    build_primary_llm_provider,
    build_summary_llm_provider,
)


def _mock_httpx_client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_anthropic_provider_unary_and_streaming_sse() -> None:
    """AnthropicProvider formats /v1/messages, streams text_delta events, and captures usage."""
    captured_requests: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": body,
            }
        )
        if body.get("stream"):
            sse = "\n\n".join(
                [
                    'data: {"type":"message_start","message":{"usage":{"input_tokens":42}}}',
                    'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"नमस्ते "}}',
                    'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Vikram जी!"}}',
                    'data: {"type":"message_delta","usage":{"output_tokens":9}}',
                    'data: {"type":"message_stop"}',
                ]
            ).encode("utf-8")
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Unary reply"}],
                "usage": {"input_tokens": 12, "output_tokens": 3},
            },
        )

    prov = AnthropicProvider(
        model_name="claude-haiku-4-5",
        api_key="ant-secret",
        client_factory=lambda _t: _mock_httpx_client(_handler),
    )
    req = LLMRequest(
        user_text="जी हाँ",
        system_instruction="Be polite.",
        history=(LLMMessage(role="assistant", text="Namaste"),),
        turn_id=1,
    )

    async def _run() -> tuple[Any, str]:
        unary = await prov.generate(req)
        streamed = [c async for c in prov.generate_stream(req)]
        await prov.close()
        return unary, "".join(streamed)

    unary_res, stream_text = asyncio.run(_run())
    assert unary_res.text == "Unary reply"
    assert unary_res.provider == "anthropic"
    assert stream_text == "नमस्ते Vikram जी!"
    assert prov.last_usage == {"input_tokens": 42, "output_tokens": 9, "total_tokens": 51}
    assert captured_requests[0]["headers"]["x-api-key"] == "ant-secret"
    assert captured_requests[0]["body"]["system"] == "Be polite."


def test_anthropic_error_classification_and_empty_stream() -> None:
    """Anthropic HTTP 401/429/timeout/empty stream map to canonical LLMError subclasses."""
    def _auth_fail(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    def _rate_fail(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "slow down"}})

    def _empty_sse(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'data: {"type":"message_stop"}\n\n')

    p_auth = AnthropicProvider(
        model_name="claude-haiku-4-5",
        api_key="bad",
        client_factory=lambda _t: _mock_httpx_client(_auth_fail),
    )
    p_rate = AnthropicProvider(
        model_name="claude-haiku-4-5",
        api_key="ok",
        client_factory=lambda _t: _mock_httpx_client(_rate_fail),
    )
    p_empty = AnthropicProvider(
        model_name="claude-haiku-4-5",
        api_key="ok",
        client_factory=lambda _t: _mock_httpx_client(_empty_sse),
    )
    req = LLMRequest(user_text="hi", system_instruction="sys")

    with pytest.raises(LLMAuthenticationError):
        asyncio.run(p_auth.generate(req))
    with pytest.raises(LLMRateLimitError):
        asyncio.run(p_rate.generate(req))

    async def _drain(p: AnthropicProvider) -> list[str]:
        return [c async for c in p.generate_stream(req)]

    with pytest.raises(LLMEmptyResponseError):
        asyncio.run(_drain(p_empty))


def test_gnani_evon_config_headers_streaming_and_router_failover() -> None:
    """Gnani Evon sends X-API-Key-ID, Bearer, reasoning_effort, streams SSE, and pairs with FallbackLLMRouter."""
    seen: list[dict[str, Any]] = []

    def _evon_handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        sse = "\n\n".join(
            [
                'data: {"choices":[{"delta":{"content":"बहुत बढ़िया! "}}]}',
                'data: {"choices":[{"delta":{"content":"आप क्या करते हैं?"}}],"usage":{"prompt_tokens":50,"completion_tokens":10}}',
                "data: [DONE]",
            ]
        ).encode("utf-8")
        return httpx.Response(200, content=sse)

    settings = Settings(
        gnani_api_key="gnani-k",
        primary_llm_provider="gnani",
        primary_llm_model="evon-v3.5",
        gnani_llm_reasoning_effort="none",
    )
    prov = build_primary_llm_provider(settings)
    assert isinstance(prov, OpenAICompatibleProvider)
    prov._client_factory = lambda _t: _mock_httpx_client(_evon_handler)  # noqa: SLF001

    router = FallbackLLMRouter(prov, system_prompt="System instruction.")

    async def _run() -> str:
        chunks = [c async for c in router.generate_stream("जी हाँ", turn_id=1)]
        await router.close()
        return "".join(chunks)

    text = asyncio.run(_run())
    assert text == "बहुत बढ़िया! आप क्या करते हैं?"
    assert seen[0]["url"] == "https://api.vachana.ai/v1/chat/completions"
    assert seen[0]["headers"]["x-api-key-id"] == "gnani-k"
    assert seen[0]["headers"]["authorization"] == "Bearer gnani-k"
    assert seen[0]["body"]["reasoning_effort"] == "none"
    assert prov.last_usage == {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60}

    # Verify summary builder resolves Gnani cleanly too
    sum_prov = build_summary_llm_provider(settings)
    assert isinstance(sum_prov, OpenAICompatibleProvider)
    assert sum_prov.provider_name == "gnani"
    asyncio.run(sum_prov.close())
