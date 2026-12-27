"""Offline regression tests for Phase 3E Gemini A/B benchmark corrections."""

from __future__ import annotations

import asyncio
import json
import logging
import ssl
import sys
import warnings
from collections.abc import AsyncIterator, Iterable
from typing import Any

import httpcore2
import httpx2
import pytest
from google import genai
from google.genai import types as genai_types
from httpcore2._backends.base import AsyncNetworkBackend, AsyncNetworkStream
from httpcore2._trace import Trace as HttpCoreTrace

from benchmarks.gemini_endpoint_benchmark import (
    ENDPOINT_GENERATE_CONTENT,
    ENDPOINT_INTERACTIONS,
    BenchmarkScenario,
    _close_stream_safely,
    build_default_scenario,
    run_generate_content_once,
    run_interactions_once,
)
from services.http_transport_trace import (
    TracingAsyncHTTPTransport,
    TransportTraceCollector,
)


def _encode_chunked(chunks: list[bytes]) -> list[bytes]:
    out: list[bytes] = []
    for chunk in chunks:
        out.append(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
    out.append(b"0\r\n\r\n")
    return out


class _ScriptedHttp11NetworkStream(AsyncNetworkStream):
    """In-memory AsyncNetworkStream speaking raw HTTP/1.1 across reused keep-alive cycles."""

    def __init__(
        self,
        response_plan: list[tuple[bytes, list[tuple[float, bytes]]]],
        *,
        on_close: Any = None,
    ) -> None:
        self._response_plan = response_plan
        self._on_close = on_close
        self._req_index = -1
        self._req_buf = bytearray()
        self._queue: list[tuple[float, bytes]] = []
        self._closed = False
        self.requests_seen = 0

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        del timeout
        self._req_buf.extend(buffer)
        # Detect end of HTTP/1.1 POST request with Content-Length once full body has arrived.
        header_end = self._req_buf.find(b"\r\n\r\n")
        if header_end == -1:
            return
        head = bytes(self._req_buf[:header_end]).decode("latin-1")
        content_len = 0
        for line in head.split("\r\n")[1:]:
            if line.lower().startswith("content-length:"):
                content_len = int(line.split(":", 1)[1].strip())
        body_start = header_end + 4
        if len(self._req_buf) < body_start + content_len:
            return
        del self._req_buf[: body_start + content_len]
        self.requests_seen += 1
        self._req_index += 1
        status_headers, delayed_body_chunks = self._response_plan[
            min(self._req_index, len(self._response_plan) - 1)
        ]
        self._queue.append((0.0, status_headers))
        self._queue.extend(delayed_body_chunks)

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        del timeout
        if self._closed:
            return b""
        while self._queue:
            delay_s, chunk = self._queue[0]
            if delay_s > 0:
                self._queue[0] = (0.0, chunk)
                await asyncio.sleep(delay_s)
            if len(chunk) <= max_bytes:
                self._queue.pop(0)
                return chunk
            self._queue[0] = (0.0, chunk[max_bytes:])
            return chunk[:max_bytes]
        return b""

    async def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> AsyncNetworkStream:
        del ssl_context, server_hostname, timeout
        return self

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            if callable(self._on_close):
                self._on_close()

    def get_extra_info(self, info: str) -> Any:
        if info == "ssl_object":
            return None
        return None


class _ScriptedNetworkBackend(AsyncNetworkBackend):
    """In-memory httpcore2 network backend counting TCP connections and serving HTTP/1.1 plans."""

    def __init__(self, response_plan: list[tuple[bytes, list[tuple[float, bytes]]]]) -> None:
        self._response_plan = response_plan
        self.connect_calls = 0
        self.close_calls = 0

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> AsyncNetworkStream:
        del host, port, timeout, local_address, socket_options
        self.connect_calls += 1
        return _ScriptedHttp11NetworkStream(
            self._response_plan,
            on_close=lambda: setattr(self, "close_calls", self.close_calls + 1),
        )

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


def _make_in_memory_httpcore_client(
    response_plan: list[tuple[bytes, list[tuple[float, bytes]]]],
) -> tuple[genai.Client, _ScriptedNetworkBackend]:
    """Build a real genai.Client backed by real httpcore2 + TracingAsyncHTTPTransport over memory."""
    backend = _ScriptedNetworkBackend(response_plan)
    inner_transport = httpx2.AsyncHTTPTransport(http2=False)
    inner_transport._pool._network_backend = backend  # type: ignore[attr-defined]
    traced_transport = TracingAsyncHTTPTransport(inner=inner_transport)
    client = genai.Client(
        api_key="dummy-offline-key",
        http_options=genai_types.HttpOptions(
            retry_options=genai_types.HttpRetryOptions(attempts=1),
            async_client_args={"transport": traced_transport},
        ),
    )
    return client, backend


def _interactions_sse_body(
    *,
    post_completed_delay_s: float = 0.0,
    first_sse_delay_s: float = 0.0,
    include_done: bool = True,
) -> list[tuple[float, bytes]]:
    ev_created = (
        b'data: {"event_type":"interaction.created","interaction":{"id":"i1","status":"in_progress"}}\n\n'
    )
    ev_text = (
        b'data: {"event_type":"step.delta","delta":{"type":"text","text":"\xe0\xa4\xac\xe0\xa4\xb9\xe0\xa5\x81\xe0\xa4\xa4 \xe0\xa4\xac\xe0\xa4\xa2\xe0\xa4\xbc\xe0\xa4\xbf\xe0\xa4\xaf\xe0\xa4\xbe!"}}\n\n'
    )
    ev_completed = (
        b'data: {"event_type":"interaction.completed","interaction":{"id":"i1","status":"completed","usage":{"total_input_tokens":100,"total_output_tokens":5}}}\n\n'
    )
    ev_done = b"data: [DONE]\n\n"

    chunks = [
        (first_sse_delay_s, f"{len(ev_created):x}\r\n".encode("ascii") + ev_created + b"\r\n"),
        (0.0, f"{len(ev_text):x}\r\n".encode("ascii") + ev_text + b"\r\n"),
        (0.0, f"{len(ev_completed):x}\r\n".encode("ascii") + ev_completed + b"\r\n"),
    ]
    if include_done:
        chunks.append(
            (post_completed_delay_s, f"{len(ev_done):x}\r\n".encode("ascii") + ev_done + b"\r\n")
        )
    chunks.append((0.0, b"0\r\n\r\n"))
    return chunks


def _generate_content_sse_body(
    *,
    first_sse_delay_s: float = 0.0,
) -> list[tuple[float, bytes]]:
    payload = (
        b'data: {"candidates":[{"content":{"parts":[{"text":"\xe0\xa4\xb8\xe0\xa4\xae\xe0\xa4\x9d \xe0\xa4\x97\xe0\xa4\x88!"}],"role":"model"},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":100,"candidatesTokenCount":5,"totalTokenCount":105}}\n\n'
    )
    return [
        (first_sse_delay_s, f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n"),
        (0.0, b"0\r\n\r\n"),
    ]


class _DelayedTraceTransport(httpx2.AsyncBaseTransport):
    """Simulate realistic httpcore2 header delay followed by SSE chunk delay."""

    def __init__(
        self,
        *,
        header_delay_s: float,
        sse_delay_s: float,
        endpoint_kind: str,
        status_code: int = 200,
        error_json: dict[str, Any] | None = None,
    ) -> None:
        self._header_delay_s = header_delay_s
        self._sse_delay_s = sse_delay_s
        self._endpoint_kind = endpoint_kind
        self._status_code = status_code
        self._error_json = error_json
        self.eof_reached = False
        self.stream_closed = False

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        core_req = httpcore2.Request(
            method=request.method.encode("ascii"),
            url=httpcore2.URL(
                scheme=b"https",
                host=b"generativelanguage.googleapis.com",
                port=443,
                target=request.url.raw_path,
            ),
            extensions=dict(request.extensions),
        )
        conn_logger = logging.getLogger("httpcore2.connection")
        h11_logger = logging.getLogger("httpcore2.http11")
        async with HttpCoreTrace("connect_tcp", conn_logger, core_req, {}):
            pass
        async with HttpCoreTrace("start_tls", conn_logger, core_req, {}):
            pass
        async with HttpCoreTrace("send_request_headers", h11_logger, core_req, {}):
            pass
        async with HttpCoreTrace("send_request_body", h11_logger, core_req, {}):
            pass
        async with HttpCoreTrace("receive_response_headers", h11_logger, core_req, {}):
            await asyncio.sleep(self._header_delay_s)

        if self._status_code != 200:
            body_bytes = json.dumps(self._error_json or {"error": {"code": self._status_code}}).encode(
                "utf-8"
            )
            return httpx2.Response(
                self._status_code,
                headers={"content-type": "application/json"},
                content=body_bytes,
            )

        outer = self

        class _Stream(httpx2.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                await asyncio.sleep(outer._sse_delay_s)
                if outer._endpoint_kind == ENDPOINT_INTERACTIONS:
                    yield b'data: {"event_type":"interaction.created","interaction":{"id":"i1","status":"in_progress"}}\n\n'
                    yield b'data: {"event_type":"step.delta","delta":{"type":"text","text":"\xe0\xa4\xac\xe0\xa4\xb9\xe0\xa5\x81\xe0\xa4\xa4 \xe0\xa4\xac\xe0\xa4\xa2\xe0\xa4\xbc\xe0\xa4\xbf\xe0\xa4\xaf\xe0\xa4\xbe!"}}\n\n'
                    yield b'data: {"event_type":"interaction.completed","interaction":{"id":"i1","status":"completed"}}\n\n'
                    yield b"data: [DONE]\n\n"
                else:
                    yield b'data: {"candidates":[{"content":{"parts":[{"text":"\xe0\xa4\xb8\xe0\xa4\xae\xe0\xa4\x9d \xe0\xa4\x97\xe0\xa4\x88!"}],"role":"model"},"finishReason":"STOP"}]}\n\n'
                outer.eof_reached = True

            async def aclose(self) -> None:
                outer.stream_closed = True

        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_Stream(),
        )


def test_both_endpoints_measure_http_headers_and_first_sse_from_transport_events() -> None:
    """Req 1 & 5.1 & 5.2: Both endpoints use actual response header time, not generator instantiation."""
    scenario = build_default_scenario(model="gemini-3.5-flash-lite")
    header_delay_s = 0.120
    sse_delay_s = 0.025

    async def _run_pair() -> tuple[Any, Any]:
        c_a = genai.Client(
            api_key="dummy-key",
            http_options=genai_types.HttpOptions(
                retry_options=genai_types.HttpRetryOptions(attempts=1),
                async_client_args={
                    "transport": TracingAsyncHTTPTransport(
                        inner=_DelayedTraceTransport(
                            header_delay_s=header_delay_s,
                            sse_delay_s=sse_delay_s,
                            endpoint_kind=ENDPOINT_INTERACTIONS,
                        )
                    )
                },
            ),
        )
        c_b = genai.Client(
            api_key="dummy-key",
            http_options=genai_types.HttpOptions(
                retry_options=genai_types.HttpRetryOptions(attempts=1),
                async_client_args={
                    "transport": TracingAsyncHTTPTransport(
                        inner=_DelayedTraceTransport(
                            header_delay_s=header_delay_s,
                            sse_delay_s=sse_delay_s,
                            endpoint_kind=ENDPOINT_GENERATE_CONTENT,
                        )
                    )
                },
            ),
        )
        try:
            ra = await run_interactions_once(c_a, scenario, phase="measured", run_index=1)
            rb = await run_generate_content_once(c_b, scenario, phase="measured", run_index=1)
            return ra, rb
        finally:
            await c_a.aio.aclose()
            await c_b.aio.aclose()

    res_a, res_b = asyncio.run(_run_pair())
    for res in (res_a, res_b):
        assert res.success is True
        assert res.llm_server_ttfb_ms is not None and res.llm_server_ttfb_ms >= 90.0
        # Generate Content must NOT report ~0.2ms generator-creation artifact for llm_http_headers_ms
        assert res.llm_http_headers_ms is not None and res.llm_http_headers_ms >= 90.0
        # First-SSE must measure ONLY response-headers -> first-SSE, excluding ~120ms header wait
        assert res.llm_first_sse_ms is not None and 10.0 <= res.llm_first_sse_ms < 85.0


def test_interactions_drains_to_eof_without_delaying_t_done_and_reuses_http_connection() -> None:
    """Req 2 & 5.3 & 5.4: Interactions captures t_done at completed, drains EOF, and reuses socket."""
    scenario = build_default_scenario(model="gemini-3.5-flash-lite")
    headers_ok = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/event-stream\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n"
    )
    # Part A: verify trailing [DONE] frame with 200ms delay is drained without inflating t_done
    plan_with_done = [
        (headers_ok, _interactions_sse_body(post_completed_delay_s=0.200, include_done=True)),
    ]

    async def _run_with_done() -> Any:
        client, _backend = _make_in_memory_httpcore_client(plan_with_done)
        try:
            return await run_interactions_once(client, scenario, phase="measured", run_index=1)
        finally:
            await client.aio.aclose()

    r_done = asyncio.run(_run_with_done())
    assert r_done.success is True and r_done.finish_reason == "completed"
    assert r_done.total_generation_ms is not None and r_done.total_generation_ms < 140.0

    # Part B: over standard HTTP/1.1 chunked EOF, draining past completed returns socket to IDLE pool
    plan_eof = [
        (headers_ok, _interactions_sse_body(post_completed_delay_s=0.0, include_done=False)),
        (headers_ok, _interactions_sse_body(post_completed_delay_s=0.0, include_done=False)),
    ]

    async def _run_two_calls() -> tuple[Any, Any, int, int]:
        client, backend = _make_in_memory_httpcore_client(plan_eof)
        try:
            r1 = await run_interactions_once(client, scenario, phase="measured", run_index=1)
            r2 = await run_interactions_once(client, scenario, phase="measured", run_index=2)
            return r1, r2, backend.connect_calls, backend.close_calls
        finally:
            await client.aio.aclose()

    r1, r2, connect_calls, _close_calls = asyncio.run(_run_two_calls())
    assert r1.success is True and r1.finish_reason == "completed"
    assert r2.success is True and r2.finish_reason == "completed"
    # Real httpcore2 pool must open TCP once and reuse connection on second Interactions call
    assert connect_calls == 1
    assert r1.llm_connection_reused is False
    assert r2.llm_connection_reused is True
    assert r1.llm_tcp_connect_ms is not None
    assert r2.llm_tcp_connect_ms is None


def test_stream_cleanup_exceptions_timeouts_and_no_asyncgen_errors() -> None:
    """Req 2 & 5.5 & 5.6 & 5.7: Cleanup awaits close/aclose on errors/timeouts with zero warnings."""
    scenario = BenchmarkScenario(
        model="gemini-3.5-flash-lite",
        system_instruction="sys",
        timeout_seconds=0.05,
    )

    unraisable_errors: list[BaseException] = []
    loop_errors: list[dict[str, Any]] = []
    orig_unraisable = sys.unraisablehook

    def _capture_unraisable(args: sys.UnraisableHookArgs) -> None:
        if args.exc_value is not None:
            unraisable_errors.append(args.exc_value)
        orig_unraisable(args)

    # 1. Interactions mid-stream timeout + mid-stream error using httpx2 AsyncResponseStream (real aiter_raw)
    class _HangingTransport(httpx2.AsyncBaseTransport):
        def __init__(self, mode: str) -> None:
            self.mode = mode

        async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
            del request
            mode = self.mode

            class _SlowStream(httpx2.AsyncByteStream):
                async def __aiter__(self) -> AsyncIterator[bytes]:
                    if mode == "inter_error":
                        yield b'data: {"event_type":"interaction.created","interaction":{"id":"i1","status":"in_progress"}}\n\n'
                        yield b'data: {"event_type":"error","error":{"message":"mid-stream boom"}}\n\n'
                    elif mode == "inter_timeout":
                        yield b'data: {"event_type":"interaction.created","interaction":{"id":"i1","status":"in_progress"}}\n\n'
                        await asyncio.sleep(5.0)
                    elif mode == "gen_error":
                        yield b'data: {"candidates":[{"content":{"parts":[{"text":"partial"}],"role":"model"}}]}\n\n'
                        raise httpx2.ReadError("gen mid-stream read fail")
                    else:
                        yield b'data: {"candidates":[{"content":{"parts":[{"text":"partial"}],"role":"model"}}]}\n\n'
                        await asyncio.sleep(5.0)

                async def aclose(self) -> None:
                    await asyncio.sleep(0)

            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_SlowStream(),
            )

    def _run_mode(mode: str, is_inter: bool) -> Any:
        async def _runner() -> Any:
            loop = asyncio.get_running_loop()
            loop.set_exception_handler(lambda _l, ctx: loop_errors.append(ctx))
            c = genai.Client(
                api_key="dummy-key",
                http_options=genai_types.HttpOptions(
                    retry_options=genai_types.HttpRetryOptions(attempts=1),
                    async_client_args={
                        "transport": TracingAsyncHTTPTransport(inner=_HangingTransport(mode))
                    },
                ),
            )
            try:
                if is_inter:
                    return await run_interactions_once(c, scenario, phase="measured", run_index=1)
                return await run_generate_content_once(c, scenario, phase="measured", run_index=1)
            finally:
                await c.aio.aclose()

        return asyncio.run(_runner())

    sys.unraisablehook = _capture_unraisable
    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            # Override timeout briefly for fast test
            scenario_fast = BenchmarkScenario(
                model="gemini-3.5-flash-lite",
                system_instruction="sys",
                timeout_seconds=0.05,
            )
            scenario = scenario_fast
            r_inter_err = _run_mode("inter_error", True)
            r_inter_to = _run_mode("inter_timeout", True)
            r_gen_err = _run_mode("gen_error", False)
            r_gen_to = _run_mode("gen_timeout", False)
    finally:
        sys.unraisablehook = orig_unraisable

    assert r_inter_err.success is False and "mid-stream boom" in (r_inter_err.error or "")
    assert r_inter_to.success is False and r_inter_to.timed_out is True
    assert r_gen_err.success is False and "read fail" in (r_gen_err.error or "")
    assert r_gen_to.success is False and r_gen_to.timed_out is True
    assert unraisable_errors == []
    assert loop_errors == []
    runtime_or_resource_warnings = [
        w for w in caught_warnings if issubclass(w.category, (RuntimeWarning, ResourceWarning))
    ]
    assert runtime_or_resource_warnings == []

    # 2. Verify _close_stream_safely supports async .close() when .aclose() is absent and skips AGEN_RUNNING
    closed_flag = {"called": False}

    class _CloseOnlyStream:
        async def close(self) -> None:
            closed_flag["called"] = True

    asyncio.run(_close_stream_safely(_CloseOnlyStream()))
    assert closed_flag["called"] is True

    async def _self_closing_gen_check() -> str:
        async def _ag() -> AsyncIterator[str]:
            await _close_stream_safely(running_gen)
            yield "ok"

        running_gen = _ag()
        val = await running_gen.__anext__()
        await running_gen.aclose()
        return val

    assert asyncio.run(_self_closing_gen_check()) == "ok"


def test_http_503_failure_preserves_transport_metrics_for_both_endpoints() -> None:
    """Req 3 & 5.8: Upstream 503 preserves TCP, TLS, request-send, server-TTFB, and header timings."""
    scenario = build_default_scenario(model="gemini-3.5-flash-lite")
    err_body = {
        "error": {
            "code": 503,
            "message": "gemini-3.5-flash-lite is currently experiencing high demand",
            "status": "UNAVAILABLE",
        }
    }

    async def _run_503_pair() -> tuple[Any, Any]:
        c_a = genai.Client(
            api_key="dummy-key",
            http_options=genai_types.HttpOptions(
                retry_options=genai_types.HttpRetryOptions(attempts=1),
                async_client_args={
                    "transport": TracingAsyncHTTPTransport(
                        inner=_DelayedTraceTransport(
                            header_delay_s=0.04,
                            sse_delay_s=0.0,
                            endpoint_kind=ENDPOINT_INTERACTIONS,
                            status_code=503,
                            error_json=err_body,
                        )
                    )
                },
            ),
        )
        c_b = genai.Client(
            api_key="dummy-key",
            http_options=genai_types.HttpOptions(
                retry_options=genai_types.HttpRetryOptions(attempts=1),
                async_client_args={
                    "transport": TracingAsyncHTTPTransport(
                        inner=_DelayedTraceTransport(
                            header_delay_s=0.04,
                            sse_delay_s=0.0,
                            endpoint_kind=ENDPOINT_GENERATE_CONTENT,
                            status_code=503,
                            error_json=err_body,
                        )
                    )
                },
            ),
        )
        try:
            ra = await run_interactions_once(c_a, scenario, phase="cold", run_index=1)
            rb = await run_generate_content_once(c_b, scenario, phase="cold", run_index=1)
            return ra, rb
        finally:
            await c_a.aio.aclose()
            await c_b.aio.aclose()

    res_a, res_b = asyncio.run(_run_503_pair())
    for res in (res_a, res_b):
        assert res.success is False
        assert "503" in (res.error or "")
        assert res.llm_connection_reused is False
        assert res.llm_tcp_connect_ms is not None
        assert res.llm_tls_handshake_ms is not None
        assert res.llm_request_send_ms is not None
        assert res.llm_server_ttfb_ms is not None and res.llm_server_ttfb_ms >= 25.0
        assert res.llm_http_headers_ms is not None and res.llm_http_headers_ms >= 25.0
        assert res.llm_first_sse_ms is None


def test_effective_headers_helper_and_missing_trace_timestamps_produce_null() -> None:
    """Req 4 & 5.9: Helper resolves response headers cleanly; missing timestamps stay null."""
    c = TransportTraceCollector()
    assert c.t_effective_headers_done is None
    c.t_dispatch_headers_done = 2.5
    assert c.t_effective_headers_done == 2.5
    c.t_resp_headers_done = 2.1
    assert c.t_effective_headers_done == 2.1

    class _NoTraceClient:
        def __init__(self, endpoint: str) -> None:
            self.endpoint = endpoint
            self.aio = type(
                "_Aio",
                (),
                {
                    "interactions": type("_I", (), {"create": self._inter})(),
                    "models": type("_M", (), {"generate_content_stream": self._gen})(),
                },
            )()

        async def _inter(self, **_kw: Any) -> AsyncIterator[Any]:
            async def _g() -> AsyncIterator[Any]:
                yield {"event_type": "step.delta", "delta": {"type": "text", "text": "ठीक है।"}}
                yield {"event_type": "interaction.completed", "interaction": {"status": "completed"}}

            return _g()

        async def _gen(self, **_kw: Any) -> AsyncIterator[Any]:
            async def _g() -> AsyncIterator[Any]:
                yield {
                    "candidates": [
                        {
                            "content": {"parts": [{"text": "ठीक है।"}], "role": "model"},
                            "finish_reason": "STOP",
                        }
                    ]
                }

            return _g()

    scenario = build_default_scenario(model="gemini-3.5-flash-lite")
    ra = asyncio.run(
        run_interactions_once(_NoTraceClient(ENDPOINT_INTERACTIONS), scenario, phase="measured", run_index=1)
    )
    rb = asyncio.run(
        run_generate_content_once(
            _NoTraceClient(ENDPOINT_GENERATE_CONTENT), scenario, phase="measured", run_index=1
        )
    )
    for res in (ra, rb):
        assert res.success is True
        assert res.llm_dns_ms is None
        assert res.llm_tcp_connect_ms is None
        assert res.llm_tls_handshake_ms is None
        assert res.llm_request_send_ms is None
        assert res.llm_server_ttfb_ms is None
        assert res.llm_http_headers_ms is None
        assert res.llm_first_sse_ms is None
        assert res.llm_connection_reused is None
