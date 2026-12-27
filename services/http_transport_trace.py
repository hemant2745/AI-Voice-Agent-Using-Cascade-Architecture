"""Non-blocking httpcore2 transport trace instrumentation for Gemini latency audits."""

from __future__ import annotations

import contextvars
import inspect
import os
import ssl
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import httpx2


def _build_default_httpx2_ssl_context() -> ssl.SSLContext:
    """Build the same default SSL context `google-genai` uses with `httpx2`."""
    cafile = os.environ.get("SSL_CERT_FILE")
    capath = os.environ.get("SSL_CERT_DIR")
    if cafile or capath:
        return ssl.create_default_context(cafile=cafile, capath=capath)
    return httpx2.create_ssl_context()


def _delta_ms(start: float | None, end: float | None) -> float | None:
    """Return rounded non-negative milliseconds between two perf_counter timestamps."""
    if start is None or end is None or end < start:
        return None
    return round((end - start) * 1000.0, 2)


class TransportTraceCollector:
    """Collect per-request `httpcore2` transport milestones without logging secrets."""

    def __init__(self) -> None:
        self.t_tcp_start: float | None = None
        self.t_tcp_done: float | None = None
        self.t_tls_start: float | None = None
        self.t_tls_done: float | None = None
        self.t_req_headers_start: float | None = None
        self.t_req_headers_done: float | None = None
        self.t_req_body_start: float | None = None
        self.t_req_body_done: float | None = None
        self.t_resp_headers_start: float | None = None
        self.t_resp_headers_done: float | None = None
        self.t_dispatch_start: float | None = None
        self.t_dispatch_headers_done: float | None = None
        self.instrumentation_errors: list[str] = []

    def reset(self) -> None:
        """Reset all captured timestamps (used before retrying a request attempt)."""
        self.t_tcp_start = None
        self.t_tcp_done = None
        self.t_tls_start = None
        self.t_tls_done = None
        self.t_req_headers_start = None
        self.t_req_headers_done = None
        self.t_req_body_start = None
        self.t_req_body_done = None
        self.t_resp_headers_start = None
        self.t_resp_headers_done = None
        self.t_dispatch_start = None
        self.t_dispatch_headers_done = None
        self.instrumentation_errors.clear()

    def record_instrumentation_error(self, exc: BaseException) -> None:
        """Record an internal trace failure separately without interrupting the API call."""
        if len(self.instrumentation_errors) >= 8:
            return
        msg = f"{type(exc).__name__}: {exc}".strip()
        self.instrumentation_errors.append(msg[:160])

    def on_trace_event(self, event_name: str, info: Mapping[str, Any] | None = None) -> None:
        """Record only timestamp milestones from `httpcore2` trace events.

        Never inspects headers, bodies, URLs, or credentials, and never raises.
        """
        del info
        try:
            now = time.perf_counter()
            if event_name == "connection.connect_tcp.started":
                if self.t_tcp_start is None:
                    self.t_tcp_start = now
            elif event_name == "connection.connect_tcp.complete":
                self.t_tcp_done = now
            elif event_name == "connection.start_tls.started":
                if self.t_tls_start is None:
                    self.t_tls_start = now
            elif event_name == "connection.start_tls.complete":
                self.t_tls_done = now
            elif event_name in (
                "http11.send_request_headers.started",
                "http2.send_request_headers.started",
            ):
                if self.t_req_headers_start is None:
                    self.t_req_headers_start = now
            elif event_name in (
                "http11.send_request_headers.complete",
                "http2.send_request_headers.complete",
            ):
                self.t_req_headers_done = now
            elif event_name in (
                "http11.send_request_body.started",
                "http2.send_request_body.started",
            ):
                if self.t_req_body_start is None:
                    self.t_req_body_start = now
            elif event_name in (
                "http11.send_request_body.complete",
                "http2.send_request_body.complete",
            ):
                self.t_req_body_done = now
            elif event_name in (
                "http11.receive_response_headers.started",
                "http2.receive_response_headers.started",
            ):
                if self.t_resp_headers_start is None:
                    self.t_resp_headers_start = now
            elif event_name in (
                "http11.receive_response_headers.complete",
                "http2.receive_response_headers.complete",
            ):
                self.t_resp_headers_done = now
        except Exception as exc:  # noqa: BLE001
            self.record_instrumentation_error(exc)

    @property
    def t_effective_headers_done(self) -> float | None:
        """Return actual HTTP response-header arrival time, falling back to dispatch completion."""
        if self.t_resp_headers_done is not None:
            return self.t_resp_headers_done
        return self.t_dispatch_headers_done

    @property
    def connection_reused(self) -> bool | None:
        """Return False if a new TCP socket opened, True if pooled socket was reused, else None."""
        if self.t_tcp_start is not None:
            return False
        if self.t_req_headers_start is not None or self.t_resp_headers_done is not None:
            return True
        return None

    def to_timing_dict(self) -> dict[str, float | bool | None]:
        """Compute clean non-overlapping transport durations (missing -> None, never 0)."""
        req_send_origin = (
            self.t_req_headers_start
            if self.t_req_headers_start is not None
            else self.t_req_body_start
        )
        return {
            # httpcore2 bundles OS DNS lookup inside connection.connect_tcp; not separately observable.
            "llm_dns_ms": None,
            "llm_tcp_connect_ms": _delta_ms(self.t_tcp_start, self.t_tcp_done),
            "llm_tls_handshake_ms": _delta_ms(self.t_tls_start, self.t_tls_done),
            "llm_request_send_ms": _delta_ms(req_send_origin, self.t_req_body_done),
            "llm_server_ttfb_ms": _delta_ms(self.t_req_body_done, self.t_resp_headers_done),
            "llm_connection_reused": self.connection_reused,
        }


_CURRENT_TRACE_COLLECTOR: contextvars.ContextVar[TransportTraceCollector | None] = (
    contextvars.ContextVar("gemini_http_trace_collector", default=None)
)


@contextmanager
def use_transport_trace(
    collector: TransportTraceCollector | None,
) -> Iterator[TransportTraceCollector | None]:
    """Bind `collector` to the current async context for one Gemini HTTP request."""
    token = _CURRENT_TRACE_COLLECTOR.set(collector)
    try:
        yield collector
    finally:
        _CURRENT_TRACE_COLLECTOR.reset(token)


class TracingAsyncHTTPTransport(httpx2.AsyncBaseTransport):
    """Wrap `httpx2.AsyncHTTPTransport` to attach per-request `httpcore2` trace hooks."""

    def __init__(
        self,
        *,
        inner: httpx2.AsyncBaseTransport | None = None,
        verify: ssl.SSLContext | str | bool | None = None,
        http2: bool = False,
        limits: httpx2.Limits | None = None,
    ) -> None:
        if inner is not None:
            self._inner = inner
        else:
            kwargs: dict[str, Any] = {
                "verify": _build_default_httpx2_ssl_context() if verify is None else verify,
                "http2": http2,
            }
            if limits is not None:
                kwargs["limits"] = limits
            self._inner = httpx2.AsyncHTTPTransport(**kwargs)

    @property
    def inner(self) -> httpx2.AsyncBaseTransport:
        """Return wrapped transport instance (useful for pool inspection)."""
        return self._inner

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        collector = _CURRENT_TRACE_COLLECTOR.get()
        if collector is None:
            return await self._inner.handle_async_request(request)

        collector.t_dispatch_start = time.perf_counter()
        orig_extensions = dict(request.extensions) if isinstance(request.extensions, dict) else {}
        existing_trace: Callable[[str, Mapping[str, Any]], Any] | None = orig_extensions.get("trace")

        async def _combined_trace(
            event_name: str, info: Mapping[str, Any] | None = None
        ) -> None:
            try:
                collector.on_trace_event(event_name, info)
            except Exception as exc:  # noqa: BLE001
                collector.record_instrumentation_error(exc)
            if callable(existing_trace):
                try:
                    ret = existing_trace(event_name, info if info is not None else {})
                    if inspect.isawaitable(ret):
                        await ret
                except Exception as exc:  # noqa: BLE001
                    collector.record_instrumentation_error(exc)

        orig_extensions["trace"] = _combined_trace
        request.extensions = orig_extensions
        response = await self._inner.handle_async_request(request)
        collector.t_dispatch_headers_done = time.perf_counter()
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()
