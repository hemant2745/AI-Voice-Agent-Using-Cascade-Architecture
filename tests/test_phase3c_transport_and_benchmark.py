"""Offline tests for Phase 3C HTTP transport tracing and Gemini endpoint A/B benchmark."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest

from benchmarks.gemini_endpoint_benchmark import (
    ENDPOINT_GENERATE_CONTENT,
    ENDPOINT_INTERACTIONS,
    BenchmarkScenario,
    aggregate_endpoint_results,
    build_default_scenario,
    create_traced_gemini_client,
    format_comparison_markdown,
    run_ab_benchmark,
    run_generate_content_once,
    run_interactions_once,
)
from config.settings import Settings
from llm import FallbackLLMRouter, GeminiProvider
from runtime.call_loop import TurnLatencyMetrics, _populate_llm_turn_metrics
from services.gemini_llm import GeminiLLM
from services.http_transport_trace import (
    TracingAsyncHTTPTransport,
    TransportTraceCollector,
    use_transport_trace,
)


def _base_settings(tmp_path: Path) -> Settings:
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("You are Sara.", encoding="utf-8")
    return Settings(
        sarvam_api_key="s-dummy",
        gemini_api_key="g-dummy",
        gemini_model="gemini-3.5-flash-lite",
        sara_system_prompt_path=prompt_file,
        log_dir=tmp_path / "logs",
    )


def test_transport_trace_separates_fresh_tcp_tls_send_and_server_ttfb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh socket events compute clean non-overlapping TCP, TLS, request send, and server TTFB."""
    times = iter([1.000, 1.045, 1.050, 1.135, 1.140, 1.142, 1.143, 1.147, 1.148, 2.350])
    monkeypatch.setattr("services.http_transport_trace.time.perf_counter", lambda: next(times))

    c = TransportTraceCollector()
    c.on_trace_event("connection.connect_tcp.started", {})
    c.on_trace_event("connection.connect_tcp.complete", {})
    c.on_trace_event("connection.start_tls.started", {})
    c.on_trace_event("connection.start_tls.complete", {})
    c.on_trace_event("http11.send_request_headers.started", {})
    c.on_trace_event("http11.send_request_headers.complete", {})
    c.on_trace_event("http11.send_request_body.started", {})
    c.on_trace_event("http11.send_request_body.complete", {})
    c.on_trace_event("http11.receive_response_headers.started", {})
    c.on_trace_event("http11.receive_response_headers.complete", {})

    timing = c.to_timing_dict()
    assert timing["llm_dns_ms"] is None
    assert timing["llm_tcp_connect_ms"] == pytest.approx(45.0)
    assert timing["llm_tls_handshake_ms"] == pytest.approx(85.0)
    assert timing["llm_request_send_ms"] == pytest.approx(7.0)
    # Server TTFB runs strictly from send_request_body.complete (1.147) to receive_response_headers.complete (2.350)
    assert timing["llm_server_ttfb_ms"] == pytest.approx(1203.0)
    assert timing["llm_connection_reused"] is False


def test_transport_trace_reused_connection_and_missing_events_stay_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pooled socket reuse leaves TCP/TLS null (not 0), and missing events stay null."""
    times = iter([10.000, 10.002, 10.003, 10.006, 10.007, 10.950])
    monkeypatch.setattr("services.http_transport_trace.time.perf_counter", lambda: next(times))

    reused = TransportTraceCollector()
    reused.on_trace_event("http11.send_request_headers.started", {})
    reused.on_trace_event("http11.send_request_headers.complete", {})
    reused.on_trace_event("http11.send_request_body.started", {})
    reused.on_trace_event("http11.send_request_body.complete", {})
    reused.on_trace_event("http11.receive_response_headers.started", {})
    reused.on_trace_event("http11.receive_response_headers.complete", {})

    t_reused = reused.to_timing_dict()
    assert t_reused["llm_dns_ms"] is None
    assert t_reused["llm_tcp_connect_ms"] is None
    assert t_reused["llm_tls_handshake_ms"] is None
    assert t_reused["llm_request_send_ms"] == pytest.approx(6.0)
    assert t_reused["llm_server_ttfb_ms"] == pytest.approx(944.0)
    assert t_reused["llm_connection_reused"] is True

    empty = TransportTraceCollector()
    assert empty.to_timing_dict() == {
        "llm_dns_ms": None,
        "llm_tcp_connect_ms": None,
        "llm_tls_handshake_ms": None,
        "llm_request_send_ms": None,
        "llm_server_ttfb_ms": None,
        "llm_connection_reused": None,
    }


def test_tracing_transport_wrapper_chains_async_trace_via_httpcore2_contract() -> None:
    """TracingAsyncHTTPTransport provides an async def callback satisfying httpcore2.Trace.atrace."""
    import httpcore2
    from httpcore2._trace import Trace as HttpCoreTrace

    observed_existing: list[str] = []

    class _InnerTransport(httpx2.AsyncBaseTransport):
        def __init__(self) -> None:
            self.seen_has_trace: list[bool] = []

        async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
            trace_cb = request.extensions.get("trace")
            self.seen_has_trace.append(callable(trace_cb))
            if callable(trace_cb):
                core_req = httpcore2.Request(
                    method=b"POST",
                    url=httpcore2.URL(scheme=b"https", host=b"example.invalid", port=443, target=b"/"),
                    extensions=dict(request.extensions),
                )
                conn_logger = logging.getLogger("httpcore2.connection")
                h11_logger = logging.getLogger("httpcore2.http11")
                # Drives real httpcore2._trace.Trace async context manager (requires coroutine callback).
                async with HttpCoreTrace("connect_tcp", conn_logger, core_req, {}):
                    pass
                async with HttpCoreTrace("start_tls", conn_logger, core_req, {}):
                    pass
                async with HttpCoreTrace("send_request_headers", h11_logger, core_req, {}):
                    pass
                async with HttpCoreTrace("send_request_body", h11_logger, core_req, {}):
                    pass
                async with HttpCoreTrace("receive_response_headers", h11_logger, core_req, {}):
                    pass
            return httpx2.Response(200, json={"ok": True})

    inner = _InnerTransport()
    transport = TracingAsyncHTTPTransport(inner=inner)
    collector = TransportTraceCollector()

    async def _existing_async_trace(ev: str, _info: Any) -> None:
        observed_existing.append(ev)

    async def _run() -> None:
        async with httpx2.AsyncClient(transport=transport) as client:
            # Untraced request has no collector bound
            await client.get("https://example.invalid/untraced")
            # Traced request with pre-existing async trace callback
            with use_transport_trace(collector):
                await client.post(
                    "https://example.invalid/traced",
                    json={"q": "hi"},
                    extensions={"trace": _existing_async_trace},
                )

    asyncio.run(_run())
    assert inner.seen_has_trace == [False, True]
    assert "http11.send_request_headers.started" in observed_existing
    assert "connection.connect_tcp.complete" in observed_existing
    assert "http11.receive_response_headers.complete" in observed_existing
    timing = collector.to_timing_dict()
    assert timing["llm_connection_reused"] is False
    assert timing["llm_tcp_connect_ms"] is not None
    assert timing["llm_tls_handshake_ms"] is not None
    assert timing["llm_request_send_ms"] is not None
    assert timing["llm_server_ttfb_ms"] is not None
    assert collector.instrumentation_errors == []


def test_tracing_transport_errors_are_recorded_without_breaking_requests_and_pool_preserved() -> None:
    """Trace callback failures never abort requests; default inner transport keeps SSL & pool limits."""
    from httpcore2._trace import Trace as HttpCoreTrace
    import httpcore2

    class _InnerTransport(httpx2.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
            core_req = httpcore2.Request(
                method=b"POST",
                url=httpcore2.URL(scheme=b"https", host=b"example.invalid", port=443, target=b"/"),
                extensions=dict(request.extensions),
            )
            h11_logger = logging.getLogger("httpcore2.http11")
            async with HttpCoreTrace("receive_response_headers", h11_logger, core_req, {}):
                pass
            return httpx2.Response(200, json={"ok": True})

    collector = TransportTraceCollector()

    def _boom_on_trace(_ev: str, _info: Any = None) -> None:
        raise RuntimeError("boom in collector")

    collector.on_trace_event = _boom_on_trace  # type: ignore[method-assign]
    transport = TracingAsyncHTTPTransport(inner=_InnerTransport())

    async def _run() -> httpx2.Response:
        async with httpx2.AsyncClient(transport=transport) as client:
            with use_transport_trace(collector):
                return await client.post("https://example.invalid/traced")

    resp = asyncio.run(_run())
    assert resp.status_code == 200
    assert len(collector.instrumentation_errors) >= 1
    assert "RuntimeError: boom in collector" in collector.instrumentation_errors[0]
    assert collector.to_timing_dict()["llm_server_ttfb_ms"] is None

    # Default transport preserves SSL context and httpcore2 AsyncConnectionPool settings
    default_transport = TracingAsyncHTTPTransport()
    pool = default_transport.inner._pool  # type: ignore[attr-defined]
    assert getattr(pool, "_keepalive_expiry", None) == 5.0
    assert getattr(pool, "_http1", None) is True
    assert getattr(pool, "_http2", None) is False
    asyncio.run(default_transport.aclose())


def test_turn_latency_metrics_null_safe_transport_population(tmp_path: Path) -> None:
    """TurnLatencyMetrics carries transport fields via GeminiLLM -> Provider -> Router -> CallLoop."""
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            interactions=SimpleNamespace(
                create=lambda **_kw: None,
            )
        )
    )
    async def _fake_create(**_kw: Any) -> Any:
        async def _events() -> AsyncIterator[Any]:
            yield SimpleNamespace(
                event_type="step.delta",
                delta=SimpleNamespace(type="text", text="बहुत बढ़िया, आपकी qualification note हो गई है।"),
            )
            yield SimpleNamespace(
                event_type="interaction.completed",
                interaction=SimpleNamespace(
                    status="completed",
                    usage={"total_input_tokens": 120, "total_output_tokens": 14},
                ),
            )

        return _events()

    fake_client.aio.interactions.create = _fake_create
    llm = GeminiLLM(_base_settings(tmp_path), client_factory=lambda _k: fake_client)
    provider = GeminiProvider(llm, model_name="gemini-3.5-flash-lite")
    router = FallbackLLMRouter(
        provider,
        fallback=None,
        fallback_enabled=False,
    )

    async def _consume() -> None:
        chunks = [c async for c in router.generate_stream("हाँ, मैंने mechanical diploma किया है।", turn_id=1)]
        assert "".join(chunks).startswith("बहुत बढ़िया")

    asyncio.run(_consume())
    metrics = TurnLatencyMetrics(turn_id=1, streaming_used=True, t_llm_request=1.0)
    _populate_llm_turn_metrics(metrics, gemini=router, used_forced_reply=False)
    d = metrics.to_log_dict()
    # Because fake_client bypasses httpcore2, transport sub-fields must stay None (never fabricated 0)
    for key in (
        "llm_dns_ms",
        "llm_tcp_connect_ms",
        "llm_tls_handshake_ms",
        "llm_request_send_ms",
        "llm_server_ttfb_ms",
        "llm_connection_reused",
    ):
        assert key in d and d[key] is None

    # Now verify production default GeminiLLM installs TracingAsyncHTTPTransport cleanly
    prod_llm = GeminiLLM(_base_settings(tmp_path))
    async_httpx = prod_llm._client._api_client._async_httpx_client  # noqa: SLF001
    assert isinstance(async_httpx._transport, TracingAsyncHTTPTransport)  # noqa: SLF001
    asyncio.run(prod_llm.close())


def test_benchmark_normalizes_both_endpoints_skips_thoughts_and_aggregates(
    tmp_path: Path,
) -> None:
    """Isolated benchmark runners normalize Interactions & GenerateContent streams + P50/P95 tables."""
    scenario = build_default_scenario(model="gemini-3.5-flash-lite")
    assert "Test Candidate" in scenario.system_instruction
    assert "B.Tech Qualification" in scenario.system_instruction

    class _FakeInteractionsClient:
        def __init__(self) -> None:
            self.aio = SimpleNamespace(
                interactions=SimpleNamespace(create=self._create),
                aclose=self._aclose,
            )

        async def _aclose(self) -> None:
            return None

        async def _create(self, **_kw: Any) -> AsyncIterator[Any]:
            async def _gen() -> AsyncIterator[Any]:
                await asyncio.sleep(0.015)
                yield SimpleNamespace(
                    event_type="step.delta",
                    delta=SimpleNamespace(type="text", text="बहुत बढ़िया! क्या आप अभी job करते हैं?"),
                )
                yield SimpleNamespace(
                    event_type="interaction.completed",
                    interaction=SimpleNamespace(
                        status="completed",
                        usage={"total_input_tokens": 2100, "total_output_tokens": 18, "total_thought_tokens": 5},
                    ),
                )

            return _gen()

    class _FakeGenerateContentClient:
        def __init__(self) -> None:
            self.aio = SimpleNamespace(
                models=SimpleNamespace(generate_content_stream=self._stream),
                aclose=self._aclose,
            )

        async def _aclose(self) -> None:
            return None

        async def _stream(self, **_kw: Any) -> AsyncIterator[Any]:
            async def _gen() -> AsyncIterator[Any]:
                await asyncio.sleep(0.008)
                # Thought chunk must be excluded from text extraction
                yield SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=SimpleNamespace(
                                parts=[SimpleNamespace(text="internal reasoning", thought=True)]
                            ),
                            finish_reason=None,
                        )
                    ],
                    usage_metadata=None,
                )
                yield SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=SimpleNamespace(
                                parts=[
                                    SimpleNamespace(
                                        text="समझ गई! क्या आप अभी job करते हैं?",
                                        thought=False,
                                    )
                                ]
                            ),
                            finish_reason="STOP",
                        )
                    ],
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=2050,
                        candidates_token_count=16,
                        thoughts_token_count=4,
                        total_token_count=2070,
                    ),
                )

            return _gen()

    res_a = asyncio.run(
        run_interactions_once(_FakeInteractionsClient(), scenario, phase="measured", run_index=1)
    )
    res_b = asyncio.run(
        run_generate_content_once(_FakeGenerateContentClient(), scenario, phase="measured", run_index=1)
    )
    assert res_a.success is True and res_a.contains_devanagari is True and res_a.contains_latin is True
    assert res_a.input_tokens == 2100 and res_a.output_tokens == 18 and res_a.thought_tokens == 5
    assert res_a.finish_reason == "completed" and res_a.first_sentence_ms is not None

    assert res_b.success is True and "internal reasoning" not in res_b.response_text
    assert res_b.response_text == "समझ गई! क्या आप अभी job करते हैं?"
    assert res_b.input_tokens == 2050 and res_b.output_tokens == 16 and res_b.thought_tokens == 4
    assert res_b.finish_reason == "STOP" and res_b.first_sentence_ms is not None

    # Test full benchmark alternation + failure/timeout isolation
    call_seq: list[tuple[str, str, int]] = []

    async def _fake_runner_a(_c: Any, _sc: BenchmarkScenario, ph: str, idx: int) -> Any:
        call_seq.append((ENDPOINT_INTERACTIONS, ph, idx))
        if ph == "measured" and idx == 2:
            return await run_interactions_once(
                _FailingClient(TimeoutError("simulated timeout")),
                _sc,
                phase=ph,
                run_index=idx,
            )
        res = await run_interactions_once(_FakeInteractionsClient(), _sc, phase=ph, run_index=idx)
        res.llm_connection_reused = ph != "cold"
        return res

    async def _fake_runner_b(_c: Any, _sc: BenchmarkScenario, ph: str, idx: int) -> Any:
        call_seq.append((ENDPOINT_GENERATE_CONTENT, ph, idx))
        res = await run_generate_content_once(_FakeGenerateContentClient(), _sc, phase=ph, run_index=idx)
        res.llm_connection_reused = ph != "cold"
        return res

    # Also test error/timeout handling inside run_interactions_once / run_generate_content_once directly
    class _FailingClient:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc
            self.aio = SimpleNamespace(
                interactions=SimpleNamespace(create=self._fail),
                models=SimpleNamespace(generate_content_stream=self._fail),
            )

        async def _fail(self, **_kw: Any) -> Any:
            raise self._exc

    err_a = asyncio.run(
        run_interactions_once(_FailingClient(TimeoutError("deadline")), scenario, phase="measured", run_index=1)
    )
    err_b = asyncio.run(
        run_generate_content_once(_FailingClient(RuntimeError("503")), scenario, phase="measured", run_index=1)
    )
    assert err_a.success is False and err_a.timed_out is True and "deadline" in (err_a.error or "")
    assert err_b.success is False and err_b.timed_out is False and "503" in (err_b.error or "")

    report = asyncio.run(
        run_ab_benchmark(
            scenario=scenario,
            cold_runs=1,
            warmup_runs=1,
            measured_runs=3,
            inter_request_delay_s=0.0,
            client_factory=lambda: SimpleNamespace(aio=SimpleNamespace()),
            interactions_runner=_fake_runner_a,
            generate_content_runner=_fake_runner_b,
        )
    )
    # Alternating order verified: (A,B), (B,A), (A,B) on measured runs
    measured_seq = [item for item in call_seq if item[1] == "measured"]
    assert measured_seq == [
        (ENDPOINT_INTERACTIONS, "measured", 1),
        (ENDPOINT_GENERATE_CONTENT, "measured", 1),
        (ENDPOINT_GENERATE_CONTENT, "measured", 2),
        (ENDPOINT_INTERACTIONS, "measured", 2),
        (ENDPOINT_INTERACTIONS, "measured", 3),
        (ENDPOINT_GENERATE_CONTENT, "measured", 3),
    ]
    agg_a = aggregate_endpoint_results(ENDPOINT_INTERACTIONS, [res_a, err_a])
    agg_b = aggregate_endpoint_results(ENDPOINT_GENERATE_CONTENT, [res_b])
    assert agg_a.successful_runs == 1 and agg_a.error_count == 1 and agg_a.timeout_count == 1
    assert agg_a.metrics["llm_dns_ms"].p50 is None
    md = format_comparison_markdown(agg_a, agg_b)
    assert "Interactions API (`interactions`)" in md and "null" in md
    assert report["total_api_requests"] == 10

    # Verify create_traced_gemini_client attaches TracingAsyncHTTPTransport without making network calls
    traced_client = create_traced_gemini_client("dummy-key")
    assert isinstance(
        traced_client._api_client._async_httpx_client._transport,  # noqa: SLF001
        TracingAsyncHTTPTransport,
    )
    assert tmp_path.exists()


def test_benchmark_settings_load_without_sarvam_credentials_and_main_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Benchmark settings loader succeeds without SARVAM_API_KEY and preserves Gemini config."""
    import benchmarks.gemini_endpoint_benchmark as bench_mod
    from config.settings import ConfigurationError

    for var in ("SARVAM_API_KEY", "GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_TIMEOUT_SECONDS"):
        monkeypatch.delenv(var, raising=False)

    env_gemini_only = tmp_path / ".env.gemini_only"
    env_gemini_only.write_text(
        "GEMINI_API_KEY=g-only-test\n"
        "GEMINI_MODEL=gemini-3.5-flash-lite\n"
        "GEMINI_TIMEOUT_SECONDS=45\n",
        encoding="utf-8",
    )
    loaded = bench_mod._load_benchmark_settings(  # noqa: SLF001
        env_path=env_gemini_only,
        override_env=True,
    )
    assert loaded.sarvam_api_key == ""
    assert loaded.gemini_api_key == "g-only-test"
    assert loaded.gemini_model == "gemini-3.5-flash-lite"
    assert loaded.gemini_timeout_seconds == pytest.approx(45.0)

    # Missing GEMINI_API_KEY must still fail cleanly with ConfigurationError.
    env_no_key = tmp_path / ".env.no_key"
    env_no_key.write_text("GEMINI_MODEL=gemini-3.5-flash-lite\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        bench_mod._load_benchmark_settings(env_path=env_no_key, override_env=True)  # noqa: SLF001

    # Verify benchmark main() loads Sarvam-free settings without TypeError or live API calls.
    captured: dict[str, Any] = {}

    async def _fake_run_ab(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "markdown_measured": "measured-table",
            "markdown_cold": "cold-table",
        }

    monkeypatch.setattr(
        bench_mod,
        "_load_benchmark_settings",
        lambda: loaded,
    )
    monkeypatch.setattr(bench_mod, "run_ab_benchmark", _fake_run_ab)
    rc = bench_mod.main(["--cold-runs", "1", "--warmup", "3", "--runs", "10"])
    assert rc == 0
    assert captured["scenario"].model == "gemini-3.5-flash-lite"
    assert captured["cold_runs"] == 1
    assert captured["warmup_runs"] == 3
    assert captured["measured_runs"] == 10
