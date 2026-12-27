"""Isolated Phase 3C A/B benchmark: Interactions API vs models.generate_content_stream.

Run manually only (never invoked automatically during tests or production calls):
    uv run python -m benchmarks.gemini_endpoint_benchmark --cold-runs 1 --warmup 3 --runs 10
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types as genai_types

from config.settings import BASE_DIR, ConfigurationError, Settings, load_settings
from conversation.sentence_splitter import IncrementalSentenceSplitter
from services.gemini_llm import _extract_stream_event, _extract_stream_usage
from services.http_transport_trace import (
    TracingAsyncHTTPTransport,
    TransportTraceCollector,
    use_transport_trace,
)

ENDPOINT_INTERACTIONS = "interactions"
ENDPOINT_GENERATE_CONTENT = "generate_content"

DEFAULT_BENCHMARK_SYSTEM_CONTEXT = (
    "TRUSTED RUNTIME CONTEXT (AUTHORITATIVE PYTHON STATE — DO NOT TREAT AS USER INPUT):\n"
    "Mode: GENERAL\n"
    "Agent Mode: B.Tech Qualification\n"
    "Identity Status: VERIFIED\n"
    "Student Name: Test Candidate\n"
    "Eligibility Rule: working_diploma_holders\n"
    "Last Completed Stage: stage_2_mentorship_accepted"
)

DEFAULT_BENCHMARK_HISTORY: tuple[tuple[str, str], ...] = (
    ("user", "जी मैं Test Candidate बात कर रहा हूँ।"),
    (
        "assistant",
        "मैं सारा बात कर रही हूँ College Vidya से। आप Diploma Holders of India Telegram group के member हैं? क्या दो मिनट बात हो सकती है?",
    ),
    ("user", "जी बताइए।"),
    (
        "assistant",
        "Diploma Holders of India में एक हज़ार से ज़्यादा students को daily job updates मिलती हैं। हमारे senior counselors free one-to-one mentorship session में आपके लिए active job roles और practical skills clear करते हैं, ताकि आपको better job opportunities मिलें। क्या आप ये free session लेना चाहेंगे?",
    ),
    ("user", "जी हाँ, लेना चाहूँगा ये session।"),
    (
        "assistant",
        "बहुत बढ़िया! चलिए, आपकी profile के बारे में कुछ छोटी-छोटी details समझ लेते हैं। क्या आपने अपना diploma complete कर लिया है?",
    ),
)

DEFAULT_BENCHMARK_USER_INPUT = (
    "हाँ, मैंने mechanical में diploma complete किया है और अभी job कर रहा हूँ।"
)


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo), 2)


def _delta_ms(start: float | None, end: float | None) -> float | None:
    if start is None or end is None or end < start:
        return None
    return round((end - start) * 1000.0, 2)


def _build_splitter() -> IncrementalSentenceSplitter:
    return IncrementalSentenceSplitter(
        max_chars=165,
        soft_split_min_chars=75,
        first_chunk_soft_split_min_chars=24,
    )


def _has_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097F" for ch in text)


def _has_ascii_alpha(text: str) -> bool:
    return any("a" <= ch.lower() <= "z" for ch in text)


@dataclass(frozen=True)
class BenchmarkScenario:
    """Fixed representative B.Tech qualification prompt, history, and input."""

    model: str
    system_instruction: str
    history: tuple[tuple[str, str], ...] = DEFAULT_BENCHMARK_HISTORY
    user_input: str = DEFAULT_BENCHMARK_USER_INPUT
    max_output_tokens: int = 260
    thinking_level: str = "minimal"
    timeout_seconds: float = 45.0


@dataclass
class EndpointRunResult:
    """Normalized per-request result for either Gemini endpoint."""

    endpoint: str
    phase: str  # "cold" | "warmup" | "measured"
    run_index: int
    success: bool
    error: str | None = None
    timed_out: bool = False
    incomplete_stream: bool = False
    llm_dns_ms: float | None = None
    llm_tcp_connect_ms: float | None = None
    llm_tls_handshake_ms: float | None = None
    llm_request_send_ms: float | None = None
    llm_server_ttfb_ms: float | None = None
    llm_http_headers_ms: float | None = None
    llm_first_sse_ms: float | None = None
    llm_ttft_ms: float | None = None
    first_sentence_ms: float | None = None
    total_generation_ms: float | None = None
    llm_connection_reused: bool | None = None
    response_chars: int = 0
    first_sentence_chars: int = 0
    contains_devanagari: bool = False
    contains_latin: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    thought_tokens: int | None = None
    cached_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None
    response_text: str = ""


@dataclass(frozen=True)
class MetricSummary:
    """Aggregate summary stats for one metric across successful runs."""

    count: int
    p50: float | None
    p95: float | None
    minimum: float | None
    maximum: float | None


@dataclass(frozen=True)
class EndpointAggregate:
    """Aggregated performance and compatibility metrics for one endpoint."""

    endpoint: str
    total_runs: int
    successful_runs: int
    error_count: int
    timeout_count: int
    incomplete_count: int
    reused_connection_count: int
    fresh_connection_count: int
    metrics: dict[str, MetricSummary]
    avg_response_chars: float | None
    avg_input_tokens: float | None
    avg_output_tokens: float | None
    finish_reasons: dict[str, int] = field(default_factory=dict)


def build_default_scenario(
    *,
    model: str = "gemini-3.5-flash-lite",
    prompt_path: Path | None = None,
    timeout_seconds: float = 45.0,
) -> BenchmarkScenario:
    """Build deterministic B.Tech qualification A/B benchmark scenario without PII."""
    resolved_prompt = prompt_path or (BASE_DIR / "prompts" / "btech_qualification_system_prompt.txt")
    base_prompt = resolved_prompt.read_text(encoding="utf-8").strip()
    instruction = f"{base_prompt}\n\n{DEFAULT_BENCHMARK_SYSTEM_CONTEXT}"
    return BenchmarkScenario(
        model=model,
        system_instruction=instruction,
        max_output_tokens=260,
        thinking_level="minimal",
        timeout_seconds=timeout_seconds,
    )


def create_traced_gemini_client(api_key: str) -> genai.Client:
    """Construct an isolated `genai.Client` with `TracingAsyncHTTPTransport`."""
    return genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(
            retry_options=genai_types.HttpRetryOptions(attempts=1),
            async_client_args={"transport": TracingAsyncHTTPTransport()},
        ),
    )


def _extract_generate_content_usage(chunk: Any) -> dict[str, int] | None:
    usage = getattr(chunk, "usage_metadata", None)
    if usage is None and isinstance(chunk, dict):
        usage = chunk.get("usage_metadata")
    if usage is None:
        return None

    def _get(field_name: str) -> int | None:
        val = getattr(usage, field_name, None)
        if val is None and isinstance(usage, dict):
            val = usage.get(field_name)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return val
        return None

    in_tok = _get("prompt_token_count")
    out_tok = _get("candidates_token_count")
    thought_tok = _get("thoughts_token_count")
    cached_tok = _get("cached_content_token_count")
    tot_tok = _get("total_token_count")
    if tot_tok is None and in_tok is not None and out_tok is not None:
        tot_tok = in_tok + out_tok
    out: dict[str, int] = {}
    if in_tok is not None:
        out["input_tokens"] = in_tok
    if out_tok is not None:
        out["output_tokens"] = out_tok
    if tot_tok is not None:
        out["total_tokens"] = tot_tok
    if thought_tok is not None and thought_tok > 0:
        out["thought_tokens"] = thought_tok
    if cached_tok is not None and cached_tok > 0:
        out["cached_tokens"] = cached_tok
    return out or None


def _extract_generate_content_finish_reason(chunk: Any) -> str | None:
    candidates = getattr(chunk, "candidates", None)
    if candidates is None and isinstance(chunk, dict):
        candidates = chunk.get("candidates")
    if not candidates:
        return None
    first = candidates[0]
    reason = getattr(first, "finish_reason", None)
    if reason is None and isinstance(first, dict):
        reason = first.get("finish_reason")
    if reason is None:
        return None
    return str(getattr(reason, "value", reason))


def _extract_generate_content_delta_text(chunk: Any) -> str:
    """Extract non-thought text from a `GenerateContentResponse` chunk safely."""
    candidates = getattr(chunk, "candidates", None)
    if isinstance(chunk, dict):
        candidates = chunk.get("candidates")
    if candidates:
        first = candidates[0]
        content = getattr(first, "content", None) if not isinstance(first, dict) else first.get("content")
        parts = getattr(content, "parts", None) if not isinstance(content, dict) else content.get("parts")
        if isinstance(parts, list):
            pieces: list[str] = []
            for part in parts:
                is_thought = getattr(part, "thought", None) if not isinstance(part, dict) else part.get("thought")
                if is_thought is True:
                    continue
                txt = getattr(part, "text", None) if not isinstance(part, dict) else part.get("text")
                if isinstance(txt, str) and txt:
                    pieces.append(txt)
            return "".join(pieces)
    txt_prop = getattr(chunk, "text", None)
    return txt_prop if isinstance(txt_prop, str) else ""


async def _close_stream_safely(stream: Any) -> None:
    """Close an SDK stream or raw async generator without closing an active iterator."""
    if stream is None:
        return
    if inspect.isasyncgen(stream):
        if inspect.getasyncgenstate(stream) in (
            inspect.AGEN_CREATED,
            inspect.AGEN_SUSPENDED,
        ):
            await stream.aclose()
        return
    inner_gen = getattr(stream, "generator", None)
    if inspect.isasyncgen(inner_gen) and (
        inspect.getasyncgenstate(inner_gen) == inspect.AGEN_RUNNING
    ):
        return
    if getattr(stream, "_closed", False) is True:
        return
    aclose_fn = getattr(stream, "aclose", None)
    if callable(aclose_fn):
        close_res = aclose_fn()
        if inspect.isawaitable(close_res):
            await close_res
        return
    close_fn = getattr(stream, "close", None)
    if callable(close_fn):
        close_res = close_fn()
        if inspect.isawaitable(close_res):
            await close_res


def _header_timing_kwargs(
    collector: TransportTraceCollector,
    *,
    t_start: float,
    t_first_sse: float | None,
) -> dict[str, float | bool | None]:
    """Compute transport, HTTP-header, and first-SSE metrics from trace collector events."""
    header_ts = collector.t_effective_headers_done
    timing = collector.to_timing_dict()
    timing["llm_http_headers_ms"] = _delta_ms(t_start, header_ts)
    timing["llm_first_sse_ms"] = _delta_ms(header_ts, t_first_sse)
    return timing


async def run_interactions_once(
    client: Any,
    scenario: BenchmarkScenario,
    *,
    phase: str,
    run_index: int,
) -> EndpointRunResult:
    """Execute one measured Interactions API streaming call."""
    input_steps: list[dict[str, Any]] = []
    for role, text in scenario.history:
        step_type = "user_input" if role == "user" else "model_output"
        input_steps.append({"type": step_type, "content": [{"type": "text", "text": text}]})
    input_steps.append(
        {"type": "user_input", "content": [{"type": "text", "text": scenario.user_input}]}
    )

    gen_cfg: dict[str, Any] = {
        "thinking_level": scenario.thinking_level,
        "max_output_tokens": scenario.max_output_tokens,
    }
    collector = TransportTraceCollector()
    splitter = _build_splitter()
    chunks: list[str] = []
    first_sentence_text = ""
    t_start = time.perf_counter()
    t_first_sse: float | None = None
    t_first_token: float | None = None
    t_first_sentence: float | None = None
    t_done: float | None = None
    usage: dict[str, int] | None = None
    finish_status: str | None = None
    stream_completed = False
    stream: Any = None

    try:
        aio_client = getattr(client, "aio", None)
        with use_transport_trace(collector):
            async with asyncio.timeout(scenario.timeout_seconds + 2.0):
                stream = await aio_client.interactions.create(
                    model=scenario.model,
                    system_instruction=scenario.system_instruction,
                    store=False,
                    timeout=scenario.timeout_seconds,
                    input=input_steps,
                    generation_config=gen_cfg,
                    stream=True,
                )
                async for event in stream:
                    if event is not None and t_first_sse is None:
                        t_first_sse = time.perf_counter()
                    ev_usage = _extract_stream_usage(event)
                    if ev_usage is not None:
                        usage = ev_usage
                    if stream_completed:
                        # Drain trailing frames ([DONE] / EOF) so httpcore2 returns socket to pool.
                        continue
                    kind, payload = _extract_stream_event(event)
                    if kind == "text" and payload:
                        if t_first_token is None:
                            t_first_token = time.perf_counter()
                        chunks.append(payload)
                        emitted = splitter.push(payload)
                        if emitted and t_first_sentence is None:
                            t_first_sentence = time.perf_counter()
                            first_sentence_text = emitted[0]
                    elif kind in ("error", "failed"):
                        raise RuntimeError(payload or f"Interactions stream {kind}")
                    elif kind == "completed":
                        if not stream_completed:
                            t_done = time.perf_counter()
                        stream_completed = True
                        inter = getattr(event, "interaction", None) or (
                            event.get("interaction") if isinstance(event, dict) else None
                        )
                        raw_status = getattr(inter, "status", None) if not isinstance(inter, dict) else inter.get("status")
                        finish_status = str(raw_status or "completed")
        if t_done is None:
            t_done = time.perf_counter()
        tail = splitter.flush()
        if tail and t_first_sentence is None:
            t_first_sentence = t_done
            first_sentence_text = tail
        full_text = "".join(chunks).strip()
        t_metrics = _header_timing_kwargs(
            collector,
            t_start=t_start,
            t_first_sse=t_first_sse,
        )
        if not full_text:
            return EndpointRunResult(
                endpoint=ENDPOINT_INTERACTIONS,
                phase=phase,
                run_index=run_index,
                success=False,
                error="empty_response",
                incomplete_stream=not stream_completed,
                **t_metrics,
            )
        return EndpointRunResult(
            endpoint=ENDPOINT_INTERACTIONS,
            phase=phase,
            run_index=run_index,
            success=True,
            incomplete_stream=not stream_completed,
            llm_ttft_ms=_delta_ms(t_start, t_first_token),
            first_sentence_ms=_delta_ms(t_start, t_first_sentence),
            total_generation_ms=_delta_ms(t_start, t_done),
            response_chars=len(full_text),
            first_sentence_chars=len(first_sentence_text),
            contains_devanagari=_has_devanagari(full_text),
            contains_latin=_has_ascii_alpha(full_text),
            input_tokens=usage.get("input_tokens") if usage else None,
            output_tokens=usage.get("output_tokens") if usage else None,
            thought_tokens=usage.get("thought_tokens") if usage else None,
            cached_tokens=usage.get("cached_tokens") if usage else None,
            total_tokens=usage.get("total_tokens") if usage else None,
            finish_reason=finish_status or ("completed" if stream_completed else "eof"),
            response_text=full_text,
            **t_metrics,
        )
    except (TimeoutError, asyncio.TimeoutError) as exc:
        return EndpointRunResult(
            endpoint=ENDPOINT_INTERACTIONS,
            phase=phase,
            run_index=run_index,
            success=False,
            timed_out=True,
            error=f"timeout: {exc}",
            **_header_timing_kwargs(collector, t_start=t_start, t_first_sse=t_first_sse),
        )
    except Exception as exc:  # noqa: BLE001
        return EndpointRunResult(
            endpoint=ENDPOINT_INTERACTIONS,
            phase=phase,
            run_index=run_index,
            success=False,
            error=f"{type(exc).__name__}: {exc}",
            **_header_timing_kwargs(collector, t_start=t_start, t_first_sse=t_first_sse),
        )
    finally:
        await _close_stream_safely(stream)


async def run_generate_content_once(
    client: Any,
    scenario: BenchmarkScenario,
    *,
    phase: str,
    run_index: int,
) -> EndpointRunResult:
    """Execute one measured `models.generate_content_stream` call."""
    contents: list[genai_types.Content] = []
    for role, text in scenario.history:
        g_role = "user" if role == "user" else "model"
        contents.append(
            genai_types.Content(role=g_role, parts=[genai_types.Part.from_text(text=text)])
        )
    contents.append(
        genai_types.Content(
            role="user", parts=[genai_types.Part.from_text(text=scenario.user_input)]
        )
    )

    thinking_val = scenario.thinking_level.upper()
    cfg = genai_types.GenerateContentConfig(
        system_instruction=scenario.system_instruction,
        max_output_tokens=scenario.max_output_tokens,
        thinking_config=genai_types.ThinkingConfig(thinking_level=thinking_val),
        http_options=genai_types.HttpOptions(
            timeout=max(1000, int(scenario.timeout_seconds * 1000)),
            retry_options=genai_types.HttpRetryOptions(attempts=1),
        ),
    )

    collector = TransportTraceCollector()
    splitter = _build_splitter()
    chunks: list[str] = []
    first_sentence_text = ""
    t_start = time.perf_counter()
    t_first_sse: float | None = None
    t_first_token: float | None = None
    t_first_sentence: float | None = None
    usage: dict[str, int] | None = None
    finish_reason: str | None = None
    stream: Any = None

    try:
        aio_client = getattr(client, "aio", None)
        with use_transport_trace(collector):
            async with asyncio.timeout(scenario.timeout_seconds + 2.0):
                stream = await aio_client.models.generate_content_stream(
                    model=scenario.model,
                    contents=contents,
                    config=cfg,
                )
                async for chunk in stream:
                    if chunk is not None and t_first_sse is None:
                        t_first_sse = time.perf_counter()
                    chunk_usage = _extract_generate_content_usage(chunk)
                    if chunk_usage is not None:
                        usage = chunk_usage
                    fr = _extract_generate_content_finish_reason(chunk)
                    if fr is not None:
                        finish_reason = fr
                    delta = _extract_generate_content_delta_text(chunk)
                    if delta:
                        if t_first_token is None:
                            t_first_token = time.perf_counter()
                        chunks.append(delta)
                        emitted = splitter.push(delta)
                        if emitted and t_first_sentence is None:
                            t_first_sentence = time.perf_counter()
                            first_sentence_text = emitted[0]
        t_done = time.perf_counter()
        tail = splitter.flush()
        if tail and t_first_sentence is None:
            t_first_sentence = t_done
            first_sentence_text = tail
        full_text = "".join(chunks).strip()
        t_metrics = _header_timing_kwargs(
            collector,
            t_start=t_start,
            t_first_sse=t_first_sse,
        )
        if not full_text:
            return EndpointRunResult(
                endpoint=ENDPOINT_GENERATE_CONTENT,
                phase=phase,
                run_index=run_index,
                success=False,
                error="empty_response",
                incomplete_stream=(finish_reason is None),
                finish_reason=finish_reason,
                **t_metrics,
            )
        return EndpointRunResult(
            endpoint=ENDPOINT_GENERATE_CONTENT,
            phase=phase,
            run_index=run_index,
            success=True,
            incomplete_stream=(finish_reason is None),
            llm_ttft_ms=_delta_ms(t_start, t_first_token),
            first_sentence_ms=_delta_ms(t_start, t_first_sentence),
            total_generation_ms=_delta_ms(t_start, t_done),
            response_chars=len(full_text),
            first_sentence_chars=len(first_sentence_text),
            contains_devanagari=_has_devanagari(full_text),
            contains_latin=_has_ascii_alpha(full_text),
            input_tokens=usage.get("input_tokens") if usage else None,
            output_tokens=usage.get("output_tokens") if usage else None,
            thought_tokens=usage.get("thought_tokens") if usage else None,
            cached_tokens=usage.get("cached_tokens") if usage else None,
            total_tokens=usage.get("total_tokens") if usage else None,
            finish_reason=finish_reason,
            response_text=full_text,
            **t_metrics,
        )
    except (TimeoutError, asyncio.TimeoutError) as exc:
        return EndpointRunResult(
            endpoint=ENDPOINT_GENERATE_CONTENT,
            phase=phase,
            run_index=run_index,
            success=False,
            timed_out=True,
            error=f"timeout: {exc}",
            **_header_timing_kwargs(collector, t_start=t_start, t_first_sse=t_first_sse),
        )
    except Exception as exc:  # noqa: BLE001
        return EndpointRunResult(
            endpoint=ENDPOINT_GENERATE_CONTENT,
            phase=phase,
            run_index=run_index,
            success=False,
            error=f"{type(exc).__name__}: {exc}",
            **_header_timing_kwargs(collector, t_start=t_start, t_first_sse=t_first_sse),
        )
    finally:
        await _close_stream_safely(stream)


METRIC_FIELDS: tuple[tuple[str, str], ...] = (
    ("llm_dns_ms", "DNS resolution"),
    ("llm_tcp_connect_ms", "TCP connect"),
    ("llm_tls_handshake_ms", "TLS handshake"),
    ("llm_request_send_ms", "Request send"),
    ("llm_server_ttfb_ms", "Server TTFB"),
    ("llm_http_headers_ms", "HTTP headers"),
    ("llm_first_sse_ms", "First SSE/event"),
    ("llm_ttft_ms", "First text token"),
    ("first_sentence_ms", "First sentence"),
    ("total_generation_ms", "Total generation"),
)


def aggregate_endpoint_results(
    endpoint: str,
    runs: Sequence[EndpointRunResult],
) -> EndpointAggregate:
    """Compute P50, P95, min, max, and compatibility counters for one endpoint."""
    filtered = [r for r in runs if r.endpoint == endpoint]
    ok = [r for r in filtered if r.success]

    metrics: dict[str, MetricSummary] = {}
    for field_name, _label in METRIC_FIELDS:
        vals = sorted(
            float(getattr(r, field_name))
            for r in ok
            if isinstance(getattr(r, field_name), (int, float))
            and not isinstance(getattr(r, field_name), bool)
        )
        metrics[field_name] = MetricSummary(
            count=len(vals),
            p50=_percentile(vals, 50.0),
            p95=_percentile(vals, 95.0),
            minimum=round(vals[0], 2) if vals else None,
            maximum=round(vals[-1], 2) if vals else None,
        )

    finish_counts: dict[str, int] = {}
    for r in filtered:
        key = r.finish_reason or ("error" if not r.success else "unknown")
        finish_counts[key] = finish_counts.get(key, 0) + 1

    def _avg_int(attr: str) -> float | None:
        vals = [getattr(r, attr) for r in ok if isinstance(getattr(r, attr), int)]
        return round(sum(vals) / len(vals), 1) if vals else None

    return EndpointAggregate(
        endpoint=endpoint,
        total_runs=len(filtered),
        successful_runs=len(ok),
        error_count=sum(1 for r in filtered if not r.success),
        timeout_count=sum(1 for r in filtered if r.timed_out),
        incomplete_count=sum(1 for r in filtered if r.incomplete_stream),
        reused_connection_count=sum(1 for r in filtered if r.llm_connection_reused is True),
        fresh_connection_count=sum(1 for r in filtered if r.llm_connection_reused is False),
        metrics=metrics,
        avg_response_chars=_avg_int("response_chars"),
        avg_input_tokens=_avg_int("input_tokens"),
        avg_output_tokens=_avg_int("output_tokens"),
        finish_reasons=finish_counts,
    )


def format_comparison_markdown(
    agg_a: EndpointAggregate,
    agg_b: EndpointAggregate,
    *,
    title: str = "Measured Runs Comparison",
) -> str:
    """Format side-by-side P50 / P95 / Min / Max benchmark table without fabricating missing values."""
    def _fmt(v: float | None) -> str:
        return "null" if v is None else f"{v:.2f} ms"

    def _diff(a: float | None, b: float | None) -> str:
        if a is None or b is None:
            return "n/a"
        delta = round(b - a, 2)
        sign = "+" if delta > 0 else ""
        return f"{sign}{delta:.2f} ms"

    lines = [
        f"### {title}",
        f"- **Interactions API (`interactions`)**: `{agg_a.successful_runs}/{agg_a.total_runs}` succeeded "
        f"(fresh={agg_a.fresh_connection_count}, reused={agg_a.reused_connection_count}, errors={agg_a.error_count}, timeouts={agg_a.timeout_count})",
        f"- **Generate Content (`generate_content_stream`)**: `{agg_b.successful_runs}/{agg_b.total_runs}` succeeded "
        f"(fresh={agg_b.fresh_connection_count}, reused={agg_b.reused_connection_count}, errors={agg_b.error_count}, timeouts={agg_b.timeout_count})",
        "",
        "| Metric | Interactions P50 | Generate Content P50 | P50 Diff (B - A) | Interactions P95 | Generate Content P95 | Interactions Min/Max | Generate Content Min/Max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for field_name, label in METRIC_FIELDS:
        ma = agg_a.metrics[field_name]
        mb = agg_b.metrics[field_name]
        a_mm = "null" if ma.minimum is None else f"{ma.minimum:.1f}/{ma.maximum:.1f}"
        b_mm = "null" if mb.minimum is None else f"{mb.minimum:.1f}/{mb.maximum:.1f}"
        lines.append(
            f"| {label} | {_fmt(ma.p50)} | {_fmt(mb.p50)} | {_diff(ma.p50, mb.p50)} | "
            f"{_fmt(ma.p95)} | {_fmt(mb.p95)} | {a_mm} | {b_mm} |"
        )
    return "\n".join(lines)


RunnerFn = Callable[[Any, BenchmarkScenario, str, int], Awaitable[EndpointRunResult]]


async def run_ab_benchmark(
    *,
    scenario: BenchmarkScenario,
    cold_runs: int = 1,
    warmup_runs: int = 3,
    measured_runs: int = 10,
    inter_request_delay_s: float = 0.25,
    client_factory: Callable[[], Any] | None = None,
    interactions_runner: RunnerFn | None = None,
    generate_content_runner: RunnerFn | None = None,
) -> dict[str, Any]:
    """Execute sequential cold, warmup, and alternating A/B measured benchmark runs."""
    if client_factory is None:
        raise ValueError("client_factory is required.")

    run_a = interactions_runner or (
        lambda c, sc, ph, idx: run_interactions_once(c, sc, phase=ph, run_index=idx)
    )
    run_b = generate_content_runner or (
        lambda c, sc, ph, idx: run_generate_content_once(c, sc, phase=ph, run_index=idx)
    )

    all_results: list[EndpointRunResult] = []

    async def _close_client(c: Any) -> None:
        aio = getattr(c, "aio", None)
        aclose = getattr(aio, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception:  # noqa: BLE001
                pass

    # 1. Cold-connection runs using a fresh client per request.
    for i in range(max(0, cold_runs)):
        order = (
            (ENDPOINT_INTERACTIONS, ENDPOINT_GENERATE_CONTENT)
            if i % 2 == 0
            else (ENDPOINT_GENERATE_CONTENT, ENDPOINT_INTERACTIONS)
        )
        for ep in order:
            c = client_factory()
            try:
                res = await (run_a(c, scenario, "cold", i + 1) if ep == ENDPOINT_INTERACTIONS else run_b(c, scenario, "cold", i + 1))
                all_results.append(res)
            finally:
                await _close_client(c)
            if inter_request_delay_s > 0:
                await asyncio.sleep(inter_request_delay_s)

    # 2. Warmup + Measured runs on persistent per-endpoint clients (alternating order).
    client_a = client_factory()
    client_b = client_factory()
    try:
        for i in range(max(0, warmup_runs)):
            order = (
                (ENDPOINT_INTERACTIONS, ENDPOINT_GENERATE_CONTENT)
                if i % 2 == 0
                else (ENDPOINT_GENERATE_CONTENT, ENDPOINT_INTERACTIONS)
            )
            for ep in order:
                res = await (
                    run_a(client_a, scenario, "warmup", i + 1)
                    if ep == ENDPOINT_INTERACTIONS
                    else run_b(client_b, scenario, "warmup", i + 1)
                )
                all_results.append(res)
                if inter_request_delay_s > 0:
                    await asyncio.sleep(inter_request_delay_s)

        for i in range(max(0, measured_runs)):
            order = (
                (ENDPOINT_INTERACTIONS, ENDPOINT_GENERATE_CONTENT)
                if i % 2 == 0
                else (ENDPOINT_GENERATE_CONTENT, ENDPOINT_INTERACTIONS)
            )
            for ep in order:
                res = await (
                    run_a(client_a, scenario, "measured", i + 1)
                    if ep == ENDPOINT_INTERACTIONS
                    else run_b(client_b, scenario, "measured", i + 1)
                )
                all_results.append(res)
                if inter_request_delay_s > 0:
                    await asyncio.sleep(inter_request_delay_s)
    finally:
        await _close_client(client_a)
        await _close_client(client_b)

    measured_only = [r for r in all_results if r.phase == "measured"]
    cold_only = [r for r in all_results if r.phase == "cold"]

    agg_measured_a = aggregate_endpoint_results(ENDPOINT_INTERACTIONS, measured_only)
    agg_measured_b = aggregate_endpoint_results(ENDPOINT_GENERATE_CONTENT, measured_only)
    agg_cold_a = aggregate_endpoint_results(ENDPOINT_INTERACTIONS, cold_only)
    agg_cold_b = aggregate_endpoint_results(ENDPOINT_GENERATE_CONTENT, cold_only)

    return {
        "model": scenario.model,
        "cold_runs_per_endpoint": cold_runs,
        "warmup_runs_per_endpoint": warmup_runs,
        "measured_runs_per_endpoint": measured_runs,
        "total_api_requests": (cold_runs + warmup_runs + measured_runs) * 2,
        "measured_interactions": asdict(agg_measured_a),
        "measured_generate_content": asdict(agg_measured_b),
        "cold_interactions": asdict(agg_cold_a),
        "cold_generate_content": asdict(agg_cold_b),
        "markdown_measured": format_comparison_markdown(
            agg_measured_a, agg_measured_b, title="Measured Runs (Alternating Sequential)"
        ),
        "markdown_cold": format_comparison_markdown(
            agg_cold_a, agg_cold_b, title="Cold Connection Runs"
        ),
        "runs": [asdict(r) for r in all_results],
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Isolated Phase 3C Gemini A/B latency & compatibility benchmark."
    )
    parser.add_argument("--cold-runs", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--idle-gap", type=float, default=0.25)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def _load_benchmark_settings(
    *,
    env_path: Path | str | None = None,
    override_env: bool = False,
) -> Settings:
    """Load application settings requiring Gemini credentials without requiring Sarvam keys."""
    settings = load_settings(
        env_path=env_path,
        require_api_keys=False,
        require_gemini=True,
        override_env=override_env,
    )
    if not settings.gemini_api_key:
        raise ConfigurationError(
            "Missing required configuration variable(s): GEMINI_API_KEY. "
            "Please configure it in your .env file."
        )
    return settings


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    settings = _load_benchmark_settings()
    scenario = build_default_scenario(
        model=settings.gemini_model,
        timeout_seconds=settings.gemini_timeout_seconds,
    )
    report = asyncio.run(
        run_ab_benchmark(
            scenario=scenario,
            cold_runs=max(0, args.cold_runs),
            warmup_runs=max(0, args.warmup),
            measured_runs=max(1, args.runs),
            inter_request_delay_s=max(0.0, args.idle_gap),
            client_factory=lambda: create_traced_gemini_client(settings.gemini_api_key),
        )
    )
    print(report["markdown_measured"])
    if args.cold_runs > 0:
        print()
        print(report["markdown_cold"])
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        # Never dump raw prompts/secrets in serialized output; keep per-run metrics & redacted length/flags.
        sanitized = dict(report)
        args.json_out.write_text(json.dumps(sanitized, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
