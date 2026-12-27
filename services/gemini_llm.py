"""Google Gemini LLM service using the stateless Interactions API."""

from __future__ import annotations

import asyncio
import inspect
import logging
import random
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import httpx2
from google import genai
from google.genai import _interactions as interactions_errors
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from config.settings import Settings
from services.http_transport_trace import (
    TracingAsyncHTTPTransport,
    TransportTraceCollector,
    use_transport_trace,
)

logger = logging.getLogger("college_vidya_agent.gemini_llm")


class GeminiLLMError(RuntimeError):
    """Base exception for Gemini LLM operations."""


class GeminiAuthenticationError(GeminiLLMError):
    """Raised when GEMINI_API_KEY is missing or rejected."""


class GeminiConfigurationError(GeminiLLMError):
    """Raised when Gemini model or prompt configuration is invalid."""


class GeminiModelNotFoundError(GeminiLLMError):
    """Raised when the configured Gemini model does not exist or is unavailable."""


class GeminiRateLimitError(GeminiLLMError):
    """Raised when Gemini API rate limit or quota is exceeded."""


class GeminiTimeoutError(GeminiLLMError):
    """Raised when a Gemini API request times out."""


class GeminiNetworkError(GeminiLLMError):
    """Raised on network/transport errors while contacting Gemini."""


class GeminiEmptyResponseError(GeminiLLMError):
    """Raised when Gemini returns an empty or malformed response."""


class GeminiServiceError(GeminiLLMError):
    """Raised on upstream Gemini service or request errors."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ConversationTurn:
    """Single in-memory conversation turn for the active session."""

    role: str  # "user" | "assistant"
    text: str


def load_system_prompt(prompt_path: Path | str) -> str:
    """Load Sara's system instruction from a plain-text prompt file."""
    path = Path(prompt_path)
    if not path.exists():
        raise GeminiConfigurationError(
            f"System prompt file not found: '{path}'."
        )
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise GeminiConfigurationError(
            f"System prompt file '{path}' is empty."
        )
    return content


def _extract_error_message(exc: Exception) -> str:
    """Extract a concise, credential-safe error message from a Gemini exception."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if body.get("message"):
            return str(body["message"])
    msg = getattr(exc, "message", None)
    if msg:
        return str(msg)
    return str(exc) or type(exc).__name__


def _classify_gemini_exception(exc: Exception, model: str) -> GeminiLLMError:
    """Map SDK and transport exceptions into structured GeminiLLMError subclasses."""
    if isinstance(exc, GeminiLLMError):
        return exc

    detail = _extract_error_message(exc)
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)

    if isinstance(
        exc,
        (
            interactions_errors.AuthenticationError,
            interactions_errors.PermissionDeniedError,
        ),
    ) or status_code in (401, 403):
        return GeminiAuthenticationError(
            f"Gemini authentication failed (status={status_code}). Verify GEMINI_API_KEY in .env."
        )

    if isinstance(exc, interactions_errors.NotFoundError) or status_code == 404:
        return GeminiModelNotFoundError(
            f"Gemini model '{model}' was not found or is unavailable: {detail}"
        )

    if isinstance(exc, interactions_errors.RateLimitError) or status_code == 429:
        return GeminiRateLimitError(
            f"Gemini rate limit or quota exceeded (status=429): {detail}"
        )

    if isinstance(exc, (interactions_errors.APITimeoutError, asyncio.TimeoutError, TimeoutError)):
        return GeminiTimeoutError(
            f"Gemini request timed out while waiting for '{model}'."
        )

    if isinstance(
        exc,
        (
            interactions_errors.APIConnectionError,
            httpx.HTTPError,
            httpx2.HTTPError,
            OSError,
        ),
    ):
        return GeminiNetworkError(
            f"Network error contacting Gemini: {type(exc).__name__}: {detail}"
        )

    if isinstance(exc, interactions_errors.APIResponseValidationError):
        return GeminiEmptyResponseError(
            f"Malformed response received from Gemini: {detail}"
        )

    if isinstance(
        exc,
        (
            interactions_errors.BadRequestError,
            interactions_errors.InternalServerError,
            interactions_errors.APIStatusError,
            interactions_errors.APIError,
            genai_errors.APIError,
        ),
    ):
        return GeminiServiceError(
            f"Gemini API error (status={status_code}): {detail}",
            status_code=int(status_code) if status_code is not None else None,
        )

    return GeminiServiceError(f"Unexpected Gemini error ({type(exc).__name__}): {detail}")


def _is_retryable_503_error(error: GeminiLLMError) -> bool:
    """Return True strictly for temporary HTTP 503 Service Unavailable errors."""
    return isinstance(error, GeminiServiceError) and error.status_code == 503


def _is_retryable_timeout_or_503(error: GeminiLLMError) -> bool:
    """Return True when `error` is a retryable timeout or HTTP 503 error."""
    return isinstance(error, GeminiTimeoutError) or _is_retryable_503_error(error)


def _extract_response_text(interaction: Any) -> str:
    """Extract clean assistant text from a Gemini Interaction response object."""
    if interaction is None:
        raise GeminiEmptyResponseError("Gemini returned a None interaction object.")

    errors = getattr(interaction, "errors", None)
    if errors:
        raise GeminiServiceError(f"Gemini interaction reported error(s): {errors}")

    status = getattr(interaction, "status", None)
    if isinstance(status, str) and status.lower() == "failed":
        raise GeminiServiceError("Gemini interaction status returned 'failed'.")

    output_text = getattr(interaction, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    # Fallback: inspect steps if output_text was not populated directly.
    steps = getattr(interaction, "steps", None)
    if isinstance(steps, list):
        parts: list[str] = []
        for step in steps:
            step_type = getattr(step, "type", None) or (
                step.get("type") if isinstance(step, dict) else None
            )
            if step_type != "model_output":
                continue
            content_list = getattr(step, "content", None) or (
                step.get("content") if isinstance(step, dict) else None
            )
            if not isinstance(content_list, list):
                continue
            for block in content_list:
                text = getattr(block, "text", None) or (
                    block.get("text") if isinstance(block, dict) else None
                )
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        if parts:
            return "\n".join(parts)

    raise GeminiEmptyResponseError("Gemini returned an empty or malformed response.")


def _extract_stream_event(event: Any) -> tuple[str, str | None]:
    """Normalize a Gemini Interactions SSE event into `(kind, payload)`.

    Isolates SDK event-shape assumptions from `GeminiLLM.generate_reply_stream`.
    Verified against `google-genai==3.6.1` `_gaos.types.interactions`:
    - `step.delta` -> `delta.type == "text"` with `delta.text`
    - `error` -> `event.error`
    - `interaction.completed` -> `event.interaction.status`
      (`"requires_continuation"` is an intermediate hop, not terminal)
    - `interaction.status_update` -> `event.status` / `event.interaction.status`
    """
    if event is None:
        return "ignore", None

    event_type = getattr(event, "event_type", None)
    if event_type is None and isinstance(event, dict):
        event_type = event.get("event_type")

    if event_type == "step.delta":
        delta = getattr(event, "delta", None)
        if delta is None and isinstance(event, dict):
            delta = event.get("delta")
        if delta is None:
            return "ignore", None
        delta_type = getattr(delta, "type", None)
        if delta_type is None and isinstance(delta, dict):
            delta_type = delta.get("type")
        if delta_type != "text":
            return "ignore", None
        text = getattr(delta, "text", None)
        if text is None and isinstance(delta, dict):
            text = delta.get("text")
        if isinstance(text, str) and text:
            return "text", text
        return "ignore", None

    if event_type == "error":
        err = getattr(event, "error", None)
        if err is None and isinstance(event, dict):
            err = event.get("error")
        msg = _extract_error_message(err) if err is not None else "Gemini stream error event."
        return "error", msg

    if event_type == "interaction.completed":
        interaction = getattr(event, "interaction", None)
        if interaction is None and isinstance(event, dict):
            interaction = event.get("interaction")
        status = getattr(interaction, "status", None)
        if status is None and isinstance(interaction, dict):
            status = interaction.get("status")
        if isinstance(status, str):
            lowered = status.lower()
            if lowered == "requires_continuation":
                return "hop_continuation", None
            if lowered == "failed":
                return "failed", "Gemini interaction stream status returned 'failed'."
        return "completed", None

    if event_type == "interaction.status_update":
        status = getattr(event, "status", None)
        if status is None and isinstance(event, dict):
            status = event.get("status")
        if isinstance(status, str) and status.lower() == "failed":
            return "failed", "Gemini interaction status update returned 'failed'."
        return "ignore", None

    return "ignore", None


def _extract_usage_dict(obj: Any) -> dict[str, int] | None:
    """Extract normalized token usage counts from a Gemini Interaction or dict payload."""
    if obj is None:
        return None
    usage = getattr(obj, "usage", None)
    if usage is None and isinstance(obj, dict):
        usage = obj.get("usage")
    if usage is None:
        return None

    def _get_int(field: str) -> int | None:
        val = getattr(usage, field, None)
        if val is None and isinstance(usage, dict):
            val = usage.get(field)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return val
        return None

    in_tok = _get_int("total_input_tokens")
    if in_tok is None:
        in_tok = _get_int("input_tokens")
    out_tok = _get_int("total_output_tokens")
    if out_tok is None:
        out_tok = _get_int("output_tokens")
    tot_tok = _get_int("total_tokens")
    if tot_tok is None and in_tok is not None and out_tok is not None:
        tot_tok = in_tok + out_tok
    cached_tok = _get_int("total_cached_tokens")
    thought_tok = _get_int("total_thought_tokens")

    result: dict[str, int] = {}
    if in_tok is not None:
        result["input_tokens"] = in_tok
    if out_tok is not None:
        result["output_tokens"] = out_tok
    if tot_tok is not None:
        result["total_tokens"] = tot_tok
    if cached_tok is not None and cached_tok > 0:
        result["cached_tokens"] = cached_tok
    if thought_tok is not None and thought_tok > 0:
        result["thought_tokens"] = thought_tok
    return result or None


def _extract_stream_usage(event: Any) -> dict[str, int] | None:
    """Extract usage metadata from a Gemini Interactions SSE event when present."""
    if event is None:
        return None
    interaction = getattr(event, "interaction", None)
    if interaction is None and isinstance(event, dict):
        interaction = event.get("interaction")
    return _extract_usage_dict(interaction) or _extract_usage_dict(event)


DEFAULT_MAX_503_RETRIES = 1
DEFAULT_RETRY_BASE_DELAY_SECONDS = 0.4
DEFAULT_RETRY_JITTER_SECONDS = 0.2
DEFAULT_GEMINI_KEEPALIVE_EXPIRY_SECONDS = 60.0


def _build_gemini_http_limits() -> httpx2.Limits:
    """Build Gemini HTTP pool limits with 60s idle keepalive, keeping other defaults unchanged."""
    default_limits = getattr(getattr(httpx2, "_config", None), "DEFAULT_LIMITS", None)
    max_connections = getattr(default_limits, "max_connections", 100)
    max_keepalive_connections = getattr(default_limits, "max_keepalive_connections", 20)
    return httpx2.Limits(
        max_connections=max_connections if max_connections is not None else 100,
        max_keepalive_connections=(
            max_keepalive_connections if max_keepalive_connections is not None else 20
        ),
        keepalive_expiry=DEFAULT_GEMINI_KEEPALIVE_EXPIRY_SECONDS,
    )


async def _close_gemini_stream_safely(stream: Any) -> None:
    """Close an SDK stream safely without colliding with a running async generator."""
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


class GeminiLLM:
    """Stateless Gemini Interactions API client with bounded in-memory session history."""

    _enforces_stream_timeouts: bool = True

    def __init__(
        self,
        settings: Settings,
        *,
        system_prompt: str | None = None,
        client_factory: Callable[[str], Any] | None = None,
        max_503_retries: int = DEFAULT_MAX_503_RETRIES,
        retry_base_delay_seconds: float = DEFAULT_RETRY_BASE_DELAY_SECONDS,
        retry_jitter_seconds: float = DEFAULT_RETRY_JITTER_SECONDS,
    ) -> None:
        if not settings.gemini_api_key:
            raise GeminiAuthenticationError(
                "Missing GEMINI_API_KEY in .env. Set GEMINI_API_KEY before starting Sara."
            )
        if not settings.gemini_model:
            raise GeminiConfigurationError(
                "Missing GEMINI_MODEL in .env. Set GEMINI_MODEL (e.g., gemini-3.5-flash-lite)."
            )

        self._settings = settings
        self._max_503_retries = max(0, max_503_retries)
        self._retry_base_delay_seconds = max(0.0, retry_base_delay_seconds)
        self._retry_jitter_seconds = max(0.0, retry_jitter_seconds)
        self._system_prompt = (
            system_prompt.strip()
            if system_prompt is not None and system_prompt.strip()
            else load_system_prompt(settings.sara_system_prompt_path)
        )
        if client_factory is not None:
            self._client_factory = client_factory
        else:
            def _default_factory(api_key: str) -> Any:
                http_limits = _build_gemini_http_limits()
                return genai.Client(
                    api_key=api_key,
                    http_options=genai_types.HttpOptions(
                        retry_options=genai_types.HttpRetryOptions(attempts=1),
                        async_client_args={
                            "transport": TracingAsyncHTTPTransport(limits=http_limits),
                            "limits": http_limits,
                        },
                    ),
                )

            self._client_factory = _default_factory
        self._client: Any = self._client_factory(settings.gemini_api_key)
        self._history: list[ConversationTurn] = []
        self._request_lock = asyncio.Lock()
        self._thinking_level_override: str | None = None
        self._last_usage: dict[str, int] | None = None
        self._last_timing: dict[str, float | None] | None = None

    @property
    def last_usage(self) -> dict[str, int] | None:
        """Token usage metadata captured from the most recent completed request."""
        return dict(self._last_usage) if self._last_usage is not None else None

    @property
    def last_timing(self) -> dict[str, float | None] | None:
        """Sub-stage perf_counter timestamps captured from the latest request."""
        return dict(self._last_timing) if self._last_timing is not None else None

    @property
    def model(self) -> str:
        """Configured Gemini model identifier."""
        return self._settings.gemini_model

    @property
    def system_prompt(self) -> str:
        """Active system instruction applied to every request."""
        return self._system_prompt

    @property
    def history(self) -> tuple[ConversationTurn, ...]:
        """Read-only snapshot of current in-memory conversation history."""
        return tuple(self._history)

    def clear_history(self) -> None:
        """Clear in-memory conversation history for the current session."""
        self._history.clear()
        logger.info("Cleared in-memory Gemini conversation history.")

    def reset_conversation_history(self) -> None:
        """Reset in-memory conversation history (alias for clear_history).

        Called when the workflow enters a wrong-person or privacy-lockdown state.
        Note: this clears the *local* history cache only; it does not modify any
        content already processed by the upstream Gemini API (which uses store=False
        and maintains no server-side session state).
        """
        self._history.clear()
        logger.warning(
            "Conversation history reset due to wrong-person or privacy-lockdown event. "
            "Local session history cleared (store=False, no server-side state affected)."
        )

    def seed_opening_greeting(
        self,
        greeting_text: str,
        *,
        anchor_text: str = "[Outbound post-admission call connected]",
    ) -> None:
        """Seed Sara's outbound opening greeting into bounded session history.

        Pairs an anchor user_input with the assistant greeting so Interactions API
        history always starts on user_input and remains evenly paired.
        """
        cleaned = greeting_text.strip()
        if not cleaned:
            return
        self._history.append(ConversationTurn(role="user", text=anchor_text))
        self._history.append(ConversationTurn(role="assistant", text=cleaned))
        self._trim_history()
        logger.debug("Seeded outbound opening greeting into Gemini session history.")

    def _trim_history(self) -> None:
        """Enforce bounded history size (`max_history_turns` user+assistant pairs)."""
        limit_turns = self._settings.gemini_max_history_turns
        meta = getattr(self._settings, "agent_runtime_metadata", None)
        if isinstance(meta, dict) or (meta is not None and hasattr(meta, "get")):
            raw_turns = meta.get("max_history_turns")
            if isinstance(raw_turns, int) and not isinstance(raw_turns, bool) and raw_turns > 0:
                limit_turns = min(limit_turns, raw_turns)
        max_entries = limit_turns * 2
        if len(self._history) > max_entries:
            self._history = self._history[-max_entries:]

    def _resolve_first_token_timeout(
        self,
        first_token_timeout_seconds: float | None,
        request_timeout: float,
    ) -> float:
        """Resolve per-attempt first-token timeout bounded by `request_timeout`."""
        raw = (
            first_token_timeout_seconds
            if first_token_timeout_seconds is not None and first_token_timeout_seconds > 0
            else getattr(self._settings, "gemini_first_token_timeout_seconds", None)
        )
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
            return min(float(raw), request_timeout)
        return request_timeout

    def _effective_thinking_level(self) -> str:
        """Return active thinking level, respecting any runtime compatibility fallback."""
        raw = (
            self._thinking_level_override
            if self._thinking_level_override is not None
            else getattr(self._settings, "gemini_thinking_level", "")
        )
        return (raw or "").strip().lower()

    def _build_generation_config(self) -> dict[str, Any] | None:
        """Build Interactions API generation_config for low-latency voice turns."""
        cfg: dict[str, Any] = {}
        level = self._effective_thinking_level()
        if level and level != "default":
            cfg["thinking_level"] = level
        meta = getattr(self._settings, "agent_runtime_metadata", None)
        if isinstance(meta, dict) or (meta is not None and hasattr(meta, "get")):
            raw_max = meta.get("max_output_tokens")
            if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0:
                cfg["max_output_tokens"] = raw_max
        return cfg or None

    def _downgrade_unsupported_thinking_level(self, classified_exc: Exception) -> bool:
        """Downgrade incompatible thinking_level ('minimal' -> 'low' -> 'default') on rejection."""
        msg = str(classified_exc).lower()
        if "thinking level" not in msg and "thinking_level" not in msg:
            return False
        if "not supported" not in msg and "unsupported" not in msg:
            return False
        current = self._effective_thinking_level()
        if current == "minimal":
            self._thinking_level_override = "low"
            logger.warning(
                "Model '%s' rejected thinking_level='minimal'; falling back to 'low'.",
                self._settings.gemini_model,
            )
            return True
        if current and current != "default":
            self._thinking_level_override = "default"
            logger.warning(
                "Model '%s' rejected thinking_level='%s'; omitting generation_config.thinking_level.",
                self._settings.gemini_model,
                current,
            )
            return True
        return False

    def build_input_steps(self, user_text: str) -> list[dict[str, Any]]:
        """Build stateless Interactions API step history ending with `user_text`."""
        steps: list[dict[str, Any]] = []
        for turn in self._history:
            step_type = "user_input" if turn.role == "user" else "model_output"
            steps.append(
                {
                    "type": step_type,
                    "content": [{"type": "text", "text": turn.text}],
                }
            )
        steps.append(
            {
                "type": "user_input",
                "content": [{"type": "text", "text": user_text}],
            }
        )
        return steps

    async def generate_reply(
        self,
        user_text: str,
        *,
        turn_id: int | None = None,
        system_instruction: str | None = None,
        commit_history: bool = True,
        timeout_seconds: float | None = None,
    ) -> str | None:
        """Send a final user utterance to Gemini Interactions API and return reply text.

        Requests are serialized via an async lock so conversation history and turn order
        remain strictly deterministic. Returns None without calling Gemini if empty.
        """
        cleaned_input = user_text.strip()
        if not cleaned_input:
            logger.debug("Skipping empty transcript before Gemini call.")
            return None

        active_instruction = (
            system_instruction.strip()
            if system_instruction is not None and system_instruction.strip()
            else self._system_prompt
        )
        turn_label = f"TURN {turn_id:03d}" if turn_id is not None else "TURN ---"
        request_timeout = float(
            timeout_seconds
            if timeout_seconds is not None and timeout_seconds > 0
            else self._settings.gemini_timeout_seconds
        )

        async with self._request_lock:
            self._last_usage = None
            self._last_timing = None
            t_lock_acquired = time.perf_counter()
            t_http_headers: float | None = None
            input_steps = self.build_input_steps(cleaned_input)
            total_attempts = 1 + self._max_503_retries
            reply_text = ""
            overall_start = time.perf_counter()
            attempt = 0
            trace_collector = TransportTraceCollector()

            while True:
                trace_collector.reset()
                logger.info(
                    "[%s] Sending request to Gemini Interactions API (model=%s, timeout=%.1fs, history_turns=%d, store=False%s).",
                    turn_label,
                    self._settings.gemini_model,
                    request_timeout,
                    len(self._history) // 2,
                    f", retry={attempt}/{self._max_503_retries}" if attempt > 0 else "",
                )
                started_at = time.perf_counter()

                try:
                    gen_cfg = self._build_generation_config()
                    create_kwargs: dict[str, Any] = {
                        "model": self._settings.gemini_model,
                        "system_instruction": active_instruction,
                        "store": False,
                        "timeout": request_timeout,
                        "input": input_steps,
                    }
                    if gen_cfg is not None:
                        create_kwargs["generation_config"] = gen_cfg

                    with use_transport_trace(trace_collector):
                        aio_client = getattr(self._client, "aio", None)
                        if aio_client is not None and hasattr(aio_client, "interactions"):
                            interaction = await asyncio.wait_for(
                                aio_client.interactions.create(**create_kwargs),
                                timeout=request_timeout + 2.0,
                            )
                        else:
                            interaction = await asyncio.wait_for(
                                asyncio.to_thread(
                                    self._client.interactions.create,
                                    **create_kwargs,
                                ),
                                timeout=request_timeout + 2.0,
                            )
                    t_http_headers = time.perf_counter()
                    self._last_usage = _extract_usage_dict(interaction)
                    self._last_timing = {
                        "t_llm_lock_acquired": t_lock_acquired,
                        "t_llm_http_headers": t_http_headers,
                        "t_llm_first_sse": None,
                        **trace_collector.to_timing_dict(),
                    }
                    reply_text = _extract_response_text(interaction)
                    break
                except Exception as exc:
                    duration_s = time.perf_counter() - started_at
                    classified = _classify_gemini_exception(exc, self._settings.gemini_model)
                    if self._downgrade_unsupported_thinking_level(classified):
                        continue
                    if _is_retryable_timeout_or_503(classified) and attempt < self._max_503_retries:
                        backoff_s = (
                            self._retry_base_delay_seconds * (2**attempt)
                            + random.uniform(0.0, self._retry_jitter_seconds)
                        )
                        attempt += 1
                        retry_reason = (
                            "timeout"
                            if isinstance(classified, GeminiTimeoutError)
                            else "temporary 503"
                        )
                        logger.warning(
                            "[%s] Gemini %s on attempt %d/%d after %.2fs; retrying in %.2fs: %s",
                            turn_label,
                            retry_reason,
                            attempt,
                            total_attempts,
                            duration_s,
                            backoff_s,
                            classified,
                        )
                        await asyncio.sleep(backoff_s)
                        continue

                    logger.error(
                        "[%s] Gemini request failed after %.2fs: %s",
                        turn_label,
                        duration_s,
                        classified,
                    )
                    raise classified from exc

            duration_s = time.perf_counter() - overall_start
            if commit_history:
                self._history.append(ConversationTurn(role="user", text=cleaned_input))
                self._history.append(ConversationTurn(role="assistant", text=reply_text))
                self._trim_history()
            logger.info(
                "[%s] Received Gemini response in %.2fs (chars=%d, stored_turns=%d).",
                turn_label,
                duration_s,
                len(reply_text),
                len(self._history) // 2,
            )
            return reply_text

    async def commit_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        generation_id: int | None = None,
    ) -> bool:
        """Commit a validated `(user, assistant)` pair to conversation history."""
        del generation_id
        cleaned_user = user_text.strip()
        cleaned_assistant = assistant_text.strip()
        if not cleaned_user or not cleaned_assistant:
            return False

        async with self._request_lock:
            self._history.append(ConversationTurn(role="user", text=cleaned_user))
            self._history.append(
                ConversationTurn(role="assistant", text=cleaned_assistant)
            )
            self._trim_history()
            return True

    commit_streamed_turn = commit_turn

    async def generate_reply_stream(
        self,
        user_text: str,
        *,
        turn_id: int | None = None,
        system_instruction: str | None = None,
        commit_history: bool = True,
        timeout_seconds: float | None = None,
        first_token_timeout_seconds: float | None = None,
    ) -> AsyncIterator[str]:
        """Stream assistant text deltas from Gemini Interactions API (`stream=True`).

        Holds `_request_lock` for the duration of the stream. Enforces separate
        `first_token_timeout_seconds` (before the first non-empty text delta) and
        `timeout_seconds` (total request budget), drains trailing `[DONE]`/EOF frames
        after `interaction.completed` so pooled HTTP connections are reused, and commits
        history ONLY after clean completion.
        """
        cleaned_input = user_text.strip()
        if not cleaned_input:
            logger.debug("Skipping empty transcript before Gemini stream call.")
            return

        active_instruction = (
            system_instruction.strip()
            if system_instruction is not None and system_instruction.strip()
            else self._system_prompt
        )
        turn_label = f"TURN {turn_id:03d}" if turn_id is not None else "TURN ---"
        request_timeout = float(
            timeout_seconds
            if timeout_seconds is not None and timeout_seconds > 0
            else self._settings.gemini_timeout_seconds
        )
        first_token_timeout = self._resolve_first_token_timeout(
            first_token_timeout_seconds, request_timeout
        )

        async with self._request_lock:
            self._last_usage = None
            self._last_timing = None
            t_lock_acquired = time.perf_counter()
            t_http_headers: float | None = None
            t_first_sse: float | None = None
            input_steps = self.build_input_steps(cleaned_input)
            total_attempts = 1 + self._max_503_retries
            chunks: list[str] = []
            overall_start = time.perf_counter()
            attempt = 0
            trace_collector = TransportTraceCollector()
            loop = asyncio.get_running_loop()

            while True:
                trace_collector.reset()
                logger.info(
                    "[%s] Starting Gemini stream (model=%s, first_token_timeout=%.1fs, timeout=%.1fs, history_turns=%d, store=False%s).",
                    turn_label,
                    self._settings.gemini_model,
                    first_token_timeout,
                    request_timeout,
                    len(self._history) // 2,
                    f", retry={attempt}/{self._max_503_retries}" if attempt > 0 else "",
                )
                started_at = time.perf_counter()
                attempt_mono_start = loop.time()
                attempt_deadline = attempt_mono_start + request_timeout
                first_token_deadline = attempt_mono_start + first_token_timeout
                yielded_any = False
                stream_completed = False
                timeout_phase = "first_token"
                stream: Any = None

                async def _await_deadline(awaitable: Any, deadline: float, phase: str) -> Any:
                    nonlocal timeout_phase
                    timeout_phase = phase
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Gemini {phase} timeout exceeded ({first_token_timeout if phase == 'first_token' else request_timeout:.1f}s)."
                        )
                    return await asyncio.wait_for(awaitable, timeout=remaining)

                try:
                    aio_client = getattr(self._client, "aio", None)
                    if aio_client is None or not hasattr(aio_client, "interactions"):
                        raise GeminiServiceError(
                            "Async Gemini Interactions client is required for streaming."
                        )

                    gen_cfg = self._build_generation_config()
                    stream_kwargs: dict[str, Any] = {
                        "model": self._settings.gemini_model,
                        "system_instruction": active_instruction,
                        "store": False,
                        "timeout": request_timeout,
                        "input": input_steps,
                        "stream": True,
                    }
                    if gen_cfg is not None:
                        stream_kwargs["generation_config"] = gen_cfg

                    with use_transport_trace(trace_collector):
                        stream = await _await_deadline(
                            aio_client.interactions.create(**stream_kwargs),
                            min(first_token_deadline, attempt_deadline),
                            "first_token",
                        )
                        t_http_headers = time.perf_counter()
                        self._last_timing = {
                            "t_llm_lock_acquired": t_lock_acquired,
                            "t_llm_http_headers": t_http_headers,
                            "t_llm_first_sse": None,
                            **trace_collector.to_timing_dict(),
                        }
                        stream_iter = stream.__aiter__()
                        while True:
                            active_phase = (
                                "total" if (yielded_any or stream_completed) else "first_token"
                            )
                            active_deadline = (
                                attempt_deadline
                                if (yielded_any or stream_completed)
                                else min(first_token_deadline, attempt_deadline)
                            )
                            try:
                                event = await _await_deadline(
                                    stream_iter.__anext__(),
                                    active_deadline,
                                    active_phase,
                                )
                            except StopAsyncIteration:
                                break
                            if event is not None and t_first_sse is None:
                                t_first_sse = time.perf_counter()
                                self._last_timing = {
                                    "t_llm_lock_acquired": t_lock_acquired,
                                    "t_llm_http_headers": t_http_headers,
                                    "t_llm_first_sse": t_first_sse,
                                    **trace_collector.to_timing_dict(),
                                }
                            ev_usage = _extract_stream_usage(event)
                            if ev_usage is not None:
                                self._last_usage = ev_usage
                            if stream_completed:
                                # Drain trailing frames ([DONE] / EOF) so httpcore2 returns socket to pool.
                                continue
                            kind, payload = _extract_stream_event(event)
                            if kind == "text" and payload:
                                yielded_any = True
                                chunks.append(payload)
                                yield payload
                            elif kind == "error":
                                raise GeminiServiceError(
                                    payload or "Gemini stream reported an error event."
                                )
                            elif kind == "failed":
                                raise GeminiServiceError(
                                    payload or "Gemini interaction stream failed."
                                )
                            elif kind == "hop_continuation":
                                logger.debug(
                                    "[%s] Gemini stream continuing across continuation hop.",
                                    turn_label,
                                )
                            elif kind == "completed":
                                stream_completed = True
                                raw_stream = getattr(
                                    getattr(stream, "response", None), "stream", None
                                )
                                if raw_stream is not None and hasattr(raw_stream, "__aiter__"):
                                    async def _drain_raw_response_stream() -> None:
                                        async for _ in raw_stream:
                                            pass
                                        gen = getattr(stream, "generator", None)
                                        if gen is not None and hasattr(gen, "aclose"):
                                            await gen.aclose()

                                    await _await_deadline(
                                        _drain_raw_response_stream(),
                                        attempt_deadline,
                                        "total",
                                    )
                                    break
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    duration_s = time.perf_counter() - started_at
                    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
                        budget = (
                            first_token_timeout
                            if timeout_phase == "first_token"
                            else request_timeout
                        )
                        classified: GeminiLLMError = GeminiTimeoutError(
                            f"Gemini stream {timeout_phase} timeout after {duration_s:.2f}s (limit={budget:.1f}s) for '{self._settings.gemini_model}'."
                        )
                    else:
                        classified = _classify_gemini_exception(
                            exc, self._settings.gemini_model
                        )
                    if not yielded_any and self._downgrade_unsupported_thinking_level(classified):
                        continue
                    if (
                        not yielded_any
                        and _is_retryable_timeout_or_503(classified)
                        and attempt < self._max_503_retries
                    ):
                        backoff_s = (
                            self._retry_base_delay_seconds * (2**attempt)
                            + random.uniform(0.0, self._retry_jitter_seconds)
                        )
                        attempt += 1
                        retry_reason = (
                            f"{timeout_phase} timeout"
                            if isinstance(classified, GeminiTimeoutError)
                            else "temporary 503"
                        )
                        logger.warning(
                            "[%s] Gemini stream %s on attempt %d/%d after %.2fs; retrying in %.2fs: %s",
                            turn_label,
                            retry_reason,
                            attempt,
                            total_attempts,
                            duration_s,
                            backoff_s,
                            classified,
                        )
                        await asyncio.sleep(backoff_s)
                        continue

                    logger.error(
                        "[%s] Gemini stream failed after %.2fs: %s",
                        turn_label,
                        duration_s,
                        classified,
                    )
                    raise classified from exc
                finally:
                    await _close_gemini_stream_safely(stream)

            reply_text = "".join(chunks).strip()
            if not reply_text:
                raise GeminiEmptyResponseError(
                    "Gemini stream completed with empty response text."
                )

            duration_s = time.perf_counter() - overall_start
            if commit_history:
                self._history.append(ConversationTurn(role="user", text=cleaned_input))
                self._history.append(ConversationTurn(role="assistant", text=reply_text))
                self._trim_history()
            logger.info(
                "[%s] Completed Gemini stream in %.2fs (chars=%d, stored_turns=%d, committed=%s, reused=%s).",
                turn_label,
                duration_s,
                len(reply_text),
                len(self._history) // 2,
                commit_history,
                trace_collector.connection_reused,
            )

    async def prewarm(self) -> bool:
        """Warm the underlying HTTPS/TLS client pool to Gemini with zero token cost."""
        started_at = time.perf_counter()
        try:
            api_client = getattr(self._client, "_api_client", None)
            async_httpx = getattr(api_client, "_async_httpx_client", None)
            head_fn = getattr(async_httpx, "head", None)
            if not callable(head_fn):
                logger.debug(
                    "Gemini connection prewarm skipped (HTTP client head method unavailable)."
                )
                return False
            resp = await asyncio.wait_for(
                head_fn("https://generativelanguage.googleapis.com"),
                timeout=3.0,
            )
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            status_code = getattr(resp, "status_code", None)
            logger.info(
                "Gemini connection prewarm completed in %.1f ms (status=%s).",
                elapsed_ms,
                status_code,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            logger.warning(
                "Gemini connection prewarm failed after %.1f ms (%s): %s",
                elapsed_ms,
                type(exc).__name__,
                exc,
            )
            return False

    async def close(self) -> None:
        """Clear in-memory history and close any underlying SDK transport."""
        self.clear_history()
        aio_client = getattr(self._client, "aio", None)
        aclose = getattr(aio_client, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring error closing async Gemini client: %s", exc)
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring error closing sync Gemini client: %s", exc)
