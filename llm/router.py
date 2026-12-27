"""Sequential primary -> fallback LLM router with shared history and cancellation safety."""

from __future__ import annotations

import asyncio
import inspect
import logging
import random
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from llm.base import LLMProvider
from llm.errors import (
    LLMConfigurationError,
    LLMEmptyResponseError,
    LLMError,
    LLMMalformedResponseError,
    classify_llm_exception,
)
from llm.models import LLMMessage, LLMRequest, LLMResponse, LLMRouterResult

logger = logging.getLogger("college_vidya_agent.llm_router")


class FallbackLLMRouter:
    """Provider-independent sequential LLM router with bounded retry and fallback."""

    def __init__(
        self,
        primary: LLMProvider,
        *,
        fallback: LLMProvider | None = None,
        fallback_enabled: bool = False,
        system_prompt: str = "",
        max_history_turns: int = 10,
        primary_timeout_seconds: float | None = None,
        primary_first_token_timeout_seconds: float | None = None,
        primary_retry_limit: int = 0,
        fallback_timeout_seconds: float | None = None,
        fallback_retry_limit: int = 0,
        retry_base_delay_seconds: float = 0.5,
        retry_jitter_seconds: float = 0.2,
        is_generation_current: Callable[[int], bool] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        if fallback_enabled and fallback is None:
            raise LLMConfigurationError(
                "Fallback LLM is enabled, but no fallback provider is configured."
            )
        if max_history_turns < 1:
            raise LLMConfigurationError("max_history_turns must be >= 1.")

        self._primary = primary
        self._fallback = fallback
        self._fallback_enabled = bool(fallback_enabled and fallback is not None)
        self._system_prompt = system_prompt.strip()
        self._max_history_turns = max_history_turns
        self._primary_timeout_seconds = primary_timeout_seconds
        self._primary_first_token_timeout_seconds = primary_first_token_timeout_seconds
        self._primary_retry_limit = max(0, primary_retry_limit)
        self._fallback_timeout_seconds = fallback_timeout_seconds
        self._fallback_retry_limit = max(0, fallback_retry_limit)
        self._retry_base_delay_seconds = max(0.0, retry_base_delay_seconds)
        self._retry_jitter_seconds = max(0.0, retry_jitter_seconds)
        self._is_generation_current = is_generation_current
        self._cancel_event = cancel_event

        self._history: list[LLMMessage] = []
        self._request_lock = asyncio.Lock()
        self._last_turn_telemetry: dict[str, Any] | None = None

    @property
    def last_turn_telemetry(self) -> dict[str, Any] | None:
        """Telemetry (provider, model, used_fallback, usage) from the latest turn."""
        return dict(self._last_turn_telemetry) if self._last_turn_telemetry is not None else None

    @property
    def primary_provider(self) -> LLMProvider:
        """Primary LLM provider."""
        return self._primary

    @property
    def fallback_provider(self) -> LLMProvider | None:
        """Optional fallback LLM provider."""
        return self._fallback

    @property
    def fallback_enabled(self) -> bool:
        """True when fallback is enabled and a fallback provider is configured."""
        return self._fallback_enabled

    @property
    def history(self) -> tuple[LLMMessage, ...]:
        """Read-only snapshot of shared conversation history."""
        return tuple(self._history)

    def _check_not_cancelled(self) -> None:
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise asyncio.CancelledError("LLM request cancelled before/during execution.")

    def _is_stale(self, generation_id: int | None) -> bool:
        if generation_id is None or self._is_generation_current is None:
            return False
        return not self._is_generation_current(generation_id)

    def _trim_history(self) -> None:
        max_entries = self._max_history_turns * 2
        if len(self._history) > max_entries:
            self._history = self._history[-max_entries:]

    def _sync_underlying_history(self) -> None:
        """Keep wrapped provider `_history` aligned with router history without duplicate commits."""
        client = getattr(self._primary, "client", None)
        if client is not None and isinstance(getattr(client, "_history", None), list):
            from services.gemini_llm import ConversationTurn

            client._history.clear()
            for msg in self._history:
                client._history.append(ConversationTurn(role=msg.role, text=msg.text))

    def clear_history(self) -> None:
        """Clear shared in-memory conversation history."""
        self._history.clear()
        client = getattr(self._primary, "client", None)
        if client is not None and callable(getattr(client, "clear_history", None)):
            client.clear_history()
        logger.info("Cleared shared LLM router conversation history.")

    def reset_conversation_history(self) -> None:
        """Reset shared conversation history on wrong-person or privacy lockdown."""
        self._history.clear()
        client = getattr(self._primary, "client", None)
        reset_fn = getattr(client, "reset_conversation_history", None)
        if callable(reset_fn):
            reset_fn()
        logger.warning("Reset shared LLM router conversation history due to security/privacy event.")

    async def replace_last_assistant_message(
        self,
        sanitized_text: str,
        generation_id: int | None = None,
    ) -> bool:
        """Replace the last committed assistant message with `sanitized_text` safely."""
        async with self._request_lock:
            if self._cancel_event is not None and self._cancel_event.is_set():
                return False
            if self._is_stale(generation_id):
                return False
            if not self._history or self._history[-1].role != "assistant":
                return False
            self._history[-1] = LLMMessage(role="assistant", text=sanitized_text)
            self._sync_underlying_history()
            return True

    def seed_opening_greeting(
        self,
        greeting_text: str,
        *,
        anchor_text: str = "[Outbound post-admission call connected]",
    ) -> None:
        """Seed outbound opening greeting into shared bounded session history."""
        cleaned = greeting_text.strip()
        if not cleaned:
            return
        self._history.append(LLMMessage(role="user", text=anchor_text))
        self._history.append(LLMMessage(role="assistant", text=cleaned))
        self._trim_history()
        client = getattr(self._primary, "client", None)
        seed_fn = getattr(client, "seed_opening_greeting", None)
        if callable(seed_fn):
            try:
                sig = inspect.signature(seed_fn)
                accepts_anchor = "anchor_text" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_anchor = False
            if accepts_anchor:
                seed_fn(cleaned, anchor_text=anchor_text)
            else:
                seed_fn(cleaned)

    async def _invoke_provider(
        self,
        provider: LLMProvider,
        request: LLMRequest,
        *,
        role_label: str,
        retry_limit: int,
        turn_label: str,
    ) -> LLMResponse:
        total_attempts = 1 + retry_limit
        for attempt in range(total_attempts):
            self._check_not_cancelled()
            if self._is_stale(request.generation_id):
                raise asyncio.CancelledError("Stale generation aborted before provider attempt.")

            logger.info(
                "[%s] %s request started (provider=%s, model=%s, attempt=%d/%d, history_turns=%d).",
                turn_label,
                role_label,
                provider.provider_name,
                provider.model_name,
                attempt + 1,
                total_attempts,
                len(request.history) // 2,
            )
            started_at = time.perf_counter()
            try:
                response = await provider.generate(request)
                if not isinstance(response, LLMResponse) or not isinstance(response.text, str):
                    raise LLMMalformedResponseError(
                        f"{provider.provider_name} returned malformed response object.",
                        provider=provider.provider_name,
                    )
                if not response.text.strip():
                    raise LLMEmptyResponseError(
                        f"{provider.provider_name} returned empty response text.",
                        provider=provider.provider_name,
                    )
                latency_s = response.latency_seconds or (time.perf_counter() - started_at)
                logger.info(
                    "[%s] %s request succeeded (provider=%s, model=%s, latency=%.2fs).",
                    turn_label,
                    role_label,
                    response.provider,
                    response.model,
                    latency_s,
                )
                return LLMResponse(
                    text=response.text.strip(),
                    provider=response.provider,
                    model=response.model,
                    latency_seconds=latency_s,
                    metadata=response.metadata,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                duration_s = time.perf_counter() - started_at
                classified = classify_llm_exception(exc, provider=provider.provider_name)
                if classified.retryable and attempt < retry_limit:
                    backoff_s = (
                        self._retry_base_delay_seconds * (2**attempt)
                        + random.uniform(0.0, self._retry_jitter_seconds)
                    )
                    logger.warning(
                        "[%s] %s transient failure (%s) after %.2fs; retrying in %.2fs.",
                        turn_label,
                        role_label,
                        classified.category.value,
                        duration_s,
                        backoff_s,
                    )
                    await asyncio.sleep(backoff_s)
                    continue
                logger.warning(
                    "[%s] %s request failed (provider=%s, model=%s, category=%s, fallback_eligible=%s, latency=%.2fs).",
                    turn_label,
                    role_label,
                    provider.provider_name,
                    provider.model_name,
                    classified.category.value,
                    classified.fallback_eligible,
                    duration_s,
                )
                raise classified from exc

        raise LLMError("Exhausted provider attempts unexpectedly.", provider=provider.provider_name)

    async def generate_response(
        self,
        user_text: str,
        *,
        turn_id: int | None = None,
        system_instruction: str | None = None,
        generation_id: int | None = None,
        commit_history: bool = True,
    ) -> LLMRouterResult | None:
        """Route one user turn sequentially through primary and optional fallback LLM."""
        cleaned_input = user_text.strip()
        if not cleaned_input:
            return None

        self._check_not_cancelled()
        if self._is_stale(generation_id):
            logger.info("[TURN %s] Skipping stale turn before LLM routing.", turn_id)
            return None

        active_instruction = (
            system_instruction.strip()
            if system_instruction is not None and system_instruction.strip()
            else self._system_prompt
        )
        turn_label = f"TURN {turn_id:03d}" if turn_id is not None else "TURN ---"

        async with self._request_lock:
            self._last_turn_telemetry = None
            self._check_not_cancelled()
            if self._is_stale(generation_id):
                logger.info("[%s] Stale generation aborted before primary attempt.", turn_label)
                return None

            history_snapshot = tuple(self._history)
            primary_req = LLMRequest(
                user_text=cleaned_input,
                system_instruction=active_instruction,
                history=history_snapshot,
                turn_id=turn_id,
                timeout_seconds=self._primary_timeout_seconds,
                first_token_timeout_seconds=self._primary_first_token_timeout_seconds,
                generation_id=generation_id,
            )

            logger.info(
                "[%s] Primary provider selected (provider=%s, model=%s).",
                turn_label,
                self._primary.provider_name,
                self._primary.model_name,
            )

            primary_error: LLMError | None = None
            try:
                primary_resp = await self._invoke_provider(
                    self._primary,
                    primary_req,
                    role_label="Primary",
                    retry_limit=self._primary_retry_limit,
                    turn_label=turn_label,
                )
                if self._is_stale(generation_id):
                    logger.info("[%s] Stale generation discarded after primary response.", turn_label)
                    return None
                if commit_history:
                    self._history.append(LLMMessage(role="user", text=cleaned_input))
                    self._history.append(LLMMessage(role="assistant", text=primary_resp.text))
                    self._trim_history()
                logger.info(
                    "[%s] Final provider selected: %s (%s), used_fallback=False.",
                    turn_label,
                    primary_resp.provider,
                    primary_resp.model,
                )
                usage = (
                    primary_resp.metadata.get("usage")
                    if isinstance(primary_resp.metadata, dict)
                    else None
                ) or getattr(self._primary, "last_usage", None)
                timing = (
                    primary_resp.metadata.get("timing")
                    if isinstance(primary_resp.metadata, dict)
                    else None
                ) or getattr(self._primary, "last_timing", None)
                self._last_turn_telemetry = {
                    "provider": primary_resp.provider,
                    "model": primary_resp.model,
                    "used_fallback": False,
                    "primary_error_category": None,
                    "usage": dict(usage) if isinstance(usage, dict) else None,
                    "timing": dict(timing) if isinstance(timing, dict) else None,
                }
                return LLMRouterResult(
                    text=primary_resp.text,
                    provider=primary_resp.provider,
                    model=primary_resp.model,
                    latency_seconds=primary_resp.latency_seconds,
                    used_fallback=False,
                )
            except asyncio.CancelledError:
                logger.info("[%s] Primary LLM request cancelled; skipping fallback.", turn_label)
                raise
            except LLMError as exc:
                primary_error = exc

            if not primary_error.fallback_eligible:
                logger.error(
                    "[%s] Primary error (%s) is not eligible for fallback.",
                    turn_label,
                    primary_error.category.value,
                )
                raise primary_error

            if not self._fallback_enabled or self._fallback is None:
                logger.info(
                    "[%s] Fallback disabled or unconfigured; propagating primary error (%s).",
                    turn_label,
                    primary_error.category.value,
                )
                raise primary_error

            self._check_not_cancelled()
            if self._is_stale(generation_id):
                logger.info("[%s] Stale generation aborted before fallback attempt.", turn_label)
                return None

            fallback_req = LLMRequest(
                user_text=cleaned_input,
                system_instruction=active_instruction,
                history=history_snapshot,
                turn_id=turn_id,
                timeout_seconds=self._fallback_timeout_seconds,
                generation_id=generation_id,
            )
            fallback_resp = await self._invoke_provider(
                self._fallback,
                fallback_req,
                role_label="Fallback",
                retry_limit=self._fallback_retry_limit,
                turn_label=turn_label,
            )

            if self._is_stale(generation_id):
                logger.info("[%s] Stale generation discarded after fallback response.", turn_label)
                return None

            if commit_history:
                self._history.append(LLMMessage(role="user", text=cleaned_input))
                self._history.append(LLMMessage(role="assistant", text=fallback_resp.text))
                self._trim_history()
                self._sync_underlying_history()
            logger.info(
                "[%s] Final provider selected: %s (%s), used_fallback=True (primary_failure=%s).",
                turn_label,
                fallback_resp.provider,
                fallback_resp.model,
                primary_error.category.value,
            )
            usage = (
                fallback_resp.metadata.get("usage")
                if isinstance(fallback_resp.metadata, dict)
                else None
            ) or getattr(self._fallback, "last_usage", None)
            timing = (
                fallback_resp.metadata.get("timing")
                if isinstance(fallback_resp.metadata, dict)
                else None
            ) or getattr(self._fallback, "last_timing", None)
            self._last_turn_telemetry = {
                "provider": fallback_resp.provider,
                "model": fallback_resp.model,
                "used_fallback": True,
                "primary_error_category": primary_error.category.value,
                "usage": dict(usage) if isinstance(usage, dict) else None,
                "timing": dict(timing) if isinstance(timing, dict) else None,
            }
            return LLMRouterResult(
                text=fallback_resp.text,
                provider=fallback_resp.provider,
                model=fallback_resp.model,
                latency_seconds=fallback_resp.latency_seconds,
                used_fallback=True,
                primary_error_category=primary_error.category.value,
            )

    async def generate_reply(
        self,
        user_text: str,
        *,
        turn_id: int | None = None,
        system_instruction: str | None = None,
        generation_id: int | None = None,
        commit_history: bool = True,
    ) -> str | None:
        """Compatibility wrapper matching `GeminiLLM.generate_reply()` return type."""
        result = await self.generate_response(
            user_text,
            turn_id=turn_id,
            system_instruction=system_instruction,
            generation_id=generation_id,
            commit_history=commit_history,
        )
        return result.text if result is not None else None

    async def commit_streamed_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        generation_id: int | None = None,
    ) -> bool:
        """Commit a validated `(user, assistant)` pair to router & provider history."""
        cleaned_user = user_text.strip()
        cleaned_assistant = assistant_text.strip()
        if not cleaned_user or not cleaned_assistant:
            return False

        async with self._request_lock:
            if self._cancel_event is not None and self._cancel_event.is_set():
                return False
            if self._is_stale(generation_id):
                return False
            self._history.append(LLMMessage(role="user", text=cleaned_user))
            self._history.append(LLMMessage(role="assistant", text=cleaned_assistant))
            self._trim_history()
            self._sync_underlying_history()
            return True

    commit_turn = commit_streamed_turn

    def snapshot_history(self) -> tuple[LLMMessage, ...]:
        """Return an immutable snapshot of shared router history for rollback."""
        return tuple(self._history)

    def restore_history(self, snapshot: tuple[LLMMessage, ...] | list[LLMMessage]) -> None:
        """Restore shared router & wrapped provider history to an earlier snapshot."""
        self._history = list(snapshot)
        self._trim_history()
        self._sync_underlying_history()

    async def generate_stream(
        self,
        user_text: str,
        *,
        turn_id: int | None = None,
        system_instruction: str | None = None,
        generation_id: int | None = None,
        auto_commit: bool = False,
    ) -> AsyncIterator[str]:
        """Stream primary LLM deltas with pre-yield fallback and staged history commit."""
        cleaned_input = user_text.strip()
        if not cleaned_input:
            return

        self._check_not_cancelled()
        if self._is_stale(generation_id):
            logger.info("[TURN %s] Skipping stale turn before LLM streaming.", turn_id)
            return

        active_instruction = (
            system_instruction.strip()
            if system_instruction is not None and system_instruction.strip()
            else self._system_prompt
        )
        turn_label = f"TURN {turn_id:03d}" if turn_id is not None else "TURN ---"

        async with self._request_lock:
            self._last_turn_telemetry = None
            self._check_not_cancelled()
            if self._is_stale(generation_id):
                logger.info("[%s] Stale generation aborted before primary stream.", turn_label)
                return

            history_snapshot = tuple(self._history)
            primary_req = LLMRequest(
                user_text=cleaned_input,
                system_instruction=active_instruction,
                history=history_snapshot,
                turn_id=turn_id,
                timeout_seconds=self._primary_timeout_seconds,
                first_token_timeout_seconds=self._primary_first_token_timeout_seconds,
                generation_id=generation_id,
            )

            primary_stream_fn = getattr(self._primary, "generate_stream", None)
            collected_chunks: list[str] = []
            yielded_any = False
            primary_error: LLMError | None = None

            if callable(primary_stream_fn):
                stream_gen: Any = None
                try:
                    stream_gen = primary_stream_fn(primary_req, commit_history=False)
                    async for chunk in stream_gen:
                        self._check_not_cancelled()
                        if self._is_stale(generation_id):
                            raise asyncio.CancelledError("Stale generation aborted during LLM stream.")
                        if isinstance(chunk, str) and chunk:
                            yielded_any = True
                            collected_chunks.append(chunk)
                            yield chunk
                except asyncio.CancelledError:
                    logger.info("[%s] Primary LLM stream cancelled.", turn_label)
                    raise
                except Exception as exc:
                    classified = classify_llm_exception(exc, provider=self._primary.provider_name)
                    if yielded_any:
                        logger.error(
                            "[%s] Primary LLM stream failed mid-stream (%s); skipping fallback.",
                            turn_label,
                            classified.category.value,
                        )
                        raise classified from exc
                    primary_error = classified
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

                if primary_error is None:
                    full_text = "".join(collected_chunks).strip()
                    if not full_text:
                        raise LLMEmptyResponseError(
                            f"{self._primary.provider_name} stream returned empty response text.",
                            provider=self._primary.provider_name,
                        )
                    primary_usage = getattr(self._primary, "last_usage", None)
                    primary_timing = getattr(self._primary, "last_timing", None)
                    self._last_turn_telemetry = {
                        "provider": self._primary.provider_name,
                        "model": self._primary.model_name,
                        "used_fallback": False,
                        "primary_error_category": None,
                        "usage": dict(primary_usage) if isinstance(primary_usage, dict) else None,
                        "timing": dict(primary_timing) if isinstance(primary_timing, dict) else None,
                    }
                    if auto_commit and not self._is_stale(generation_id):
                        self._history.append(LLMMessage(role="user", text=cleaned_input))
                        self._history.append(LLMMessage(role="assistant", text=full_text))
                        self._trim_history()
                        self._sync_underlying_history()
                    return
            else:
                try:
                    primary_resp = await self._invoke_provider(
                        self._primary,
                        primary_req,
                        role_label="Primary",
                        retry_limit=self._primary_retry_limit,
                        turn_label=turn_label,
                    )
                    if self._is_stale(generation_id):
                        return
                    primary_usage = (
                        primary_resp.metadata.get("usage")
                        if isinstance(primary_resp.metadata, dict)
                        else None
                    ) or getattr(self._primary, "last_usage", None)
                    primary_timing = (
                        primary_resp.metadata.get("timing")
                        if isinstance(primary_resp.metadata, dict)
                        else None
                    ) or getattr(self._primary, "last_timing", None)
                    self._last_turn_telemetry = {
                        "provider": primary_resp.provider,
                        "model": primary_resp.model,
                        "used_fallback": False,
                        "primary_error_category": None,
                        "usage": dict(primary_usage) if isinstance(primary_usage, dict) else None,
                        "timing": dict(primary_timing) if isinstance(primary_timing, dict) else None,
                    }
                    yielded_any = True
                    yield primary_resp.text
                    if auto_commit and not self._is_stale(generation_id):
                        self._history.append(LLMMessage(role="user", text=cleaned_input))
                        self._history.append(LLMMessage(role="assistant", text=primary_resp.text))
                        self._trim_history()
                        self._sync_underlying_history()
                    return
                except asyncio.CancelledError:
                    raise
                except LLMError as exc:
                    primary_error = exc

            assert primary_error is not None
            if not primary_error.fallback_eligible or not self._fallback_enabled or self._fallback is None:
                raise primary_error

            self._check_not_cancelled()
            if self._is_stale(generation_id):
                return

            fallback_req = LLMRequest(
                user_text=cleaned_input,
                system_instruction=active_instruction,
                history=history_snapshot,
                turn_id=turn_id,
                timeout_seconds=self._fallback_timeout_seconds,
                generation_id=generation_id,
            )
            logger.warning(
                "[%s] Primary LLM failed (%s); failing over to fallback provider %s (%s).",
                turn_label,
                primary_error.category.value,
                self._fallback.provider_name,
                self._fallback.model_name,
            )
            fb_stream_fn = getattr(self._fallback, "generate_stream", None)
            if callable(fb_stream_fn):
                fb_chunks: list[str] = []
                fb_yielded = False
                fb_gen: Any = None
                fb_stream_err: LLMError | None = None
                try:
                    fb_gen = fb_stream_fn(fallback_req, commit_history=False)
                    async for fb_chunk in fb_gen:
                        self._check_not_cancelled()
                        if self._is_stale(generation_id):
                            raise asyncio.CancelledError("Stale generation aborted during fallback stream.")
                        if isinstance(fb_chunk, str) and fb_chunk:
                            fb_yielded = True
                            fb_chunks.append(fb_chunk)
                            yield fb_chunk
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    classified_fb = classify_llm_exception(exc, provider=self._fallback.provider_name)
                    if fb_yielded:
                        raise classified_fb from exc
                    fb_stream_err = classified_fb
                finally:
                    if fb_gen is not None:
                        try:
                            if inspect.isasyncgen(fb_gen):
                                if inspect.getasyncgenstate(fb_gen) in (
                                    inspect.AGEN_CREATED,
                                    inspect.AGEN_SUSPENDED,
                                ):
                                    await fb_gen.aclose()
                            else:
                                aclose_fn = getattr(fb_gen, "aclose", None)
                                if callable(aclose_fn):
                                    await aclose_fn()
                        except Exception:  # noqa: BLE001
                            pass

                if fb_stream_err is None:
                    fb_text = "".join(fb_chunks).strip()
                    if not fb_text:
                        raise LLMEmptyResponseError(
                            f"{self._fallback.provider_name} fallback stream returned empty text.",
                            provider=self._fallback.provider_name,
                        )
                    fb_usage = getattr(self._fallback, "last_usage", None)
                    fb_timing = getattr(self._fallback, "last_timing", None)
                    self._last_turn_telemetry = {
                        "provider": self._fallback.provider_name,
                        "model": self._fallback.model_name,
                        "used_fallback": True,
                        "primary_error_category": primary_error.category.value,
                        "usage": dict(fb_usage) if isinstance(fb_usage, dict) else None,
                        "timing": dict(fb_timing) if isinstance(fb_timing, dict) else None,
                    }
                    if auto_commit and not self._is_stale(generation_id):
                        self._history.append(LLMMessage(role="user", text=cleaned_input))
                        self._history.append(LLMMessage(role="assistant", text=fb_text))
                        self._trim_history()
                        self._sync_underlying_history()
                    return
                if not fb_stream_err.retryable or self._fallback_retry_limit <= 0:
                    raise fb_stream_err

            fallback_resp = await self._invoke_provider(
                self._fallback,
                fallback_req,
                role_label="Fallback",
                retry_limit=self._fallback_retry_limit,
                turn_label=turn_label,
            )
            if self._is_stale(generation_id):
                return

            fb_usage = (
                fallback_resp.metadata.get("usage")
                if isinstance(fallback_resp.metadata, dict)
                else None
            ) or getattr(self._fallback, "last_usage", None)
            fb_timing = (
                fallback_resp.metadata.get("timing")
                if isinstance(fallback_resp.metadata, dict)
                else None
            ) or getattr(self._fallback, "last_timing", None)
            self._last_turn_telemetry = {
                "provider": fallback_resp.provider,
                "model": fallback_resp.model,
                "used_fallback": True,
                "primary_error_category": primary_error.category.value,
                "usage": dict(fb_usage) if isinstance(fb_usage, dict) else None,
                "timing": dict(fb_timing) if isinstance(fb_timing, dict) else None,
            }
            yield fallback_resp.text
            if auto_commit and not self._is_stale(generation_id):
                self._history.append(LLMMessage(role="user", text=cleaned_input))
                self._history.append(LLMMessage(role="assistant", text=fallback_resp.text))
                self._trim_history()
                self._sync_underlying_history()

    async def prewarm(self) -> bool:
        """Delegate startup prewarming to the active primary provider within a 3s bound."""
        prewarm_fn = getattr(self._primary, "prewarm", None)
        if not callable(prewarm_fn):
            logger.debug(
                "Primary provider %s has no prewarm() method; skipping.",
                self._primary.provider_name,
            )
            return False
        started_at = time.perf_counter()
        try:
            res = prewarm_fn()
            if inspect.isawaitable(res):
                res = await asyncio.wait_for(res, timeout=3.0)
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            ok = True if res is None else bool(res)
            logger.info(
                "LLM router prewarm completed via %s (%s) in %.1f ms (ok=%s).",
                self._primary.provider_name,
                self._primary.model_name,
                elapsed_ms,
                ok,
            )
            return ok
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            logger.warning(
                "LLM router prewarm failed for %s (%s) after %.1f ms (%s): %s",
                self._primary.provider_name,
                self._primary.model_name,
                elapsed_ms,
                type(exc).__name__,
                exc,
            )
            return False

    async def close(self) -> None:
        """Clear shared history and close primary/fallback providers."""
        self._history.clear()
        await self._primary.close()
        if self._fallback is not None:
            await self._fallback.close()
