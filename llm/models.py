"""Typed request/response contracts for provider-independent LLM routing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class LLMMessage:
    """Immutable conversation message shared across LLM providers."""

    role: Literal["user", "assistant"]
    text: str


@dataclass(frozen=True)
class LLMRequest:
    """Normalized LLM request passed to a provider adapter."""

    user_text: str
    system_instruction: str
    history: tuple[LLMMessage, ...] = ()
    turn_id: int | None = None
    timeout_seconds: float | None = None
    first_token_timeout_seconds: float | None = None
    generation_id: int | None = None


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM response returned by a provider adapter."""

    text: str
    provider: str
    model: str
    latency_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMRouterResult:
    """Final selected response and routing diagnostics from `FallbackLLMRouter`."""

    text: str
    provider: str
    model: str
    latency_seconds: float
    used_fallback: bool
    primary_error_category: str | None = None
