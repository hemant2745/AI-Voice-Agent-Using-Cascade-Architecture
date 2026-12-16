"""Provider-independent LLM error hierarchy and exception classification."""

from __future__ import annotations

import asyncio
from enum import Enum

from services.gemini_llm import (
    GeminiAuthenticationError,
    GeminiConfigurationError,
    GeminiEmptyResponseError,
    GeminiLLMError,
    GeminiModelNotFoundError,
    GeminiNetworkError,
    GeminiRateLimitError,
    GeminiServiceError,
    GeminiTimeoutError,
)


class LLMErrorCategory(str, Enum):
    """Normalized failure categories across LLM providers."""

    TIMEOUT = "timeout"
    NETWORK = "network"
    RATE_LIMIT = "rate_limit"
    SERVICE_UNAVAILABLE = "service_unavailable"
    AUTHENTICATION = "authentication"
    CONFIGURATION = "configuration"
    MODEL_NOT_FOUND = "model_not_found"
    EMPTY_RESPONSE = "empty_response"
    MALFORMED_RESPONSE = "malformed_response"
    UNEXPECTED_PROGRAMMING_ERROR = "unexpected_programming_error"


class LLMError(RuntimeError):
    """Base error for provider-independent LLM operations."""

    def __init__(
        self,
        message: str,
        *,
        category: LLMErrorCategory = LLMErrorCategory.UNEXPECTED_PROGRAMMING_ERROR,
        retryable: bool = False,
        fallback_eligible: bool = False,
        status_code: int | None = None,
        provider: str = "",
    ) -> None:
        super().__init__(message)
        self.category = category
        self.retryable = retryable
        self.fallback_eligible = fallback_eligible
        self.status_code = status_code
        self.provider = provider


class LLMTimeoutError(LLMError):
    """Raised when an LLM request times out."""

    def __init__(self, message: str, *, provider: str = "") -> None:
        super().__init__(
            message,
            category=LLMErrorCategory.TIMEOUT,
            retryable=False,
            fallback_eligible=True,
            provider=provider,
        )


class LLMNetworkError(LLMError):
    """Raised on temporary transport or network failures."""

    def __init__(self, message: str, *, provider: str = "") -> None:
        super().__init__(
            message,
            category=LLMErrorCategory.NETWORK,
            retryable=False,
            fallback_eligible=True,
            provider=provider,
        )


class LLMRateLimitError(LLMError):
    """Raised when a provider rate limit or quota is hit."""

    def __init__(self, message: str, *, provider: str = "", status_code: int | None = 429) -> None:
        super().__init__(
            message,
            category=LLMErrorCategory.RATE_LIMIT,
            retryable=True,
            fallback_eligible=True,
            status_code=status_code,
            provider=provider,
        )


class LLMServiceError(LLMError):
    """Raised on temporary upstream server/service errors."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        status_code: int | None = 503,
        retryable: bool = True,
    ) -> None:
        super().__init__(
            message,
            category=LLMErrorCategory.SERVICE_UNAVAILABLE,
            retryable=retryable,
            fallback_eligible=True,
            status_code=status_code,
            provider=provider,
        )


class LLMAuthenticationError(LLMError):
    """Raised when provider credentials are missing, invalid, or forbidden."""

    def __init__(self, message: str, *, provider: str = "", status_code: int | None = 401) -> None:
        super().__init__(
            message,
            category=LLMErrorCategory.AUTHENTICATION,
            retryable=False,
            fallback_eligible=False,
            status_code=status_code,
            provider=provider,
        )


class LLMConfigurationError(LLMError):
    """Raised when provider or fallback configuration is invalid."""

    def __init__(self, message: str, *, provider: str = "") -> None:
        super().__init__(
            message,
            category=LLMErrorCategory.CONFIGURATION,
            retryable=False,
            fallback_eligible=False,
            provider=provider,
        )


class LLMModelNotFoundError(LLMError):
    """Raised when the configured model does not exist or is unsupported."""

    def __init__(self, message: str, *, provider: str = "", status_code: int | None = 404) -> None:
        super().__init__(
            message,
            category=LLMErrorCategory.MODEL_NOT_FOUND,
            retryable=False,
            fallback_eligible=False,
            status_code=status_code,
            provider=provider,
        )


class LLMEmptyResponseError(LLMError):
    """Raised when a provider returns an empty response."""

    def __init__(self, message: str, *, provider: str = "") -> None:
        super().__init__(
            message,
            category=LLMErrorCategory.EMPTY_RESPONSE,
            retryable=False,
            fallback_eligible=True,
            provider=provider,
        )


class LLMMalformedResponseError(LLMError):
    """Raised when a provider returns an unusable or malformed response."""

    def __init__(self, message: str, *, provider: str = "") -> None:
        super().__init__(
            message,
            category=LLMErrorCategory.MALFORMED_RESPONSE,
            retryable=False,
            fallback_eligible=True,
            provider=provider,
        )


class LLMUnexpectedError(LLMError):
    """Raised on unexpected programming or adapter exceptions; never triggers fallback."""

    def __init__(self, message: str, *, provider: str = "") -> None:
        super().__init__(
            message,
            category=LLMErrorCategory.UNEXPECTED_PROGRAMMING_ERROR,
            retryable=False,
            fallback_eligible=False,
            provider=provider,
        )


class LLMProviderError(LLMUnexpectedError):
    """Backward-compatible alias for unexpected non-fallback provider errors."""


def classify_llm_exception(exc: Exception, *, provider: str = "") -> LLMError:
    """Normalize provider-specific exceptions into `LLMError` subclasses.

    Cancellation (`asyncio.CancelledError`) is always preserved and re-raised.
    """
    if isinstance(exc, asyncio.CancelledError):
        raise exc
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, asyncio.TimeoutError):
        return LLMTimeoutError(f"LLM request timed out ({provider or 'provider'}).", provider=provider)
    if isinstance(exc, GeminiAuthenticationError):
        return LLMAuthenticationError(str(exc), provider=provider)
    if isinstance(exc, GeminiConfigurationError):
        return LLMConfigurationError(str(exc), provider=provider)
    if isinstance(exc, GeminiModelNotFoundError):
        return LLMModelNotFoundError(str(exc), provider=provider)
    if isinstance(exc, GeminiRateLimitError):
        return LLMRateLimitError(str(exc), provider=provider)
    if isinstance(exc, GeminiTimeoutError):
        return LLMTimeoutError(str(exc), provider=provider)
    if isinstance(exc, GeminiNetworkError):
        return LLMNetworkError(str(exc), provider=provider)
    if isinstance(exc, GeminiEmptyResponseError):
        return LLMEmptyResponseError(str(exc), provider=provider)
    if isinstance(exc, GeminiServiceError):
        status = exc.status_code
        return LLMServiceError(
            str(exc),
            provider=provider,
            status_code=status,
            retryable=(status in (429, 500, 502, 503, 504) if status is not None else True),
        )
    if isinstance(exc, GeminiLLMError):
        return LLMUnexpectedError(str(exc), provider=provider)
    return LLMUnexpectedError(
        f"Unexpected {type(exc).__name__}: {exc}",
        provider=provider,
    )
