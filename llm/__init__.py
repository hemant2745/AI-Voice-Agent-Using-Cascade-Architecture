"""Provider-independent LLM abstraction and sequential fallback router."""

from llm.base import LLMProvider
from llm.errors import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMEmptyResponseError,
    LLMError,
    LLMErrorCategory,
    LLMMalformedResponseError,
    LLMModelNotFoundError,
    LLMNetworkError,
    LLMProviderError,
    LLMRateLimitError,
    LLMServiceError,
    LLMTimeoutError,
    LLMUnexpectedError,
    classify_llm_exception,
)
from llm.models import LLMMessage, LLMRequest, LLMResponse, LLMRouterResult
from llm.providers.anthropic import AnthropicProvider
from llm.providers.factory import (
    build_fallback_llm_provider,
    build_primary_llm_provider,
    build_summary_llm_provider,
)
from llm.providers.gemini import GeminiProvider
from llm.providers.openai_compat import OpenAICompatibleProvider
from llm.router import FallbackLLMRouter

__all__ = [
    "AnthropicProvider",
    "FallbackLLMRouter",
    "GeminiProvider",
    "OpenAICompatibleProvider",
    "build_fallback_llm_provider",
    "build_primary_llm_provider",
    "build_summary_llm_provider",
    "LLMAuthenticationError",
    "LLMConfigurationError",
    "LLMEmptyResponseError",
    "LLMError",
    "LLMErrorCategory",
    "LLMMalformedResponseError",
    "LLMMessage",
    "LLMModelNotFoundError",
    "LLMNetworkError",
    "LLMProvider",
    "LLMProviderError",
    "LLMRateLimitError",
    "LLMRequest",
    "LLMResponse",
    "LLMRouterResult",
    "LLMServiceError",
    "LLMTimeoutError",
    "LLMUnexpectedError",
    "classify_llm_exception",
]
