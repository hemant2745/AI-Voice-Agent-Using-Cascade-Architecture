"""Factory helpers for constructing configured fallback LLM providers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from config.settings import Settings
from llm.base import LLMProvider
from llm.errors import LLMConfigurationError
from llm.providers.gemini import GeminiProvider
from llm.providers.openai_compat import OpenAICompatibleProvider

DISALLOWED_FALLBACK_GEMINI_MODELS = frozenset({"gemini-2.5-flash"})
SUPPORTED_FALLBACK_PROVIDERS = frozenset(
    {"openai", "groq", "openai_compatible", "gemini"}
)


def build_fallback_llm_provider(
    settings: Settings,
    *,
    system_prompt: str | None = None,
) -> LLMProvider | None:
    """Instantiate the configured secondary fallback LLM provider, or return None if disabled."""
    if not getattr(settings, "fallback_llm_enabled", False):
        return None

    provider = (getattr(settings, "fallback_llm_provider", "") or "").strip().lower()
    model = (getattr(settings, "fallback_llm_model", "") or "").strip()
    timeout_s = float(getattr(settings, "fallback_llm_timeout_seconds", 30.0) or 30.0)
    api_key = (getattr(settings, "fallback_llm_api_key", "") or "").strip()
    base_url = (getattr(settings, "fallback_llm_base_url", "") or "").strip()

    if not provider or not model:
        raise LLMConfigurationError(
            "FALLBACK_LLM_ENABLED is true, but FALLBACK_LLM_PROVIDER and FALLBACK_LLM_MODEL must be configured.",
            provider=provider,
        )

    if provider not in SUPPORTED_FALLBACK_PROVIDERS:
        allowed = ", ".join(sorted(SUPPORTED_FALLBACK_PROVIDERS))
        raise LLMConfigurationError(
            f"Unsupported FALLBACK_LLM_PROVIDER '{provider}'. Supported values: {allowed}.",
            provider=provider,
        )

    meta = getattr(settings, "agent_runtime_metadata", None)
    max_tokens: int | None = getattr(settings, "agent_max_output_tokens", None)
    if max_tokens is None and isinstance(meta, Mapping):
        raw_max = meta.get("max_output_tokens")
        if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0:
            max_tokens = raw_max

    if provider in ("openai", "groq", "openai_compatible"):
        return OpenAICompatibleProvider(
            provider_name=provider,
            model_name=model,
            api_key=api_key,
            base_url=base_url,
            timeout_seconds=timeout_s,
            max_output_tokens=max_tokens,
        )

    # Secondary Gemini fallback (distinct independent model; gemini-2.5-flash is forbidden).
    if model.lower() in DISALLOWED_FALLBACK_GEMINI_MODELS:
        raise LLMConfigurationError(
            "FALLBACK_LLM_MODEL='gemini-2.5-flash' is disallowed because it routes to "
            "gemini-3.5-flash-lite; choose an independent fallback model.",
            provider="gemini",
        )

    from services.gemini_llm import GeminiLLM

    fb_key = api_key or (getattr(settings, "gemini_api_key", "") or "").strip()
    if not fb_key:
        raise LLMConfigurationError(
            "FALLBACK_LLM_API_KEY (or GEMINI_API_KEY) is required for fallback provider 'gemini'.",
            provider="gemini",
        )
    fb_settings = replace(
        settings,
        gemini_api_key=fb_key,
        gemini_model=model,
        gemini_timeout_seconds=timeout_s,
    )
    fb_client = GeminiLLM(fb_settings, system_prompt=system_prompt)
    return GeminiProvider(fb_client, provider_name="gemini", model_name=model)
