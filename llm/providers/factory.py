"""Factory helpers for primary, summary, and fallback LLM providers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from config.settings import Settings
from llm.base import LLMProvider
from llm.errors import LLMConfigurationError
from llm.providers.anthropic import AnthropicProvider
from llm.providers.gemini import GeminiProvider
from llm.providers.openai_compat import OpenAICompatibleProvider

DISALLOWED_FALLBACK_GEMINI_MODELS = frozenset({"gemini-2.5-flash"})
SUPPORTED_FALLBACK_PROVIDERS = frozenset(
    {"openai", "groq", "openai_compatible", "gemini", "anthropic", "gnani"}
)
SUPPORTED_PRIMARY_PROVIDERS = SUPPORTED_FALLBACK_PROVIDERS


def _resolve_agent_max_tokens(settings: Settings) -> int | None:
    meta = getattr(settings, "agent_runtime_metadata", None)
    max_tokens: int | None = getattr(settings, "agent_max_output_tokens", None)
    if max_tokens is None and isinstance(meta, Mapping):
        raw_max = meta.get("max_output_tokens")
        if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0:
            max_tokens = raw_max
    return max_tokens


def _build_llm_provider_from_config(
    *,
    settings: Settings,
    provider: str,
    model: str,
    api_key: str,
    base_url: str,
    timeout_s: float,
    max_tokens: int | None,
    system_prompt: str | None = None,
    is_fallback: bool = False,
    honor_main_overrides: bool = True,
) -> LLMProvider:
    cleaned_provider = (provider or "").strip().lower()
    cleaned_model = (model or "").strip()
    cleaned_key = (api_key or "").strip()
    cleaned_url = (base_url or "").strip()
    role_prefix = "Fallback" if is_fallback else "Primary"

    if not cleaned_provider or not cleaned_model:
        raise LLMConfigurationError(
            f"{role_prefix} LLM provider and model must be configured.",
            provider=cleaned_provider,
        )

    if cleaned_provider not in SUPPORTED_PRIMARY_PROVIDERS:
        allowed = ", ".join(sorted(SUPPORTED_PRIMARY_PROVIDERS))
        raise LLMConfigurationError(
            f"Unsupported {role_prefix.lower()} LLM provider '{cleaned_provider}'. "
            f"Supported values: {allowed}.",
            provider=cleaned_provider,
        )

    if cleaned_provider == "anthropic":
        return AnthropicProvider(
            model_name=cleaned_model,
            api_key=cleaned_key,
            base_url=cleaned_url,
            timeout_seconds=timeout_s,
            max_output_tokens=max_tokens,
        )

    if cleaned_provider in ("openai", "groq", "openai_compatible", "gnani"):
        extra_headers: dict[str, str] | None = None
        extra_body: dict[str, Any] | None = None
        if cleaned_provider == "gnani":
            extra_headers = {"X-API-Key-ID": cleaned_key} if cleaned_key else None
            effort = (
                getattr(settings, "gnani_llm_reasoning_effort", "none") or ""
            ).strip().lower()
            if effort:
                extra_body = {"reasoning_effort": effort}
        return OpenAICompatibleProvider(
            provider_name=cleaned_provider,
            model_name=cleaned_model,
            api_key=cleaned_key,
            base_url=cleaned_url,
            timeout_seconds=timeout_s,
            max_output_tokens=max_tokens,
            extra_headers=extra_headers,
            extra_body=extra_body,
        )

    if is_fallback and cleaned_model.lower() in DISALLOWED_FALLBACK_GEMINI_MODELS:
        raise LLMConfigurationError(
            "FALLBACK_LLM_MODEL='gemini-2.5-flash' is disallowed because it routes to "
            "gemini-3.5-flash-lite; choose an independent fallback model.",
            provider="gemini",
        )

    from runtime._compat import resolve_main_attr
    from services.gemini_llm import GeminiLLM

    resolved_key = cleaned_key or (getattr(settings, "gemini_api_key", "") or "").strip()
    if not resolved_key:
        env_hint = "FALLBACK_LLM_API_KEY (or GEMINI_API_KEY)" if is_fallback else "GEMINI_API_KEY"
        raise LLMConfigurationError(
            f"{env_hint} is required for provider 'gemini'.",
            provider="gemini",
        )

    gemini_cls = (
        resolve_main_attr("GeminiLLM", GeminiLLM)
        if honor_main_overrides
        else GeminiLLM
    )
    gem_settings = replace(
        settings,
        gemini_api_key=resolved_key,
        gemini_model=cleaned_model,
        gemini_timeout_seconds=timeout_s,
    )
    if is_fallback and system_prompt is not None:
        client = gemini_cls(gem_settings, system_prompt=system_prompt)
    else:
        client = gemini_cls(gem_settings)
    return GeminiProvider(client, provider_name="gemini", model_name=cleaned_model)


def build_primary_llm_provider(
    settings: Settings,
    *,
    system_prompt: str | None = None,
    honor_main_overrides: bool = True,
) -> LLMProvider:
    """Instantiate the configured primary LLM provider (`gemini`, `openai`, `anthropic`, `gnani`, `groq`, `openai_compatible`)."""
    provider = (getattr(settings, "primary_llm_provider", "gemini") or "gemini").strip().lower()
    model = (
        getattr(settings, "primary_llm_model", "") or getattr(settings, "gemini_model", "")
    ).strip()
    timeout_s = float(
        getattr(settings, "primary_llm_timeout_seconds", None)
        or getattr(settings, "gemini_timeout_seconds", 45.0)
        or 45.0
    )
    resolved_key_fn = getattr(settings, "resolved_primary_llm_api_key", None)
    api_key = (
        resolved_key_fn()
        if callable(resolved_key_fn)
        else (getattr(settings, "gemini_api_key", "") or "")
    )
    resolved_url_fn = getattr(settings, "resolved_primary_llm_base_url", None)
    base_url = (
        resolved_url_fn()
        if callable(resolved_url_fn)
        else (getattr(settings, "primary_llm_base_url", "") or "")
    )
    return _build_llm_provider_from_config(
        settings=settings,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout_s=timeout_s,
        max_tokens=_resolve_agent_max_tokens(settings),
        system_prompt=system_prompt,
        is_fallback=False,
        honor_main_overrides=honor_main_overrides,
    )


def build_summary_llm_provider(
    settings: Settings,
    *,
    honor_main_overrides: bool = True,
) -> LLMProvider | None:
    """Instantiate an isolated stateless LLM provider for post-call summary generation."""
    summary_cfg_fn = getattr(settings, "resolved_summary_llm_config", None)
    if callable(summary_cfg_fn):
        provider, model, api_key, base_url = summary_cfg_fn()
    else:
        provider = (getattr(settings, "primary_llm_provider", "gemini") or "gemini").strip().lower()
        model = (
            getattr(settings, "primary_llm_model", "") or getattr(settings, "gemini_model", "")
        ).strip()
        api_key = (getattr(settings, "gemini_api_key", "") or "").strip()
        base_url = ""

    if not api_key or not model:
        return None

    return _build_llm_provider_from_config(
        settings=settings,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout_s=float(getattr(settings, "primary_llm_timeout_seconds", 30.0) or 30.0),
        max_tokens=None,
        system_prompt=None,
        is_fallback=False,
        honor_main_overrides=honor_main_overrides,
    )


def build_fallback_llm_provider(
    settings: Settings,
    *,
    system_prompt: str | None = None,
    honor_main_overrides: bool = True,
) -> LLMProvider | None:
    """Instantiate the configured secondary fallback LLM provider, or return None if disabled."""
    if not getattr(settings, "fallback_llm_enabled", False):
        return None

    provider = (getattr(settings, "fallback_llm_provider", "") or "").strip().lower()
    model = (getattr(settings, "fallback_llm_model", "") or "").strip()
    timeout_s = float(getattr(settings, "fallback_llm_timeout_seconds", 30.0) or 30.0)
    api_key = (getattr(settings, "fallback_llm_api_key", "") or "").strip()
    base_url = (getattr(settings, "fallback_llm_base_url", "") or "").strip()
    if not base_url and provider == "gnani":
        base_url = (getattr(settings, "gnani_llm_base_url", "") or "").strip()

    if not provider or not model:
        raise LLMConfigurationError(
            "FALLBACK_LLM_ENABLED is true, but FALLBACK_LLM_PROVIDER and FALLBACK_LLM_MODEL must be configured.",
            provider=provider,
        )

    return _build_llm_provider_from_config(
        settings=settings,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout_s=timeout_s,
        max_tokens=_resolve_agent_max_tokens(settings),
        system_prompt=system_prompt,
        is_fallback=True,
        honor_main_overrides=honor_main_overrides,
    )
