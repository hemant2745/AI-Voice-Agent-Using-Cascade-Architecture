"""Offline tests for pluggable STT, LLM, and TTS provider selection and config."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import ConfigurationError, Settings, load_settings
from llm import AnthropicProvider, FallbackLLMRouter, OpenAICompatibleProvider, build_primary_llm_provider, build_summary_llm_provider
from runtime.cli import _apply_cli_provider_overrides, _collect_storage_redaction_secrets, _parse_args, _print_header
from runtime.summary_runner import _create_isolated_summary_provider
from services.gnani_prisma_stt import GnaniPrismaSTT
from services.gnani_timbre_tts import GnaniTimbreTTS
from services.sarvam_stt import SarvamSTT
from services.sarvam_tts import SarvamTTS
from services.stt_factory import build_stt_provider
from services.tts_factory import build_tts_provider

PROVIDER_ENV_KEYS = (
    "SARVAM_API_KEY",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "GNANI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GROQ_API_KEY",
    "STT_API_KEY",
    "PRIMARY_LLM_API_KEY",
    "TTS_API_KEY",
    "STT_PROVIDER",
    "STT_MODEL",
    "STT_LANGUAGE",
    "TTS_PROVIDER",
    "TTS_MODEL",
    "TTS_VOICE",
    "PRIMARY_LLM_PROVIDER",
    "PRIMARY_LLM_MODEL",
    "PRIMARY_LLM_BASE_URL",
    "GNANI_STT_URL",
    "GNANI_STT_MODEL",
    "GNANI_STT_LANGUAGE",
    "GNANI_LLM_BASE_URL",
    "GNANI_LLM_MODEL",
    "GNANI_LLM_REASONING_EFFORT",
    "GNANI_TTS_TRANSPORT",
    "GNANI_TTS_MODEL",
    "GNANI_TTS_VOICE",
    "SUMMARY_LLM_PROVIDER",
    "SUMMARY_LLM_MODEL",
    "SUMMARY_LLM_API_KEY",
    "SUMMARY_LLM_BASE_URL",
    "FALLBACK_LLM_ENABLED",
    "FALLBACK_LLM_PROVIDER",
    "FALLBACK_LLM_MODEL",
    "FALLBACK_LLM_API_KEY",
)


def _clear_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in PROVIDER_ENV_KEYS:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)


def test_gnani_full_stack_loads_without_sarvam_or_gemini_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting Gnani STT+LLM+TTS requires only GNANI_API_KEY, not Sarvam or Gemini keys."""
    _clear_provider_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "STT_PROVIDER=gnani",
                "TTS_PROVIDER=gnani",
                "PRIMARY_LLM_PROVIDER=gnani",
                "GNANI_API_KEY=gnani-secret-123",
                "GNANI_TTS_VOICE=Avinash",
                "GNANI_TTS_TRANSPORT=ws",
            ]
        ),
        encoding="utf-8",
    )

    s = load_settings(env_path=env_file, require_api_keys=True, override_env=True)
    assert s.stt_provider_id == "gnani"
    assert s.tts_provider_id == "gnani"
    assert s.primary_llm_provider == "gnani"
    assert s.primary_llm_model == "evon-v3.5"
    assert s.gnani_tts_voice == "Avinash"
    assert s.gnani_tts_transport == "ws"
    assert s.missing_api_keys() == []
    assert "gnani-secret-123" not in repr(s)
    assert "gnani-secret-123" in s.collect_secrets()

    stt = build_stt_provider(s)
    tts = build_tts_provider(s)
    llm = build_primary_llm_provider(s)
    assert isinstance(stt, GnaniPrismaSTT)
    assert isinstance(tts, GnaniTimbreTTS)
    assert isinstance(llm, OpenAICompatibleProvider)
    assert llm.provider_name == "gnani"
    assert llm.model_name == "evon-v3.5"


def test_mixed_providers_anthropic_openai_and_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixing Sarvam STT/TTS with Anthropic or OpenAI primary+summary LLM works via .env only."""
    _clear_provider_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "SARVAM_API_KEY=sarvam-k-1",
                "STT_PROVIDER=sarvam",
                "TTS_PROVIDER=sarvam",
                "PRIMARY_LLM_PROVIDER=anthropic",
                "PRIMARY_LLM_MODEL=claude-haiku-4-5",
                "ANTHROPIC_API_KEY=anthropic-k-2",
                "SUMMARY_LLM_PROVIDER=openai",
                "SUMMARY_LLM_MODEL=gpt-4o-mini",
                "OPENAI_API_KEY=openai-k-3",
            ]
        ),
        encoding="utf-8",
    )

    s = load_settings(env_path=env_file, require_api_keys=True, override_env=True)
    assert s.missing_api_keys() == []
    assert isinstance(build_stt_provider(s), SarvamSTT)
    assert isinstance(build_tts_provider(s), SarvamTTS)

    primary = build_primary_llm_provider(s)
    assert isinstance(primary, AnthropicProvider)
    assert primary.model_name == "claude-haiku-4-5"

    summary_prov = _create_isolated_summary_provider(s)
    assert isinstance(summary_prov, OpenAICompatibleProvider)
    assert summary_prov.provider_name == "openai"
    assert summary_prov.model_name == "gpt-4o-mini"

    secrets = _collect_storage_redaction_secrets(env_file)
    assert set(("sarvam-k-1", "anthropic-k-2", "openai-k-3")).issubset(set(secrets))


def test_cli_provider_overrides_and_header_rendering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --stt/--llm/--tts flags override active providers cleanly and validate keys."""
    _clear_provider_env(monkeypatch)
    base = Settings(
        sarvam_api_key="s-key",
        gnani_api_key="g-key",
        openai_api_key="o-key",
        anthropic_api_key="a-key",
    )
    args = _parse_args(
        [
            "--stt",
            "gnani",
            "--llm",
            "openai",
            "--llm-model",
            "gpt-4o-mini",
            "--tts",
            "gnani",
            "--tts-voice",
            "Shivani",
        ]
    )
    overridden = _apply_cli_provider_overrides(args, base)
    assert overridden.stt_provider_id == "gnani"
    assert overridden.primary_llm_provider == "openai"
    assert overridden.primary_llm_model == "gpt-4o-mini"
    assert overridden.tts_provider_id == "gnani"
    assert overridden.gnani_tts_voice == "Shivani"

    _print_header(overridden, "[1] Mic")
    out = capsys.readouterr().out
    assert "Gnani Prisma (prisma-v3.0)" in out
    assert "OpenAI (gpt-4o-mini)" in out
    assert "Gnani Timbre (timbre-v3.0, speaker: Shivani)" in out

    # Missing key for selected provider fails cleanly
    missing_key_base = Settings(sarvam_api_key="s-key")
    bad_args = _parse_args(["--llm", "anthropic", "--llm-model", "claude-haiku-4-5"])
    with pytest.raises(ConfigurationError, match="ANTHROPIC_API_KEY"):
        _apply_cli_provider_overrides(bad_args, missing_key_base)
