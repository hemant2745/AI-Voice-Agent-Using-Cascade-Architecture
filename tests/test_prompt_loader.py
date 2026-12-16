"""Phase 9.3.3 unit tests for configurable prompt loading and settings validation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from config.settings import (
    BASE_DIR,
    DEFAULT_SARA_SYSTEM_PROMPT_PATH,
    ConfigurationError,
    load_settings,
)
from engine import LoadedPrompt, load_agent_prompt, resolve_prompt_path
from llm import FallbackLLMRouter, LLMRequest, LLMResponse, LLMTimeoutError


def test_default_prompt_loads_with_metadata() -> None:
    loaded = load_agent_prompt()
    assert isinstance(loaded, LoadedPrompt)
    assert loaded.path == DEFAULT_SARA_SYSTEM_PROMPT_PATH.resolve()
    assert loaded.is_default is True
    assert "Sara" in loaded.text
    assert "College Vidya" in loaded.text


def test_relative_path_resolves_from_base_dir_independent_of_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    resolved = resolve_prompt_path("prompts/sara_system_prompt.txt")
    assert resolved == (BASE_DIR / "prompts" / "sara_system_prompt.txt").resolve()

    loaded = load_agent_prompt("prompts/sara_system_prompt.txt")
    assert loaded.path == resolved
    assert loaded.is_default is True


def test_custom_relative_and_absolute_paths(tmp_path: Path) -> None:
    custom_rel_dir = tmp_path / "custom_prompts"
    custom_rel_dir.mkdir()
    rel_file = custom_rel_dir / "role.txt"
    rel_file.write_text("  You are a custom support agent.  ", encoding="utf-8")

    loaded_rel = load_agent_prompt("custom_prompts/role.txt", base_dir=tmp_path)
    assert loaded_rel.path == rel_file.resolve()
    assert loaded_rel.text == "You are a custom support agent."
    assert loaded_rel.is_default is False

    loaded_abs = load_agent_prompt(str(rel_file.resolve()))
    assert loaded_abs.path == rel_file.resolve()
    assert loaded_abs.text == "You are a custom support agent."
    assert loaded_abs.is_default is False


def test_utf8_hindi_devanagari_prompt_loads_intact(tmp_path: Path) -> None:
    prompt_file = tmp_path / "hindi_prompt.txt"
    hindi_text = "आप सारा हैं। कृपया विनम्र और स्पष्ट हिंदी में बात करें।"
    prompt_file.write_text(hindi_text, encoding="utf-8")

    loaded = load_agent_prompt(prompt_file)
    assert loaded.text == hindi_text


def test_missing_file_raises_clear_error_without_silent_fallback(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.txt"
    with pytest.raises(ConfigurationError, match="Agent prompt file not found"):
        load_agent_prompt(missing)


def test_directory_path_raises_configuration_error(tmp_path: Path) -> None:
    folder = tmp_path / "prompt_dir"
    folder.mkdir()
    with pytest.raises(ConfigurationError, match="not a file"):
        load_agent_prompt(folder)


@pytest.mark.parametrize("content", ["", "   \n\t  \n"])
def test_empty_or_whitespace_prompt_raises_configuration_error(
    tmp_path: Path, content: str
) -> None:
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigurationError, match="is empty"):
        load_agent_prompt(empty_file)


def test_invalid_utf8_raises_configuration_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_utf8.txt"
    bad_file.write_bytes(b"\xff\xfe\x00\x80")
    with pytest.raises(ConfigurationError, match="Unable to read UTF-8 agent prompt file"):
        load_agent_prompt(bad_file)


def test_load_settings_synchronizes_agent_and_legacy_prompt_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_prompt = tmp_path / "custom.txt"
    custom_prompt.write_text("Custom prompt instructions.", encoding="utf-8")

    env_file = tmp_path / ".env"
    env_file.write_text(
        (
            "SARVAM_API_KEY=test-sarvam-key\n"
            "GEMINI_API_KEY=test-gemini-key\n"
            "GEMINI_MODEL=gemini-4-hydrogen\n"
            f"AGENT_PROMPT_PATH={custom_prompt}\n"
        ),
        encoding="utf-8",
    )
    for key in ("SARVAM_API_KEY", "GEMINI_API_KEY", "GEMINI_MODEL", "AGENT_PROMPT_PATH"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)

    settings = load_settings(env_path=env_file, override_env=True)
    assert settings.agent_prompt_path == custom_prompt.resolve()
    assert settings.sara_system_prompt_path == custom_prompt.resolve()


def test_load_settings_rejects_missing_agent_prompt_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_prompt = tmp_path / "missing_prompt.txt"
    env_file = tmp_path / ".env"
    env_file.write_text(
        (
            "SARVAM_API_KEY=test-sarvam-key\n"
            "GEMINI_API_KEY=test-gemini-key\n"
            "GEMINI_MODEL=gemini-4-hydrogen\n"
            f"AGENT_PROMPT_PATH={missing_prompt}\n"
        ),
        encoding="utf-8",
    )
    for key in ("SARVAM_API_KEY", "GEMINI_API_KEY", "GEMINI_MODEL", "AGENT_PROMPT_PATH"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(ConfigurationError, match="Agent prompt file not found"):
        load_settings(env_path=env_file, override_env=True)


def test_loaded_prompt_reaches_both_primary_and_fallback_providers(tmp_path: Path) -> None:
    prompt_file = tmp_path / "active_role.txt"
    prompt_file.write_text("Active role prompt for primary and fallback.", encoding="utf-8")
    loaded = load_agent_prompt(prompt_file)

    class _FakeProvider:
        def __init__(self, name: str, outcome: Any) -> None:
            self._name = name
            self._outcome = outcome
            self.requests: list[LLMRequest] = []

        @property
        def provider_name(self) -> str:
            return self._name

        @property
        def model_name(self) -> str:
            return f"{self._name}-model"

        async def generate(self, request: LLMRequest) -> LLMResponse:
            self.requests.append(request)
            if isinstance(self._outcome, BaseException):
                raise self._outcome
            return self._outcome

        async def close(self) -> None:
            return None

    primary = _FakeProvider("gemini", LLMTimeoutError("primary down", provider="gemini"))
    fallback = _FakeProvider(
        "backup",
        LLMResponse(
            text="Fallback answer",
            provider="backup",
            model="backup-model",
            latency_seconds=0.01,
        ),
    )
    router = FallbackLLMRouter(
        primary=primary,
        fallback=fallback,
        fallback_enabled=True,
        system_prompt=loaded.text,
    )

    result = asyncio.run(router.generate_response("Hello!", turn_id=1))
    assert result is not None
    assert result.text == "Fallback answer"
    assert primary.requests[0].system_instruction == loaded.text
    assert fallback.requests[0].system_instruction == loaded.text


def test_post_admission_prompt_covers_seven_step_onboarding_flow() -> None:
    loaded = load_agent_prompt()
    text = loaded.text
    lower = text.lower()

    for step_marker in (
        "Step 1 — Identity Confirmation",
        "Step 2 — Congratulate the Student",
        "Step 3 — Introduce the Assigned Mentor",
        "Step 4 — Pending Documents",
        "Step 5 — Mentor Contact Details",
        "Step 6 — Student Feedback",
        "Step 7 — Warm Closure",
    ):
        assert step_marker in text

    assert "congratulate" in lower
    assert "primary contact throughout the degree" in lower
    assert "academic and non-academic" in lower
    assert "stay connected with their mentor" in lower or "stay connected with their assigned mentor" in lower


def test_post_admission_prompt_preserves_identity_and_privacy_safeguards() -> None:
    loaded = load_agent_prompt()
    lower = loaded.text.lower()

    assert "never independently verify identity" in lower
    assert "python-authoritative identity verification" in lower
    assert "never reveal" in lower
    assert "before verification" in lower
    assert "wrong person" in lower or "wrong-person" in lower
    assert "never override python security decisions" in lower
    assert "trusted runtime context (authoritative python state" in lower


def test_post_admission_prompt_enforces_context_grounding_and_non_fabrication() -> None:
    loaded = load_agent_prompt()
    lower = loaded.text.lower()

    # Mentor grounding
    assert "never invent a mentor name, role, phone number, or availability" in lower
    assert "personal mobile or phone number" in lower

    # Document upload check, referral program, and LMS non-fabrication
    assert "uploaded their documents or not" in lower
    assert "referral program" in lower
    assert "university to university" in lower
    assert "never claim lms activation or access unless explicitly confirmed by runtime context" in lower
    assert "never invent lms urls, login credentials, passwords, otps" in lower

    # Email / WhatsApp delivery non-fabrication
    assert "email and whatsapp" in lower
    assert "never claim that details have already been sent or delivered" in lower

    # Feedback URL and delivery non-fabrication
    assert "feedback form links will be shared" in lower
    assert "never invent feedback urls" in lower
    assert "claim that links have already been sent" in lower


def test_post_admission_prompt_preserves_multilingual_and_conversational_behaviour() -> None:
    loaded = load_agent_prompt()
    lower = loaded.text.lower()

    assert "english, hindi, and hinglish" in lower
    assert "devanagari" in lower
    assert "ask at most one clear question at a time" in lower
    assert "never deliver all seven onboarding steps as one long monologue" in lower
    assert "robotic checklist-style language" in lower
    assert "incomplete fragment" in lower
