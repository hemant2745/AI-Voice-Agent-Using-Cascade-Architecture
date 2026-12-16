"""Phase 9.5a unit tests for `AgentProfile` and isolated agent configuration loading."""

from __future__ import annotations

import json
import os
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from config.settings import ConfigurationError, Settings
from engine import (
    AgentProfile,
    LoadedAgentProfile,
    build_default_sara_profile,
    load_agent_profile,
    load_agent_profile_from_file,
)


def _make_base_settings(tmp_path: Path) -> Settings:
    return Settings(
        sarvam_api_key="dummy-sarvam-key",
        gemini_api_key="dummy-gemini-key",
        gemini_model="gemini-base",
        primary_llm_model="gemini-base",
        agent_name="Sara",
        agent_prompt_path=Path("prompts/sara_system_prompt.txt"),
        sara_system_prompt_path=Path("prompts/sara_system_prompt.txt"),
        sarvam_stt_model="saaras:v4",
        sarvam_stt_language="auto",
        sarvam_tts_model="bulbul:v4-flash",
        sarvam_tts_speaker="aparna_hi_customer",
        sarvam_tts_language_mode="auto",
        log_dir=tmp_path / "logs",
    )


def test_load_valid_sara_profile_preserves_defaults(tmp_path: Path) -> None:
    base = _make_base_settings(tmp_path)
    loaded = load_agent_profile(None, base_settings=base)

    assert isinstance(loaded, LoadedAgentProfile)
    assert loaded.profile.agent_id == "sara_post_admission"
    assert loaded.profile.agent_name == "Sara"
    assert loaded.loaded_prompt.is_default is True
    assert "College Vidya" in loaded.loaded_prompt.text
    assert loaded.settings.agent_name == "Sara"
    assert loaded.settings.sarvam_tts_speaker == "aparna_hi_customer"
    assert loaded.settings.gemini_model == "gemini-base"


def test_load_independent_support_and_booking_profiles(tmp_path: Path) -> None:
    base = _make_base_settings(tmp_path)

    support_prompt = tmp_path / "support_prompt.txt"
    support_prompt.write_text("SUPPORT_AGENT: Handle customer tickets.", encoding="utf-8")
    booking_prompt = tmp_path / "booking_prompt.txt"
    booking_prompt.write_text("BOOKING_AGENT: Schedule appointments.", encoding="utf-8")

    support_profile = AgentProfile(
        agent_id="support",
        agent_name="SupportBot",
        prompt_path=support_prompt,
        llm_model="gemini-support",
        stt_language="en-IN",
        tts_speaker="anushka_en_support",
        tts_language_mode="en-IN",
        runtime_metadata={"department": "support"},
    )
    booking_profile = AgentProfile(
        agent_id="booking",
        agent_name="BookingBot",
        prompt_path=booking_prompt,
        llm_model="gemini-booking",
        stt_language="hi-IN",
        tts_speaker="vikram_hi_sales",
        tts_language_mode="hi-IN",
        runtime_metadata={"department": "booking"},
    )

    loaded_support = load_agent_profile(support_profile, base_settings=base)
    loaded_booking = load_agent_profile(booking_profile, base_settings=base)

    assert loaded_support.loaded_prompt.text == "SUPPORT_AGENT: Handle customer tickets."
    assert loaded_support.loaded_prompt.is_default is False
    assert loaded_support.settings.agent_name == "SupportBot"
    assert loaded_support.settings.gemini_model == "gemini-support"
    assert loaded_support.settings.primary_llm_model == "gemini-support"
    assert loaded_support.settings.sarvam_stt_language == "en-IN"
    assert loaded_support.settings.sarvam_tts_speaker == "anushka_en_support"
    assert loaded_support.settings.sarvam_tts_language_mode == "en-IN"

    assert loaded_booking.loaded_prompt.text == "BOOKING_AGENT: Schedule appointments."
    assert loaded_booking.loaded_prompt.is_default is False
    assert loaded_booking.settings.agent_name == "BookingBot"
    assert loaded_booking.settings.gemini_model == "gemini-booking"
    assert loaded_booking.settings.sarvam_stt_language == "hi-IN"
    assert loaded_booking.settings.sarvam_tts_speaker == "vikram_hi_sales"
    assert loaded_booking.settings.sarvam_tts_language_mode == "hi-IN"


def test_profile_and_settings_isolation_cannot_mutate_base_or_other_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENT_NAME", "Sara")
    base = _make_base_settings(tmp_path)
    prompt_a = tmp_path / "a.txt"
    prompt_a.write_text("Prompt A", encoding="utf-8")

    raw_meta = {"tier": "gold"}
    profile_a = AgentProfile(
        agent_id="agent-a",
        agent_name="AgentA",
        prompt_path=prompt_a,
        llm_model="model-a",
        runtime_metadata=raw_meta,
    )
    raw_meta["tier"] = "mutated"
    assert profile_a.runtime_metadata["tier"] == "gold"

    with pytest.raises(TypeError):
        profile_a.runtime_metadata["tier"] = "hacked"  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        profile_a.agent_name = "Changed"  # type: ignore[misc]

    loaded_a = load_agent_profile(profile_a, base_settings=base)
    assert loaded_a.settings is not base
    assert base.agent_name == "Sara"
    assert base.gemini_model == "gemini-base"
    assert base.agent_prompt_path == Path("prompts/sara_system_prompt.txt")
    assert os.environ["AGENT_NAME"] == "Sara"


def test_load_agent_profile_from_json_file_and_relative_prompt(tmp_path: Path) -> None:
    base = _make_base_settings(tmp_path)
    prompt_file = tmp_path / "prompts" / "custom.txt"
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    prompt_file.write_text("Custom JSON-loaded prompt.", encoding="utf-8")

    profile_json = tmp_path / "support_profile.json"
    profile_json.write_text(
        json.dumps(
            {
                "agent_id": "support",
                "agent_name": "SupportDesk",
                "prompt_path": "prompts/custom.txt",
                "llm_model": "gemini-custom",
                "llm_timeout_seconds": 25.0,
                "tts_speaker": "custom_speaker",
                "runtime_metadata": {"channel": "voice"},
            }
        ),
        encoding="utf-8",
    )

    loaded = load_agent_profile_from_file(
        "support_profile.json",
        base_settings=base,
        base_dir=tmp_path,
    )
    assert loaded.profile.agent_id == "support"
    assert loaded.profile.agent_name == "SupportDesk"
    assert loaded.loaded_prompt.path == prompt_file.resolve()
    assert loaded.loaded_prompt.text == "Custom JSON-loaded prompt."
    assert loaded.settings.gemini_timeout_seconds == 25.0
    assert loaded.profile.runtime_metadata["channel"] == "voice"


def test_missing_profile_file_raises_configuration_error(tmp_path: Path) -> None:
    base = _make_base_settings(tmp_path)
    with pytest.raises(ConfigurationError, match="not found"):
        load_agent_profile_from_file(
            tmp_path / "does_not_exist.json",
            base_settings=base,
            base_dir=tmp_path,
        )


def test_missing_prompt_does_not_fall_back_to_sara(tmp_path: Path) -> None:
    base = _make_base_settings(tmp_path)
    profile = AgentProfile(
        agent_id="booking",
        agent_name="BookingBot",
        prompt_path=tmp_path / "missing_prompt.txt",
    )
    with pytest.raises(ConfigurationError, match="not found"):
        load_agent_profile(profile, base_settings=base, base_dir=tmp_path)


def test_invalid_profile_configurations_raise_configuration_error(tmp_path: Path) -> None:
    base = _make_base_settings(tmp_path)
    valid_prompt = tmp_path / "valid.txt"
    valid_prompt.write_text("Valid prompt", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="agent_id"):
        AgentProfile(agent_id="  ", agent_name="Bot", prompt_path=valid_prompt)

    with pytest.raises(ConfigurationError, match="agent_name"):
        AgentProfile(agent_id="bot", agent_name="", prompt_path=valid_prompt)

    with pytest.raises(ConfigurationError, match="llm_timeout_seconds"):
        load_agent_profile(
            AgentProfile(
                agent_id="bot",
                agent_name="Bot",
                prompt_path=valid_prompt,
                llm_timeout_seconds=-5.0,
            ),
            base_settings=base,
        )

    with pytest.raises(ConfigurationError, match="tts_language_mode"):
        load_agent_profile(
            AgentProfile(
                agent_id="bot",
                agent_name="Bot",
                prompt_path=valid_prompt,
                tts_language_mode="fr-FR",
            ),
            base_settings=base,
        )

    with pytest.raises(ConfigurationError, match="tts_speaker"):
        load_agent_profile(
            AgentProfile(
                agent_id="bot",
                agent_name="Bot",
                prompt_path=valid_prompt,
                tts_speaker="shubh",
            ),
            base_settings=base,
        )

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Unable to parse"):
        load_agent_profile_from_file(bad_json, base_settings=base, base_dir=tmp_path)


def test_default_sara_profile_respects_custom_base_settings(tmp_path: Path) -> None:
    custom_prompt = tmp_path / "custom_sara.txt"
    custom_prompt.write_text("Custom Sara prompt.", encoding="utf-8")
    base = Settings(
        sarvam_api_key="dummy-sarvam-key",
        gemini_api_key="dummy-gemini-key",
        gemini_model="gemini-sara-v2",
        primary_llm_model="gemini-sara-v2",
        agent_name="SaraCustom",
        agent_prompt_path=custom_prompt,
        sara_system_prompt_path=custom_prompt,
        log_dir=tmp_path / "logs",
    )
    default_profile = build_default_sara_profile(base)
    loaded = load_agent_profile(default_profile, base_settings=base)
    assert loaded.profile.agent_name == "SaraCustom"
    assert loaded.loaded_prompt.text == "Custom Sara prompt."
    assert loaded.settings.gemini_model == "gemini-sara-v2"
