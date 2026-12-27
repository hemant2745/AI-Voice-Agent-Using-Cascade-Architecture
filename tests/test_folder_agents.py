"""Tests for folder-based agents (`agents/<agent_id>/prompt.md`, `agent.env`, `summary.md`)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import main as app_main
from config.settings import BASE_DIR, ConfigurationError, Settings
from engine import (
    AgentProfile,
    apply_context_to_settings,
    discover_agent_profiles,
    load_agent_profile_from_folder,
    load_context_file,
    parse_agent_folder,
)
from llm import LLMRequest, LLMResponse
from storage import SQLiteCallStorage


def _base_settings(tmp_path: Path) -> Settings:
    return Settings(
        sarvam_api_key="dummy-sarvam-key",
        gemini_api_key="dummy-gemini-key",
        gemini_model="gemini-base",
        primary_llm_model="gemini-base",
        agent_name="Sara",
        agent_prompt_path=BASE_DIR / "prompts" / "sara_system_prompt.txt",
        sara_system_prompt_path=BASE_DIR / "prompts" / "sara_system_prompt.txt",
        sarvam_stt_model="saaras:v4",
        sarvam_stt_language="auto",
        sarvam_tts_model="bulbul:v4-flash",
        sarvam_tts_speaker="aparna_hi_customer",
        sarvam_tts_language_mode="auto",
        tts_post_playback_delay_seconds=0.0,
        log_dir=tmp_path / "logs",
    )


def _create_folder_agent(
    agents_dir: Path,
    folder_name: str,
    *,
    env_text: str | None = "AGENT_NAME=Maya\n",
    prompt_text: str | None = "You are Maya, a helpful assistant.",
    summary_text: str | None = None,
) -> Path:
    folder = agents_dir / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    if env_text is not None:
        (folder / "agent.env").write_text(env_text, encoding="utf-8")
    if prompt_text is not None:
        (folder / "prompt.md").write_text(prompt_text, encoding="utf-8")
    if summary_text is not None:
        (folder / "summary.md").write_text(summary_text, encoding="utf-8")
    return folder


def test_minimal_folder_agent_defaults_and_cli_selection(tmp_path: Path) -> None:
    agents_dir = tmp_path / "agents"
    folder = _create_folder_agent(
        agents_dir,
        "helpdesk_bot",
        env_text="AGENT_NAME=Maya\n",
        prompt_text="Help callers with general inquiries.",
    )

    registry = discover_agent_profiles(agents_dir, base_dir=tmp_path)
    assert set(registry.profiles_by_id.keys()) == {"helpdesk_bot"}

    profile = registry.resolve("helpdesk_bot").profile
    assert isinstance(profile, AgentProfile)
    assert profile.agent_id == "helpdesk_bot"
    assert profile.agent_name == "Maya"
    assert profile.role_adapter == "generic"
    assert profile.summary_prompt is None
    assert profile.require_identity_verification is True
    assert Path(profile.prompt_path) == (folder / "prompt.md").resolve()

    loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "helpdesk_bot"]),
        base_settings=_base_settings(tmp_path),
        agents_dir=agents_dir,
        base_dir=tmp_path,
    )
    assert loaded.profile.agent_id == "helpdesk_bot"
    assert loaded.settings.agent_name == "Maya"
    assert loaded.settings.agent_role_adapter == "generic"
    assert loaded.settings.agent_summary_prompt_path is None
    assert loaded.settings.agent_require_identity_verification is True
    assert loaded.loaded_prompt.text == "Help callers with general inquiries."


def test_folder_agent_with_summary_and_all_env_fields_isolated_from_os_environ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENT_NAME", "RootSara")
    monkeypatch.delenv("TTS_SPEAKER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    agents_dir = tmp_path / "agents"
    folder_a = _create_folder_agent(
        agents_dir,
        "billing_bot",
        env_text=(
            "AGENT_ID=fee_bot\n"
            "ALIASES=fee_alias,billing\n"
            "AGENT_NAME=Asha\n"
            "MODE_LABEL=Fee Desk\n"
            "ROLE_ADAPTER=generic\n"
            "PROACTIVE_OPENING=true\n"
            "REQUIRE_IDENTITY_VERIFICATION=true\n"
            "OPENING_GREETING=Hello {student_name}, Asha here.\n"
            "FALLBACK_OPENING_GREETING=Hello, Asha here.\n"
            "CONTEXT_FIELDS=student_name,due_amount\n"
            "CLOSE_ON=not_interested,wrong_person\n"
            "LLM_PROVIDER=openai\n"
            "LLM_MODEL=gpt-4o-mini\n"
            "LLM_TIMEOUT_SECONDS=22.5\n"
            "STT_MODEL=saaras:v4\n"
            "STT_LANGUAGE=en-IN\n"
            "TTS_MODEL=bulbul:v4-flash\n"
            "TTS_SPEAKER=anushka_en_support\n"
            "TTS_LANGUAGE_MODE=en-IN\n"
            "TTS_PACE=1.12\n"
            "SILENCE_TIMEOUT_SECONDS=9.5\n"
            "MAX_OUTPUT_TOKENS=180\n"
            'RUNTIME_METADATA={"department":"billing"}\n'
        ),
        prompt_text="Handle billing reminders.",
        summary_text='Return JSON with details {"identity_status": "verified", "call_outcome": "ok"}.',
    )
    _create_folder_agent(
        agents_dir,
        "second_bot",
        env_text="AGENT_NAME=Rohan\nTTS_SPEAKER=vikram_hi_sales\n",
        prompt_text="Second agent prompt.",
    )

    registry = discover_agent_profiles(agents_dir, base_dir=tmp_path)
    loaded_a = load_agent_profile_from_folder(
        folder_a,
        base_settings=_base_settings(tmp_path),
        base_dir=tmp_path,
    )
    loaded_b = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "second_bot"]),
        base_settings=_base_settings(tmp_path),
        agents_dir=agents_dir,
        base_dir=tmp_path,
    )

    assert registry.resolve("fee_alias").profile.agent_id == "fee_bot"
    assert loaded_a.profile.agent_id == "fee_bot"
    assert loaded_a.profile.agent_name == "Asha"
    assert loaded_a.profile.mode_label == "Fee Desk"
    assert loaded_a.profile.aliases == ("fee_alias", "billing")
    assert loaded_a.profile.context_fields == ("student_name", "due_amount")
    assert loaded_a.profile.close_on == ("not_interested", "wrong_person")
    assert loaded_a.profile.proactive_opening is True
    assert loaded_a.profile.require_identity_verification is True
    assert loaded_a.profile.runtime_metadata["department"] == "billing"
    assert loaded_a.settings.primary_llm_provider == "openai"
    assert loaded_a.settings.primary_llm_model == "gpt-4o-mini"
    assert loaded_a.settings.gemini_timeout_seconds == 22.5
    assert loaded_a.settings.sarvam_tts_speaker == "anushka_en_support"
    assert loaded_a.settings.sarvam_tts_pace == 1.12
    assert loaded_a.settings.agent_silence_timeout_seconds == 9.5
    assert loaded_a.settings.agent_max_output_tokens == 180
    assert loaded_a.settings.agent_summary_prompt_path == (folder_a / "summary.md").resolve()

    # Neither os.environ nor the sibling folder agent was polluted.
    assert os.environ["AGENT_NAME"] == "RootSara"
    assert "TTS_SPEAKER" not in os.environ
    assert "LLM_MODEL" not in os.environ
    assert loaded_b.settings.agent_name == "Rohan"
    assert loaded_b.settings.sarvam_tts_speaker == "vikram_hi_sales"
    assert loaded_b.settings.primary_llm_model == "gemini-base"
    assert loaded_b.settings.agent_summary_prompt_path is None


def test_folder_agent_rejects_missing_files_agent_name_and_unknown_keys(
    tmp_path: Path,
) -> None:
    agents_dir = tmp_path / "agents"

    missing_name = _create_folder_agent(
        agents_dir,
        "no_name",
        env_text="ROLE_ADAPTER=generic\n",
        prompt_text="Prompt",
    )
    with pytest.raises(ConfigurationError, match="AGENT_NAME"):
        parse_agent_folder(missing_name, base_dir=tmp_path)

    missing_env = _create_folder_agent(
        agents_dir,
        "no_env",
        env_text=None,
        prompt_text="Prompt",
    )
    with pytest.raises(ConfigurationError, match="agent.env"):
        parse_agent_folder(missing_env, base_dir=tmp_path)

    missing_prompt = _create_folder_agent(
        agents_dir,
        "no_prompt",
        env_text="AGENT_NAME=Maya\n",
        prompt_text=None,
    )
    with pytest.raises(ConfigurationError, match="prompt"):
        parse_agent_folder(missing_prompt, base_dir=tmp_path)

    api_key_in_env = _create_folder_agent(
        agents_dir,
        "with_api_key",
        env_text="AGENT_NAME=Maya\nGEMINI_API_KEY=should-not-be-here\n",
        prompt_text="Prompt",
    )
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        parse_agent_folder(api_key_in_env, base_dir=tmp_path)

    typo_key = _create_folder_agent(
        agents_dir,
        "with_typo",
        env_text="AGENT_NAME=Maya\nOPENNING_GREETING=Hello\n",
        prompt_text="Prompt",
    )
    with pytest.raises(ConfigurationError, match="OPENING_GREETING"):
        parse_agent_folder(typo_key, base_dir=tmp_path)

    missing_summary = _create_folder_agent(
        agents_dir,
        "missing_summary",
        env_text="AGENT_NAME=Maya\nSUMMARY_PROMPT=does_not_exist.md\n",
        prompt_text="Prompt",
    )
    with pytest.raises(ConfigurationError, match="Summary prompt file not found"):
        parse_agent_folder(missing_summary, base_dir=tmp_path)


def test_broken_folder_does_not_stop_other_agents_and_raises_when_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agents_dir = tmp_path / "agents"
    prompts_dir = tmp_path / "prompts"
    agents_dir.mkdir()
    prompts_dir.mkdir()
    (prompts_dir / "json_agent.txt").write_text("JSON agent prompt.", encoding="utf-8")
    (agents_dir / "existing_json.json").write_text(
        json.dumps(
            {
                "agent_id": "json_bot",
                "aliases": ["jbot"],
                "agent_name": "JsonBot",
                "prompt_path": "prompts/json_agent.txt",
            }
        ),
        encoding="utf-8",
    )
    _create_folder_agent(
        agents_dir,
        "good_folder",
        env_text="AGENT_NAME=GoodAgent\n",
        prompt_text="Good folder prompt.",
    )
    _create_folder_agent(
        agents_dir,
        "broken_folder",
        env_text="AGENT_NAME=Broken\nUNKNOWN_FIELD=abc\n",
        prompt_text="Broken folder prompt.",
    )
    _create_folder_agent(
        agents_dir,
        "dup_json_folder",
        env_text="AGENT_ID=json_bot\nAGENT_NAME=DupBot\n",
        prompt_text="Dup folder prompt.",
    )
    _create_folder_agent(
        agents_dir,
        "dup_alias_folder",
        env_text="AGENT_NAME=DupAlias\nALIASES=jbot\n",
        prompt_text="Dup alias prompt.",
    )

    registry = discover_agent_profiles(agents_dir, base_dir=tmp_path)
    assert set(registry.profiles_by_id.keys()) == {"json_bot", "good_folder"}
    assert "broken_folder" in registry.folder_errors
    assert "dup_json_folder" in registry.folder_errors
    assert "dup_alias_folder" in registry.folder_errors

    # Valid JSON and valid folder agents still work.
    assert registry.resolve("json_bot").profile.agent_name == "JsonBot"
    assert registry.resolve("good_folder").profile.agent_name == "GoodAgent"

    # Explicitly selecting a broken/duplicate folder raises its clear ConfigurationError.
    with pytest.raises(ConfigurationError, match="UNKNOWN_FIELD"):
        registry.resolve("broken_folder")
    with pytest.raises(ConfigurationError, match="Duplicate agent_id"):
        registry.resolve("dup_json_folder")
    with pytest.raises(ConfigurationError, match="Duplicate agent alias"):
        registry.resolve("dup_alias_folder")

    # End-to-end CLI check: valid folder runs, broken folder fails cleanly with exit code 1.
    seen_agents: list[str] = []

    async def _fake_run_realtime_stt(settings: Settings, *_a: Any, **_kw: Any) -> int:
        seen_agents.append(settings.agent_name)
        return 0

    monkeypatch.setattr(app_main, "DEFAULT_AGENTS_DIR", agents_dir)
    monkeypatch.setattr(app_main, "BASE_DIR", tmp_path)
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: _base_settings(tmp_path))
    monkeypatch.setattr(app_main, "setup_logging", lambda **_kw: logging.getLogger("test_iso"))
    monkeypatch.setattr(app_main, "run_realtime_stt", _fake_run_realtime_stt)

    assert app_main.run(["--agent", "good_folder"]) == 0
    assert app_main.run(["--agent", "json_bot"]) == 0
    assert seen_agents == ["GoodAgent", "JsonBot"]
    assert app_main.run(["--agent", "broken_folder"]) == 1


@pytest.mark.parametrize("require_verification", [True, False])
def test_require_identity_verification_true_and_false_in_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    require_verification: bool,
) -> None:
    agents_dir = tmp_path / "agents"
    _create_folder_agent(
        agents_dir,
        "support_desk",
        env_text=(
            "AGENT_NAME=Asha\n"
            "MODE_LABEL=Support Desk\n"
            "OPENING_GREETING=Hello {student_name}, ticket {ticket_id} is ready.\n"
            "FALLBACK_OPENING_GREETING=Hello, Asha from Support Desk.\n"
            "CONTEXT_FIELDS=student_name,ticket_id\n"
            "CLOSE_ON=not_interested\n"
            "PROACTIVE_OPENING=true\n"
            f"REQUIRE_IDENTITY_VERIFICATION={'true' if require_verification else 'false'}\n"
        ),
        prompt_text="You are Asha. Help the caller with their support ticket.",
    )
    ctx_file = tmp_path / "ctx.json"
    ctx_file.write_text(
        json.dumps({"student_name": "Riya Verma", "ticket_id": "TKT-9091"}),
        encoding="utf-8",
    )

    loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "support_desk"]),
        base_settings=_base_settings(tmp_path),
        agents_dir=agents_dir,
        base_dir=tmp_path,
    )
    ctx = load_context_file(
        ctx_file,
        context_fields=loaded.profile.context_fields,
        base_dir=tmp_path,
    )
    merged_settings = apply_context_to_settings(loaded.settings, ctx)

    seen_requests: list[LLMRequest] = []

    class _FakeMic:
        capture_sample_rate = 16000
        capture_channels = 1
        needs_resampling = False

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def resolve_device(self) -> Any:
            return SimpleNamespace(index=0, name="DummyMic", is_default=False)

        def close(self) -> None:
            return None

    tts_spoken: list[str] = []

    class _FakeTTS:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        async def synthesize(self, text: str, **_kw: Any) -> Any:
            tts_spoken.append(text)
            return SimpleNamespace(
                samples=np.full(50, 10, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.01,
            )

        async def close(self) -> None:
            return None

    class _FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    class _FakeLLM:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self._history: list[Any] = []

        async def generate_reply(
            self,
            user_text: str,
            *,
            system_instruction: str | None = None,
            **_kw: Any,
        ) -> str:
            seen_requests.append(
                LLMRequest(
                    user_text=user_text,
                    system_instruction=system_instruction,
                    history=tuple(self._history),
                )
            )
            return "Goodbye."

        def reset_conversation_history(self) -> None:
            self._history.clear()

        async def close(self) -> None:
            return None

    async def _fake_stream(
        _settings: Settings,
        _mic: Any,
        _logger: logging.Logger,
        stop_event: asyncio.Event,
        *,
        display: Any,
        stream_ready_event: asyncio.Event,
        **_kw: Any,
    ) -> None:
        stream_ready_event.set()
        display._on_final_transcript(1, "Can you check status?")
        await asyncio.sleep(0.08)
        display._on_final_transcript(2, "No thanks, not interested")
        await asyncio.wait_for(stop_event.wait(), timeout=2.0)

    monkeypatch.setattr(app_main, "MicrophoneInput", _FakeMic)
    monkeypatch.setattr(app_main, "GeminiLLM", _FakeLLM)
    monkeypatch.setattr(app_main, "SarvamTTS", _FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)
    monkeypatch.setattr(app_main, "_run_streaming_session", _fake_stream)

    rc = asyncio.run(
        app_main.run_realtime_stt(
            merged_settings,
            logging.getLogger(f"test_verify_{require_verification}"),
            storage=SQLiteCallStorage(tmp_path / f"calls_{require_verification}.db"),
        )
    )
    assert rc == 0
    assert seen_requests, "Expected at least one LLM request on Turn 1"
    turn1_sys = seen_requests[0].system_instruction or ""

    if require_verification:
        # Unverified Turn 1 withholds TKT-9091 and falls back on opening greeting.
        assert merged_settings.agent_runtime_metadata["opening_greeting"] == "Hello, Asha from Support Desk."
        assert tts_spoken[0] == "Hello, Asha from Support Desk."
        assert "Identity Status: UNVERIFIED" in turn1_sys
        assert "TKT-9091" not in turn1_sys
    else:
        # Verification disabled allows immediate context and template substitution.
        assert (
            merged_settings.agent_runtime_metadata["opening_greeting"]
            == "Hello Riya Verma, ticket TKT-9091 is ready."
        )
        assert tts_spoken[0] == "Hello Riya Verma, ticket TKT-9091 is ready."
        assert "Identity Status: UNVERIFIED" not in turn1_sys
        assert "TKT-9091" in turn1_sys


def test_repo_template_folder_is_skipped_by_discovery_and_json_agents_unchanged() -> None:
    registry = discover_agent_profiles()
    expected_json_ids = {
        "btech_qualification",
        "pre_admission",
        "sara_post_admission",
        "sara_creator_club",
    }
    assert expected_json_ids.issubset(registry.profiles_by_id.keys())
    assert {
        agent_id
        for agent_id, entry in registry.profiles_by_id.items()
        if entry.path.is_file() and entry.path.suffix == ".json"
    } == expected_json_ids
    assert "_template" not in registry.profiles_by_id
    assert "_template" not in registry.folder_errors

    template_dir = BASE_DIR / "agents" / "_template"
    assert (template_dir / "prompt.md").is_file()
    assert (template_dir / "agent.env").is_file()
    assert (template_dir / "summary.md").is_file()

    # The shipped template parses cleanly if someone copies it to an agent folder.
    parsed = parse_agent_folder(template_dir)
    assert parsed.agent_name == "Maya"
    assert parsed.role_adapter == "generic"
    assert parsed.require_identity_verification is True
