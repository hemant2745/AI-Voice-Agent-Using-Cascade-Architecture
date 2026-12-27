"""Tests for filesystem-based agent profile discovery and CLI selection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import main as app_main
from config.settings import BASE_DIR, ConfigurationError, Settings
from engine.agent_config import discover_agent_profiles


def _make_base_settings(
    tmp_path: Path,
    *,
    agent_name: str = "Sara",
    agent_prompt_path: Path | None = None,
) -> Settings:
    prompt_path = agent_prompt_path or (BASE_DIR / "prompts" / "sara_system_prompt.txt")
    return Settings(
        sarvam_api_key="dummy-sarvam-key",
        gemini_api_key="dummy-gemini-key",
        agent_name=agent_name,
        agent_prompt_path=prompt_path,
        sara_system_prompt_path=prompt_path,
        log_dir=tmp_path / "logs",
    )


def _write_profile(
    path: Path,
    *,
    agent_id: str,
    agent_name: str,
    prompt_path: str,
    aliases: list[str] | None = None,
) -> None:
    payload: dict[str, object] = {
        "agent_id": agent_id,
        "agent_name": agent_name,
        "prompt_path": prompt_path,
    }
    if aliases is not None:
        payload["aliases"] = aliases
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_discover_agent_profiles_loads_repo_agents_and_aliases() -> None:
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
    for expected_choice in (
        "btech_qualification",
        "btech",
        "sara_btech_qualification",
        "pre_admission",
        "sara_pre_admission",
        "lead_qualification",
        "sara_post_admission",
        "sara",
        "sara_creator_club",
        "creator_club",
    ):
        assert expected_choice in registry.choices

    assert registry.resolve(None).profile.agent_id == "sara_post_admission"
    assert registry.resolve("").profile.agent_id == "sara_post_admission"
    assert registry.resolve("sara").profile.agent_id == "sara_post_admission"
    assert registry.resolve("sara_post_admission").profile.agent_id == "sara_post_admission"
    assert registry.resolve("pre_admission").profile.agent_id == "pre_admission"
    assert registry.resolve("sara_pre_admission").profile.agent_id == "pre_admission"
    assert registry.resolve("btech_qualification").profile.agent_id == "btech_qualification"
    assert registry.resolve("btech").profile.agent_id == "btech_qualification"
    assert registry.resolve("creator_club").profile.agent_id == "sara_creator_club"
    assert registry.resolve("sara_creator_club").profile.agent_id == "sara_creator_club"


def test_discover_agent_profiles_rejects_invalid_and_conflicting_profiles(
    tmp_path: Path,
) -> None:
    agents_dir = tmp_path / "agents"
    agents_dir.mkdir()

    with pytest.raises(ConfigurationError, match="No agent profile JSON files"):
        discover_agent_profiles(agents_dir, base_dir=tmp_path)

    bad_file = agents_dir / "broken.json"
    bad_file.write_text("{invalid", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Unable to parse"):
        discover_agent_profiles(agents_dir, base_dir=tmp_path)
    bad_file.unlink()

    # Duplicate agent_id across two files
    p1 = agents_dir / "a.json"
    p2 = agents_dir / "b.json"
    _write_profile(p1, agent_id="bot_one", agent_name="Bot One", prompt_path="p1.txt")
    _write_profile(p2, agent_id="bot_one", agent_name="Bot Two", prompt_path="p2.txt")
    with pytest.raises(ConfigurationError, match="Duplicate agent_id"):
        discover_agent_profiles(agents_dir, base_dir=tmp_path)

    # Alias colliding with another profile's alias
    _write_profile(
        p1,
        agent_id="bot_one",
        agent_name="Bot One",
        prompt_path="p1.txt",
        aliases=["shared_alias"],
    )
    _write_profile(
        p2,
        agent_id="bot_two",
        agent_name="Bot Two",
        prompt_path="p2.txt",
        aliases=["shared_alias"],
    )
    with pytest.raises(ConfigurationError, match="Duplicate agent alias"):
        discover_agent_profiles(agents_dir, base_dir=tmp_path)

    # Alias colliding with another profile's agent_id
    _write_profile(
        p1,
        agent_id="bot_one",
        agent_name="Bot One",
        prompt_path="p1.txt",
        aliases=["bot_two"],
    )
    _write_profile(p2, agent_id="bot_two", agent_name="Bot Two", prompt_path="p2.txt")
    with pytest.raises(ConfigurationError, match="conflicts"):
        discover_agent_profiles(agents_dir, base_dir=tmp_path)

    # Non-list aliases field
    p2.unlink()
    p1.write_text(
        json.dumps(
            {
                "agent_id": "bot_one",
                "agent_name": "Bot One",
                "prompt_path": "p1.txt",
                "aliases": "not_a_list",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="aliases"):
        discover_agent_profiles(agents_dir, base_dir=tmp_path)


def test_discover_agent_profiles_picks_up_new_profile_without_code_changes(
    tmp_path: Path,
) -> None:
    agents_dir = tmp_path / "agents"
    prompts_dir = tmp_path / "prompts"
    agents_dir.mkdir()
    prompts_dir.mkdir()
    prompt_file = prompts_dir / "temp_agent.txt"
    prompt_file.write_text("Temporary test agent prompt.", encoding="utf-8")

    _write_profile(
        agents_dir / "temp_profile.json",
        agent_id="temp_helper",
        agent_name="TempHelper",
        prompt_path="prompts/temp_agent.txt",
        aliases=["helper"],
    )

    choices = app_main._discover_agent_choices(agents_dir=agents_dir, base_dir=tmp_path)
    assert choices == ("temp_helper", "helper")

    base = _make_base_settings(tmp_path)
    loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "helper"]),
        base_settings=base,
        agents_dir=agents_dir,
        base_dir=tmp_path,
    )
    assert loaded.profile.agent_id == "temp_helper"
    assert loaded.profile.agent_name == "TempHelper"
    assert loaded.loaded_prompt.path == prompt_file.resolve()
    assert loaded.loaded_prompt.text == "Temporary test agent prompt."


@pytest.mark.parametrize(
    ("cli_args", "expected_id", "expected_prompt_rel", "expected_role"),
    [
        ([], "sara_post_admission", "prompts/sara_system_prompt.txt", "post_admission"),
        (["--agent", "sara"], "sara_post_admission", "prompts/sara_system_prompt.txt", "post_admission"),
        (
            ["--agent", "sara_post_admission"],
            "sara_post_admission",
            "prompts/sara_system_prompt.txt",
            "post_admission",
        ),
        (
            ["--agent", "pre_admission"],
            "pre_admission",
            "prompts/pre_admission_system_prompt.txt",
            "pre_admission",
        ),
        (
            ["--agent", "creator_club"],
            "sara_creator_club",
            "prompts/creator_club_system_prompt.txt",
            "creator_club",
        ),
        (
            ["--agent", "sara_creator_club"],
            "sara_creator_club",
            "prompts/creator_club_system_prompt.txt",
            "creator_club",
        ),
        (
            ["--agent", "btech_qualification"],
            "btech_qualification",
            "prompts/btech_qualification_system_prompt.txt",
            "btech_qualification",
        ),
        (
            ["--agent", "btech"],
            "btech_qualification",
            "prompts/btech_qualification_system_prompt.txt",
            "btech_qualification",
        ),
    ],
)
def test_cli_agent_resolution_loads_expected_profiles(
    tmp_path: Path,
    cli_args: list[str],
    expected_id: str,
    expected_prompt_rel: str,
    expected_role: str,
) -> None:
    base = _make_base_settings(tmp_path)
    loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(cli_args),
        base_settings=base,
    )
    assert loaded.profile.agent_id == expected_id
    assert loaded.loaded_prompt.path == (BASE_DIR / expected_prompt_rel).resolve()
    assert loaded.profile.runtime_metadata.get("role") == expected_role


def test_default_agent_env_overrides_and_explicit_agent_profile_preserved(
    tmp_path: Path,
) -> None:
    custom_prompt = tmp_path / "custom_sara.txt"
    custom_prompt.write_text("Custom Sara override prompt.", encoding="utf-8")
    base = _make_base_settings(
        tmp_path,
        agent_name="SaraOverride",
        agent_prompt_path=custom_prompt,
    )

    for cli_args in ([], ["--agent", "sara"], ["--agent", "sara_post_admission"]):
        overridden_loaded = app_main._resolve_cli_agent_profile(
            app_main._parse_args(cli_args),
            base_settings=base,
        )
        assert overridden_loaded.profile.agent_id == "sara_post_admission"
        assert overridden_loaded.profile.agent_name == "SaraOverride"
        assert overridden_loaded.loaded_prompt.path == custom_prompt.resolve()

    pre_loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "pre_admission"]),
        base_settings=base,
    )
    assert pre_loaded.profile.agent_id == "pre_admission"
    assert pre_loaded.profile.agent_name == "Sara"
    assert pre_loaded.loaded_prompt.path == (
        BASE_DIR / "prompts" / "pre_admission_system_prompt.txt"
    ).resolve()

    ext_prompt = tmp_path / "external.txt"
    ext_prompt.write_text("External profile prompt.", encoding="utf-8")
    ext_profile = tmp_path / "external_profile.json"
    _write_profile(
        ext_profile,
        agent_id="external_bot",
        agent_name="ExternalBot",
        prompt_path=str(ext_prompt),
    )
    ext_loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent-profile", str(ext_profile)]),
        base_settings=base,
    )
    assert ext_loaded.profile.agent_id == "external_bot"
    assert ext_loaded.profile.agent_name == "ExternalBot"
    assert ext_loaded.loaded_prompt.path == ext_prompt.resolve()


def test_broken_agent_json_does_not_block_storage_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_agents_dir = tmp_path / "agents"
    broken_agents_dir.mkdir()
    (broken_agents_dir / "broken.json").write_text("{not valid json", encoding="utf-8")

    monkeypatch.setattr(app_main, "DEFAULT_AGENTS_DIR", broken_agents_dir)
    monkeypatch.setattr(app_main, "BASE_DIR", tmp_path)

    db_path = tmp_path / "calls.db"
    assert app_main.run(["--list-calls", "--db-path", str(db_path)]) == 0


def test_build_default_sara_profile_matches_sara_post_admission_json(tmp_path: Path) -> None:
    from engine.agent_config import build_default_sara_profile

    base = _make_base_settings(tmp_path)
    default_profile = build_default_sara_profile(base)
    json_profile = discover_agent_profiles().resolve("sara_post_admission").profile

    assert default_profile.agent_id == json_profile.agent_id
    assert default_profile.aliases == json_profile.aliases
    assert default_profile.agent_name == json_profile.agent_name
    assert str(default_profile.prompt_path) == str(json_profile.prompt_path)
    assert dict(default_profile.runtime_metadata) == dict(json_profile.runtime_metadata)
