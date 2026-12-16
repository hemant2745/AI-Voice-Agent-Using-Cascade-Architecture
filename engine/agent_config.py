"""Lightweight immutable agent profile and configuration loader."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from config.settings import (
    BASE_DIR,
    DEFAULT_AGENT_NAME,
    DEFAULT_SARA_SYSTEM_PROMPT_PATH,
    LEGACY_V3_SPEAKER_NAMES,
    VALID_TTS_LANGUAGES,
    ConfigurationError,
    Settings,
)
from engine.prompt_loader import LoadedPrompt, load_agent_prompt

DEFAULT_AGENT_ID = "sara_post_admission"
DEFAULT_AGENTS_DIR = BASE_DIR / "agents"
DEFAULT_SARA_PROFILE_PATH = Path("agents/sara_post_admission_profile.json")


def _clean_required_str(value: Any, field_name: str) -> str:
    """Validate and strip a required non-empty string field."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"Agent profile '{field_name}' must be a non-empty string.")
    return value.strip()


def _clean_optional_str(value: Any, field_name: str) -> str | None:
    """Validate an optional string field, returning None when unset/blank."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ConfigurationError(f"Agent profile '{field_name}' must be a string.")
    cleaned = value.strip()
    return cleaned if cleaned else None


@dataclass(frozen=True)
class AgentProfile:
    """Immutable per-agent configuration overrides layered over base `Settings`."""

    agent_id: str
    agent_name: str
    prompt_path: Path | str
    aliases: tuple[str, ...] = ()
    llm_provider: str | None = None
    llm_model: str | None = None
    llm_timeout_seconds: float | None = None
    stt_model: str | None = None
    stt_language: str | None = None
    tts_model: str | None = None
    tts_speaker: str | None = None
    tts_language_mode: str | None = None
    runtime_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "agent_id", _clean_required_str(self.agent_id, "agent_id"))
        object.__setattr__(self, "agent_name", _clean_required_str(self.agent_name, "agent_name"))
        if isinstance(self.prompt_path, Path):
            if not str(self.prompt_path).strip():
                raise ConfigurationError("Agent profile 'prompt_path' must not be empty.")
        else:
            object.__setattr__(
                self,
                "prompt_path",
                _clean_required_str(self.prompt_path, "prompt_path"),
            )

        normalized_aliases = _normalize_aliases(self.aliases, agent_id=self.agent_id)
        object.__setattr__(self, "aliases", normalized_aliases)

        if self.runtime_metadata is None:
            frozen_meta: Mapping[str, Any] = MappingProxyType({})
        elif isinstance(self.runtime_metadata, Mapping):
            frozen_meta = MappingProxyType(dict(self.runtime_metadata))
        else:
            raise ConfigurationError("Agent profile 'runtime_metadata' must be a mapping.")
        object.__setattr__(self, "runtime_metadata", frozen_meta)


def _normalize_aliases(raw_aliases: Any, *, agent_id: str) -> tuple[str, ...]:
    """Validate and normalize per-profile CLI aliases."""
    if raw_aliases is None:
        return ()
    if isinstance(raw_aliases, (str, bytes)) or not isinstance(raw_aliases, Sequence):
        raise ConfigurationError(
            f"Agent profile 'aliases' for '{agent_id}' must be a list of non-empty strings."
        )
    seen: set[str] = {agent_id.strip().lower()}
    cleaned_list: list[str] = []
    for item in raw_aliases:
        alias = _clean_required_str(item, "aliases[]")
        key = alias.lower()
        if key in seen:
            raise ConfigurationError(
                f"Duplicate or redundant alias '{alias}' in agent '{agent_id}'."
            )
        seen.add(key)
        cleaned_list.append(alias)
    return tuple(cleaned_list)


@dataclass(frozen=True)
class DiscoveredAgentProfile:
    """Validated `AgentProfile` discovered from a JSON file on disk."""

    profile: AgentProfile
    path: Path


@dataclass(frozen=True)
class AgentRegistry:
    """Discovered agent profiles and case-insensitive CLI name/alias index."""

    profiles_by_id: Mapping[str, DiscoveredAgentProfile]
    lookup: Mapping[str, DiscoveredAgentProfile]
    choices: tuple[str, ...]
    default_agent_id: str = DEFAULT_AGENT_ID

    def resolve(self, name_or_alias: str | None) -> DiscoveredAgentProfile:
        """Resolve an agent ID or alias (defaulting to `default_agent_id`)."""
        raw = (name_or_alias or "").strip()
        key = raw.lower() if raw else self.default_agent_id.lower()
        entry = self.lookup.get(key)
        if entry is None:
            valid = ", ".join(self.choices) if self.choices else "<none>"
            raise ConfigurationError(
                f"Unknown agent '{name_or_alias}'. Available agents/aliases: {valid}. "
                "Or provide '--agent-profile <path>'."
            )
        return entry


@dataclass(frozen=True)
class LoadedAgentProfile:
    """Resolved `AgentProfile`, validated `LoadedPrompt`, and isolated `Settings`."""

    profile: AgentProfile
    loaded_prompt: LoadedPrompt
    settings: Settings


def build_default_sara_profile(
    settings: Settings,
    *,
    base_dir: Path = BASE_DIR,
) -> AgentProfile:
    """Construct the default Sara `AgentProfile` from `agents/sara_post_admission_profile.json`."""
    candidate = base_dir / DEFAULT_SARA_PROFILE_PATH
    profile_path = candidate if candidate.exists() else (BASE_DIR / DEFAULT_SARA_PROFILE_PATH)
    try:
        payload = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigurationError(
            f"Unable to parse default Sara profile JSON '{profile_path}': {exc}"
        ) from exc

    base_profile = parse_agent_profile_payload(payload, source_label=profile_path)
    overridden = apply_default_env_overrides(base_profile, settings, base_dir=base_dir)
    return replace(
        overridden,
        llm_provider=overridden.llm_provider or settings.primary_llm_provider,
        llm_model=overridden.llm_model or settings.primary_llm_model,
        llm_timeout_seconds=(
            overridden.llm_timeout_seconds
            if overridden.llm_timeout_seconds is not None
            else settings.primary_llm_timeout_seconds
        ),
        stt_model=overridden.stt_model or settings.sarvam_stt_model,
        stt_language=overridden.stt_language or settings.sarvam_stt_language,
        tts_model=overridden.tts_model or settings.sarvam_tts_model,
        tts_speaker=overridden.tts_speaker or settings.sarvam_tts_speaker,
        tts_language_mode=overridden.tts_language_mode or settings.sarvam_tts_language_mode,
    )


def apply_default_env_overrides(
    profile: AgentProfile,
    base_settings: Settings,
    *,
    base_dir: Path = BASE_DIR,
) -> AgentProfile:
    """Apply `AGENT_NAME` / `AGENT_PROMPT_PATH` overrides from `base_settings` when customized."""
    if profile.agent_id.strip().lower() != DEFAULT_AGENT_ID:
        return profile

    updated_name = profile.agent_name
    if base_settings.agent_name != DEFAULT_AGENT_NAME:
        updated_name = base_settings.agent_name

    updated_prompt: Path | str = profile.prompt_path
    default_prompt_resolved = (
        DEFAULT_SARA_SYSTEM_PROMPT_PATH.resolve()
        if DEFAULT_SARA_SYSTEM_PROMPT_PATH.is_absolute()
        else (base_dir / DEFAULT_SARA_SYSTEM_PROMPT_PATH).resolve()
    )
    settings_prompt = base_settings.agent_prompt_path
    settings_prompt_resolved = (
        settings_prompt.resolve()
        if settings_prompt.is_absolute()
        else (base_dir / settings_prompt).resolve()
    )
    if settings_prompt_resolved != default_prompt_resolved:
        updated_prompt = settings_prompt

    if updated_name == profile.agent_name and updated_prompt == profile.prompt_path:
        return profile
    return replace(profile, agent_name=updated_name, prompt_path=updated_prompt)


def validate_agent_profile(
    profile: AgentProfile,
    *,
    base_settings: Settings | None = None,
) -> AgentProfile:
    """Validate optional LLM, STT, and TTS overrides on an `AgentProfile`."""
    if profile.llm_timeout_seconds is not None and profile.llm_timeout_seconds <= 0:
        raise ConfigurationError(
            f"Invalid llm_timeout_seconds '{profile.llm_timeout_seconds}' for agent '{profile.agent_id}'. Must be > 0."
        )

    if (
        profile.tts_language_mode is not None
        and profile.tts_language_mode not in VALID_TTS_LANGUAGES
    ):
        allowed = ", ".join(sorted(VALID_TTS_LANGUAGES))
        raise ConfigurationError(
            f"Invalid tts_language_mode '{profile.tts_language_mode}' for agent '{profile.agent_id}'. "
            f"Must be one of: {allowed}."
        )

    effective_tts_model = profile.tts_model or (
        base_settings.sarvam_tts_model if base_settings is not None else "bulbul:v4-flash"
    )
    if profile.tts_speaker is not None:
        speaker = profile.tts_speaker.strip().lower()
        if effective_tts_model == "bulbul:v4-flash" and speaker in LEGACY_V3_SPEAKER_NAMES:
            raise ConfigurationError(
                f"Invalid tts_speaker '{profile.tts_speaker}' for model '{effective_tts_model}' "
                f"in agent '{profile.agent_id}'."
            )

    return profile


def apply_agent_profile_to_settings(
    base_settings: Settings,
    profile: AgentProfile,
    *,
    resolved_prompt_path: Path | None = None,
) -> Settings:
    """Return a new isolated `Settings` instance with `profile` overrides applied."""
    prompt_path = resolved_prompt_path or Path(profile.prompt_path)
    updates: dict[str, Any] = {
        "agent_id": profile.agent_id,
        "agent_name": profile.agent_name,
        "agent_prompt_path": prompt_path,
        "sara_system_prompt_path": prompt_path,
        "agent_runtime_metadata": profile.runtime_metadata,
    }
    if profile.llm_provider is not None:
        updates["primary_llm_provider"] = profile.llm_provider.strip().lower()
    if profile.llm_model is not None:
        model_name = profile.llm_model.strip()
        updates["gemini_model"] = model_name
        updates["primary_llm_model"] = model_name
    if profile.llm_timeout_seconds is not None:
        updates["gemini_timeout_seconds"] = float(profile.llm_timeout_seconds)
        updates["primary_llm_timeout_seconds"] = float(profile.llm_timeout_seconds)
    if profile.stt_model is not None:
        updates["sarvam_stt_model"] = profile.stt_model.strip()
    if profile.stt_language is not None:
        updates["sarvam_stt_language"] = profile.stt_language.strip()
    if profile.tts_model is not None:
        updates["sarvam_tts_model"] = profile.tts_model.strip()
    if profile.tts_speaker is not None:
        updates["sarvam_tts_speaker"] = profile.tts_speaker.strip().lower()
    if profile.tts_language_mode is not None:
        updates["sarvam_tts_language_mode"] = profile.tts_language_mode.strip()

    return replace(base_settings, **updates)


def load_agent_profile(
    profile: AgentProfile | None = None,
    *,
    base_settings: Settings,
    base_dir: Path = BASE_DIR,
) -> LoadedAgentProfile:
    """Validate `profile` (defaulting to Sara), load its prompt, and build isolated `Settings`."""
    active_profile = (
        profile
        if profile is not None
        else build_default_sara_profile(base_settings, base_dir=base_dir)
    )
    validate_agent_profile(active_profile, base_settings=base_settings)

    loaded_prompt = load_agent_prompt(
        active_profile.prompt_path,
        base_dir=base_dir,
    )
    isolated_settings = apply_agent_profile_to_settings(
        base_settings,
        active_profile,
        resolved_prompt_path=loaded_prompt.path,
    )
    return LoadedAgentProfile(
        profile=active_profile,
        loaded_prompt=loaded_prompt,
        settings=isolated_settings,
    )


def parse_agent_profile_payload(
    payload: Any,
    *,
    source_label: Path | str = "<memory>",
) -> AgentProfile:
    """Parse and validate an `AgentProfile` from a decoded JSON object."""
    if not isinstance(payload, dict):
        raise ConfigurationError(
            f"Agent profile '{source_label}' must contain a JSON object."
        )

    raw_timeout = payload.get("llm_timeout_seconds")
    timeout_val: float | None
    if raw_timeout is None:
        timeout_val = None
    elif isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool):
        timeout_val = float(raw_timeout)
    else:
        raise ConfigurationError(
            f"Agent profile 'llm_timeout_seconds' in '{source_label}' must be a positive number."
        )

    raw_prompt = payload.get("prompt_path")
    if not isinstance(raw_prompt, str) or not raw_prompt.strip():
        raise ConfigurationError(
            f"Agent profile 'prompt_path' in '{source_label}' must be a non-empty string."
        )

    return AgentProfile(
        agent_id=payload.get("agent_id", ""),
        agent_name=payload.get("agent_name", ""),
        prompt_path=raw_prompt,
        aliases=payload.get("aliases"),
        llm_provider=_clean_optional_str(payload.get("llm_provider"), "llm_provider"),
        llm_model=_clean_optional_str(payload.get("llm_model"), "llm_model"),
        llm_timeout_seconds=timeout_val,
        stt_model=_clean_optional_str(payload.get("stt_model"), "stt_model"),
        stt_language=_clean_optional_str(payload.get("stt_language"), "stt_language"),
        tts_model=_clean_optional_str(payload.get("tts_model"), "tts_model"),
        tts_speaker=_clean_optional_str(payload.get("tts_speaker"), "tts_speaker"),
        tts_language_mode=_clean_optional_str(
            payload.get("tts_language_mode"), "tts_language_mode"
        ),
        runtime_metadata=payload.get("runtime_metadata") or {},
    )


def load_agent_profile_from_file(
    profile_path: Path | str,
    *,
    base_settings: Settings,
    base_dir: Path = BASE_DIR,
) -> LoadedAgentProfile:
    """Load, validate, and resolve an `AgentProfile` from a UTF-8 JSON file."""
    raw = str(profile_path).strip()
    if not raw:
        raise ConfigurationError("Agent profile path must not be empty.")
    candidate = Path(raw)
    resolved = candidate.resolve() if candidate.is_absolute() else (base_dir / candidate).resolve()

    if not resolved.exists():
        raise ConfigurationError(f"Agent profile file not found: '{resolved}'.")
    if not resolved.is_file():
        raise ConfigurationError(f"Agent profile path is not a file: '{resolved}'.")

    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigurationError(
            f"Unable to parse agent profile JSON '{resolved}': {exc}"
        ) from exc

    profile = parse_agent_profile_payload(payload, source_label=resolved)
    return load_agent_profile(
        profile,
        base_settings=base_settings,
        base_dir=base_dir,
    )


def discover_agent_profiles(
    agents_dir: Path | str = DEFAULT_AGENTS_DIR,
    *,
    base_dir: Path = BASE_DIR,
) -> AgentRegistry:
    """Discover, validate, and index every `*.json` agent profile in `agents_dir`."""
    candidate = Path(agents_dir)
    resolved_dir = candidate.resolve() if candidate.is_absolute() else (base_dir / candidate).resolve()
    if not resolved_dir.exists():
        raise ConfigurationError(f"Agents directory not found: '{resolved_dir}'.")
    if not resolved_dir.is_dir():
        raise ConfigurationError(f"Agents path is not a directory: '{resolved_dir}'.")

    json_paths = sorted(resolved_dir.glob("*.json"))
    if not json_paths:
        raise ConfigurationError(
            f"No agent profile JSON files found in '{resolved_dir}'."
        )

    profiles_by_id: dict[str, DiscoveredAgentProfile] = {}
    lookup: dict[str, DiscoveredAgentProfile] = {}
    owner_paths: dict[str, Path] = {}
    choices: list[str] = []

    for profile_path in json_paths:
        try:
            payload = json.loads(profile_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ConfigurationError(
                f"Unable to parse agent profile JSON '{profile_path}': {exc}"
            ) from exc

        profile = parse_agent_profile_payload(payload, source_label=profile_path)
        validate_agent_profile(profile)
        entry = DiscoveredAgentProfile(profile=profile, path=profile_path)

        id_key = profile.agent_id.strip().lower()
        if id_key in profiles_by_id:
            raise ConfigurationError(
                f"Duplicate agent_id '{profile.agent_id}' found in '{owner_paths[id_key]}' and '{profile_path}'."
            )
        if id_key in lookup:
            raise ConfigurationError(
                f"Agent ID '{profile.agent_id}' in '{profile_path}' conflicts with an alias in '{owner_paths[id_key]}'."
            )

        profiles_by_id[id_key] = entry
        lookup[id_key] = entry
        owner_paths[id_key] = profile_path
        choices.append(profile.agent_id)

        for alias in profile.aliases:
            alias_key = alias.strip().lower()
            if alias_key in lookup:
                raise ConfigurationError(
                    f"Duplicate agent alias '{alias}' in '{profile_path}' conflicts with '{owner_paths[alias_key]}'."
                )
            lookup[alias_key] = entry
            owner_paths[alias_key] = profile_path
            choices.append(alias)

    return AgentRegistry(
        profiles_by_id=MappingProxyType(profiles_by_id),
        lookup=MappingProxyType(lookup),
        choices=tuple(choices),
    )
