"""Lightweight immutable agent profile and configuration loader."""

from __future__ import annotations

import difflib
import json
import logging
import re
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
logger = logging.getLogger("college_vidya_agent.engine.agent_config")
VALID_CLOSE_ON_VALUES: frozenset[str] = frozenset({"not_interested", "wrong_person"})
VALID_ROLE_ADAPTERS: frozenset[str] = frozenset({"generic", "post_admission", "pre_counselling"})
VALID_SUMMARY_SCHEMAS: frozenset[str] = frozenset({"generic", "post_admission", "pre_counselling"})
ALLOWED_PROFILE_KEYS: frozenset[str] = frozenset(
    {
        "agent_id",
        "aliases",
        "agent_name",
        "mode_label",
        "prompt_path",
        "opening_greeting",
        "fallback_opening_greeting",
        "context_fields",
        "close_on",
        "summary_prompt",
        "summary_schema",
        "accepts_student_file",
        "role_adapter",
        "proactive_opening",
        "llm_provider",
        "llm_model",
        "llm_timeout_seconds",
        "stt_model",
        "stt_language",
        "tts_model",
        "tts_speaker",
        "tts_language_mode",
        "tts_pace",
        "silence_timeout_seconds",
        "max_output_tokens",
        "runtime_metadata",
    }
)
_PLACEHOLDER_PATTERN = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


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
    mode_label: str | None = None
    opening_greeting: str | None = None
    fallback_opening_greeting: str | None = None
    context_fields: tuple[str, ...] = ()
    close_on: tuple[str, ...] = ()
    summary_prompt: Path | str | None = None
    summary_schema: str | None = None
    accepts_student_file: bool = False
    role_adapter: str | None = None
    proactive_opening: bool = False
    llm_provider: str | None = None
    llm_model: str | None = None
    llm_timeout_seconds: float | None = None
    stt_model: str | None = None
    stt_language: str | None = None
    tts_model: str | None = None
    tts_speaker: str | None = None
    tts_language_mode: str | None = None
    tts_pace: float | None = None
    silence_timeout_seconds: float | None = None
    max_output_tokens: int | None = None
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

        object.__setattr__(
            self,
            "mode_label",
            _clean_optional_str(self.mode_label, "mode_label"),
        )
        object.__setattr__(
            self,
            "opening_greeting",
            _clean_optional_str(self.opening_greeting, "opening_greeting"),
        )
        object.__setattr__(
            self,
            "fallback_opening_greeting",
            _clean_optional_str(
                self.fallback_opening_greeting,
                "fallback_opening_greeting",
            ),
        )
        object.__setattr__(
            self,
            "context_fields",
            _normalize_context_fields(self.context_fields, agent_id=self.agent_id),
        )
        object.__setattr__(
            self,
            "close_on",
            _normalize_close_on(self.close_on, agent_id=self.agent_id),
        )

        if self.summary_prompt is not None:
            if isinstance(self.summary_prompt, Path):
                if not str(self.summary_prompt).strip():
                    raise ConfigurationError("Agent profile 'summary_prompt' must not be empty.")
            elif isinstance(self.summary_prompt, str):
                cleaned_summary = self.summary_prompt.strip()
                if not cleaned_summary:
                    raise ConfigurationError("Agent profile 'summary_prompt' must not be empty.")
                object.__setattr__(self, "summary_prompt", cleaned_summary)
            else:
                raise ConfigurationError("Agent profile 'summary_prompt' must be a file path string.")

        if not isinstance(self.accepts_student_file, bool):
            raise ConfigurationError("Agent profile 'accepts_student_file' must be a boolean.")
        if not isinstance(self.proactive_opening, bool):
            raise ConfigurationError("Agent profile 'proactive_opening' must be a boolean.")

        cleaned_adapter = _clean_optional_str(self.role_adapter, "role_adapter")
        object.__setattr__(
            self,
            "role_adapter",
            cleaned_adapter.lower() if cleaned_adapter is not None else None,
        )
        cleaned_summary_schema = _clean_optional_str(self.summary_schema, "summary_schema")
        object.__setattr__(
            self,
            "summary_schema",
            cleaned_summary_schema.lower() if cleaned_summary_schema is not None else None,
        )

        if self.max_output_tokens is not None and (
            isinstance(self.max_output_tokens, bool)
            or not isinstance(self.max_output_tokens, int)
            or self.max_output_tokens <= 0
        ):
            raise ConfigurationError(
                f"Agent profile 'max_output_tokens' for '{self.agent_id}' must be a positive integer."
            )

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


def _normalize_context_fields(raw_fields: Any, *, agent_id: str) -> tuple[str, ...]:
    """Validate and normalize declared `context_fields` names."""
    if raw_fields is None:
        return ()
    if isinstance(raw_fields, (str, bytes)) or not isinstance(raw_fields, Sequence):
        raise ConfigurationError(
            f"Agent profile 'context_fields' for '{agent_id}' must be a list of field names."
        )
    seen: set[str] = set()
    cleaned_list: list[str] = []
    for item in raw_fields:
        field_name = _clean_required_str(item, "context_fields[]")
        if any(ch.isspace() for ch in field_name) or "{" in field_name or "}" in field_name:
            raise ConfigurationError(
                f"Invalid context field name '{field_name}' in agent '{agent_id}'."
            )
        if field_name not in seen:
            seen.add(field_name)
            cleaned_list.append(field_name)
    return tuple(cleaned_list)


def _normalize_close_on(raw_close_on: Any, *, agent_id: str) -> tuple[str, ...]:
    """Validate and normalize deterministic `close_on` intent triggers."""
    if raw_close_on is None:
        return ()
    if isinstance(raw_close_on, (str, bytes)) or not isinstance(raw_close_on, Sequence):
        raise ConfigurationError(
            f"Agent profile 'close_on' for '{agent_id}' must be a list of intent names."
        )
    allowed_desc = ", ".join(sorted(VALID_CLOSE_ON_VALUES))
    seen: set[str] = set()
    cleaned_list: list[str] = []
    for item in raw_close_on:
        raw_val = _clean_required_str(item, "close_on[]").lower()
        if raw_val not in VALID_CLOSE_ON_VALUES:
            raise ConfigurationError(
                f"Unknown close_on value '{raw_val}' in agent '{agent_id}'. "
                f"Must be one of: {allowed_desc}."
            )
        if raw_val not in seen:
            seen.add(raw_val)
            cleaned_list.append(raw_val)
    return tuple(cleaned_list)


def resolve_summary_prompt_path(
    summary_prompt: Path | str | None,
    *,
    base_dir: Path = BASE_DIR,
    agent_id: str = "<agent>",
) -> Path | None:
    """Resolve and validate an optional `summary_prompt` file path."""
    if summary_prompt is None:
        return None
    raw = str(summary_prompt).strip()
    if not raw:
        raise ConfigurationError(f"Agent profile 'summary_prompt' for '{agent_id}' must not be empty.")
    candidate = Path(raw)
    resolved = candidate.resolve() if candidate.is_absolute() else (base_dir / candidate).resolve()
    if not resolved.exists():
        raise ConfigurationError(
            f"Summary prompt file not found for agent '{agent_id}': '{resolved}'."
        )
    if not resolved.is_file():
        raise ConfigurationError(
            f"Summary prompt path for agent '{agent_id}' is not a file: '{resolved}'."
        )
    return resolved


def format_opening_greeting(
    template: str | None,
    values: Mapping[str, Any] | None = None,
    *,
    fallback_greeting: str | None = None,
    agent_name: str | None = None,
) -> str | None:
    """Substitute `{placeholder}` tokens in `template`, using a safe natural fallback if any are missing."""
    if not isinstance(template, str) or not template.strip():
        return None
    context = values if isinstance(values, Mapping) else {}
    missing_placeholder = False

    def _lookup_value(key: str) -> str | None:
        val = context.get(key)
        if val is None and key == "agent_name" and isinstance(agent_name, str) and agent_name.strip():
            val = agent_name.strip()
        if isinstance(val, (str, int, float)) and not isinstance(val, bool):
            cleaned = str(val).strip()
            return cleaned if cleaned else None
        return None

    def _replace(match: re.Match[str]) -> str:
        nonlocal missing_placeholder
        resolved = _lookup_value(match.group(1))
        if resolved is None:
            missing_placeholder = True
            return ""
        return resolved

    rendered = _PLACEHOLDER_PATTERN.sub(_replace, template)
    if not missing_placeholder:
        cleaned = re.sub(r"[ \t]{2,}", " ", rendered).strip()
        return cleaned or None

    speaker = (
        agent_name.strip()
        if isinstance(agent_name, str) and agent_name.strip()
        else "Sara"
    )
    if isinstance(fallback_greeting, str) and fallback_greeting.strip():
        fb_missing = False

        def _replace_fb(match: re.Match[str]) -> str:
            nonlocal fb_missing
            resolved = _lookup_value(match.group(1))
            if resolved is None:
                fb_missing = True
                return ""
            return resolved

        fb_rendered = _PLACEHOLDER_PATTERN.sub(_replace_fb, fallback_greeting)
        if not fb_missing and fb_rendered.strip():
            return re.sub(r"[ \t]{2,}", " ", fb_rendered).strip()

    return f"नमस्ते, मैं {speaker} बात कर रही हूँ।"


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
    base_dir: Path = BASE_DIR,
) -> AgentProfile:
    """Validate optional LLM, STT, TTS, role adapter, and summary overrides on an `AgentProfile`."""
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
    if profile.tts_pace is not None and not (0.5 <= profile.tts_pace <= 2.0):
        raise ConfigurationError(
            f"Invalid tts_pace '{profile.tts_pace}' for agent '{profile.agent_id}'. "
            "Must be between 0.5 and 2.0."
        )
    if profile.silence_timeout_seconds is not None and profile.silence_timeout_seconds < 0:
        raise ConfigurationError(
            f"Invalid silence_timeout_seconds '{profile.silence_timeout_seconds}' for agent '{profile.agent_id}'. "
            "Must be >= 0."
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

    if profile.role_adapter is not None and profile.role_adapter not in VALID_ROLE_ADAPTERS:
        allowed_adapters = ", ".join(sorted(VALID_ROLE_ADAPTERS))
        raise ConfigurationError(
            f"Invalid role_adapter '{profile.role_adapter}' for agent '{profile.agent_id}'. "
            f"Must be one of: {allowed_adapters}."
        )
    if profile.summary_schema is not None and profile.summary_schema not in VALID_SUMMARY_SCHEMAS:
        allowed_schemas = ", ".join(sorted(VALID_SUMMARY_SCHEMAS))
        raise ConfigurationError(
            f"Invalid summary_schema '{profile.summary_schema}' for agent '{profile.agent_id}'. "
            f"Must be one of: {allowed_schemas}."
        )

    resolve_summary_prompt_path(
        profile.summary_prompt,
        base_dir=base_dir,
        agent_id=profile.agent_id,
    )

    meta = profile.runtime_metadata
    if isinstance(meta, Mapping):
        if (
            profile.mode_label is not None
            and "mode_label" in meta
            and meta["mode_label"] != profile.mode_label
        ):
            raise ConfigurationError(
                f"Conflicting 'mode_label' between top-level profile field and 'runtime_metadata' "
                f"in agent '{profile.agent_id}'."
            )
        if (
            profile.opening_greeting is not None
            and "opening_greeting" in meta
            and meta["opening_greeting"] != profile.opening_greeting
        ):
            raise ConfigurationError(
                f"Conflicting 'opening_greeting' between top-level profile field and 'runtime_metadata' "
                f"in agent '{profile.agent_id}'."
            )
        if (
            profile.max_output_tokens is not None
            and "max_output_tokens" in meta
            and meta["max_output_tokens"] != profile.max_output_tokens
        ):
            raise ConfigurationError(
                f"Conflicting 'max_output_tokens' between top-level profile field and 'runtime_metadata' "
                f"in agent '{profile.agent_id}'."
            )
        if (
            "proactive_opening" in meta
            and isinstance(meta["proactive_opening"], bool)
            and profile.proactive_opening is True
            and meta["proactive_opening"] is False
        ):
            raise ConfigurationError(
                f"Conflicting 'proactive_opening' between top-level profile field and 'runtime_metadata' "
                f"in agent '{profile.agent_id}'."
            )

    return profile


def apply_agent_profile_to_settings(
    base_settings: Settings,
    profile: AgentProfile,
    *,
    resolved_prompt_path: Path | None = None,
    resolved_summary_prompt_path: Path | None = None,
) -> Settings:
    """Return a new isolated `Settings` instance with `profile` overrides applied."""
    prompt_path = resolved_prompt_path or Path(profile.prompt_path)
    summary_prompt_path = resolved_summary_prompt_path
    if summary_prompt_path is None and profile.summary_prompt is not None:
        summary_prompt_path = Path(profile.summary_prompt)

    merged_meta = dict(profile.runtime_metadata) if isinstance(profile.runtime_metadata, Mapping) else {}
    effective_mode_label = profile.mode_label
    if effective_mode_label is not None and "mode_label" not in merged_meta:
        merged_meta["mode_label"] = effective_mode_label
    elif effective_mode_label is None and isinstance(merged_meta.get("mode_label"), str):
        effective_mode_label = merged_meta["mode_label"].strip() or None

    effective_max_tokens = profile.max_output_tokens
    if effective_max_tokens is not None and "max_output_tokens" not in merged_meta:
        merged_meta["max_output_tokens"] = effective_max_tokens
    elif effective_max_tokens is None and isinstance(merged_meta.get("max_output_tokens"), int):
        effective_max_tokens = merged_meta["max_output_tokens"]

    effective_proactive = profile.proactive_opening
    if "proactive_opening" not in merged_meta and effective_proactive:
        merged_meta["proactive_opening"] = True
    elif "proactive_opening" in merged_meta and isinstance(merged_meta["proactive_opening"], bool):
        effective_proactive = merged_meta["proactive_opening"]

    if profile.opening_greeting is not None and "opening_greeting" not in merged_meta:
        rendered_opening = format_opening_greeting(
            profile.opening_greeting,
            merged_meta,
            fallback_greeting=profile.fallback_opening_greeting,
            agent_name=profile.agent_name,
        )
        if rendered_opening is not None:
            merged_meta["opening_greeting"] = rendered_opening

    updates: dict[str, Any] = {
        "agent_id": profile.agent_id,
        "agent_name": profile.agent_name,
        "agent_prompt_path": prompt_path,
        "sara_system_prompt_path": prompt_path,
        "agent_runtime_metadata": MappingProxyType(merged_meta),
        "agent_mode_label": effective_mode_label,
        "agent_opening_greeting": profile.opening_greeting,
        "agent_fallback_opening_greeting": profile.fallback_opening_greeting,
        "agent_context_fields": profile.context_fields,
        "agent_close_on": profile.close_on,
        "agent_summary_prompt_path": summary_prompt_path,
        "agent_summary_schema": profile.summary_schema,
        "agent_accepts_student_file": profile.accepts_student_file,
        "agent_role_adapter": profile.role_adapter,
        "agent_proactive_opening": effective_proactive,
        "agent_max_output_tokens": effective_max_tokens,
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
    if profile.tts_pace is not None:
        updates["sarvam_tts_pace"] = float(profile.tts_pace)
    if profile.silence_timeout_seconds is not None:
        updates["agent_silence_timeout_seconds"] = float(profile.silence_timeout_seconds)
        updates["silence_timeout_seconds"] = float(profile.silence_timeout_seconds)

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
    validate_agent_profile(active_profile, base_settings=base_settings, base_dir=base_dir)

    loaded_prompt = load_agent_prompt(
        active_profile.prompt_path,
        base_dir=base_dir,
    )
    resolved_summary_prompt = resolve_summary_prompt_path(
        active_profile.summary_prompt,
        base_dir=base_dir,
        agent_id=active_profile.agent_id,
    )
    isolated_settings = apply_agent_profile_to_settings(
        base_settings,
        active_profile,
        resolved_prompt_path=loaded_prompt.path,
        resolved_summary_prompt_path=resolved_summary_prompt,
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

    unknown_keys = sorted(set(payload.keys()) - ALLOWED_PROFILE_KEYS)
    if unknown_keys:
        details: list[str] = []
        allowed_sorted = sorted(ALLOWED_PROFILE_KEYS)
        for bad_key in unknown_keys:
            suggestion = difflib.get_close_matches(bad_key, allowed_sorted, n=1, cutoff=0.6)
            if suggestion:
                details.append(f"'{bad_key}' (did you mean '{suggestion[0]}'?)")
            else:
                details.append(f"'{bad_key}'")
        raise ConfigurationError(
            f"Unknown key(s) in agent profile '{source_label}': {', '.join(details)}."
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

    raw_tts_pace = payload.get("tts_pace")
    tts_pace_val: float | None
    if raw_tts_pace is None:
        tts_pace_val = None
    elif isinstance(raw_tts_pace, (int, float)) and not isinstance(raw_tts_pace, bool):
        tts_pace_val = float(raw_tts_pace)
    else:
        raise ConfigurationError(
            f"Agent profile 'tts_pace' in '{source_label}' must be a number between 0.5 and 2.0."
        )

    raw_silence_timeout = payload.get("silence_timeout_seconds")
    silence_timeout_val: float | None
    if raw_silence_timeout is None:
        silence_timeout_val = None
    elif isinstance(raw_silence_timeout, (int, float)) and not isinstance(raw_silence_timeout, bool):
        silence_timeout_val = float(raw_silence_timeout)
    else:
        raise ConfigurationError(
            f"Agent profile 'silence_timeout_seconds' in '{source_label}' must be a non-negative number."
        )

    raw_max_tokens = payload.get("max_output_tokens")
    max_tokens_val: int | None
    if raw_max_tokens is None:
        max_tokens_val = None
    elif isinstance(raw_max_tokens, int) and not isinstance(raw_max_tokens, bool):
        max_tokens_val = raw_max_tokens
    else:
        raise ConfigurationError(
            f"Agent profile 'max_output_tokens' in '{source_label}' must be a positive integer."
        )

    raw_accepts_student = payload.get("accepts_student_file")
    if raw_accepts_student is None:
        accepts_student_file = False
    elif isinstance(raw_accepts_student, bool):
        accepts_student_file = raw_accepts_student
    else:
        raise ConfigurationError(
            f"Agent profile 'accepts_student_file' in '{source_label}' must be a boolean."
        )

    raw_proactive_opening = payload.get("proactive_opening")
    if raw_proactive_opening is None:
        proactive_opening = False
    elif isinstance(raw_proactive_opening, bool):
        proactive_opening = raw_proactive_opening
    else:
        raise ConfigurationError(
            f"Agent profile 'proactive_opening' in '{source_label}' must be a boolean."
        )

    raw_summary_prompt = payload.get("summary_prompt")
    if raw_summary_prompt is None:
        summary_prompt_val: str | None = None
    elif isinstance(raw_summary_prompt, str) and raw_summary_prompt.strip():
        summary_prompt_val = raw_summary_prompt.strip()
    else:
        raise ConfigurationError(
            f"Agent profile 'summary_prompt' in '{source_label}' must be a non-empty string."
        )

    raw_runtime_meta = payload.get("runtime_metadata") or {}
    if not isinstance(raw_runtime_meta, dict):
        raise ConfigurationError("Agent profile 'runtime_metadata' must be a mapping.")
    if (
        "proactive_opening" in payload
        and "proactive_opening" in raw_runtime_meta
        and payload["proactive_opening"] != raw_runtime_meta["proactive_opening"]
    ):
        raise ConfigurationError(
            f"Conflicting 'proactive_opening' between top-level profile field and 'runtime_metadata' "
            f"in '{source_label}'."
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
        mode_label=_clean_optional_str(payload.get("mode_label"), "mode_label"),
        opening_greeting=_clean_optional_str(
            payload.get("opening_greeting"), "opening_greeting"
        ),
        fallback_opening_greeting=_clean_optional_str(
            payload.get("fallback_opening_greeting"), "fallback_opening_greeting"
        ),
        context_fields=payload.get("context_fields"),
        close_on=payload.get("close_on"),
        summary_prompt=summary_prompt_val,
        summary_schema=_clean_optional_str(payload.get("summary_schema"), "summary_schema"),
        accepts_student_file=accepts_student_file,
        role_adapter=_clean_optional_str(payload.get("role_adapter"), "role_adapter"),
        proactive_opening=proactive_opening,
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
        tts_pace=tts_pace_val,
        silence_timeout_seconds=silence_timeout_val,
        max_output_tokens=max_tokens_val,
        runtime_metadata=raw_runtime_meta,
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
        validate_agent_profile(profile, base_dir=base_dir)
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


@dataclass(frozen=True)
class LoadedContextFile:
    """Validated per-call context JSON filtered strictly by `context_fields`."""

    path: Path
    values: Mapping[str, Any]
    raw_values: Mapping[str, Any]
    ignored_keys: tuple[str, ...] = ()


def load_context_file(
    context_path: Path | str,
    *,
    context_fields: Sequence[str] = (),
    base_dir: Path = BASE_DIR,
    log: logging.Logger | None = None,
) -> LoadedContextFile:
    """Load and validate a JSON context file, keeping only keys in `context_fields`."""
    raw = str(context_path).strip()
    if not raw:
        raise ConfigurationError("Context file path must not be empty.")
    candidate = Path(raw)
    resolved = candidate.resolve() if candidate.is_absolute() else (base_dir / candidate).resolve()

    if not resolved.exists():
        raise ConfigurationError(f"Context file not found: '{resolved}'.")
    if not resolved.is_file():
        raise ConfigurationError(f"Context path is not a file: '{resolved}'.")

    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigurationError(
            f"Unable to parse context JSON '{resolved}': {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise ConfigurationError(
            f"Context file '{resolved}' must contain a JSON object."
        )

    allowed = set(context_fields)
    filtered: dict[str, Any] = {}
    ignored: list[str] = []
    active_logger = log or logger

    for key, val in payload.items():
        if key not in allowed:
            ignored.append(key)
            active_logger.warning(
                "Ignoring unlisted context field '%s' from '%s'.",
                key,
                resolved,
            )
            continue
        if isinstance(val, bool) or val is None:
            continue
        if isinstance(val, str):
            cleaned = val.strip()
            if cleaned:
                filtered[key] = cleaned
        elif isinstance(val, (int, float)):
            filtered[key] = val
        else:
            raise ConfigurationError(
                f"Context field '{key}' in '{resolved}' must be a string or number."
            )

    return LoadedContextFile(
        path=resolved,
        values=MappingProxyType(filtered),
        raw_values=MappingProxyType(dict(payload)),
        ignored_keys=tuple(ignored),
    )


def validate_student_and_context_compatibility(
    student: Any,
    loaded_context: LoadedContextFile,
) -> None:
    """Ensure `--student-file` and `--context-file` do not mix two students' records."""
    if student is None:
        return

    raw_student_name = getattr(student, "full_name", None)
    student_name = raw_student_name.strip() if isinstance(raw_student_name, str) else ""
    raw_ctx_name = loaded_context.raw_values.get("student_name") or loaded_context.raw_values.get(
        "full_name"
    )
    ctx_name = raw_ctx_name.strip() if isinstance(raw_ctx_name, str) else ""

    if student_name and ctx_name:
        norm_student = " ".join(student_name.lower().split())
        norm_ctx = " ".join(ctx_name.lower().split())
        if norm_student != norm_ctx:
            raise ConfigurationError(
                f"Conflicting student names between --student-file ('{student_name}') "
                f"and --context-file ('{ctx_name}'). Cannot mix two students' data."
            )

    raw_student_id = getattr(student, "student_id", None)
    student_id = raw_student_id.strip() if isinstance(raw_student_id, str) else ""
    raw_ctx_id = loaded_context.raw_values.get("student_id")
    ctx_id = raw_ctx_id.strip() if isinstance(raw_ctx_id, str) else ""
    if student_id and ctx_id and student_id.lower() != ctx_id.lower():
        raise ConfigurationError(
            f"Conflicting student IDs between --student-file ('{student_id}') "
            f"and --context-file ('{ctx_id}'). Cannot mix two students' data."
        )


def apply_context_to_settings(
    settings: Settings,
    context_data: LoadedContextFile | Mapping[str, Any],
) -> Settings:
    """Return a new `Settings` instance merged with allowed per-call context values."""
    source = (
        context_data.values
        if isinstance(context_data, LoadedContextFile)
        else context_data
    )
    allowed = set(getattr(settings, "agent_context_fields", ()) or ())
    merged_meta = (
        dict(settings.agent_runtime_metadata)
        if isinstance(settings.agent_runtime_metadata, Mapping)
        else {}
    )
    for key, val in source.items():
        if key not in allowed or val is None or isinstance(val, bool):
            continue
        if isinstance(val, str):
            cleaned = val.strip()
            if cleaned:
                merged_meta[key] = cleaned
        elif isinstance(val, (int, float)):
            merged_meta[key] = val

    opening_template = getattr(settings, "agent_opening_greeting", None)
    if isinstance(opening_template, str) and opening_template.strip():
        role_adapter = getattr(settings, "agent_role_adapter", None)
        if role_adapter == "pre_counselling":
            greeting_values = merged_meta
        else:
            greeting_values = {
                k: v for k, v in merged_meta.items() if k in ("student_name", "full_name")
            }
        rendered_opening = format_opening_greeting(
            opening_template,
            greeting_values,
            fallback_greeting=getattr(settings, "agent_fallback_opening_greeting", None),
            agent_name=settings.agent_name,
        )
        if rendered_opening is not None:
            merged_meta["opening_greeting"] = rendered_opening

    return replace(settings, agent_runtime_metadata=MappingProxyType(merged_meta))
