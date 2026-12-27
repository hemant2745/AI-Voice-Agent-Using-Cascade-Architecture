"""Immutable campaign snapshot to `CallSessionContext` builder for Stage 4B.

Translates frozen `CampaignConfigSnapshot` payloads (provider, prompt, and
campaign settings snapshots) plus in-memory decrypted credentials into an
isolated `CallSessionContext` without mutating process-wide environment state
or silently falling back to global provider settings.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from config.settings import (
    BASE_DIR,
    DEFAULT_GNANI_LLM_BASE_URL,
    DEFAULT_GNANI_LLM_REASONING_EFFORT,
    DEFAULT_GNANI_STT_LANGUAGE,
    DEFAULT_GNANI_STT_MODEL,
    DEFAULT_GNANI_STT_URL,
    DEFAULT_GNANI_TTS_LANGUAGE_MODE,
    DEFAULT_GNANI_TTS_MODEL,
    DEFAULT_GNANI_TTS_REST_URL,
    DEFAULT_GNANI_TTS_SAMPLE_RATE,
    DEFAULT_GNANI_TTS_SSE_URL,
    DEFAULT_GNANI_TTS_TIMEOUT_SECONDS,
    DEFAULT_GNANI_TTS_TRANSPORT,
    DEFAULT_GNANI_TTS_URL,
    DEFAULT_GNANI_TTS_VOICE,
    LLM_DISPLAY_NAMES,
    STT_DISPLAY_NAMES,
    SUPPORTED_PRIMARY_LLM_PROVIDERS,
    SUPPORTED_STT_PROVIDERS,
    SUPPORTED_TTS_PROVIDERS,
    TTS_DISPLAY_NAMES,
    ConfigurationError,
    Settings,
)
from engine.agent_config import DEFAULT_AGENTS_DIR, discover_agent_profiles
from runtime.transports import CallSessionContext
from storage.models import sanitize_error_message
from workflows.models import StudentContext

_SAFE_SETTINGS_OVERRIDE_KEYS = frozenset(
    {
        "silence_timeout_seconds",
        "max_output_tokens",
        "stt_language",
        "stt_mode",
        "stt_endpointing",
        "tts_pace",
        "tts_pitch",
        "tts_loudness",
        "tts_language_mode",
        "tts_sample_rate",
        "tts_timeout_seconds",
        "llm_timeout_seconds",
        "first_token_timeout_seconds",
        "vad_enabled",
        "barge_in_enabled",
        "audio_noise_cancellation_enabled",
    }
)


class SnapshotConfigurationError(ConfigurationError):
    """Raised when a campaign snapshot or its decrypted credentials are invalid."""


def decrypt_provider_credential(
    encrypted_token: str,
    *,
    encryption_key: str,
    secrets_to_redact: tuple[str, ...] = (),
) -> str:
    """Decrypt a Fernet-encrypted provider token strictly in memory.

    Raises `SnapshotConfigurationError` without exposing ciphertext, plaintext,
    or the encryption key when configuration or token validation fails.
    """
    token = (encrypted_token or "").strip()
    if not token:
        return ""
    key = (encryption_key or "").strip()
    if not key or key.startswith("REPLACE_WITH_"):
        raise SnapshotConfigurationError(
            "CREDENTIAL_ENCRYPTION_KEY is missing or unconfigured; cannot decrypt snapshot credentials."
        )
    redact = tuple(dict.fromkeys([key, *secrets_to_redact]))
    try:
        fernet = Fernet(key.encode("utf-8"))
        return fernet.decrypt(token.encode("utf-8")).decode("utf-8").strip()
    except InvalidToken as exc:
        raise SnapshotConfigurationError(
            "Stored provider credential could not be decrypted with the configured encryption key."
        ) from exc
    except Exception as exc:  # noqa: BLE001
        safe = sanitize_error_message(str(exc), secrets=redact)
        raise SnapshotConfigurationError(
            f"Invalid credential encryption key or token format: {safe}"
        ) from exc


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SnapshotConfigurationError(f"Snapshot field '{name}' is missing or invalid.")
    return value


def _require_non_empty_str(mapping: Mapping[str, Any], key: str, *, context_label: str) -> str:
    raw = mapping.get(key)
    if not isinstance(raw, str) or not raw.strip():
        raise SnapshotConfigurationError(
            f"Required snapshot field '{context_label}.{key}' is missing or empty."
        )
    return raw.strip()


def _optional_str(value: Any) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else None
    return None


def _coerce_optional_float(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SnapshotConfigurationError(f"Snapshot field '{field_name}' must be numeric.")
    return float(value)


def _coerce_optional_int(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise SnapshotConfigurationError(f"Snapshot field '{field_name}' must be an integer.")
    return int(value)


def _build_cleared_base_settings(base_settings: Settings | None) -> Settings:
    """Create a baseline `Settings` stripped of ALL global provider keys and selections."""
    seed = base_settings if base_settings is not None else Settings()
    return replace(
        seed,
        sarvam_api_key="",
        gemini_api_key="",
        gemini_model="gemini-3.5-flash-lite",
        gnani_api_key="",
        openai_api_key="",
        anthropic_api_key="",
        groq_api_key="",
        stt_api_key="",
        primary_llm_api_key="",
        tts_api_key="",
        primary_llm_base_url="",
        fallback_llm_enabled=False,
        fallback_llm_provider="openai",
        fallback_llm_model="gpt-4o-mini",
        fallback_llm_api_key="",
        fallback_llm_base_url="",
        summary_llm_provider="",
        summary_llm_model="",
        summary_llm_api_key="",
        summary_llm_base_url="",
        agent_summary_prompt_path=None,
    )


def _resolve_repo_agent_defaults(
    agent_key: str,
    *,
    agents_dir: Path | None,
) -> Mapping[str, Any]:
    """Load structural adapter defaults (never prompt/provider overrides) when present on disk."""
    target_dir = agents_dir if agents_dir is not None else DEFAULT_AGENTS_DIR
    if not target_dir.exists() or not target_dir.is_dir():
        return {}
    try:
        registry = discover_agent_profiles(target_dir, base_dir=BASE_DIR)
        loaded = registry.resolve(agent_key)
    except Exception:  # noqa: BLE001
        return {}
    profile = loaded.profile
    return {
        "agent_name": profile.agent_name,
        "mode_label": profile.mode_label,
        "role_adapter": profile.role_adapter,
        "context_fields": list(profile.context_fields),
        "close_on": list(profile.close_on),
        "opening_greeting": profile.opening_greeting,
        "fallback_opening_greeting": profile.fallback_opening_greeting,
        "proactive_opening": profile.proactive_opening,
        "accepts_student_file": profile.accepts_student_file,
        "summary_schema": profile.summary_schema,
        "require_identity_verification": profile.require_identity_verification,
        "max_output_tokens": profile.max_output_tokens,
        "silence_timeout_seconds": profile.silence_timeout_seconds,
        "summary_prompt": (
            str(profile.summary_prompt)
            if getattr(profile, "summary_prompt", None) is not None
            else None
        ),
        "runtime_metadata": dict(profile.runtime_metadata),
    }


def build_call_session_context_from_snapshot(
    *,
    session_id: str,
    provider_configuration_snapshot: Mapping[str, Any],
    prompt_configuration_snapshot: Mapping[str, Any],
    campaign_settings_snapshot: Mapping[str, Any],
    decrypted_credentials: Mapping[str, str] | None = None,
    encrypted_credentials: Mapping[str, str] | None = None,
    encryption_key: str | None = None,
    decrypt_fn: Callable[[str], str] | None = None,
    campaign_id: str | None = None,
    call_id: str | None = None,
    student_context: StudentContext | None = None,
    student_data: Mapping[str, Any] | None = None,
    base_settings: Settings | None = None,
    agents_dir: Path | None = None,
    require_telephony: bool = False,
) -> CallSessionContext:
    """Resolve an immutable campaign snapshot into an isolated `CallSessionContext`.

    Never mutates `os.environ` and never silently falls back to current global
    provider settings or live agent prompt files.
    """
    cleaned_session_id = _optional_str(session_id)
    if cleaned_session_id is None:
        raise SnapshotConfigurationError("session_id must be a non-empty string.")

    providers_snap = _require_mapping(
        provider_configuration_snapshot, "provider_configuration_snapshot"
    )
    prompt_snap = _require_mapping(
        prompt_configuration_snapshot, "prompt_configuration_snapshot"
    )
    campaign_snap = _require_mapping(
        campaign_settings_snapshot, "campaign_settings_snapshot"
    )

    # 1. Resolve prompt strictly from snapshot
    prompt_content = _require_non_empty_str(
        prompt_snap, "prompt_content", context_label="prompt_configuration_snapshot"
    )

    # 2. Resolve agent key & non-secret agent configuration from snapshot
    agent_key = _require_non_empty_str(
        campaign_snap, "agent_key", context_label="campaign_settings_snapshot"
    )
    snap_agent_meta = campaign_snap.get("agent_metadata")
    if snap_agent_meta is not None and not isinstance(snap_agent_meta, Mapping):
        raise SnapshotConfigurationError(
            "Snapshot field 'campaign_settings_snapshot.agent_metadata' must be a mapping."
        )
    snap_meta_dict = dict(snap_agent_meta) if isinstance(snap_agent_meta, Mapping) else {}
    repo_defaults = _resolve_repo_agent_defaults(agent_key, agents_dir=agents_dir)

    agent_display_name = _optional_str(campaign_snap.get("agent_display_name"))
    agent_name = (
        _optional_str(snap_meta_dict.get("agent_name"))
        or _optional_str(repo_defaults.get("agent_name"))
        or (
            agent_display_name.split("—")[0].split("-")[0].strip()
            if agent_display_name
            else None
        )
        or "Sara"
    )
    mode_label = (
        _optional_str(snap_meta_dict.get("mode_label"))
        or _optional_str(repo_defaults.get("mode_label"))
        or agent_display_name
    )
    role_adapter = (
        _optional_str(snap_meta_dict.get("role_adapter"))
        or _optional_str(repo_defaults.get("role_adapter"))
    )

    def _str_tuple(val: Any, fallback: Any = ()) -> tuple[str, ...]:
        src = val if isinstance(val, (list, tuple)) else fallback
        if not isinstance(src, (list, tuple)):
            return ()
        return tuple(str(x).strip() for x in src if isinstance(x, str) and x.strip())

    context_fields = _str_tuple(
        snap_meta_dict.get("context_fields"), repo_defaults.get("context_fields")
    )
    close_on = _str_tuple(
        snap_meta_dict.get("close_on"), repo_defaults.get("close_on")
    )
    opening_greeting = (
        _optional_str(snap_meta_dict.get("opening_greeting"))
        or _optional_str(repo_defaults.get("opening_greeting"))
    )
    fallback_opening_greeting = (
        _optional_str(snap_meta_dict.get("fallback_opening_greeting"))
        or _optional_str(repo_defaults.get("fallback_opening_greeting"))
    )
    proactive_opening = bool(
        snap_meta_dict.get(
            "proactive_opening",
            repo_defaults.get("proactive_opening", False),
        )
    )
    accepts_student_file = bool(
        snap_meta_dict.get(
            "accepts_student_file",
            repo_defaults.get("accepts_student_file", False),
        )
    )
    require_identity_verification = bool(
        snap_meta_dict.get(
            "require_identity_verification",
            repo_defaults.get("require_identity_verification", True),
        )
    )
    summary_schema = (
        _optional_str(snap_meta_dict.get("summary_schema"))
        or _optional_str(repo_defaults.get("summary_schema"))
    )
    max_output_tokens = _coerce_optional_int(
        snap_meta_dict.get("max_output_tokens", repo_defaults.get("max_output_tokens")),
        "agent_metadata.max_output_tokens",
    )
    agent_silence_timeout = _coerce_optional_float(
        snap_meta_dict.get(
            "silence_timeout_seconds", repo_defaults.get("silence_timeout_seconds")
        ),
        "agent_metadata.silence_timeout_seconds",
    )
    summary_prompt_raw = _optional_str(repo_defaults.get("summary_prompt"))
    summary_prompt_path = Path(summary_prompt_raw) if summary_prompt_raw else None

    # 3. Validate provider snapshots (llm, stt, tts required; telephony optional unless required)
    resolved_providers: dict[str, Mapping[str, Any]] = {}
    provider_profile_ids: dict[str, str | None] = {}
    for ptype in ("llm", "stt", "tts"):
        raw_entry = providers_snap.get(ptype)
        entry = _require_mapping(raw_entry, f"provider_configuration_snapshot.{ptype}")
        snap_ptype = _optional_str(entry.get("provider_type"))
        if snap_ptype is not None and snap_ptype.lower() != ptype:
            raise SnapshotConfigurationError(
                f"Snapshot provider_type mismatch for '{ptype}': got '{snap_ptype}'."
            )
        _require_non_empty_str(
            entry, "provider_name", context_label=f"provider_configuration_snapshot.{ptype}"
        )
        _require_non_empty_str(
            entry, "model_name", context_label=f"provider_configuration_snapshot.{ptype}"
        )
        resolved_providers[ptype] = entry
        provider_profile_ids[ptype] = _optional_str(entry.get("profile_id"))

    telephony_entry_raw = providers_snap.get("telephony")
    telephony_config: dict[str, Any] | None = None
    if telephony_entry_raw is not None:
        tel_entry = _require_mapping(
            telephony_entry_raw, "provider_configuration_snapshot.telephony"
        )
        tel_provider_name = _require_non_empty_str(
            tel_entry,
            "provider_name",
            context_label="provider_configuration_snapshot.telephony",
        ).lower()
        provider_profile_ids["telephony"] = _optional_str(tel_entry.get("profile_id"))
        tel_cfg_raw = tel_entry.get("configuration")
        telephony_config = {
            "profile_id": provider_profile_ids["telephony"],
            "name": _optional_str(tel_entry.get("name")),
            "provider_name": tel_provider_name,
            "model_name": _optional_str(tel_entry.get("model_name")) or "",
            "configuration": dict(tel_cfg_raw) if isinstance(tel_cfg_raw, Mapping) else {},
            "credential_hint": _optional_str(tel_entry.get("credential_hint")) or "",
        }
    elif require_telephony:
        raise SnapshotConfigurationError(
            "Required snapshot field 'provider_configuration_snapshot.telephony' is missing."
        )
    else:
        provider_profile_ids["telephony"] = None

    llm_entry = resolved_providers["llm"]
    stt_entry = resolved_providers["stt"]
    tts_entry = resolved_providers["tts"]

    llm_provider = str(llm_entry["provider_name"]).strip().lower()
    llm_model = str(llm_entry["model_name"]).strip()
    if llm_provider not in SUPPORTED_PRIMARY_LLM_PROVIDERS:
        raise SnapshotConfigurationError(
            f"Unsupported snapshot LLM provider '{llm_provider}'."
        )

    stt_provider = str(stt_entry["provider_name"]).strip().lower()
    stt_model = str(stt_entry["model_name"]).strip()
    if stt_provider not in SUPPORTED_STT_PROVIDERS:
        raise SnapshotConfigurationError(
            f"Unsupported snapshot STT provider '{stt_provider}'."
        )

    tts_provider = str(tts_entry["provider_name"]).strip().lower()
    tts_model = str(tts_entry["model_name"]).strip()
    if tts_provider not in SUPPORTED_TTS_PROVIDERS:
        raise SnapshotConfigurationError(
            f"Unsupported snapshot TTS provider '{tts_provider}'."
        )

    # 4. Decrypt / resolve credentials strictly in memory (fail closed)
    resolved_secrets: dict[str, str] = {}
    dec_map = decrypted_credentials if isinstance(decrypted_credentials, Mapping) else {}
    enc_map = encrypted_credentials if isinstance(encrypted_credentials, Mapping) else {}

    def _resolve_secret(key_name: str, *, required: bool) -> str:
        plain = _optional_str(dec_map.get(key_name))
        if plain is not None:
            return plain
        enc_tok = _optional_str(enc_map.get(key_name))
        if enc_tok is not None:
            if decrypt_fn is not None:
                try:
                    out = (decrypt_fn(enc_tok) or "").strip()
                except SnapshotConfigurationError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    raise SnapshotConfigurationError(
                        f"Failed to decrypt '{key_name}' credential."
                    ) from exc
            elif encryption_key is not None:
                out = decrypt_provider_credential(
                    enc_tok,
                    encryption_key=encryption_key,
                )
            else:
                raise SnapshotConfigurationError(
                    f"Encryption key is required to decrypt snapshot '{key_name}' credentials."
                )
            if out:
                return out
        if required:
            raise SnapshotConfigurationError(
                f"Missing decrypted credentials for required snapshot '{key_name}' provider."
            )
        return ""

    for req_service in ("llm", "stt", "tts"):
        resolved_secrets[req_service] = _resolve_secret(req_service, required=True)
    for opt_service in ("telephony", "fallback_llm"):
        val = _resolve_secret(opt_service, required=False)
        if val:
            resolved_secrets[opt_service] = val

    secrets_tuple = tuple(dict.fromkeys(v for v in resolved_secrets.values() if v))

    # 5. Extract provider-specific configuration dicts from snapshot
    llm_cfg = llm_entry.get("configuration")
    llm_cfg_map = dict(llm_cfg) if isinstance(llm_cfg, Mapping) else {}
    stt_cfg = stt_entry.get("configuration")
    stt_cfg_map = dict(stt_cfg) if isinstance(stt_cfg, Mapping) else {}
    tts_cfg = tts_entry.get("configuration")
    tts_cfg_map = dict(tts_cfg) if isinstance(tts_cfg, Mapping) else {}

    # 6. Build isolated Settings with zero fallback to global env keys or global providers
    settings_seed = _build_cleared_base_settings(base_settings)

    llm_timeout_s = _coerce_optional_float(
        llm_cfg_map.get("timeout_seconds"), "llm.configuration.timeout_seconds"
    )
    first_token_timeout_s = _coerce_optional_float(
        llm_cfg_map.get("first_token_timeout_seconds"),
        "llm.configuration.first_token_timeout_seconds",
    )
    llm_base_url = _optional_str(llm_cfg_map.get("base_url")) or ""

    updates: dict[str, Any] = {
        "agent_id": agent_key,
        "agent_name": agent_name,
        "agent_mode_label": mode_label,
        "agent_opening_greeting": opening_greeting,
        "agent_fallback_opening_greeting": fallback_opening_greeting,
        "agent_context_fields": context_fields,
        "agent_close_on": close_on,
        "agent_summary_prompt_path": summary_prompt_path,
        "agent_summary_schema": summary_schema,
        "agent_accepts_student_file": accepts_student_file,
        "agent_role_adapter": role_adapter,
        "agent_proactive_opening": proactive_opening,
        "agent_require_identity_verification": require_identity_verification,
        "agent_max_output_tokens": max_output_tokens,
        "agent_silence_timeout_seconds": agent_silence_timeout,
        # LLM
        "primary_llm_provider": llm_provider,
        "primary_llm_model": llm_model,
        "primary_llm_api_key": resolved_secrets["llm"],
        "primary_llm_base_url": llm_base_url,
        "llm_provider": LLM_DISPLAY_NAMES.get(llm_provider, llm_provider),
        "summary_llm_provider": llm_provider,
        "summary_llm_model": llm_model,
        "summary_llm_api_key": resolved_secrets["llm"],
        "summary_llm_base_url": llm_base_url,
        # STT
        "stt_provider_id": stt_provider,
        "stt_provider": STT_DISPLAY_NAMES.get(stt_provider, stt_provider),
        "stt_api_key": resolved_secrets["stt"],
        # TTS
        "tts_provider_id": tts_provider,
        "tts_provider": TTS_DISPLAY_NAMES.get(tts_provider, tts_provider),
        "tts_api_key": resolved_secrets["tts"],
    }

    if llm_timeout_s is not None and llm_timeout_s > 0:
        updates["primary_llm_timeout_seconds"] = llm_timeout_s
        updates["gemini_timeout_seconds"] = llm_timeout_s
    if first_token_timeout_s is not None and first_token_timeout_s > 0:
        updates["gemini_first_token_timeout_seconds"] = first_token_timeout_s

    if llm_provider == "gemini":
        updates["gemini_api_key"] = resolved_secrets["llm"]
        updates["gemini_model"] = llm_model
        if _optional_str(llm_cfg_map.get("thinking_level")):
            updates["gemini_thinking_level"] = str(llm_cfg_map["thinking_level"]).strip().lower()
    elif llm_provider == "openai":
        updates["openai_api_key"] = resolved_secrets["llm"]
    elif llm_provider == "anthropic":
        updates["anthropic_api_key"] = resolved_secrets["llm"]
    elif llm_provider == "groq":
        updates["groq_api_key"] = resolved_secrets["llm"]
    elif llm_provider == "gnani":
        updates["gnani_llm_model"] = llm_model
        updates["gnani_llm_base_url"] = llm_base_url or DEFAULT_GNANI_LLM_BASE_URL
        updates["gnani_llm_reasoning_effort"] = (
            _optional_str(llm_cfg_map.get("reasoning_effort"))
            or DEFAULT_GNANI_LLM_REASONING_EFFORT
        )

    # STT specifics
    stt_lang = _optional_str(stt_cfg_map.get("language")) or _optional_str(
        snap_meta_dict.get("stt_language")
    )
    if stt_provider == "sarvam":
        updates["sarvam_stt_model"] = stt_model
        if stt_lang:
            updates["sarvam_stt_language"] = stt_lang
        if _optional_str(stt_cfg_map.get("mode")):
            updates["sarvam_stt_mode"] = str(stt_cfg_map["mode"]).strip()
        if _optional_str(stt_cfg_map.get("endpointing")):
            updates["sarvam_stt_endpointing"] = str(stt_cfg_map["endpointing"]).strip()
        if _optional_str(stt_cfg_map.get("stream_type")):
            updates["sarvam_stt_stream_type"] = str(stt_cfg_map["stream_type"]).strip()
    elif stt_provider == "gnani":
        updates["gnani_stt_model"] = stt_model
        updates["gnani_stt_language"] = stt_lang or DEFAULT_GNANI_STT_LANGUAGE
        updates["gnani_stt_url"] = _optional_str(stt_cfg_map.get("url")) or DEFAULT_GNANI_STT_URL

    # TTS specifics
    tts_voice = _optional_str(tts_entry.get("voice_name")) or _optional_str(
        snap_meta_dict.get("tts_speaker")
    )
    tts_lang_mode = _optional_str(tts_cfg_map.get("language_mode")) or _optional_str(
        snap_meta_dict.get("tts_language_mode")
    )
    tts_pace = _coerce_optional_float(
        tts_cfg_map.get("pace", snap_meta_dict.get("tts_pace")),
        "tts.configuration.pace",
    )
    if tts_provider == "sarvam":
        updates["sarvam_tts_model"] = tts_model
        if tts_voice:
            updates["sarvam_tts_speaker"] = tts_voice
        if tts_lang_mode:
            updates["sarvam_tts_language_mode"] = tts_lang_mode
        if tts_pace is not None:
            updates["sarvam_tts_pace"] = tts_pace
    elif tts_provider == "gnani":
        updates["gnani_tts_model"] = tts_model
        updates["gnani_tts_voice"] = tts_voice or DEFAULT_GNANI_TTS_VOICE
        updates["gnani_tts_language_mode"] = tts_lang_mode or DEFAULT_GNANI_TTS_LANGUAGE_MODE
        updates["gnani_tts_transport"] = (
            _optional_str(tts_cfg_map.get("transport")) or DEFAULT_GNANI_TTS_TRANSPORT
        ).lower()
        updates["gnani_tts_url"] = _optional_str(tts_cfg_map.get("url")) or DEFAULT_GNANI_TTS_URL
        updates["gnani_tts_sse_url"] = (
            _optional_str(tts_cfg_map.get("sse_url")) or DEFAULT_GNANI_TTS_SSE_URL
        )
        updates["gnani_tts_rest_url"] = (
            _optional_str(tts_cfg_map.get("rest_url")) or DEFAULT_GNANI_TTS_REST_URL
        )
        sr_override = _coerce_optional_int(
            tts_cfg_map.get("sample_rate"), "tts.configuration.sample_rate"
        )
        updates["gnani_tts_sample_rate"] = (
            sr_override if sr_override is not None else DEFAULT_GNANI_TTS_SAMPLE_RATE
        )
        ts_override = _coerce_optional_float(
            tts_cfg_map.get("timeout_seconds"), "tts.configuration.timeout_seconds"
        )
        updates["gnani_tts_timeout_seconds"] = (
            ts_override if ts_override is not None else DEFAULT_GNANI_TTS_TIMEOUT_SECONDS
        )

    # 7. Apply safe campaign-specific `settings_override` (blocking provider/secret keys)
    raw_override = campaign_snap.get("settings_override")
    override_map = dict(raw_override) if isinstance(raw_override, Mapping) else {}
    for k, v in override_map.items():
        if k not in _SAFE_SETTINGS_OVERRIDE_KEYS:
            continue
        if k == "silence_timeout_seconds" and v is not None:
            val = float(v)
            updates["agent_silence_timeout_seconds"] = val
            updates["silence_timeout_seconds"] = val
        elif k == "max_output_tokens" and v is not None:
            updates["agent_max_output_tokens"] = int(v)
        elif k == "stt_language" and isinstance(v, str) and v.strip():
            if stt_provider == "sarvam":
                updates["sarvam_stt_language"] = v.strip()
            else:
                updates["gnani_stt_language"] = v.strip()
        elif k == "stt_mode" and isinstance(v, str) and v.strip() and stt_provider == "sarvam":
            updates["sarvam_stt_mode"] = v.strip()
        elif k == "stt_endpointing" and isinstance(v, str) and v.strip() and stt_provider == "sarvam":
            updates["sarvam_stt_endpointing"] = v.strip()
        elif k == "tts_pace" and v is not None and tts_provider == "sarvam":
            updates["sarvam_tts_pace"] = float(v)
        elif k == "tts_pitch" and v is not None and tts_provider == "sarvam":
            updates["sarvam_tts_pitch"] = float(v)
        elif k == "tts_loudness" and v is not None and tts_provider == "sarvam":
            updates["sarvam_tts_loudness"] = float(v)
        elif k == "tts_language_mode" and isinstance(v, str) and v.strip():
            if tts_provider == "sarvam":
                updates["sarvam_tts_language_mode"] = v.strip()
            else:
                updates["gnani_tts_language_mode"] = v.strip()
        elif k == "tts_sample_rate" and v is not None and tts_provider == "gnani":
            updates["gnani_tts_sample_rate"] = int(v)
        elif k == "tts_timeout_seconds" and v is not None:
            if tts_provider == "sarvam":
                updates["sarvam_tts_timeout_seconds"] = float(v)
            else:
                updates["gnani_tts_timeout_seconds"] = float(v)
        elif k == "llm_timeout_seconds" and v is not None:
            updates["primary_llm_timeout_seconds"] = float(v)
            updates["gemini_timeout_seconds"] = float(v)
        elif k == "first_token_timeout_seconds" and v is not None:
            updates["gemini_first_token_timeout_seconds"] = float(v)
        elif k in ("vad_enabled", "barge_in_enabled", "audio_noise_cancellation_enabled"):
            updates[k] = bool(v)

    # 8. Build non-secret runtime_metadata & student context
    runtime_meta: dict[str, Any] = {}
    repo_rt = repo_defaults.get("runtime_metadata")
    if isinstance(repo_rt, Mapping):
        runtime_meta.update(repo_rt)
    snap_rt = snap_meta_dict.get("runtime_metadata")
    if isinstance(snap_rt, Mapping):
        runtime_meta.update(snap_rt)
    if mode_label:
        runtime_meta["mode_label"] = mode_label
    if max_output_tokens is not None:
        runtime_meta["max_output_tokens"] = max_output_tokens
    if proactive_opening:
        runtime_meta["proactive_opening"] = True

    resolved_student = student_context
    if isinstance(student_data, Mapping):
        if resolved_student is None and role_adapter == "post_admission":
            resolved_student = StudentContext.from_dict(dict(student_data))
        for k, v in student_data.items():
            if isinstance(k, str) and v is not None and k not in runtime_meta:
                runtime_meta[k] = v
    elif resolved_student is not None:
        if "student_name" not in runtime_meta:
            runtime_meta["student_name"] = resolved_student.full_name

    # Attach non-secret snapshot lineage & telephony config (strictly zero credentials)
    if campaign_id:
        runtime_meta["campaign_id"] = campaign_id
    if call_id:
        runtime_meta["call_id"] = call_id
    runtime_meta["prompt_id"] = _optional_str(prompt_snap.get("prompt_id"))
    runtime_meta["prompt_version_id"] = _optional_str(prompt_snap.get("version_id"))
    runtime_meta["prompt_version_number"] = prompt_snap.get("version_number")
    runtime_meta["provider_profile_ids"] = dict(provider_profile_ids)
    if telephony_config is not None:
        runtime_meta["telephony_config"] = telephony_config

    updates["agent_runtime_metadata"] = MappingProxyType(runtime_meta)
    isolated_settings = replace(settings_seed, **updates)

    return CallSessionContext(
        session_id=cleaned_session_id,
        agent_id=agent_key,
        settings=isolated_settings,
        prompt_text=prompt_content,
        student_context=resolved_student,
        runtime_metadata=runtime_meta,
        secrets_to_redact=secrets_tuple,
        campaign_id=_optional_str(campaign_id),
        call_id=_optional_str(call_id),
        provider_profile_ids=provider_profile_ids,
    )
