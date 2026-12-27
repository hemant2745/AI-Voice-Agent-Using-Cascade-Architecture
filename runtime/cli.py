"""Terminal CLI argument parsing, console banner formatting, storage commands, and runner."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from audio.microphone import MicrophoneError, format_input_devices
from config.logger import setup_logging
from config.settings import (
    BASE_DIR,
    DEFAULT_ENV_PATH,
    LLM_DISPLAY_NAMES,
    STT_DISPLAY_NAMES,
    TTS_DISPLAY_NAMES,
    ConfigurationError,
    Settings,
    load_settings,
)
from engine import (
    DEFAULT_AGENT_ID,
    apply_context_to_settings,
    load_context_file,
    validate_student_and_context_compatibility,
)
from runtime._compat import resolve_main_attr
from runtime.agent_loading import _discover_agent_choices, _resolve_cli_agent_profile
from storage import (
    DEFAULT_DB_PATH,
    DEFAULT_EXPORT_DIR,
    SessionOutcome,
    SQLiteCallStorage,
    export_calls_csv,
    export_report_json,
    export_session_json,
    export_transcripts_csv,
    format_call_detail,
    format_call_report,
    format_calls_table,
)
from workflows.models import StudentContext, StudentContextValidationError


def _ensure_utf8_console() -> None:
    """Best-effort UTF-8 stdout setup on Windows terminals for Devanagari/Hinglish text."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def _resolve_agent_mode_label(
    agent_name: str,
    runtime_metadata: Mapping[str, Any] | None = None,
    *,
    mode_label: str | None = None,
) -> str | None:
    """Return human-readable mode label for configured agents."""
    if isinstance(mode_label, str) and mode_label.strip():
        return mode_label.strip()
    if isinstance(runtime_metadata, Mapping):
        raw_label = runtime_metadata.get("mode_label")
        if isinstance(raw_label, str) and raw_label.strip():
            return raw_label.strip()
    if (agent_name.strip() or "Sara").lower() == "sara":
        return "Post-Admission"
    return None


def _format_banner_title(
    agent_name: str,
    runtime_metadata: Mapping[str, Any] | None = None,
    *,
    mode_label: str | None = None,
) -> str:
    """Build the uppercase banner title from `agent_name` and optional mode metadata."""
    cleaned = agent_name.strip() or "Sara"
    if cleaned.lower() == "sara":
        resolved_label = _resolve_agent_mode_label(
            cleaned,
            runtime_metadata,
            mode_label=mode_label,
        )
        if resolved_label:
            return f"COLLEGE VIDYA - SARA ({resolved_label.upper()})"
        return "COLLEGE VIDYA - SARA AI AGENT"
    if cleaned.lower().startswith("college vidya "):
        cleaned = cleaned[len("college vidya "):].strip() or cleaned
    upper = cleaned.upper()
    if upper.endswith(" AGENT"):
        return f"COLLEGE VIDYA - {upper}"
    return f"COLLEGE VIDYA - {upper} AI AGENT"


def _print_header(
    settings: Settings,
    mic_label: str,
    capture_rate: int | None = None,
    capture_channels: int | None = None,
) -> None:
    """Display the Phase 5 terminal banner."""
    stt_id = (getattr(settings, "stt_provider_id", "sarvam") or "sarvam").strip().lower()
    tts_id = (getattr(settings, "tts_provider_id", "sarvam") or "sarvam").strip().lower()
    llm_id = (getattr(settings, "primary_llm_provider", "gemini") or "gemini").strip().lower()

    if stt_id == "gnani":
        raw_lang = getattr(settings, "gnani_stt_language", "hi-IN")
        stt_model_label = getattr(settings, "gnani_stt_model", "prisma-v3.0")
        language_label = "Auto Detection" if raw_lang in ("auto", "indic-auto") else raw_lang
        mode_label = "Streaming PCM"
    else:
        stt_model_label = settings.sarvam_stt_model
        language_label = (
            "Auto Detection"
            if settings.sarvam_stt_language == "auto"
            else settings.sarvam_stt_language
        )
        mode_label = (
            "Code-Mixed Transcription"
            if settings.sarvam_stt_mode == "codemix"
            else settings.sarvam_stt_mode
        )

    llm_model_label = (
        getattr(settings, "primary_llm_model", "") or settings.gemini_model
    )
    if tts_id == "gnani":
        tts_model_label = getattr(settings, "gnani_tts_model", "timbre-v3.0")
        tts_voice_label = getattr(settings, "gnani_tts_voice", "Shivani")
    else:
        tts_model_label = settings.sarvam_tts_model
        tts_voice_label = settings.sarvam_tts_speaker

    rate_label = (
        f"{capture_rate} Hz -> {settings.audio_sample_rate} Hz"
        if capture_rate and capture_rate != settings.audio_sample_rate
        else f"{settings.audio_sample_rate} Hz"
    )
    channel_label = (
        f"{capture_channels} -> {settings.audio_channels} (Mono)"
        if capture_channels and capture_channels != settings.audio_channels
        else f"{settings.audio_channels} (Mono)"
    )

    profile_mode_label = getattr(settings, "agent_mode_label", None)
    agent_mode_label = _resolve_agent_mode_label(
        settings.agent_name,
        settings.agent_runtime_metadata,
        mode_label=profile_mode_label,
    )
    print("===============================================")
    print(
        f"       {_format_banner_title(settings.agent_name, settings.agent_runtime_metadata, mode_label=profile_mode_label)}"
    )
    print("===============================================")
    print()
    print(f"Agent: {settings.agent_name}")
    if agent_mode_label:
        print(f"Agent Mode: {settings.agent_name} — {agent_mode_label}")
    print(f"STT Provider: {settings.stt_provider} ({stt_model_label})")
    print(f"LLM Provider: {settings.llm_provider} ({llm_model_label})")
    print(
        f"TTS Provider: {settings.tts_provider} "
        f"({tts_model_label}, speaker: {tts_voice_label})"
    )
    if llm_id == "gnani":
        print("LLM Reasoning: " + str(getattr(settings, "gnani_llm_reasoning_effort", "none")))
    print(f"Audio Input: {mic_label}")
    print(f"Sample Rate: {rate_label}")
    print(f"Channels: {channel_label}")
    print(f"Language: {language_label}")
    print(f"Mode: {mode_label}")
    nc_enabled = bool(getattr(settings, "audio_noise_cancellation_enabled", False))
    nc_backend = getattr(settings, "audio_noise_cancellation_backend", "webrtc")
    nc_strength = getattr(settings, "audio_noise_cancellation_strength", "balanced")
    print(
        f"Noise Cancellation: {'Enabled' if nc_enabled else 'Disabled'} "
        f"(backend={nc_backend}, strength={nc_strength})"
    )
    print(
        f"VAD: {'Enabled' if settings.vad_enabled else 'Disabled'} "
        f"(rms>={settings.vad_rms_threshold:.0f}, silence={settings.vad_silence_duration_ms}ms)"
    )
    print(
        f"Barge-In: {'Enabled' if settings.barge_in_enabled else 'Disabled'} "
        f"(rms>={settings.barge_in_rms_threshold:.0f}, ratio={settings.barge_in_echo_ratio:.1f}x)"
    )
    print("Streaming: Real-Time Two-Way Conversation")
    print()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse supported CLI arguments."""
    discover_fn = resolve_main_attr("_discover_agent_choices", _discover_agent_choices)
    discovered_choices = discover_fn()
    choices_desc = (
        ", ".join(f"'{choice}'" for choice in discovered_choices)
        if discovered_choices
        else f"'{DEFAULT_AGENT_ID}'"
    )
    parser = argparse.ArgumentParser(
        description=(
            "College Vidya Voice AI Agent (Sara) - Post-Admission & Pre-Counselling "
            "Two-Way Voice Engine"
        )
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available microphone input devices and exit.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="PortAudio microphone device ID to use (overrides AUDIO_DEVICE_INDEX).",
    )
    parser.add_argument(
        "--student-file",
        type=str,
        default=None,
        help="Optional path to a student context JSON file to enable post-admission workflow mode.",
    )
    parser.add_argument(
        "--context-file",
        type=str,
        default=None,
        help="Optional path to a per-call JSON file providing values for profile context_fields.",
    )
    parser.add_argument(
        "--agent",
        type=str,
        default=None,
        help=(
            f"Optional configured agent ID or alias (default: '{DEFAULT_AGENT_ID}'). "
            f"Available: {choices_desc}."
        ),
    )
    parser.add_argument(
        "--agent-profile",
        type=str,
        default=None,
        help="Optional path to an external JSON agent profile file.",
    )
    parser.add_argument(
        "--stt",
        type=str,
        default=None,
        choices=("sarvam", "gnani"),
        help="Optional STT provider override (sarvam or gnani).",
    )
    parser.add_argument(
        "--llm",
        type=str,
        default=None,
        choices=("gemini", "openai", "anthropic", "gnani", "groq", "openai_compatible"),
        help="Optional primary LLM provider override.",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help="Optional primary LLM model override.",
    )
    parser.add_argument(
        "--tts",
        type=str,
        default=None,
        choices=("sarvam", "gnani"),
        help="Optional TTS provider override (sarvam or gnani).",
    )
    parser.add_argument(
        "--tts-voice",
        type=str,
        default=None,
        help="Optional TTS speaker/voice override.",
    )
    parser.add_argument(
        "--list-calls",
        action="store_true",
        help="List recent persisted call sessions and exit.",
    )
    parser.add_argument(
        "--show-call",
        type=str,
        default=None,
        metavar="SESSION_ID",
        help="Display details and chronological transcript for a specific call session.",
    )
    parser.add_argument(
        "--call-report",
        action="store_true",
        help="Display aggregate call analytics from the local SQLite database.",
    )
    parser.add_argument(
        "--export-call",
        type=str,
        default=None,
        metavar="SESSION_ID",
        help="Export a single call session and transcript to exports/ (JSON or CSV).",
    )
    parser.add_argument(
        "--export-report",
        action="store_true",
        help="Export aggregate call report and matching sessions to exports/ (JSON or CSV).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of call sessions to list or export (default: 20).",
    )
    parser.add_argument(
        "--from-date",
        type=str,
        default=None,
        help="Filter calls started on or after this UTC date/timestamp (YYYY-MM-DD or ISO-8601).",
    )
    parser.add_argument(
        "--to-date",
        type=str,
        default=None,
        help="Filter calls started on or before this UTC date/timestamp (YYYY-MM-DD or ISO-8601).",
    )
    parser.add_argument(
        "--outcome",
        type=str,
        default=None,
        choices=[o.value for o in SessionOutcome],
        help="Filter calls by session outcome.",
    )
    parser.add_argument(
        "--verified-only",
        action="store_true",
        help="Filter to identity-verified calls only.",
    )
    parser.add_argument(
        "--unverified-only",
        action="store_true",
        help="Filter to unverified or wrong-person calls only.",
    )
    parser.add_argument(
        "--student-id",
        type=str,
        default=None,
        help="Filter verified calls by student_id.",
    )
    parser.add_argument(
        "--format",
        dest="export_format",
        choices=("json", "csv"),
        default="json",
        help="Export file format for --export-call and --export-report (default: json).",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=None,
        help="Optional override path to SQLite call_records.db.",
    )
    args = parser.parse_args(argv)
    if args.agent is not None and args.agent_profile is not None:
        parser.error(
            "Arguments --agent and --agent-profile are mutually exclusive. Specify only one."
        )
    return args


def _has_storage_cli_command(args: argparse.Namespace) -> bool:
    return bool(
        args.list_calls
        or args.show_call
        or args.call_report
        or args.export_call
        or args.export_report
    )


def _collect_storage_redaction_secrets(env_path: Path) -> tuple[str, ...]:
    """Gather API keys from env and `.env` without mutating `os.environ` or printing secrets."""
    key_names = (
        "SARVAM_API_KEY",
        "GEMINI_API_KEY",
        "FALLBACK_LLM_API_KEY",
        "GNANI_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GROQ_API_KEY",
        "STT_API_KEY",
        "PRIMARY_LLM_API_KEY",
        "TTS_API_KEY",
        "SUMMARY_LLM_API_KEY",
    )
    seen: list[str] = []
    for name in key_names:
        val = os.environ.get(name, "").strip()
        if val and val not in seen:
            seen.append(val)
    try:
        if env_path.is_file():
            env_map = dotenv_values(env_path)
            for name in key_names:
                raw = env_map.get(name)
                val = raw.strip() if isinstance(raw, str) else ""
                if val and val not in seen:
                    seen.append(val)
    except OSError:
        pass
    return tuple(seen)


async def _run_storage_cli(args: argparse.Namespace) -> int:
    """Execute Phase 7.4 retrieval, reporting, and export CLI commands without audio/LLM setup."""
    if args.verified_only and args.unverified_only:
        print("Error: --verified-only and --unverified-only cannot be used together.")
        return 1
    if args.limit is not None and args.limit < 1:
        print("Error: --limit must be >= 1.")
        return 1

    env_path = Path(resolve_main_attr("DEFAULT_ENV_PATH", DEFAULT_ENV_PATH))
    secrets = _collect_storage_redaction_secrets(env_path)
    db_path = Path(args.db_path) if args.db_path else DEFAULT_DB_PATH
    identity_filter: bool | None = None
    if args.verified_only:
        identity_filter = True
    elif args.unverified_only:
        identity_filter = False

    storage_cls = resolve_main_attr("SQLiteCallStorage", SQLiteCallStorage)
    export_dir = resolve_main_attr("DEFAULT_EXPORT_DIR", DEFAULT_EXPORT_DIR)
    storage = storage_cls(db_path=db_path, secrets_to_redact=secrets)
    init_res = await storage.initialize()
    if not init_res.ok:
        print(f"Error: Unable to open call storage: {init_res.error}")
        await storage.close()
        return 1

    try:
        if args.list_calls:
            sessions = await storage.list_sessions(
                student_id=args.student_id,
                session_outcome=args.outcome,
                started_after=args.from_date,
                started_before=args.to_date,
                identity_verified=identity_filter,
                limit=args.limit,
            )
            print(format_calls_table(sessions))
            return 0

        if args.show_call:
            session = await storage.get_session(args.show_call)
            if session is None:
                print(f"Call session '{args.show_call}' not found.")
                return 1
            messages = await storage.get_messages(args.show_call)
            print(format_call_detail(session, messages, secrets_to_redact=secrets))
            return 0

        if args.call_report:
            report = await storage.get_aggregate_report(
                started_after=args.from_date,
                started_before=args.to_date,
                session_outcome=args.outcome,
                identity_verified=identity_filter,
            )
            print(format_call_report(report))
            return 0

        if args.export_call:
            session = await storage.get_session(args.export_call)
            if session is None:
                print(f"Call session '{args.export_call}' not found.")
                return 1
            messages = await storage.get_messages(args.export_call)
            if args.export_format == "csv":
                out_path = export_transcripts_csv(
                    [(session, messages)],
                    export_dir=export_dir,
                    filename=f"transcript_{session.session_id}.csv",
                    secrets_to_redact=secrets,
                )
            else:
                out_path = export_session_json(
                    session,
                    messages,
                    export_dir=export_dir,
                    secrets_to_redact=secrets,
                )
            print(f"Exported call session to: {out_path}")
            return 0

        if args.export_report:
            report = await storage.get_aggregate_report(
                started_after=args.from_date,
                started_before=args.to_date,
                session_outcome=args.outcome,
                identity_verified=identity_filter,
            )
            sessions = await storage.list_sessions(
                student_id=args.student_id,
                session_outcome=args.outcome,
                started_after=args.from_date,
                started_before=args.to_date,
                identity_verified=identity_filter,
                limit=args.limit,
            )
            if args.export_format == "csv":
                out_path = export_calls_csv(
                    sessions,
                    export_dir=export_dir,
                    secrets_to_redact=secrets,
                )
            else:
                out_path = export_report_json(
                    report,
                    sessions,
                    export_dir=export_dir,
                    secrets_to_redact=secrets,
                )
            print(f"Exported call report to: {out_path}")
            return 0

        return 0
    finally:
        await storage.close()


def _apply_cli_provider_overrides(args: argparse.Namespace, settings: Settings) -> Settings:
    """Apply optional --stt / --llm / --llm-model / --tts / --tts-voice flags cleanly."""
    updates: dict[str, Any] = {}
    stt_arg = getattr(args, "stt", None)
    llm_arg = getattr(args, "llm", None)
    llm_model_arg = getattr(args, "llm_model", None)
    tts_arg = getattr(args, "tts", None)
    tts_voice_arg = getattr(args, "tts_voice", None)

    if stt_arg:
        stt_id = stt_arg.strip().lower()
        updates["stt_provider_id"] = stt_id
        updates["stt_provider"] = STT_DISPLAY_NAMES.get(stt_id, settings.stt_provider)

    if llm_arg:
        llm_id = llm_arg.strip().lower()
        updates["primary_llm_provider"] = llm_id
        updates["llm_provider"] = LLM_DISPLAY_NAMES.get(llm_id, settings.llm_provider)
        if llm_id == "gnani" and not llm_model_arg:
            updates["primary_llm_model"] = settings.gnani_llm_model
        elif llm_id == "gemini" and not llm_model_arg:
            updates["primary_llm_model"] = settings.gemini_model

    if llm_model_arg:
        cleaned_model = llm_model_arg.strip()
        updates["primary_llm_model"] = cleaned_model
        if (llm_arg or settings.primary_llm_provider) == "gemini":
            updates["gemini_model"] = cleaned_model

    if tts_arg:
        tts_id = tts_arg.strip().lower()
        updates["tts_provider_id"] = tts_id
        updates["tts_provider"] = TTS_DISPLAY_NAMES.get(tts_id, settings.tts_provider)

    if tts_voice_arg:
        target_tts = (tts_arg or getattr(settings, "tts_provider_id", "sarvam")).strip().lower()
        cleaned_voice = tts_voice_arg.strip()
        if target_tts == "gnani":
            updates["gnani_tts_voice"] = cleaned_voice
        else:
            updates["sarvam_tts_speaker"] = cleaned_voice.lower()

    updated = replace(settings, **updates) if updates else settings
    missing = updated.missing_api_keys()
    if missing:
        joined = ", ".join(missing)
        raise ConfigurationError(
            f"Missing required configuration variable(s): {joined}. "
            "Please configure them in your .env file."
        )
    active_llm = (updated.primary_llm_provider or "gemini").strip().lower()
    active_model = (updated.primary_llm_model or "").strip()
    if not active_model:
        raise ConfigurationError(
            f"Missing model for primary LLM provider '{active_llm}'. "
            "Pass --llm-model or set PRIMARY_LLM_MODEL in .env."
        )
    return updated


def run(argv: Sequence[str] | None = None) -> int:
    """Run Sara's Phase 5 two-way real-time voice conversation engine."""
    from runtime.call_loop import run_realtime_stt

    _ensure_utf8_console()
    parse_args_fn = resolve_main_attr("_parse_args", _parse_args)
    args = parse_args_fn(argv)

    if args.list_devices:
        try:
            devices_fn = resolve_main_attr("format_input_devices", format_input_devices)
            print(devices_fn())
            return 0
        except MicrophoneError as exc:
            print(f"Error: {exc}")
            return 1

    if args.device is not None and args.device < 0:
        print(f"Error: Invalid --device ID '{args.device}'. Device ID must be >= 0.")
        return 1

    if _has_storage_cli_command(args):
        return asyncio.run(_run_storage_cli(args))

    student: StudentContext | None = None
    if args.student_file:
        try:
            student = StudentContext.from_json_file(args.student_file)
        except (StudentContextValidationError, OSError) as exc:
            print(f"Error: Invalid student context file '{args.student_file}': {exc}")
            return 1

    load_settings_fn = resolve_main_attr("load_settings", load_settings)
    setup_logging_fn = resolve_main_attr("setup_logging", setup_logging)
    resolve_profile_fn = resolve_main_attr(
        "_resolve_cli_agent_profile", _resolve_cli_agent_profile
    )
    resolved_base_dir = resolve_main_attr("BASE_DIR", BASE_DIR)
    load_ctx_fn = resolve_main_attr("load_context_file", load_context_file)
    validate_compat_fn = resolve_main_attr(
        "validate_student_and_context_compatibility",
        validate_student_and_context_compatibility,
    )
    apply_ctx_fn = resolve_main_attr(
        "apply_context_to_settings", apply_context_to_settings
    )

    has_provider_cli_override = any(
        getattr(args, attr, None)
        for attr in ("stt", "llm", "llm_model", "tts", "tts_voice")
    )

    early_secrets: tuple[str, ...] = ()
    try:
        if has_provider_cli_override:
            raw_settings = load_settings_fn(require_api_keys=False, require_gemini=False)
            base_settings = _apply_cli_provider_overrides(args, raw_settings)
        else:
            base_settings = load_settings_fn(require_api_keys=True, require_gemini=True)
        early_secrets = (
            base_settings.collect_secrets()
            if hasattr(base_settings, "collect_secrets")
            else tuple(
                s
                for s in (
                    getattr(base_settings, "sarvam_api_key", ""),
                    getattr(base_settings, "gemini_api_key", ""),
                    getattr(base_settings, "fallback_llm_api_key", ""),
                )
                if isinstance(s, str) and s.strip()
            )
        )
        loaded_agent_profile = resolve_profile_fn(
            args,
            base_settings=base_settings,
        )
        if student is not None and not loaded_agent_profile.profile.accepts_student_file:
            raise ConfigurationError(
                f"Argument '--student-file' is not accepted by agent "
                f"'{loaded_agent_profile.profile.agent_id}'."
            )
        settings = loaded_agent_profile.settings
        run_secrets = (
            settings.collect_secrets()
            if hasattr(settings, "collect_secrets")
            else tuple(
                s
                for s in (
                    getattr(settings, "sarvam_api_key", ""),
                    getattr(settings, "gemini_api_key", ""),
                    getattr(settings, "fallback_llm_api_key", ""),
                )
                if isinstance(s, str) and s.strip()
            )
        )
        early_logger = setup_logging_fn(
            log_level=settings.log_level,
            log_dir=settings.log_dir,
            secrets_to_redact=run_secrets,
            console_level="WARNING",
        )
        if args.context_file:
            loaded_context = load_ctx_fn(
                args.context_file,
                context_fields=loaded_agent_profile.profile.context_fields,
                base_dir=resolved_base_dir,
                log=early_logger,
            )
            if student is not None:
                validate_compat_fn(student, loaded_context)
            settings = apply_ctx_fn(settings, loaded_context)
    except ConfigurationError as exc:
        logger = setup_logging_fn(secrets_to_redact=early_secrets)
        logger.error("Configuration error: %s", exc)
        print(f"Configuration Error: {exc}")
        return 1

    logger = early_logger
    run_stt_fn = resolve_main_attr("run_realtime_stt", run_realtime_stt)

    try:
        if student is not None:
            return asyncio.run(
                run_stt_fn(settings, logger, device_index=args.device, student=student)
            )
        return asyncio.run(
            run_stt_fn(settings, logger, device_index=args.device)
        )
    except KeyboardInterrupt:
        print("\n-----------------------------------------------")
        print(f"{settings.agent_name} stopped cleanly.")
        print("-----------------------------------------------")
        logger.info("Shutdown reason: interrupted by user (Ctrl+C).")
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    run_fn = resolve_main_attr("run", run)
    return run_fn(argv)
