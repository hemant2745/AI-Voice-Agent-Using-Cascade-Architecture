"""Isolated in-memory Agent Playground session manager (browser voice testing)."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import secrets
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote
from uuid import UUID

from fastapi import Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import REPO_ROOT_DIR, BackendSettings
from app.core.security import (
    CredentialConfigurationError,
    CredentialEncryptor,
    redact_sensitive_text,
)
from app.models.entities import (
    Agent,
    PlatformSetting,
    Prompt,
    PromptVersion,
    ProviderProfile,
)
from app.services.agent_schemas import (
    build_runtime_student_dict,
    get_agent_student_schema,
    validate_and_normalize_agent_data,
)
from app.services.voice_execution import _build_default_llm_router

logger = logging.getLogger("cv_platform_backend.playground")

_APP_SETTING_KEY = "platform_settings"


class PlaygroundError(RuntimeError):
    """Base error with HTTP status code for Playground control/WS paths."""

    status_code: int = 400

    def __init__(self, message: str, *, status_code: int | None = None, detail: Any = None) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        self.detail_payload = detail if detail is not None else message


class PlaygroundDisabledError(PlaygroundError):
    status_code = 503


class PlaygroundNotFoundError(PlaygroundError):
    status_code = 404


class PlaygroundValidationError(PlaygroundError):
    status_code = 422


class PlaygroundConfigurationError(PlaygroundError):
    status_code = 400


class PlaygroundCapacityError(PlaygroundError):
    status_code = 429


def _ensure_repo_root_on_syspath() -> None:
    repo_root = str(REPO_ROOT_DIR)
    if repo_root not in sys.path:
        sys.path.append(repo_root)


def _safe_provider_snapshot_entry(prof: ProviderProfile) -> dict[str, Any]:
    return {
        "profile_id": str(prof.id),
        "name": prof.name,
        "provider_type": prof.provider_type,
        "provider_name": prof.provider_name,
        "model_name": prof.model_name,
        "voice_name": prof.voice_name,
        "configuration": dict(prof.configuration or {}),
        "credential_hint": prof.credential_hint,
    }


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


@dataclass
class PlaygroundSessionRecord:
    """In-memory ephemeral browser voice session state."""

    session_id: str
    agent_id: str
    agent_key: str
    agent_display_name: str
    normalized_student: dict[str, Any]
    provider_snapshot: dict[str, Any]
    prompt_snapshot: dict[str, Any]
    settings_snapshot: dict[str, Any]
    runtime_student: dict[str, Any]
    decrypted_credentials: Mapping[str, str] = field(repr=False)
    sample_rate_hz: int = 16000
    frame_duration_ms: int = 40
    max_session_seconds: int = 600
    token_hash: str = ""
    token_expires_at_mono: float = 0.0
    created_at_mono: float = field(default_factory=time.monotonic)
    token_consumed: bool = False
    state: str = "pending"
    call_context: Any = None
    bridge: Any | None = None
    runner_task: asyncio.Task[int] | None = None
    reaper_task: asyncio.Task[None] | None = None


class PlaygroundSessionManager:
    """Coordinates ephemeral browser-voice Playground sessions cleanly within FastAPI."""

    def __init__(
        self,
        *,
        settings: BackendSettings,
        encryptor: CredentialEncryptor,
        base_settings: Any | None = None,
        agents_dir: Path | None = None,
        stt_factory: Callable[[Any], Any] | None = None,
        tts_factory: Callable[[Any], Any] | None = None,
        llm_router_factory: Callable[[Any, str | None], Any] | None = None,
        realtime_pacing: bool = True,
    ) -> None:
        self._settings = settings
        self._encryptor = encryptor
        self._base_settings = base_settings
        self._agents_dir = agents_dir or (REPO_ROOT_DIR / "agents")
        self._stt_factory = stt_factory
        self._tts_factory = tts_factory
        self._llm_router_factory = llm_router_factory
        self._realtime_pacing = bool(realtime_pacing)

        hmac_seed = (settings.credential_encryption_key or "").strip()
        if not hmac_seed or hmac_seed.startswith("REPLACE_WITH_"):
            self._hmac_key = secrets.token_bytes(32)
        else:
            self._hmac_key = hashlib.sha256(hmac_seed.encode("utf-8")).digest()

        self._lock = asyncio.Lock()
        self._sessions: dict[str, PlaygroundSessionRecord] = {}

    @property
    def active_count(self) -> int:
        return sum(1 for item in self._sessions.values() if item.state != "closed")

    def _issue_ws_token(self, session_id: str, ttl_seconds: int) -> tuple[str, float]:
        exp_epoch = int(time.time()) + max(15, int(ttl_seconds))
        nonce = secrets.token_urlsafe(18)
        payload = f"{session_id}:{exp_epoch}:{nonce}"
        sig = hmac.new(self._hmac_key, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        raw_token = f"{payload}:{sig}"
        return raw_token, time.monotonic() + float(max(15, int(ttl_seconds)))

    def _verify_ws_token_signature(self, session_id: str, raw_token: str) -> bool:
        parts = (raw_token or "").split(":")
        if len(parts) != 4:
            return False
        tok_session_id, exp_str, nonce, got_sig = parts
        if tok_session_id != session_id or not nonce or not got_sig:
            return False
        try:
            exp_epoch = int(exp_str)
        except ValueError:
            return False
        if exp_epoch < int(time.time()):
            return False
        payload = f"{tok_session_id}:{exp_str}:{nonce}"
        expected_sig = hmac.new(
            self._hmac_key, payload.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        return hmac.compare_digest(expected_sig, got_sig)

    async def _prune_expired_unlocked(self) -> None:
        now = time.monotonic()
        expired_ids = [
            sid
            for sid, rec in self._sessions.items()
            if rec.state == "closed"
            or (rec.state == "pending" and now >= rec.token_expires_at_mono)
            or (now - rec.created_at_mono >= float(rec.max_session_seconds) + 15.0)
        ]
        for sid in expired_ids:
            rec = self._sessions.pop(sid, None)
            if rec is not None:
                await self._dispose_record(rec)

    async def _dispose_record(self, rec: PlaygroundSessionRecord) -> None:
        rec.state = "closed"
        if rec.reaper_task is not None and not rec.reaper_task.done():
            rec.reaper_task.cancel()
        if rec.bridge is not None:
            try:
                rec.bridge.close()
            except Exception:  # noqa: BLE001
                pass
        if rec.runner_task is not None and not rec.runner_task.done():
            rec.runner_task.cancel()
            try:
                await asyncio.wait_for(rec.runner_task, timeout=2.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Playground runner cleanup exception (session=%s): %s",
                    rec.session_id,
                    redact_sensitive_text(f"{type(exc).__name__}: {exc}"),
                )

    async def _resolve_agent(
        self,
        db: AsyncSession,
        *,
        agent_id: str | None,
        agent_key: str | None,
    ) -> Agent:
        candidate = (agent_id or agent_key or "").strip()
        if not candidate:
            raise PlaygroundValidationError("Either agent_id or agent_key is required.")

        try:
            uid = UUID(candidate)
        except ValueError:
            uid = None

        agent: Agent | None = None
        if uid is not None:
            agent = await db.get(Agent, uid)

        if agent is None:
            all_agents = (await db.scalars(select(Agent).order_by(Agent.created_at.asc()))).all()
            lowered = candidate.lower()
            for item in all_agents:
                if item.agent_key.lower() == lowered:
                    agent = item
                    break
                meta = item.metadata_json or {}
                aliases = meta.get("aliases") if isinstance(meta, dict) else None
                if isinstance(aliases, list) and any(str(a).strip().lower() == lowered for a in aliases):
                    agent = item
                    break

        if agent is None:
            raise PlaygroundNotFoundError(f"Agent '{candidate}' not found.")
        if not agent.is_active:
            raise PlaygroundValidationError(
                f"Agent '{agent.display_name}' ({agent.agent_key}) is currently inactive."
            )
        return agent

    async def _resolve_provider_profile(
        self,
        db: AsyncSession,
        *,
        provider_type: str,
        explicit_id: UUID | None,
        default_from_platform: str | None,
    ) -> ProviderProfile:
        chosen: ProviderProfile | None = None
        if explicit_id is not None:
            chosen = await db.get(ProviderProfile, explicit_id)
            if chosen is None or chosen.provider_type != provider_type:
                raise PlaygroundValidationError(
                    f"Invalid {provider_type} provider profile ID '{explicit_id}'."
                )
            if not chosen.is_active:
                raise PlaygroundValidationError(
                    f"Selected {provider_type} provider profile '{chosen.name}' is inactive."
                )
            return chosen

        if default_from_platform:
            try:
                pid = UUID(str(default_from_platform))
                candidate = await db.get(ProviderProfile, pid)
                if (
                    candidate is not None
                    and candidate.provider_type == provider_type
                    and candidate.is_active
                ):
                    return candidate
            except ValueError:
                pass

        chosen = await db.scalar(
            select(ProviderProfile)
            .where(
                ProviderProfile.provider_type == provider_type,
                ProviderProfile.is_active.is_(True),
            )
            .order_by(ProviderProfile.is_default.desc(), ProviderProfile.created_at.desc())
        )
        if chosen is None:
            raise PlaygroundConfigurationError(
                f"No active '{provider_type}' provider profile is configured. "
                f"Configure one under Provider Settings first.",
                status_code=400,
            )
        return chosen

    async def _resolve_prompt_snapshot(
        self,
        db: AsyncSession,
        *,
        agent: Agent,
        prompt_id: UUID | None,
        prompt_version_id: UUID | None,
    ) -> dict[str, Any]:
        prompt_row: Prompt | None = None
        if prompt_id is not None:
            prompt_row = await db.get(Prompt, prompt_id)
            if prompt_row is None or prompt_row.agent_id != agent.id:
                raise PlaygroundValidationError(
                    f"Prompt '{prompt_id}' does not belong to agent '{agent.agent_key}'."
                )
        else:
            prompt_row = await db.scalar(
                select(Prompt)
                .where(Prompt.agent_id == agent.id, Prompt.is_active.is_(True))
                .order_by(Prompt.created_at.asc())
            )

        version_row: PromptVersion | None = None
        if prompt_version_id is not None:
            version_row = await db.get(PromptVersion, prompt_version_id)
            if version_row is None:
                raise PlaygroundValidationError(
                    f"Prompt version '{prompt_version_id}' not found."
                )
            if prompt_row is not None and version_row.prompt_id != prompt_row.id:
                raise PlaygroundValidationError(
                    f"Prompt version '{prompt_version_id}' does not belong to selected prompt."
                )
        elif prompt_row is not None:
            version_row = await db.scalar(
                select(PromptVersion)
                .where(
                    PromptVersion.prompt_id == prompt_row.id,
                    PromptVersion.status == "published",
                )
                .order_by(PromptVersion.version_number.desc())
            )
            if version_row is None:
                version_row = await db.scalar(
                    select(PromptVersion)
                    .where(PromptVersion.prompt_id == prompt_row.id)
                    .order_by(PromptVersion.version_number.desc())
                )

        if prompt_row is not None and version_row is not None and version_row.prompt_content.strip():
            return {
                "prompt_id": str(prompt_row.id),
                "prompt_name": prompt_row.prompt_name,
                "prompt_version_id": str(version_row.id),
                "version_number": version_row.version_number,
                "status": version_row.status,
                "prompt_content": version_row.prompt_content,
                "is_override": False,
            }

        return {
            "prompt_id": str(prompt_row.id) if prompt_row else None,
            "prompt_name": prompt_row.prompt_name if prompt_row else f"{agent.display_name} Default",
            "prompt_version_id": None,
            "version_number": 1,
            "status": "published",
            "prompt_content": "",
            "is_override": False,
        }

    def _decrypt_profile_key(self, profile: ProviderProfile) -> str:
        if not profile.encrypted_credentials:
            return ""
        try:
            return self._encryptor.decrypt(profile.encrypted_credentials).strip()
        except CredentialConfigurationError as exc:
            raise PlaygroundConfigurationError(
                redact_sensitive_text(
                    f"Unable to decrypt '{profile.provider_type}' provider credentials: {exc}"
                ),
                status_code=503,
            ) from exc

    async def create_session(
        self,
        db: AsyncSession,
        *,
        request: Request,
        agent_id: str | None,
        agent_key: str | None,
        student_data: Mapping[str, Any],
        llm_profile_id: UUID | None = None,
        stt_profile_id: UUID | None = None,
        tts_profile_id: UUID | None = None,
        prompt_id: UUID | None = None,
        prompt_version_id: UUID | None = None,
    ) -> PlaygroundSessionRecord:
        if not self._settings.playground_enabled:
            raise PlaygroundDisabledError("Agent Playground is disabled on this server.")

        agent = await self._resolve_agent(db, agent_id=agent_id, agent_key=agent_key)
        schema = get_agent_student_schema(
            agent.agent_key,
            display_name=agent.display_name,
            metadata=agent.metadata_json,
        )
        normalized_data, missing_fields, invalid_fields = validate_and_normalize_agent_data(
            schema,
            student_data,
            strict_required=True,
        )
        if missing_fields or invalid_fields:
            raise PlaygroundValidationError(
                "Please fill all required student fields accurately before starting the conversation.",
                status_code=422,
                detail={
                    "message": "Student validation failed for selected agent.",
                    "agent_key": agent.agent_key,
                    "missing_fields": missing_fields,
                    "invalid_fields": invalid_fields,
                },
            )

        platform_defaults: dict[str, Any] = {}
        setting_row = await db.scalar(
            select(PlatformSetting).where(PlatformSetting.setting_key == _APP_SETTING_KEY)
        )
        if setting_row and isinstance(setting_row.setting_value, dict):
            platform_defaults = setting_row.setting_value

        llm_profile = await self._resolve_provider_profile(
            db,
            provider_type="llm",
            explicit_id=llm_profile_id,
            default_from_platform=platform_defaults.get("default_llm_profile_id"),
        )
        stt_profile = await self._resolve_provider_profile(
            db,
            provider_type="stt",
            explicit_id=stt_profile_id,
            default_from_platform=platform_defaults.get("default_stt_profile_id"),
        )
        tts_profile = await self._resolve_provider_profile(
            db,
            provider_type="tts",
            explicit_id=tts_profile_id,
            default_from_platform=platform_defaults.get("default_tts_profile_id"),
        )
        prompt_snap = await self._resolve_prompt_snapshot(
            db,
            agent=agent,
            prompt_id=prompt_id,
            prompt_version_id=prompt_version_id,
        )

        llm_key = self._decrypt_profile_key(llm_profile)
        stt_key = self._decrypt_profile_key(stt_profile)
        tts_key = self._decrypt_profile_key(tts_profile)

        # Allow environment / base_settings fallback in dev when profile credentials were seeded blank
        if not llm_key:
            llm_key = str(
                getattr(self._base_settings, "gemini_api_key", "")
                or os.environ.get("GEMINI_API_KEY", "")
            ).strip()
        if not stt_key:
            stt_key = str(
                getattr(self._base_settings, "sarvam_api_key", "")
                or os.environ.get("SARVAM_API_KEY", "")
            ).strip()
        if not tts_key:
            tts_key = str(
                getattr(self._base_settings, "sarvam_api_key", "")
                or stt_key
                or os.environ.get("SARVAM_API_KEY", "")
            ).strip()

        if not llm_key or not stt_key or not tts_key:
            missing_providers: list[str] = []
            if not llm_key:
                missing_providers.append("LLM")
            if not stt_key:
                missing_providers.append("STT")
            if not tts_key:
                missing_providers.append("TTS")
            raise PlaygroundConfigurationError(
                f"Missing API credentials for {', '.join(missing_providers)} provider profile(s). "
                "Add valid credentials under Provider Settings before launching Playground.",
                status_code=400,
            )

        session_id = f"pg-{uuid.uuid4().hex}"
        runtime_student = build_runtime_student_dict(
            student_id=f"playground-{session_id}",
            student_name=str(normalized_data.get("student_name") or "").strip(),
            phone_number=str(normalized_data.get("phone_number") or "").strip(),
            email=(str(normalized_data.get("email")).strip() if normalized_data.get("email") else None),
            course=(
                str(
                    normalized_data.get("course_name")
                    or normalized_data.get("program_name")
                    or ""
                ).strip()
                or None
            ),
            university=(
                str(
                    normalized_data.get("university_name")
                    or normalized_data.get("preferred_university")
                    or ""
                ).strip()
                or None
            ),
            qualification=(
                str(normalized_data.get("qualification") or "").strip() or None
            ),
            additional_data=normalized_data,
            agent_key=agent.agent_key,
            profile_data=normalized_data,
        )

        provider_snapshot = {
            "llm": _safe_provider_snapshot_entry(llm_profile),
            "stt": _safe_provider_snapshot_entry(stt_profile),
            "tts": _safe_provider_snapshot_entry(tts_profile),
            "telephony": None,
        }
        settings_snapshot = {
            "agent_id": str(agent.id),
            "agent_key": agent.agent_key,
            "agent_display_name": agent.display_name,
            "agent_type": agent.agent_type,
            "settings_override": {
                # Force playground audio rate alignment without mutating business logic
                "audio_sample_rate": int(self._settings.playground_sample_rate_hz),
            },
        }
        decrypted_creds = {
            "llm": llm_key,
            "stt": stt_key,
            "tts": tts_key,
        }

        async with self._lock:
            await self._prune_expired_unlocked()
            current_active = self.active_count
            if current_active >= self._settings.playground_max_concurrent_sessions:
                raise PlaygroundCapacityError(
                    f"Playground concurrency limit reached ({current_active}/{self._settings.playground_max_concurrent_sessions} active sessions). End an active test session and try again.",
                    status_code=429,
                )

            raw_token, token_expires_mono = self._issue_ws_token(
                session_id,
                self._settings.playground_stream_token_ttl_seconds,
            )
            record = PlaygroundSessionRecord(
                session_id=session_id,
                agent_id=str(agent.id),
                agent_key=agent.agent_key,
                agent_display_name=agent.display_name,
                normalized_student=normalized_data,
                provider_snapshot=provider_snapshot,
                prompt_snapshot=prompt_snap,
                settings_snapshot=settings_snapshot,
                runtime_student=runtime_student,
                decrypted_credentials=decrypted_creds,
                sample_rate_hz=int(self._settings.playground_sample_rate_hz),
                frame_duration_ms=40,
                max_session_seconds=int(self._settings.playground_max_session_seconds),
                token_hash=_hash_token(raw_token),
                token_expires_at_mono=token_expires_mono,
            )
            self._sessions[session_id] = record
            record._raw_ws_token = raw_token  # transient return attribute; never logged
            record.reaper_task = asyncio.create_task(
                self._reap_session_after_timeout(session_id, record.max_session_seconds),
                name=f"playground-reaper-{session_id}",
            )

        _ = request
        return record

    async def _reap_session_after_timeout(self, session_id: str, timeout_s: int) -> None:
        try:
            await asyncio.sleep(float(max(30, int(timeout_s))))
            await self.close_session(session_id, reason="max_duration_reached")
        except asyncio.CancelledError:
            return

    def derive_ws_url(self, request: Request, *, session_id: str, ws_token: str) -> str:
        """Build public WSS/WS URL matching reverse proxy headers when behind Nginx."""
        forwarded_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        forwarded_host = (request.headers.get("x-forwarded-host") or "").split(",")[0].strip()
        if forwarded_proto in ("http", "https"):
            ws_scheme = "wss" if forwarded_proto == "https" else "ws"
        else:
            ws_scheme = "wss" if request.url.scheme == "https" else "ws"
        host = forwarded_host or request.headers.get("host") or request.url.netloc
        return (
            f"{ws_scheme}://{host}/ws/playground/sessions/"
            f"{quote(session_id, safe='')}?token={quote(ws_token, safe='')}"
        )

    async def authenticate_and_claim_ws(
        self,
        *,
        session_id: str,
        raw_token: str,
    ) -> PlaygroundSessionRecord:
        if not self._settings.playground_enabled:
            raise PlaygroundDisabledError("Agent Playground is disabled.")
        if not self._verify_ws_token_signature(session_id, raw_token):
            raise PlaygroundError("Invalid or expired Playground WebSocket token.", status_code=403)

        got_hash = _hash_token(raw_token)
        async with self._lock:
            await self._prune_expired_unlocked()
            rec = self._sessions.get(session_id)
            if rec is None:
                raise PlaygroundNotFoundError("Playground session not found or expired.")
            if rec.state != "pending" or rec.token_consumed:
                raise PlaygroundError(
                    "Playground WebSocket token has already been used or session is active.",
                    status_code=403,
                )
            if time.monotonic() >= rec.token_expires_at_mono:
                await self._dispose_record(rec)
                self._sessions.pop(session_id, None)
                raise PlaygroundError("Playground WebSocket token expired.", status_code=403)
            if not hmac.compare_digest(rec.token_hash, got_hash):
                raise PlaygroundError("Playground WebSocket token mismatch.", status_code=403)

            rec.token_consumed = True
            rec.state = "active"
            return rec

    def create_runner_and_bridge(self, record: PlaygroundSessionRecord) -> tuple[Any, Any]:
        """Instantiate isolated BrowserCallSessionBridge and CascadeCallRunner."""
        _ensure_repo_root_on_syspath()
        from config.settings import ConfigurationError, load_settings
        from runtime.browser_transport import BrowserCallSessionBridge
        from runtime.call_loop import CascadeCallRunner
        from runtime.snapshot_builder import build_call_session_context_from_snapshot
        from services.stt_factory import build_stt_provider
        from services.tts_factory import build_tts_provider

        if record.call_context is None:
            base_settings = self._base_settings or load_settings(
                require_api_keys=False,
                require_gemini=False,
            )
            try:
                record.call_context = build_call_session_context_from_snapshot(
                    session_id=record.session_id,
                    provider_configuration_snapshot=record.provider_snapshot,
                    prompt_configuration_snapshot=record.prompt_snapshot,
                    campaign_settings_snapshot=record.settings_snapshot,
                    decrypted_credentials=record.decrypted_credentials,
                    student_data=record.runtime_student,
                    base_settings=base_settings,
                    agents_dir=self._agents_dir,
                    require_telephony=False,
                )
            except ConfigurationError as exc:
                raise PlaygroundConfigurationError(
                    redact_sensitive_text(f"Unable to build Playground voice session context: {exc}"),
                    status_code=400,
                ) from exc

        bridge = BrowserCallSessionBridge(
            session_id=record.session_id,
            sample_rate_hz=record.sample_rate_hz,
            frame_duration_ms=record.frame_duration_ms,
            realtime_pacing=self._realtime_pacing,
        )
        ctx = record.call_context
        stt_client = (
            self._stt_factory(ctx)
            if self._stt_factory is not None
            else build_stt_provider(ctx.settings, honor_main_overrides=False)
        )
        tts_client = (
            self._tts_factory(ctx)
            if self._tts_factory is not None
            else build_tts_provider(ctx.settings, honor_main_overrides=False)
        )
        llm_router = (
            self._llm_router_factory(ctx, ctx.prompt_text)
            if self._llm_router_factory is not None
            else _build_default_llm_router(ctx.settings, prompt_text=ctx.prompt_text)
        )
        runner = CascadeCallRunner(
            ctx,
            audio_in=bridge.audio_in,
            audio_out=bridge.audio_out,
            event_sink=bridge.event_sink,
            logger=logger,
            llm_router=llm_router,
            stt_client=stt_client,
            tts_client=tts_client,
            show_terminal_output=False,
            resolve_from_main=False,
        )
        record.bridge = bridge
        return bridge, runner

    async def close_session(self, session_id: str, *, reason: str = "closed") -> bool:
        async with self._lock:
            rec = self._sessions.pop(session_id, None)
        if rec is None:
            return False
        if reason and rec.bridge is not None and reason != "closed":
            rec.bridge._enqueue_json({"type": "session_notice", "reason": reason})
        await self._dispose_record(rec)
        return True

    async def shutdown(self) -> None:
        async with self._lock:
            records = list(self._sessions.values())
            self._sessions.clear()
        for rec in records:
            await self._dispose_record(rec)
