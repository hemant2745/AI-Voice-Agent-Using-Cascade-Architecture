"""Backend service executing one snapshot-configured campaign call through CascadeCallRunner."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import REPO_ROOT_DIR, get_settings
from app.core.security import CredentialEncryptor, redact_sensitive_text
from app.models.entities import Call, Campaign, CampaignConfigSnapshot, CampaignStudent, Student
from app.services.compliance_gate import PreDialComplianceGate, TelecomCompliancePolicy
from app.services.postgres_event_sink import (
    MandatoryPersistenceError,
    PostgresCallEventSink,
)
from app.services.snapshot_context import (
    BackendSnapshotError,
    resolve_campaign_runtime_bundle,
)
from app.services.student_import import mask_phone_number
from app.services.telephony_registry import TelephonySessionRegistry, WorkerRouteUnavailableError

logger = logging.getLogger("cv_platform_backend.voice_execution")

_ELIGIBLE_CAMPAIGN_STATUSES = frozenset({"queued", "running"})
_ELIGIBLE_STUDENT_STATUSES = frozenset({"pending", "retry_scheduled", "in_progress"})


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _archive_call_attempt_before_retry(
    call_row: Call,
    *,
    reset_external_id: bool = False,
) -> None:
    """Archive prior attempt lifecycle metadata into `Call.summary` before reusing row on retry."""
    summary_map = dict(call_row.summary or {})
    prev_status = (call_row.call_status or "").strip()
    if prev_status and prev_status != "pending":
        history = list(summary_map.get("previous_attempts") or [])
        history.append(
            {
                "attempt_id": summary_map.get("active_attempt_id"),
                "call_status": prev_status,
                "external_call_id": call_row.external_call_id,
                "started_at": call_row.started_at.isoformat() if call_row.started_at else None,
                "ended_at": call_row.ended_at.isoformat() if call_row.ended_at else None,
                "duration_seconds": int(call_row.duration_seconds or 0),
                "hangup_cause": call_row.hangup_cause,
                "hangup_source": call_row.hangup_source,
                "error_message": summary_map.get("error_message"),
                "failure_category": summary_map.get("failure_category"),
            }
        )
        summary_map["previous_attempts"] = history[-10:]

    call_row.started_at = None
    call_row.ended_at = None
    call_row.duration_seconds = 0
    call_row.hangup_cause = None
    call_row.hangup_source = None
    if reset_external_id:
        call_row.external_call_id = f"pending-{uuid.uuid4()}"
    summary_map["finalized"] = False
    for transient_key in (
        "active_attempt_id",
        "error_message",
        "failure_category",
        "telephony_disabled",
        "compliance_blocked",
        "blocking_reasons",
        "cancelled",
    ):
        summary_map.pop(transient_key, None)
    call_row.summary = summary_map


class VoiceExecutionError(RuntimeError):
    """Raised when pre-flight validation or mandatory persistence fails."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = True,
        failure_category: str = "execution_error",
        call_status: str = "failed",
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.failure_category = failure_category
        self.call_status = call_status


class PermanentVoiceExecutionError(VoiceExecutionError):
    """Unrecoverable snapshot, credential, or campaign configuration error (do not retry)."""

    def __init__(
        self,
        message: str,
        *,
        failure_category: str = "permanent_error",
        call_status: str = "failed",
    ) -> None:
        super().__init__(
            message,
            retryable=False,
            failure_category=failure_category,
            call_status=call_status,
        )


@dataclass(frozen=True)
class VoiceExecutionResult:
    """Normalized outcome of executing one campaign call via `CascadeCallRunner`."""

    campaign_id: UUID
    campaign_student_id: UUID
    call_id: UUID
    session_id: str
    runner_rc: int
    call_status: str
    usage_persisted: bool
    persistence_errors: tuple[str, ...] = ()
    error_message: str | None = None
    call_direction: str | None = None
    provider_name: str | None = None
    execution_status: str | None = None
    retryable: bool = True
    failure_category: str | None = None
    duration_seconds: float | None = None


def _build_default_llm_router(
    settings: Any,
    *,
    prompt_text: str | None,
) -> Any:
    """Construct an isolated `FallbackLLMRouter` honoring only snapshot `settings`."""
    from llm import FallbackLLMRouter, build_fallback_llm_provider, build_primary_llm_provider

    resolved_prompt = prompt_text or ""
    primary_provider = build_primary_llm_provider(
        settings,
        system_prompt=resolved_prompt,
        honor_main_overrides=False,
    )
    fallback_provider = (
        build_fallback_llm_provider(
            settings,
            system_prompt=resolved_prompt,
            honor_main_overrides=False,
        )
        if getattr(settings, "fallback_llm_enabled", False)
        else None
    )
    return FallbackLLMRouter(
        primary=primary_provider,
        fallback=fallback_provider,
        fallback_enabled=bool(
            getattr(settings, "fallback_llm_enabled", False) and fallback_provider is not None
        ),
        system_prompt=resolved_prompt,
        max_history_turns=int(getattr(settings, "gemini_max_history_turns", 10)),
        primary_timeout_seconds=float(
            getattr(settings, "primary_llm_timeout_seconds", 45.0)
        ),
        primary_first_token_timeout_seconds=float(
            getattr(settings, "gemini_first_token_timeout_seconds", 6.0)
        ),
        primary_retry_limit=0,
        fallback_timeout_seconds=float(
            getattr(settings, "fallback_llm_timeout_seconds", 30.0)
        ),
        fallback_retry_limit=int(getattr(settings, "fallback_llm_retry_limit", 0)),
    )


class VoiceExecutionService:
    """Executes one immutable-snapshot campaign call via the existing Cascade engine."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        encryptor: CredentialEncryptor,
        base_settings: Any | None = None,
        backend_settings: Any | None = None,
        telephony_enabled: bool | None = None,
        public_webhook_base_url: str = "",
        public_ws_base_url: str = "",
        ring_timeout_seconds: float | None = None,
        agents_dir: Path | None = None,
        telephony_registry: TelephonySessionRegistry | None = None,
        compliance_gate: PreDialComplianceGate | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._encryptor = encryptor
        self._base_settings = base_settings
        self._backend_settings = backend_settings
        if telephony_enabled is not None:
            self._telephony_enabled = bool(telephony_enabled)
        elif backend_settings is not None:
            self._telephony_enabled = bool(getattr(backend_settings, "telephony_enabled", False))
        else:
            self._telephony_enabled = bool(getattr(get_settings(), "telephony_enabled", False))
        self._public_webhook_base_url = (
            public_webhook_base_url
            or str(getattr(backend_settings, "vobiz_public_webhook_base_url", "") or "")
        ).rstrip("/")
        self._public_ws_base_url = (
            public_ws_base_url
            or str(getattr(backend_settings, "vobiz_public_ws_base_url", "") or "")
        ).rstrip("/")
        self._ring_timeout_seconds = float(
            ring_timeout_seconds
            if ring_timeout_seconds is not None
            else getattr(backend_settings, "vobiz_ring_timeout_seconds", 45.0)
        )
        self._agents_dir = agents_dir or (REPO_ROOT_DIR / "agents")
        self._telephony_registry = telephony_registry
        self._compliance_gate = compliance_gate or PreDialComplianceGate()

    @property
    def telephony_enabled(self) -> bool:
        return self._telephony_enabled

    async def has_telephony_profile_in_snapshot(self, campaign_id: UUID) -> bool:
        """Return True if campaign snapshot includes an explicit telephony provider entry."""
        async with self._session_factory() as db:
            snap = await db.scalar(
                select(CampaignConfigSnapshot).where(
                    CampaignConfigSnapshot.campaign_id == campaign_id
                )
            )
            if snap is None or not isinstance(snap.provider_configuration_snapshot, dict):
                return False
            tel = snap.provider_configuration_snapshot.get("telephony")
            return isinstance(tel, dict) and bool(tel.get("provider_name"))

    async def execute_call(
        self,
        *,
        campaign_id: UUID,
        campaign_student_id: UUID,
        audio_in: Any | None = None,
        audio_out: Any | None = None,
        audio_in_factory: Callable[[Any], Any] | None = None,
        audio_out_factory: Callable[[Any], Any] | None = None,
        call_id: UUID | None = None,
        session_id: str | None = None,
        stt_client: Any | None = None,
        tts_client: Any | None = None,
        llm_router: Any | None = None,
        stt_factory: Callable[[Any], Any] | None = None,
        tts_factory: Callable[[Any], Any] | None = None,
        llm_router_factory: Callable[[Any, str | None], Any] | None = None,
    ) -> VoiceExecutionResult:
        """Resolve snapshot + secrets, execute `CascadeCallRunner`, and persist PG state."""
        if audio_in is None and audio_in_factory is None:
            raise PermanentVoiceExecutionError(
                "Headless VoiceExecutionService requires explicit `audio_in` or `audio_in_factory` (desktop mic fallback is disabled)."
            )
        if audio_out is None and audio_out_factory is None:
            raise PermanentVoiceExecutionError(
                "Headless VoiceExecutionService requires explicit `audio_out` or `audio_out_factory` (desktop speaker fallback is disabled)."
            )

        active_session_id = session_id or str(uuid.uuid4())
        secrets_for_error: tuple[str, ...] = ()

        # 1-5. Validate campaign, snapshot, student eligibility, and resolve/create Call row
        async with self._session_factory() as db:
            campaign = await db.get(Campaign, campaign_id)
            if campaign is None:
                raise PermanentVoiceExecutionError(f"Campaign '{campaign_id}' not found.")
            if campaign.status not in _ELIGIBLE_CAMPAIGN_STATUSES:
                raise PermanentVoiceExecutionError(
                    f"Campaign '{campaign_id}' has status '{campaign.status}', expected 'queued' or 'running'."
                )

            snapshot = await db.scalar(
                select(CampaignConfigSnapshot).where(
                    CampaignConfigSnapshot.campaign_id == campaign_id
                )
            )
            if snapshot is None:
                raise PermanentVoiceExecutionError(
                    f"Campaign '{campaign_id}' has no immutable configuration snapshot."
                )

            camp_student = await db.get(CampaignStudent, campaign_student_id)
            if camp_student is None or camp_student.campaign_id != campaign_id:
                raise PermanentVoiceExecutionError(
                    f"CampaignStudent '{campaign_student_id}' does not belong to campaign '{campaign_id}'."
                )
            if camp_student.status not in _ELIGIBLE_STUDENT_STATUSES and call_id is None:
                raise PermanentVoiceExecutionError(
                    f"CampaignStudent '{campaign_student_id}' has ineligible status '{camp_student.status}'."
                )

            call_row: Call | None = None
            if call_id is not None:
                call_row = await db.get(Call, call_id)
            if call_row is None:
                call_row = Call(
                    id=call_id or uuid.uuid4(),
                    campaign_id=campaign.id,
                    campaign_student_id=camp_student.id,
                    agent_id=campaign.agent_id,
                    student_id=camp_student.student_id,
                    external_call_id=active_session_id,
                    call_status="in_progress",
                    transcript=[],
                    summary={},
                )
                db.add(call_row)
            else:
                if call_row.call_status != "answered" and (
                    (isinstance(call_row.summary, dict) and call_row.summary.get("finalized") is True)
                    or call_row.ended_at is not None
                ):
                    _archive_call_attempt_before_retry(call_row, reset_external_id=False)
                call_row.call_status = "in_progress"
                if not call_row.external_call_id or str(call_row.external_call_id).startswith("pending-"):
                    call_row.external_call_id = active_session_id
                existing_summary = dict(call_row.summary or {})
                existing_summary["finalized"] = False
                call_row.summary = existing_summary
            await db.commit()
            await db.refresh(call_row)
            resolved_call_id = call_row.id
            resolved_agent_id = campaign.agent_id
            resolved_student_id = camp_student.student_id

            # 6-7. Decrypt credentials strictly in memory & build CallSessionContext
            try:
                bundle = await resolve_campaign_runtime_bundle(
                    db,
                    campaign_id=campaign_id,
                    encryptor=self._encryptor,
                    call_id=resolved_call_id,
                    session_id=active_session_id,
                    student_id=resolved_student_id,
                )
            except BackendSnapshotError as exc:
                safe_msg = redact_sensitive_text(str(exc))
                call_row.call_status = "failed"
                call_row.summary = {
                    **dict(call_row.summary or {}),
                    "error_message": safe_msg,
                    "session_outcome": "error",
                    "permanent_error": True,
                }
                await db.commit()
                raise PermanentVoiceExecutionError(safe_msg) from exc

        ctx = bundle.to_call_session_context(
            base_settings=self._base_settings,
            agents_dir=self._agents_dir,
        )
        secrets_for_error = tuple(getattr(ctx, "secrets_to_redact", ()) or ())

        # 8-9. Instantiate PostgreSQL event sink, transports, and isolated Cascade clients
        event_sink = PostgresCallEventSink(
            session_factory=self._session_factory,
            call_id=resolved_call_id,
            campaign_id=campaign_id,
            campaign_student_id=campaign_student_id,
            agent_id=resolved_agent_id,
            student_id=resolved_student_id,
            provider_profile_ids=ctx.provider_profile_ids,
            secrets_to_redact=secrets_for_error,
        )

        resolved_audio_in: Any | None = None
        resolved_audio_out: Any | None = None
        active_stt: Any | None = None
        active_tts: Any | None = None
        active_llm: Any | None = None
        runner_entered = False

        from runtime import CascadeCallRunner
        from services.stt_factory import build_stt_provider
        from services.tts_factory import build_tts_provider

        runner_rc = 1
        exec_error: str | None = None
        cancelled = False

        try:
            resolved_audio_in = (
                audio_in if audio_in is not None else audio_in_factory(ctx)  # type: ignore[misc]
            )
            resolved_audio_out = (
                audio_out if audio_out is not None else audio_out_factory(ctx)  # type: ignore[misc]
            )
            active_stt = (
                stt_client
                if stt_client is not None
                else (
                    stt_factory(ctx.settings)
                    if stt_factory is not None
                    else build_stt_provider(ctx.settings, honor_main_overrides=False)
                )
            )
            active_tts = (
                tts_client
                if tts_client is not None
                else (
                    tts_factory(ctx.settings)
                    if tts_factory is not None
                    else build_tts_provider(ctx.settings, honor_main_overrides=False)
                )
            )
            active_llm = (
                llm_router
                if llm_router is not None
                else (
                    llm_router_factory(ctx.settings, ctx.prompt_text)
                    if llm_router_factory is not None
                    else _build_default_llm_router(ctx.settings, prompt_text=ctx.prompt_text)
                )
            )

            # 10. Execute existing CascadeCallRunner without touching global logging or main.py
            runner = CascadeCallRunner(
                ctx,
                audio_in=resolved_audio_in,
                audio_out=resolved_audio_out,
                event_sink=event_sink,
                logger=logger,
                llm_router=active_llm,
                stt_client=active_stt,
                tts_client=active_tts,
                show_terminal_output=False,
                resolve_from_main=False,
            )
            runner_entered = True
            runner_rc = await runner.run()
            if getattr(event_sink, "raw_outcome", None) == "interrupted":
                cancelled = True
                exec_error = "Execution cancelled"
                raise asyncio.CancelledError("CascadeCallRunner execution interrupted")
        except asyncio.CancelledError:
            cancelled = True
            exec_error = "Execution cancelled"
            raise
        except Exception as exc:  # noqa: BLE001
            exec_error = redact_sensitive_text(f"{type(exc).__name__}: {exc}")
            for sec in secrets_for_error:
                if sec in exec_error:
                    exec_error = exec_error.replace(sec, "[REDACTED]")
            logger.warning("CascadeCallRunner execution raised (call_id=%s): %s", resolved_call_id, exec_error)
            runner_rc = 1
        finally:
            if not runner_entered:
                for label, obj in (("stt", active_stt), ("tts", active_tts), ("llm", active_llm)):
                    close_fn = getattr(obj, "close", None) if obj is not None else None
                    if callable(close_fn):
                        try:
                            maybe_coro = close_fn()
                            if asyncio.iscoroutine(maybe_coro):
                                await maybe_coro
                        except Exception as close_exc:  # noqa: BLE001
                            safe_close_err = redact_sensitive_text(str(close_exc))
                            for sec in secrets_for_error:
                                if sec in safe_close_err:
                                    safe_close_err = safe_close_err.replace(sec, "[REDACTED]")
                            logger.warning(
                                "Early %s close failed (call_id=%s): %s",
                                label,
                                resolved_call_id,
                                safe_close_err,
                            )

            if resolved_audio_out is not None:
                try:
                    resolved_audio_out.stop()
                except Exception:  # noqa: BLE001
                    pass
            if resolved_audio_in is not None:
                try:
                    resolved_audio_in.close()
                except Exception:  # noqa: BLE001
                    pass

            # 11-12. Ensure Call finalization attempted cleanly when runner exited before sink completion
            if event_sink.final_call_status is None and event_sink.completion_error is None:
                fallback_outcome = "interrupted" if cancelled else ("error" if runner_rc != 0 or exec_error else "incomplete")
                try:
                    await event_sink.on_call_completed(
                        session_id=active_session_id,
                        outcome=fallback_outcome,
                        duration_seconds=0.0,
                        completed_normally=False,
                        error_message=exec_error,
                        call_telemetry=None,
                    )
                except MandatoryPersistenceError as persist_exc:
                    if not exec_error:
                        exec_error = redact_sensitive_text(str(persist_exc))

        if (
            not event_sink.completion_persisted
            or (event_sink.usage_expected and not event_sink.usage_persisted)
            or event_sink.completion_error is not None
        ):
            detail = event_sink.completion_error or exec_error or "Mandatory completion or usage persistence failed."
            raise VoiceExecutionError(
                f"Mandatory PostgreSQL persistence failed: {detail}",
                retryable=True,
            )

        final_status = event_sink.final_call_status or ("failed" if runner_rc != 0 or exec_error else "completed")
        if runner_rc != 0 and final_status not in ("failed", "completed"):
            final_status = "failed"

        return VoiceExecutionResult(
            campaign_id=campaign_id,
            campaign_student_id=campaign_student_id,
            call_id=resolved_call_id,
            session_id=active_session_id,
            runner_rc=runner_rc,
            call_status=final_status,
            usage_persisted=event_sink.usage_persisted,
            persistence_errors=tuple(event_sink.persistence_errors),
            error_message=exec_error,
        )

    async def execute_telephony_call(
        self,
        *,
        campaign_id: UUID,
        campaign_student_id: UUID,
        telephony_provider: Any | None = None,
        telephony_provider_factory: Callable[[Any], Any] | None = None,
        telephony_registry: TelephonySessionRegistry | None = None,
        public_webhook_base_url: str = "",
        public_ws_base_url: str = "",
        ring_timeout_seconds: float | None = None,
        call_id: UUID | None = None,
        session_id: str | None = None,
        stt_client: Any | None = None,
        tts_client: Any | None = None,
        llm_router: Any | None = None,
        stt_factory: Callable[[Any], Any] | None = None,
        tts_factory: Callable[[Any], Any] | None = None,
        llm_router_factory: Callable[[Any, str | None], Any] | None = None,
    ) -> VoiceExecutionResult:
        """Compliance-gated PSTN call initiation followed by bridged Cascade execution.

        Call initiation and audio session execution remain strictly decoupled:
        - `CampaignStudent` is never marked completed when call initiation returns.
        - `CascadeCallRunner` runs only after Vobiz establishes the authenticated WS stream.
        - When `telephony_enabled=False`, fails safely without contacting any provider.
        """
        started_mono = time.perf_counter()
        active_session_id = session_id or str(uuid.uuid4())
        effective_ring_timeout = float(
            ring_timeout_seconds if ring_timeout_seconds is not None else self._ring_timeout_seconds
        )

        # 1. Validate Campaign & Student eligibility + fail closed when telephony is disabled
        async with self._session_factory() as db:
            campaign = await db.get(Campaign, campaign_id)
            if campaign is None:
                raise PermanentVoiceExecutionError(
                    f"Campaign '{campaign_id}' not found.",
                    failure_category="missing_campaign",
                )
            if campaign.status not in _ELIGIBLE_CAMPAIGN_STATUSES:
                raise PermanentVoiceExecutionError(
                    f"Campaign '{campaign_id}' has status '{campaign.status}', expected 'queued' or 'running'.",
                    failure_category="ineligible_campaign_status",
                )
            camp_student = await db.get(CampaignStudent, campaign_student_id)
            if camp_student is None or camp_student.campaign_id != campaign_id:
                raise PermanentVoiceExecutionError(
                    f"CampaignStudent '{campaign_student_id}' does not belong to campaign '{campaign_id}'.",
                    failure_category="missing_campaign_student",
                )
            if camp_student.status not in _ELIGIBLE_STUDENT_STATUSES and call_id is None:
                raise PermanentVoiceExecutionError(
                    f"CampaignStudent '{campaign_student_id}' has ineligible status '{camp_student.status}'.",
                    failure_category="ineligible_student_status",
                )
            student_row = await db.get(Student, camp_student.student_id)
            if student_row is None:
                raise PermanentVoiceExecutionError(
                    "Student record not found.",
                    failure_category="missing_student",
                )

            existing_call = await db.get(Call, call_id) if call_id is not None else None
            snap_row = await db.scalar(
                select(CampaignConfigSnapshot).where(
                    CampaignConfigSnapshot.campaign_id == campaign_id
                )
            )
            tel_meta = (
                snap_row.provider_configuration_snapshot.get("telephony")
                if snap_row is not None and isinstance(snap_row.provider_configuration_snapshot, dict)
                else None
            )
            snapshot_tel_provider = (
                str(tel_meta.get("provider_name") or "").strip() or None
                if isinstance(tel_meta, dict)
                else None
            )

            # Strict Fail-Closed Guard when telephony_enabled=False (no provider/Vobiz/WS/mic execution)
            if not self._telephony_enabled:
                if existing_call is None:
                    existing_call = Call(
                        id=call_id or uuid.uuid4(),
                        campaign_id=campaign_id,
                        campaign_student_id=campaign_student_id,
                        agent_id=campaign.agent_id,
                        student_id=camp_student.student_id,
                        external_call_id=f"disabled-{uuid.uuid4()}",
                        call_direction="outbound",
                        telephony_provider=snapshot_tel_provider,
                        call_status="telephony_disabled",
                        ended_at=_utcnow(),
                        transcript=[],
                        summary={"telephony_disabled": True, "finalized": True},
                    )
                    db.add(existing_call)
                else:
                    existing_call.call_direction = existing_call.call_direction or "outbound"
                    existing_call.telephony_provider = existing_call.telephony_provider or snapshot_tel_provider
                    existing_call.call_status = "telephony_disabled"
                    existing_call.ended_at = existing_call.ended_at or _utcnow()
                    existing_call.summary = {
                        **dict(existing_call.summary or {}),
                        "telephony_disabled": True,
                        "finalized": True,
                    }
                await db.commit()
                await db.refresh(existing_call)
                dur_s = round(max(0.0, time.perf_counter() - started_mono), 3)
                logger.info(
                    "Telephony call skipped (telephony_enabled=False): campaign_id=%s call_id=%s student_id=%s agent_id=%s provider=%s status=telephony_disabled duration_s=%.3f",
                    campaign_id,
                    existing_call.id,
                    camp_student.student_id,
                    campaign.agent_id,
                    snapshot_tel_provider or "unconfigured",
                    dur_s,
                )
                return VoiceExecutionResult(
                    campaign_id=campaign_id,
                    campaign_student_id=campaign_student_id,
                    call_id=existing_call.id,
                    session_id=active_session_id,
                    runner_rc=1,
                    call_status="telephony_disabled",
                    usage_persisted=False,
                    error_message="Telephony execution is disabled (telephony_enabled=False).",
                    call_direction="outbound",
                    provider_name=snapshot_tel_provider,
                    execution_status="telephony_disabled",
                    retryable=False,
                    failure_category="telephony_disabled",
                    duration_seconds=dur_s,
                )

            registry = telephony_registry or self._telephony_registry
            if registry is None:
                raise PermanentVoiceExecutionError(
                    "TelephonySessionRegistry is required for execute_telephony_call.",
                    failure_category="missing_telephony_registry",
                )

            # 2. Resolve immutable CampaignConfigSnapshot & decrypt credentials strictly in memory
            try:
                bundle = await resolve_campaign_runtime_bundle(
                    db,
                    campaign_id=campaign_id,
                    encryptor=self._encryptor,
                    call_id=call_id,
                    session_id=active_session_id,
                    student_id=camp_student.student_id,
                    require_telephony=True,
                )
            except BackendSnapshotError as exc:
                safe_msg = redact_sensitive_text(str(exc))
                if existing_call is not None:
                    existing_call.call_status = "failed"
                    existing_call.ended_at = existing_call.ended_at or _utcnow()
                    existing_call.summary = {
                        **dict(existing_call.summary or {}),
                        "error_message": safe_msg,
                        "failure_category": "snapshot_error",
                    }
                    await db.commit()
                raise PermanentVoiceExecutionError(
                    safe_msg,
                    failure_category="snapshot_error",
                ) from exc

            tel_rt = bundle.telephony
            assert tel_rt is not None
            tel_cfg = dict(tel_rt.configuration or {})
            camp_settings_snap = dict(bundle.campaign_settings_snapshot or {})
            raw_compliance = (
                camp_settings_snap.get("compliance_policy")
                or (camp_settings_snap.get("settings_override") or {}).get("compliance_policy")
                or tel_cfg.get("compliance_policy")
                or tel_cfg
            )
            policy = TelecomCompliancePolicy.from_mapping(raw_compliance)
            stu_extra = dict(student_row.additional_data or {})
            masked_phone, _ = mask_phone_number(student_row.phone_number)

            # 3. Fail-closed Pre-Dial Compliance Gate BEFORE creating transport/provider resources
            comp_res = self._compliance_gate.evaluate(
                campaign_status=campaign.status,
                agent_key=bundle.agent_key,
                destination_phone=student_row.phone_number,
                policy=policy,
                student_consent_granted=stu_extra.get("consent_granted"),
                student_dnd_status=stu_extra.get("dnd_status"),
            )
            if not comp_res.allowed:
                reasons_text = "; ".join(comp_res.blocking_reasons)
                if existing_call is None:
                    existing_call = Call(
                        id=call_id or uuid.uuid4(),
                        campaign_id=campaign_id,
                        campaign_student_id=campaign_student_id,
                        agent_id=campaign.agent_id,
                        student_id=camp_student.student_id,
                        external_call_id=f"blocked-{uuid.uuid4()}",
                        call_direction="outbound",
                        telephony_provider=tel_rt.provider_name,
                        call_status="compliance_blocked",
                        ended_at=_utcnow(),
                        transcript=[],
                        summary={
                            "compliance_blocked": True,
                            "blocking_reasons": list(comp_res.blocking_reasons),
                            "finalized": True,
                        },
                    )
                    db.add(existing_call)
                else:
                    existing_call.call_direction = "outbound"
                    existing_call.telephony_provider = tel_rt.provider_name
                    existing_call.call_status = "compliance_blocked"
                    existing_call.ended_at = existing_call.ended_at or _utcnow()
                    existing_call.summary = {
                        **dict(existing_call.summary or {}),
                        "compliance_blocked": True,
                        "blocking_reasons": list(comp_res.blocking_reasons),
                        "finalized": True,
                    }
                await db.commit()
                await db.refresh(existing_call)
                logger.warning(
                    "Compliance blocked outbound call: campaign_id=%s call_id=%s student_id=%s agent_id=%s provider=%s phone=%s status=compliance_blocked reasons=%s",
                    campaign_id,
                    existing_call.id,
                    camp_student.student_id,
                    campaign.agent_id,
                    tel_rt.provider_name,
                    masked_phone,
                    reasons_text,
                )
                raise PermanentVoiceExecutionError(
                    "Compliance gate blocked outbound call: " + reasons_text,
                    failure_category="compliance_blocked",
                    call_status="compliance_blocked",
                )

            from_number = str(
                tel_cfg.get("from_number")
                or tel_cfg.get("caller_id")
                or ""
            ).strip()
            if not from_number:
                if existing_call is not None:
                    existing_call.call_status = "failed"
                    existing_call.ended_at = existing_call.ended_at or _utcnow()
                    await db.commit()
                raise PermanentVoiceExecutionError(
                    "Telephony profile configuration is missing 'from_number'.",
                    failure_category="missing_caller_id",
                )

            attempt_id = uuid.uuid4().hex[:16]
            call_row = existing_call
            if call_row is None:
                call_row = Call(
                    id=call_id or uuid.uuid4(),
                    campaign_id=campaign_id,
                    campaign_student_id=campaign_student_id,
                    agent_id=campaign.agent_id,
                    student_id=camp_student.student_id,
                    external_call_id=f"pending-{uuid.uuid4()}",
                    call_direction="outbound",
                    telephony_provider=tel_rt.provider_name,
                    cdr_reconciliation_status="pending",
                    call_status="dispatching",
                    transcript=[],
                    summary={"active_attempt_id": attempt_id},
                )
                db.add(call_row)
            else:
                _archive_call_attempt_before_retry(call_row, reset_external_id=True)
                call_row.call_direction = "outbound"
                call_row.telephony_provider = tel_rt.provider_name
                call_row.cdr_reconciliation_status = "pending"
                call_row.call_status = "dispatching"
                call_row.summary = {
                    **dict(call_row.summary or {}),
                    "active_attempt_id": attempt_id,
                }
            await db.commit()
            await db.refresh(call_row)
            resolved_call_id = call_row.id
            resolved_agent_id = campaign.agent_id
            resolved_student_id = camp_student.student_id
            destination_phone = student_row.phone_number

        import sys
        if str(REPO_ROOT_DIR) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT_DIR))
        from telephony.base import TelephonyPermanentError, TelephonyRetryableError
        from telephony.vobiz_client import VobizClientConfig, VobizRestClient
        from telephony.vobiz_transport import VobizCallSessionBridge

        owns_provider = telephony_provider is None and telephony_provider_factory is None
        active_provider = telephony_provider
        if active_provider is None:
            if telephony_provider_factory is not None:
                active_provider = telephony_provider_factory(tel_rt)
            else:
                auth_id = str(tel_cfg.get("auth_id") or "").strip()
                active_provider = VobizRestClient(
                    VobizClientConfig(
                        auth_id=auth_id,
                        auth_token=tel_rt.api_key,
                        api_base_url=str(
                            tel_cfg.get("api_base_url") or "https://api.vobiz.ai/api/v1"
                        ),
                    )
                )

        bridge = VobizCallSessionBridge(
            call_id=str(resolved_call_id),
            input_endianness=str(tel_cfg.get("pcm_endianness") or "little"),
            output_endianness=str(tel_cfg.get("pcm_endianness") or "little"),
        )
        external_call_uuid: str | None = None
        entered_media_session = False
        cancellation_persisted = False

        try:
            try:
                await registry.register_pending_call(
                    call_id=str(resolved_call_id),
                    bridge=bridge,
                    signing_secret=tel_rt.api_key,
                    attempt_id=attempt_id,
                    public_ws_base_url=(
                        public_ws_base_url
                        or str(tel_cfg.get("public_ws_base_url") or "")
                        or self._public_ws_base_url
                    ),
                )
            except WorkerRouteUnavailableError as exc:
                raise VoiceExecutionError(
                    redact_sensitive_text(str(exc)),
                    retryable=True,
                    failure_category="redis_route_unavailable",
                ) from exc

            webhook_base = (
                public_webhook_base_url
                or str(tel_cfg.get("public_webhook_base_url") or "")
                or self._public_webhook_base_url
            ).rstrip("/")
            if not webhook_base:
                raise PermanentVoiceExecutionError(
                    "Public HTTPS webhook base URL is required for Vobiz callbacks.",
                    failure_category="missing_webhook_base_url",
                )

            logger.info(
                "Dispatching outbound telephony call: campaign_id=%s call_id=%s student_id=%s agent_id=%s provider=%s phone=%s status=dispatching",
                campaign_id,
                resolved_call_id,
                resolved_student_id,
                resolved_agent_id,
                tel_rt.provider_name,
                masked_phone,
            )

            try:
                init_res = await active_provider.initiate_call(
                    from_number=from_number,
                    to_number=destination_phone,
                    answer_url=f"{webhook_base}/api/v1/telephony/vobiz/answer?call_id={resolved_call_id}&attempt_id={attempt_id}",
                    answer_method="POST",
                    ring_url=f"{webhook_base}/api/v1/telephony/vobiz/ring?call_id={resolved_call_id}&attempt_id={attempt_id}",
                    hangup_url=f"{webhook_base}/api/v1/telephony/vobiz/hangup?call_id={resolved_call_id}&attempt_id={attempt_id}",
                )
            except TelephonyPermanentError as exc:
                safe_err = redact_sensitive_text(str(exc))
                async with self._session_factory() as db:
                    row = await db.get(Call, resolved_call_id)
                    if row is not None:
                        row.call_status = "failed"
                        row.ended_at = row.ended_at or _utcnow()
                        row.summary = {**dict(row.summary or {}), "error_message": safe_err, "failure_category": "provider_permanent_error"}
                        await db.commit()
                raise PermanentVoiceExecutionError(
                    safe_err,
                    failure_category="provider_permanent_error",
                ) from exc
            except TelephonyRetryableError as exc:
                safe_err = redact_sensitive_text(str(exc))
                async with self._session_factory() as db:
                    row = await db.get(Call, resolved_call_id)
                    if row is not None:
                        row.call_status = "failed"
                        row.ended_at = row.ended_at or _utcnow()
                        row.summary = {**dict(row.summary or {}), "error_message": safe_err, "failure_category": "provider_retryable_error"}
                        await db.commit()
                raise VoiceExecutionError(
                    safe_err,
                    retryable=True,
                    failure_category="provider_retryable_error",
                ) from exc

            external_call_uuid = init_res.external_call_id
            await registry.bind_external_call_id(
                call_id=str(resolved_call_id),
                external_call_id=external_call_uuid,
            )

            async with self._session_factory() as db:
                row = await db.get(Call, resolved_call_id)
                if row is not None:
                    row.external_call_id = external_call_uuid
                    row.call_status = "initiated"
                    await db.commit()

            attach_state = await registry.wait_for_attachment(
                call_id=str(resolved_call_id),
                timeout_seconds=effective_ring_timeout,
            )
            if attach_state != "attached":
                # Busy / No-Answer / Cancelled / Timeout before media stream attached
                reg_outcome: str | None = None
                get_term_fn = getattr(registry, "get_terminal_outcome", None)
                if callable(get_term_fn):
                    reg_outcome = await get_term_fn(str(resolved_call_id))
                reg_outcome_clean = (reg_outcome or "").strip().lower()
                async with self._session_factory() as db:
                    row = await db.get(Call, resolved_call_id)
                    if row is not None and row.call_status in (
                        "busy",
                        "no_answer",
                        "cancelled",
                        "failed",
                        "timeout",
                    ):
                        final_status = row.call_status
                    elif reg_outcome_clean in (
                        "busy",
                        "no_answer",
                        "cancelled",
                        "failed",
                        "timeout",
                    ):
                        final_status = reg_outcome_clean
                    elif attach_state == "timeout":
                        final_status = "no_answer"
                    else:
                        final_status = "failed"
                    if row is not None and row.call_status in ("pending", "dispatching", "initiated", "ringing"):
                        row.call_status = final_status
                    if row is not None and row.ended_at is None:
                        row.ended_at = _utcnow()
                    await db.commit()
                dur_s = round(max(0.0, time.perf_counter() - started_mono), 3)
                logger.info(
                    "Telephony call did not answer: campaign_id=%s call_id=%s student_id=%s agent_id=%s provider=%s status=%s failure_category=%s duration_s=%.3f",
                    campaign_id,
                    resolved_call_id,
                    resolved_student_id,
                    resolved_agent_id,
                    tel_rt.provider_name,
                    final_status,
                    final_status,
                    dur_s,
                )
                return VoiceExecutionResult(
                    campaign_id=campaign_id,
                    campaign_student_id=campaign_student_id,
                    call_id=resolved_call_id,
                    session_id=active_session_id,
                    runner_rc=1,
                    call_status=final_status,
                    usage_persisted=False,
                    error_message=f"Call did not reach answered media stream ({attach_state}).",
                    call_direction="outbound",
                    provider_name=tel_rt.provider_name,
                    execution_status=final_status,
                    retryable=(final_status in ("busy", "no_answer", "timeout")),
                    failure_category=final_status,
                    duration_seconds=dur_s,
                )

            # Record 'answered' milestone cleanly before execute_call() runs CascadeCallRunner
            async with self._session_factory() as db:
                row = await db.get(Call, resolved_call_id)
                if row is not None and row.call_status in ("pending", "dispatching", "initiated", "ringing"):
                    row.call_status = "answered"
                    if row.started_at is None:
                        row.started_at = _utcnow()
                    await db.commit()

            entered_media_session = True
            result = await self.execute_call(
                campaign_id=campaign_id,
                campaign_student_id=campaign_student_id,
                audio_in=bridge.audio_in,
                audio_out=bridge.audio_out,
                call_id=resolved_call_id,
                session_id=active_session_id,
                stt_client=stt_client,
                tts_client=tts_client,
                llm_router=llm_router,
                stt_factory=stt_factory,
                tts_factory=tts_factory,
                llm_router_factory=llm_router_factory,
            )
            dur_s = round(max(0.0, time.perf_counter() - started_mono), 3)
            logger.info(
                "Telephony call finished: campaign_id=%s call_id=%s student_id=%s agent_id=%s provider=%s status=%s failure_category=%s duration_s=%.3f",
                campaign_id,
                resolved_call_id,
                resolved_student_id,
                resolved_agent_id,
                tel_rt.provider_name,
                result.call_status,
                None if result.call_status == "completed" else result.call_status,
                dur_s,
            )
            return VoiceExecutionResult(
                campaign_id=result.campaign_id,
                campaign_student_id=result.campaign_student_id,
                call_id=result.call_id,
                session_id=result.session_id,
                runner_rc=result.runner_rc,
                call_status=result.call_status,
                usage_persisted=result.usage_persisted,
                persistence_errors=result.persistence_errors,
                error_message=result.error_message,
                call_direction="outbound",
                provider_name=tel_rt.provider_name,
                execution_status=result.call_status,
                retryable=(result.call_status != "completed"),
                failure_category=None if result.call_status == "completed" else result.call_status,
                duration_seconds=dur_s,
            )
        except asyncio.CancelledError:
            if not entered_media_session and not cancellation_persisted:
                cancellation_persisted = True
                try:
                    async with self._session_factory() as db:
                        row = await db.get(Call, resolved_call_id)
                        if row is not None and row.call_status in (
                            "pending",
                            "dispatching",
                            "initiated",
                            "ringing",
                            "answered",
                        ):
                            row.call_status = "cancelled"
                            if row.ended_at is None:
                                row.ended_at = _utcnow()
                            row.summary = {
                                **dict(row.summary or {}),
                                "cancelled": True,
                                "failure_category": "cancelled",
                            }
                            await db.commit()
                except Exception as cancel_db_exc:  # noqa: BLE001
                    logger.warning(
                        "Failed to persist cancelled call status (call_id=%s): %s",
                        resolved_call_id,
                        redact_sensitive_text(f"{type(cancel_db_exc).__name__}: {cancel_db_exc}"),
                    )
            raise
        finally:
            if external_call_uuid and not bridge.closed_event.is_set():
                try:
                    await active_provider.hangup_call(external_call_uuid)
                except Exception:  # noqa: BLE001
                    pass
            await bridge.close()
            await registry.release_call(str(resolved_call_id))
            if owns_provider and callable(getattr(active_provider, "close", None)):
                await active_provider.close()
