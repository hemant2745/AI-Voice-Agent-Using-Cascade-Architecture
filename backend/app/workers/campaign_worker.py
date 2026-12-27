"""Stage 4C sequential single-worker campaign call processor."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.security import redact_sensitive_text
from app.models.entities import Call, Campaign, CampaignStudent
from app.services.voice_execution import (
    PermanentVoiceExecutionError,
    VoiceExecutionError,
    VoiceExecutionResult,
    VoiceExecutionService,
)
from app.workers.queue import BackgroundJobQueue, RedisQueueUnavailableError

logger = logging.getLogger("cv_platform_backend.campaign_worker")

_ACTIVE_CAMPAIGN_STATUSES = ("queued", "running")
_ELIGIBLE_STUDENT_STATUSES = ("pending", "retry_scheduled")
_NON_COMPLETED_TERMINAL_STUDENT_STATUSES = frozenset(
    {
        "failed",
        "compliance_blocked",
        "telephony_disabled",
        "busy",
        "no_answer",
        "cancelled",
        "timeout",
    }
)
_DISTINCT_TERMINAL_OUTCOME_STATUSES = frozenset(
    {"compliance_blocked", "telephony_disabled", "busy", "no_answer", "cancelled"}
)
_SYNTHETIC_AUDIO_OVERRIDE_KEYS = frozenset(
    {"audio_in", "audio_out", "audio_in_factory", "audio_out_factory"}
)
_TELEPHONY_CALL_KWARG_KEYS = frozenset(
    {
        "telephony_provider",
        "telephony_provider_factory",
        "telephony_registry",
        "public_webhook_base_url",
        "public_ws_base_url",
        "ring_timeout_seconds",
        "session_id",
        "stt_client",
        "tts_client",
        "llm_router",
        "stt_factory",
        "tts_factory",
        "llm_router_factory",
    }
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def resolve_terminal_student_status(
    *,
    terminal_status: str | None,
    retryable: bool,
) -> str:
    """Resolve non-success terminal CampaignStudent status without conflating rejections."""
    cleaned = (terminal_status or "").strip().lower()
    if cleaned in ("compliance_blocked", "telephony_disabled"):
        return cleaned
    if not retryable and cleaned in ("cancelled",):
        return cleaned
    if cleaned in _DISTINCT_TERMINAL_OUTCOME_STATUSES:
        return cleaned
    return "failed"


async def dispatch_worker_execution(
    *,
    execution_service: VoiceExecutionService,
    campaign_id: UUID,
    campaign_student_id: UUID,
    call_id: UUID,
    exec_kwargs: dict[str, Any],
    dispatch_mode: str = "auto",
    worker_telephony_defaults: dict[str, Any] | None = None,
) -> VoiceExecutionResult:
    """Route a claimed worker call to either `execute_telephony_call` or synthetic `execute_call`."""
    has_synthetic_override = any(k in exec_kwargs for k in _SYNTHETIC_AUDIO_OVERRIDE_KEYS)
    defaults = {k: v for k, v in (worker_telephony_defaults or {}).items() if v is not None and v != ""}
    has_worker_tel = any(
        k in defaults for k in ("telephony_provider", "telephony_provider_factory")
    )
    has_call_tel = any(
        k in exec_kwargs for k in ("telephony_provider", "telephony_provider_factory")
    )
    mode = (dispatch_mode or "auto").strip().lower()

    if has_synthetic_override:
        use_telephony = False
    elif mode == "synthetic":
        use_telephony = False
    elif mode == "telephony" or has_worker_tel or has_call_tel:
        use_telephony = True
    else:
        use_telephony = bool(
            await execution_service.has_telephony_profile_in_snapshot(campaign_id)
            or getattr(execution_service, "telephony_enabled", False)
        )

    if not use_telephony:
        return await execution_service.execute_call(
            campaign_id=campaign_id,
            campaign_student_id=campaign_student_id,
            call_id=call_id,
            **exec_kwargs,
        )

    merged: dict[str, Any] = dict(defaults)
    for k, v in exec_kwargs.items():
        if k in _TELEPHONY_CALL_KWARG_KEYS and v is not None:
            merged[k] = v
    return await execution_service.execute_telephony_call(
        campaign_id=campaign_id,
        campaign_student_id=campaign_student_id,
        call_id=call_id,
        **merged,
    )


@dataclass(frozen=True)
class WorkerJobOutcome:
    """Outcome for one worker iteration (idle, skipped, redis_unavailable, or executed)."""

    action: str  # "idle" | "skipped_duplicate" | "skipped_ineligible" | "redis_unavailable" | "executed" | "failed"
    campaign_id: UUID | None = None
    campaign_student_id: UUID | None = None
    call_id: UUID | None = None
    execution_result: VoiceExecutionResult | None = None
    detail: str | None = None


async def recompute_campaign_counters(db: AsyncSession, campaign_id: UUID) -> None:
    """Recompute Campaign counters transactionally using a row lock when supported."""
    camp = await db.scalar(
        select(Campaign).where(Campaign.id == campaign_id).with_for_update()
    )
    if camp is None:
        return
    rows = (
        await db.scalars(
            select(CampaignStudent).where(CampaignStudent.campaign_id == campaign_id)
        )
    ).all()
    completed = sum(1 for r in rows if r.status == "completed")
    failed = sum(1 for r in rows if r.status in _NON_COMPLETED_TERMINAL_STUDENT_STATUSES)
    pending = sum(
        1 for r in rows if r.status in ("pending", "retry_scheduled", "in_progress")
    )
    telephony_disabled_count = sum(1 for r in rows if r.status == "telephony_disabled")
    camp.completed_calls = completed
    camp.failed_calls = failed
    camp.pending_calls = pending
    if pending == 0 and camp.status in _ACTIVE_CAMPAIGN_STATUSES:
        if telephony_disabled_count > 0:
            camp.status = "paused"
        else:
            camp.status = "completed"


class SingleCallCampaignWorker:
    """Conservative single-call sequential worker (Stage 4C.1 hardened; zero concurrency)."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        execution_service: VoiceExecutionService,
        queue: BackgroundJobQueue | None = None,
        worker_id: str | None = None,
        max_attempts: int = 2,
        claim_ttl_seconds: int = 300,
        stale_in_progress_seconds: float = 600.0,
        redis_lock_fail_closed: bool = True,
        recover_on_poll: bool = True,
        execution_kwargs_factory: Callable[[UUID, UUID], dict[str, Any]] | None = None,
        dispatch_mode: str = "auto",
        telephony_provider: Any | None = None,
        telephony_provider_factory: Callable[[Any], Any] | None = None,
        telephony_registry: Any | None = None,
        public_webhook_base_url: str = "",
        public_ws_base_url: str = "",
        ring_timeout_seconds: float | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._execution_service = execution_service
        self._queue = queue
        self._worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
        self._max_attempts = max(1, int(max_attempts))
        self._claim_ttl_seconds = max(10, int(claim_ttl_seconds))
        self._stale_in_progress_seconds = max(1.0, float(stale_in_progress_seconds))
        self._redis_lock_fail_closed = bool(redis_lock_fail_closed)
        self._recover_on_poll = bool(recover_on_poll)
        self._execution_kwargs_factory = execution_kwargs_factory
        self._dispatch_mode = dispatch_mode
        self._worker_telephony_defaults = {
            "telephony_provider": telephony_provider,
            "telephony_provider_factory": telephony_provider_factory,
            "telephony_registry": telephony_registry,
            "public_webhook_base_url": public_webhook_base_url,
            "public_ws_base_url": public_ws_base_url,
            "ring_timeout_seconds": ring_timeout_seconds,
        }

    async def recover_stale_in_progress_jobs(self) -> int:
        """Reclaim abandoned `in_progress` students whose execution lease has expired."""
        cutoff = _utcnow() - timedelta(seconds=self._stale_in_progress_seconds)
        recovered = 0
        async with self._session_factory() as db:
            stale_rows = (
                await db.scalars(
                    select(CampaignStudent)
                    .where(
                        CampaignStudent.status == "in_progress",
                        (CampaignStudent.last_attempt_at.is_(None))
                        | (CampaignStudent.last_attempt_at <= cutoff),
                    )
                    .order_by(CampaignStudent.last_attempt_at.asc(), CampaignStudent.created_at.asc())
                )
            ).all()

            touched_campaigns: set[UUID] = set()
            for cs in stale_rows:
                # Never steal a live worker's job if a Redis claim lock still exists
                if self._queue is not None:
                    try:
                        if await self._queue.has_active_call_claim(str(cs.id)):
                            continue
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Skipping stale recovery for %s while Redis health is unknown: %s",
                            cs.id,
                            type(exc).__name__,
                        )
                        if self._redis_lock_fail_closed:
                            continue

                latest_call = await db.scalar(
                    select(Call)
                    .where(Call.campaign_student_id == cs.id)
                    .order_by(Call.created_at.desc())
                    .limit(1)
                )
                camp = await db.get(Campaign, cs.campaign_id)
                call_already_completed = (
                    latest_call is not None
                    and latest_call.call_status == "completed"
                    and isinstance(latest_call.summary, dict)
                    and latest_call.summary.get("finalized") is True
                )
                call_status_lower = (
                    (latest_call.call_status or "").strip().lower()
                    if latest_call is not None
                    else ""
                )
                if call_already_completed:
                    target_status = "completed"
                elif call_status_lower in ("compliance_blocked", "telephony_disabled"):
                    target_status = call_status_lower
                elif (
                    cs.attempt_count < self._max_attempts
                    and camp is not None
                    and camp.status in _ACTIVE_CAMPAIGN_STATUSES
                ):
                    target_status = "retry_scheduled"
                elif call_status_lower in _DISTINCT_TERMINAL_OUTCOME_STATUSES:
                    target_status = call_status_lower
                else:
                    target_status = "failed"
                upd = (
                    update(CampaignStudent)
                    .where(
                        CampaignStudent.id == cs.id,
                        CampaignStudent.status == "in_progress",
                        (CampaignStudent.last_attempt_at.is_(None))
                        | (CampaignStudent.last_attempt_at <= cutoff),
                    )
                    .values(status=target_status)
                    .execution_options(synchronize_session=False)
                )
                res = await db.execute(upd)
                if getattr(res, "rowcount", 0) != 1:
                    continue

                if latest_call is not None and latest_call.call_status in (
                    "pending",
                    "dispatching",
                    "initiated",
                    "ringing",
                    "answered",
                    "in_progress",
                ):
                    prev_call_status = latest_call.call_status
                    latest_call.call_status = "incomplete"
                    if latest_call.ended_at is None:
                        latest_call.ended_at = _utcnow()
                    summary_map = dict(latest_call.summary or {})
                    summary_map["recovery_reason"] = "stale_in_progress_reclaimed"
                    summary_map["recovered_at"] = _utcnow().isoformat()
                    summary_map["recovered_from_call_status"] = prev_call_status
                    latest_call.summary = summary_map

                recovered += 1
                touched_campaigns.add(cs.campaign_id)

            for cid in touched_campaigns:
                await self._recompute_campaign_counters(db, cid)
            if recovered > 0:
                await db.commit()
        return recovered

    async def _pick_next_candidate(self) -> tuple[UUID, UUID, UUID | None] | None:
        """Pop from Redis call queue if present, otherwise query PostgreSQL for next eligible row."""
        if self._queue is not None:
            try:
                job = await self._queue.dequeue_campaign_call()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Redis dequeue_campaign_call failed: %s", type(exc).__name__)
                if self._redis_lock_fail_closed:
                    raise RedisQueueUnavailableError(
                        f"Redis unavailable during queue pop: {type(exc).__name__}"
                    ) from exc
                job = None
            if job is not None:
                try:
                    c_id = UUID(str(job["campaign_id"]))
                    cs_id = UUID(str(job["campaign_student_id"]))
                    raw_call_id = job.get("call_id")
                    call_uuid = UUID(str(raw_call_id)) if raw_call_id else None
                    return c_id, cs_id, call_uuid
                except (KeyError, ValueError, TypeError):
                    logger.warning("Ignoring malformed campaign call job payload.")

        now = _utcnow()
        async with self._session_factory() as db:
            stmt = (
                select(CampaignStudent)
                .join(Campaign, Campaign.id == CampaignStudent.campaign_id)
                .where(
                    Campaign.status.in_(_ACTIVE_CAMPAIGN_STATUSES),
                    (Campaign.scheduled_at.is_(None)) | (Campaign.scheduled_at <= now),
                    CampaignStudent.status.in_(_ELIGIBLE_STUDENT_STATUSES),
                )
                .order_by(Campaign.created_at.asc(), CampaignStudent.created_at.asc())
                .limit(1)
            )
            cs = await db.scalar(stmt)
            if cs is None:
                return None
            return cs.campaign_id, cs.id, None

    async def _recompute_campaign_counters(self, db: AsyncSession, campaign_id: UUID) -> None:
        await recompute_campaign_counters(db, campaign_id)

    async def _finalize_student_state(
        self,
        *,
        campaign_id: UUID,
        camp_student_id: UUID,
        attempt_num: int,
        succeeded: bool = False,
        retryable: bool = True,
        cancelled_shutdown: bool = False,
        terminal_status: str | None = None,
    ) -> str | None:
        """Persist post-call CampaignStudent status & counters safely without crashing worker."""
        try:
            async with self._session_factory() as db:
                camp = await db.scalar(
                    select(Campaign).where(Campaign.id == campaign_id).with_for_update()
                )
                cs = await db.get(CampaignStudent, camp_student_id)
                if cs is not None and cs.status == "in_progress":
                    if cancelled_shutdown:
                        cs.status = (
                            "retry_scheduled"
                            if (camp is not None and camp.status in _ACTIVE_CAMPAIGN_STATUSES)
                            else "failed"
                        )
                        if attempt_num > 0 and cs.attempt_count >= attempt_num:
                            cs.attempt_count = max(0, cs.attempt_count - 1)
                    elif succeeded:
                        cs.status = "completed"
                    elif (terminal_status or "").strip().lower() in (
                        "compliance_blocked",
                        "telephony_disabled",
                    ):
                        cs.status = (terminal_status or "").strip().lower()
                    elif (
                        retryable
                        and attempt_num < self._max_attempts
                        and camp is not None
                        and camp.status in _ACTIVE_CAMPAIGN_STATUSES
                    ):
                        cs.status = "retry_scheduled"
                    else:
                        cs.status = resolve_terminal_student_status(
                            terminal_status=terminal_status,
                            retryable=retryable,
                        )
                    await db.flush()
                await self._recompute_campaign_counters(db, campaign_id)
                await db.commit()
            return None
        except Exception as db_exc:  # noqa: BLE001
            safe_db_err = redact_sensitive_text(f"{type(db_exc).__name__}: {db_exc}")
            logger.warning(
                "Post-call student state finalization failed (campaign_student=%s): %s",
                camp_student_id,
                safe_db_err,
            )
            return safe_db_err

    async def process_next_job(self) -> WorkerJobOutcome:
        """Claim and execute at most one eligible campaign call sequentially."""
        if self._recover_on_poll:
            try:
                await self.recover_stale_in_progress_jobs()
            except Exception as rec_exc:  # noqa: BLE001
                logger.warning("Stale job recovery check failed: %s", type(rec_exc).__name__)

        try:
            candidate = await self._pick_next_candidate()
        except RedisQueueUnavailableError as exc:
            return WorkerJobOutcome(action="redis_unavailable", detail=str(exc))

        if candidate is None:
            return WorkerJobOutcome(action="idle")

        campaign_id, camp_student_id, requested_call_id = candidate
        claim_owner = f"{self._worker_id}:{uuid.uuid4().hex[:12]}"

        # Owner-safe Redis lock protects against duplicate queue delivery before DB claim
        if self._queue is not None:
            try:
                locked = await self._queue.acquire_call_claim(
                    str(camp_student_id),
                    worker_id=claim_owner,
                    ttl_seconds=self._claim_ttl_seconds,
                    fail_closed=self._redis_lock_fail_closed,
                )
            except RedisQueueUnavailableError as exc:
                return WorkerJobOutcome(
                    action="redis_unavailable",
                    campaign_id=campaign_id,
                    campaign_student_id=camp_student_id,
                    detail=str(exc),
                )
            if not locked:
                return WorkerJobOutcome(
                    action="skipped_duplicate",
                    campaign_id=campaign_id,
                    campaign_student_id=camp_student_id,
                    detail="Already claimed by active worker lock.",
                )

        resolved_call_id: UUID | None = requested_call_id
        attempt_num = 1
        try:
            async with self._session_factory() as db:
                camp = await db.get(Campaign, campaign_id)
                if camp is None:
                    return WorkerJobOutcome(
                        action="skipped_ineligible",
                        campaign_id=campaign_id,
                        campaign_student_id=camp_student_id,
                        detail="Campaign status is 'missing'.",
                    )
                if camp.status == "completed":
                    existing_cs = await db.get(CampaignStudent, camp_student_id)
                    if existing_cs is not None and existing_cs.status in ("completed", "in_progress"):
                        return WorkerJobOutcome(
                            action="skipped_duplicate",
                            campaign_id=campaign_id,
                            campaign_student_id=camp_student_id,
                            detail=f"CampaignStudent already '{existing_cs.status}'.",
                        )
                if camp.status not in _ACTIVE_CAMPAIGN_STATUSES:
                    return WorkerJobOutcome(
                        action="skipped_ineligible",
                        campaign_id=campaign_id,
                        campaign_student_id=camp_student_id,
                        detail=f"Campaign status is '{camp.status}'.",
                    )

                now = _utcnow()
                if camp.scheduled_at is not None:
                    sched = (
                        camp.scheduled_at
                        if camp.scheduled_at.tzinfo is not None
                        else camp.scheduled_at.replace(tzinfo=timezone.utc)
                    )
                    if sched > now:
                        return WorkerJobOutcome(
                            action="skipped_ineligible",
                            campaign_id=campaign_id,
                            campaign_student_id=camp_student_id,
                            detail="Campaign scheduled time not yet reached.",
                        )

                # Atomic conditional DB claim prevents duplicate execution across retries/redeliveries
                claim_stmt = (
                    update(CampaignStudent)
                    .where(
                        CampaignStudent.id == camp_student_id,
                        CampaignStudent.campaign_id == campaign_id,
                        CampaignStudent.status.in_(_ELIGIBLE_STUDENT_STATUSES),
                    )
                    .values(
                        status="in_progress",
                        attempt_count=CampaignStudent.attempt_count + 1,
                        last_attempt_at=now,
                    )
                )
                claim_res = await db.execute(claim_stmt)
                if getattr(claim_res, "rowcount", 0) != 1:
                    await db.rollback()
                    return WorkerJobOutcome(
                        action="skipped_duplicate",
                        campaign_id=campaign_id,
                        campaign_student_id=camp_student_id,
                        detail="CampaignStudent already claimed or completed.",
                    )

                if camp.status == "queued":
                    camp.status = "running"

                claimed_cs = await db.get(CampaignStudent, camp_student_id)
                attempt_num = claimed_cs.attempt_count if claimed_cs is not None else 1

                # Reuse an existing non-terminal Call record for this CampaignStudent on retry
                if resolved_call_id is None:
                    existing_call = await db.scalar(
                        select(Call)
                        .where(Call.campaign_student_id == camp_student_id)
                        .order_by(Call.created_at.desc())
                        .limit(1)
                    )
                    if existing_call is not None:
                        resolved_call_id = existing_call.id
                    else:
                        new_call = Call(
                            id=uuid.uuid4(),
                            campaign_id=campaign_id,
                            campaign_student_id=camp_student_id,
                            agent_id=camp.agent_id,
                            student_id=claimed_cs.student_id if claimed_cs else None,
                            call_status="pending",
                            transcript=[],
                            summary={},
                        )
                        db.add(new_call)
                        await db.flush()
                        resolved_call_id = new_call.id

                await db.commit()

            exec_kwargs = (
                dict(self._execution_kwargs_factory(campaign_id, camp_student_id))
                if self._execution_kwargs_factory is not None
                else {}
            )
            result = await dispatch_worker_execution(
                execution_service=self._execution_service,
                campaign_id=campaign_id,
                campaign_student_id=camp_student_id,
                call_id=resolved_call_id,
                exec_kwargs=exec_kwargs,
                dispatch_mode=self._dispatch_mode,
                worker_telephony_defaults=self._worker_telephony_defaults,
            )

            succeeded = result.runner_rc == 0 and result.call_status == "completed"
            res_retryable = bool(getattr(result, "retryable", True))
            res_term_status = getattr(result, "execution_status", None) or result.call_status
            db_err = await self._finalize_student_state(
                campaign_id=campaign_id,
                camp_student_id=camp_student_id,
                attempt_num=attempt_num,
                succeeded=succeeded,
                retryable=res_retryable,
                terminal_status=None if succeeded else res_term_status,
            )
            if db_err is not None:
                return WorkerJobOutcome(
                    action="failed",
                    campaign_id=campaign_id,
                    campaign_student_id=camp_student_id,
                    call_id=result.call_id,
                    execution_result=result,
                    detail=f"Post-call DB status commit failed: {db_err}",
                )

            return WorkerJobOutcome(
                action="executed" if succeeded else "failed",
                campaign_id=campaign_id,
                campaign_student_id=camp_student_id,
                call_id=result.call_id,
                execution_result=result,
                detail=result.error_message,
            )
        except asyncio.CancelledError:
            await self._finalize_student_state(
                campaign_id=campaign_id,
                camp_student_id=camp_student_id,
                attempt_num=attempt_num,
                cancelled_shutdown=True,
            )
            raise
        except PermanentVoiceExecutionError as exc:
            safe_detail = redact_sensitive_text(str(exc))
            await self._finalize_student_state(
                campaign_id=campaign_id,
                camp_student_id=camp_student_id,
                attempt_num=attempt_num,
                succeeded=False,
                retryable=False,
                terminal_status=getattr(exc, "call_status", None),
            )
            return WorkerJobOutcome(
                action="failed",
                campaign_id=campaign_id,
                campaign_student_id=camp_student_id,
                call_id=resolved_call_id,
                detail=safe_detail,
            )
        except VoiceExecutionError as exc:
            safe_detail = redact_sensitive_text(str(exc))
            await self._finalize_student_state(
                campaign_id=campaign_id,
                camp_student_id=camp_student_id,
                attempt_num=attempt_num,
                succeeded=False,
                retryable=bool(getattr(exc, "retryable", True)),
            )
            return WorkerJobOutcome(
                action="failed",
                campaign_id=campaign_id,
                campaign_student_id=camp_student_id,
                call_id=resolved_call_id,
                detail=safe_detail,
            )
        except Exception as exc:  # noqa: BLE001
            safe_detail = redact_sensitive_text(f"{type(exc).__name__}: {exc}")
            await self._finalize_student_state(
                campaign_id=campaign_id,
                camp_student_id=camp_student_id,
                attempt_num=attempt_num,
                succeeded=False,
                retryable=True,
            )
            return WorkerJobOutcome(
                action="failed",
                campaign_id=campaign_id,
                campaign_student_id=camp_student_id,
                call_id=resolved_call_id,
                detail=safe_detail,
            )
        finally:
            if self._queue is not None:
                await self._queue.release_call_claim(
                    str(camp_student_id), worker_id=claim_owner
                )

    async def run_until_idle(self, *, max_jobs: int = 100) -> list[WorkerJobOutcome]:
        """Sequentially drain eligible jobs until idle or `max_jobs` reached."""
        outcomes: list[WorkerJobOutcome] = []
        for _ in range(max_jobs):
            res = await self.process_next_job()
            if res.action in ("idle", "redis_unavailable"):
                if res.action == "redis_unavailable":
                    outcomes.append(res)
                break
            outcomes.append(res)
        return outcomes

    async def run_loop(
        self,
        stop_event: asyncio.Event,
        *,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        """Continuous sequential worker loop with clean cancellation/shutdown."""
        while not stop_event.is_set():
            try:
                outcome = await self.process_next_job()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("Worker loop iteration failed cleanly: %s", type(exc).__name__)
                outcome = WorkerJobOutcome(action="failed", detail=type(exc).__name__)

            if outcome.action in ("idle", "redis_unavailable"):
                try:
                    await asyncio.wait_for(
                        stop_event.wait(), timeout=max(0.05, float(poll_interval_seconds))
                    )
                except asyncio.TimeoutError:
                    continue
