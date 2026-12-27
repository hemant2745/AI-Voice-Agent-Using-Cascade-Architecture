"""Bounded asyncio concurrent campaign worker with strict per-session isolation (Stage 4D)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timezone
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
from app.workers.campaign_worker import (
    _ACTIVE_CAMPAIGN_STATUSES,
    _ELIGIBLE_STUDENT_STATUSES,
    SingleCallCampaignWorker,
    WorkerJobOutcome,
    _utcnow,
    dispatch_worker_execution,
    recompute_campaign_counters,
    resolve_terminal_student_status,
)
from app.workers.queue import BackgroundJobQueue, RedisQueueUnavailableError

logger = logging.getLogger("cv_platform_backend.concurrent_worker")


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 3)
    return round(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f), 3)


@dataclass
class ConcurrentWorkerMetrics:
    """Measured runtime and resource metrics collected during concurrent worker execution."""

    max_concurrent_calls: int
    active_calls: int = 0
    peak_active_calls: int = 0
    total_dispatched: int = 0
    total_succeeded: int = 0
    total_failed: int = 0
    total_skipped: int = 0
    total_cancelled: int = 0
    retry_count: int = 0
    lease_renewals: int = 0
    lease_losses: int = 0
    redis_unavailable_events: int = 0
    cleanup_completed_count: int = 0
    cleanup_error_count: int = 0
    provider_request_failures: int = 0
    execution_durations_ms: list[float] = field(default_factory=list)
    event_loop_lag_samples_ms: list[float] = field(default_factory=list)
    queue_depth_latest: int | None = None

    def snapshot(self) -> dict[str, Any]:
        """Return an immutable summary dict of measured metrics."""
        durs = sorted(self.execution_durations_ms)
        lags = sorted(self.event_loop_lag_samples_ms)
        avg_dur = round(sum(durs) / len(durs), 2) if durs else None
        return {
            "max_concurrent_calls": self.max_concurrent_calls,
            "active_calls": self.active_calls,
            "peak_active_calls": self.peak_active_calls,
            "total_dispatched": self.total_dispatched,
            "total_succeeded": self.total_succeeded,
            "total_failed": self.total_failed,
            "total_skipped": self.total_skipped,
            "total_cancelled": self.total_cancelled,
            "retry_count": self.retry_count,
            "lease_renewals": self.lease_renewals,
            "lease_losses": self.lease_losses,
            "redis_unavailable_events": self.redis_unavailable_events,
            "cleanup_completed_count": self.cleanup_completed_count,
            "cleanup_error_count": self.cleanup_error_count,
            "provider_request_failures": self.provider_request_failures,
            "queue_depth_latest": self.queue_depth_latest,
            "avg_execution_duration_ms": avg_dur,
            "p95_execution_duration_ms": _percentile(durs, 95.0),
            "max_execution_duration_ms": round(max(durs), 2) if durs else None,
            "avg_event_loop_lag_ms": round(sum(lags) / len(lags), 3) if lags else None,
            "p95_event_loop_lag_ms": _percentile(lags, 95.0),
            "max_event_loop_lag_ms": round(max(lags), 3) if lags else None,
        }


class ConcurrentCampaignWorker:
    """Bounded asyncio concurrent worker executing independent Cascade sessions safely."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        execution_service: VoiceExecutionService,
        queue: BackgroundJobQueue | None = None,
        worker_id: str | None = None,
        max_concurrent_calls: int = 2,
        max_attempts: int = 2,
        claim_ttl_seconds: int = 300,
        lease_renew_interval_seconds: float | None = None,
        stale_in_progress_seconds: float = 600.0,
        worker_poll_interval_seconds: float = 0.25,
        shutdown_grace_period_seconds: float = 15.0,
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
        self._worker_id = worker_id or f"cworker-{uuid.uuid4().hex[:8]}"
        self._max_concurrent_calls = max(1, int(max_concurrent_calls))
        self._max_attempts = max(1, int(max_attempts))
        self._claim_ttl_seconds = max(10, int(claim_ttl_seconds))
        self._lease_renew_interval_seconds = (
            float(lease_renew_interval_seconds)
            if lease_renew_interval_seconds is not None
            else max(1.0, float(self._claim_ttl_seconds) / 3.0)
        )
        self._stale_in_progress_seconds = max(1.0, float(stale_in_progress_seconds))
        self._worker_poll_interval_seconds = max(0.02, float(worker_poll_interval_seconds))
        self._shutdown_grace_period_seconds = max(0.1, float(shutdown_grace_period_seconds))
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

        # Bounded concurrency controls (no unlimited task creation)
        self._semaphore = asyncio.Semaphore(self._max_concurrent_calls)
        self._active_tasks: set[asyncio.Task[WorkerJobOutcome]] = set()
        self._active_student_ids: set[UUID] = set()
        self._campaign_locks: dict[UUID, asyncio.Lock] = {}
        self.metrics = ConcurrentWorkerMetrics(max_concurrent_calls=self._max_concurrent_calls)

        # Reuse Stage 4C.1 stale-in-progress recovery implementation cleanly
        self._recovery_helper = SingleCallCampaignWorker(
            session_factory=session_factory,
            execution_service=execution_service,
            queue=queue,
            worker_id=self._worker_id,
            max_attempts=self._max_attempts,
            claim_ttl_seconds=self._claim_ttl_seconds,
            stale_in_progress_seconds=self._stale_in_progress_seconds,
            redis_lock_fail_closed=self._redis_lock_fail_closed,
            recover_on_poll=False,
        )

    @property
    def max_concurrent_calls(self) -> int:
        return self._max_concurrent_calls

    def _get_campaign_lock(self, campaign_id: UUID) -> asyncio.Lock:
        lock = self._campaign_locks.get(campaign_id)
        if lock is None:
            lock = asyncio.Lock()
            self._campaign_locks[campaign_id] = lock
        return lock

    async def recover_stale_in_progress_jobs(self) -> int:
        """Delegate stale abandoned `in_progress` recovery safely to Stage 4C.1 logic."""
        return await self._recovery_helper.recover_stale_in_progress_jobs()

    async def _finalize_student_state(
        self,
        *,
        campaign_id: UUID,
        camp_student_id: UUID,
        attempt_num: int,
        succeeded: bool = False,
        retryable: bool = True,
        cancelled_shutdown: bool = False,
        lease_lost: bool = False,
        terminal_status: str | None = None,
    ) -> str | None:
        """Serialize post-call status + Campaign counter updates across concurrent tasks."""
        camp_lock = self._get_campaign_lock(campaign_id)
        async with camp_lock:
            try:
                async with self._session_factory() as db:
                    camp = await db.scalar(
                        select(Campaign).where(Campaign.id == campaign_id).with_for_update()
                    )
                    cs = await db.get(CampaignStudent, camp_student_id)
                    if cs is not None:
                        if lease_lost and cs.status != "in_progress":
                            # Another worker reclaimed or completed this student after lease expiry
                            await recompute_campaign_counters(db, campaign_id)
                            await db.commit()
                            return None
                        if cs.status == "in_progress":
                            if cancelled_shutdown:
                                cs.status = (
                                    "retry_scheduled"
                                    if (camp is not None and camp.status in _ACTIVE_CAMPAIGN_STATUSES)
                                    else "failed"
                                )
                                if attempt_num > 0 and cs.attempt_count >= attempt_num:
                                    cs.attempt_count = max(0, cs.attempt_count - 1)
                            elif lease_lost:
                                # Lease ownership lost before finalization; allow clean retry if allowed
                                cs.status = (
                                    "retry_scheduled"
                                    if (
                                        attempt_num < self._max_attempts
                                        and camp is not None
                                        and camp.status in _ACTIVE_CAMPAIGN_STATUSES
                                    )
                                    else "failed"
                                )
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
                    await recompute_campaign_counters(db, campaign_id)
                    await db.commit()
                return None
            except Exception as db_exc:  # noqa: BLE001
                safe_db_err = redact_sensitive_text(f"{type(db_exc).__name__}: {db_exc}")
                logger.warning(
                    "Concurrent post-call student finalize failed (cs=%s): %s",
                    camp_student_id,
                    safe_db_err,
                )
                return safe_db_err

    async def _pick_batch_candidates(self, limit: int) -> list[tuple[UUID, UUID, UUID | None]]:
        """Pull up to `limit` candidates from Redis queue first, then eligible DB rows."""
        if limit <= 0:
            return []
        picked: list[tuple[UUID, UUID, UUID | None]] = []
        seen_cs: set[UUID] = set(self._active_student_ids)

        if self._queue is not None:
            for _ in range(limit):
                try:
                    job = await self._queue.dequeue_campaign_call()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Redis dequeue_campaign_call failed: %s", type(exc).__name__)
                    if self._redis_lock_fail_closed:
                        self.metrics.redis_unavailable_events += 1
                        raise RedisQueueUnavailableError(
                            f"Redis unavailable during queue pop: {type(exc).__name__}"
                        ) from exc
                    break
                if job is None:
                    break
                try:
                    c_id = UUID(str(job["campaign_id"]))
                    cs_id = UUID(str(job["campaign_student_id"]))
                    raw_call_id = job.get("call_id")
                    call_uuid = UUID(str(raw_call_id)) if raw_call_id else None
                except (KeyError, ValueError, TypeError):
                    logger.warning("Ignoring malformed campaign call job payload.")
                    continue
                picked.append((c_id, cs_id, call_uuid))
                seen_cs.add(cs_id)

        remaining = limit - len(picked)
        if remaining > 0:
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
                )
                if seen_cs:
                    stmt = stmt.where(CampaignStudent.id.notin_(seen_cs))
                stmt = stmt.order_by(
                    Campaign.created_at.asc(), CampaignStudent.created_at.asc()
                ).limit(remaining)
                rows = (await db.scalars(stmt)).all()
                for row in rows:
                    picked.append((row.campaign_id, row.id, None))
        return picked

    async def _execute_claimed_candidate(
        self,
        *,
        campaign_id: UUID,
        camp_student_id: UUID,
        requested_call_id: UUID | None,
        claim_owner: str | None,
        resolved_call_id: UUID,
        attempt_num: int,
    ) -> WorkerJobOutcome:
        """Run one isolated call inside bounded semaphore slot with lease renewal and cleanup."""
        started_mono = time.perf_counter()
        lease_lost = asyncio.Event()
        renew_stop = asyncio.Event()
        renew_task: asyncio.Task[None] | None = None

        async def _lease_heartbeat() -> None:
            interval = max(0.05, self._lease_renew_interval_seconds)
            while not renew_stop.is_set():
                try:
                    await asyncio.wait_for(renew_stop.wait(), timeout=interval)
                    return
                except asyncio.TimeoutError:
                    pass
                if self._queue is None or not claim_owner:
                    continue
                ok = await self._queue.renew_call_claim(
                    str(camp_student_id),
                    worker_id=claim_owner,
                    ttl_seconds=self._claim_ttl_seconds,
                )
                if ok:
                    self.metrics.lease_renewals += 1
                else:
                    self.metrics.lease_losses += 1
                    lease_lost.set()
                    logger.warning(
                        "Lost Redis claim lease during execution (cs=%s, owner=%s).",
                        camp_student_id,
                        claim_owner,
                    )
                    return

        self.metrics.active_calls += 1
        if self.metrics.active_calls > self.metrics.peak_active_calls:
            self.metrics.peak_active_calls = self.metrics.active_calls
        self.metrics.total_dispatched += 1

        try:
            if self._queue is not None and claim_owner and self._lease_renew_interval_seconds > 0:
                renew_task = asyncio.create_task(
                    _lease_heartbeat(),
                    name=f"lease-heartbeat-{camp_student_id}",
                )

            exec_kwargs = (
                dict(self._execution_kwargs_factory(campaign_id, camp_student_id))
                if self._execution_kwargs_factory is not None
                else {}
            )
            result: VoiceExecutionResult = await dispatch_worker_execution(
                execution_service=self._execution_service,
                campaign_id=campaign_id,
                campaign_student_id=camp_student_id,
                call_id=resolved_call_id,
                exec_kwargs=exec_kwargs,
                dispatch_mode=self._dispatch_mode,
                worker_telephony_defaults=self._worker_telephony_defaults,
            )

            succeeded = (
                result.runner_rc == 0
                and result.call_status == "completed"
                and not lease_lost.is_set()
            )
            if not succeeded:
                self.metrics.provider_request_failures += 1

            res_retryable = bool(getattr(result, "retryable", True))
            res_term_status = getattr(result, "execution_status", None) or result.call_status
            db_err = await self._finalize_student_state(
                campaign_id=campaign_id,
                camp_student_id=camp_student_id,
                attempt_num=attempt_num,
                succeeded=succeeded,
                retryable=res_retryable,
                lease_lost=lease_lost.is_set(),
                terminal_status=None if succeeded else res_term_status,
            )
            if db_err is not None or lease_lost.is_set():
                self.metrics.total_failed += 1
                reason = (
                    "Lost Redis claim lease during execution."
                    if lease_lost.is_set()
                    else f"Post-call DB status commit failed: {db_err}"
                )
                return WorkerJobOutcome(
                    action="failed",
                    campaign_id=campaign_id,
                    campaign_student_id=camp_student_id,
                    call_id=result.call_id,
                    execution_result=result,
                    detail=reason,
                )

            if succeeded:
                self.metrics.total_succeeded += 1
            else:
                self.metrics.total_failed += 1
                if res_retryable and attempt_num < self._max_attempts:
                    self.metrics.retry_count += 1
            return WorkerJobOutcome(
                action="executed" if succeeded else "failed",
                campaign_id=campaign_id,
                campaign_student_id=camp_student_id,
                call_id=result.call_id,
                execution_result=result,
                detail=result.error_message,
            )
        except asyncio.CancelledError:
            self.metrics.total_cancelled += 1
            await self._finalize_student_state(
                campaign_id=campaign_id,
                camp_student_id=camp_student_id,
                attempt_num=attempt_num,
                cancelled_shutdown=True,
            )
            raise
        except PermanentVoiceExecutionError as exc:
            self.metrics.total_failed += 1
            self.metrics.provider_request_failures += 1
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
            self.metrics.total_failed += 1
            self.metrics.provider_request_failures += 1
            safe_detail = redact_sensitive_text(str(exc))
            retryable = bool(getattr(exc, "retryable", True))
            if retryable and attempt_num < self._max_attempts:
                self.metrics.retry_count += 1
            await self._finalize_student_state(
                campaign_id=campaign_id,
                camp_student_id=camp_student_id,
                attempt_num=attempt_num,
                succeeded=False,
                retryable=retryable,
            )
            return WorkerJobOutcome(
                action="failed",
                campaign_id=campaign_id,
                campaign_student_id=camp_student_id,
                call_id=resolved_call_id,
                detail=safe_detail,
            )
        except Exception as exc:  # noqa: BLE001
            self.metrics.total_failed += 1
            self.metrics.provider_request_failures += 1
            safe_detail = redact_sensitive_text(f"{type(exc).__name__}: {exc}")
            if attempt_num < self._max_attempts:
                self.metrics.retry_count += 1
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
            try:
                renew_stop.set()
                if renew_task is not None and not renew_task.done():
                    renew_task.cancel()
                if renew_task is not None:
                    await asyncio.gather(renew_task, return_exceptions=True)
                if self._queue is not None and claim_owner:
                    await self._queue.release_call_claim(
                        str(camp_student_id), worker_id=claim_owner
                    )
                self.metrics.cleanup_completed_count += 1
            except Exception:  # noqa: BLE001
                self.metrics.cleanup_error_count += 1
            finally:
                self.metrics.execution_durations_ms.append(
                    round((time.perf_counter() - started_mono) * 1000.0, 2)
                )
                self.metrics.active_calls = max(0, self.metrics.active_calls - 1)
                self._active_student_ids.discard(camp_student_id)
                self._semaphore.release()

    async def _try_claim_and_dispatch(
        self,
        *,
        campaign_id: UUID,
        camp_student_id: UUID,
        requested_call_id: UUID | None,
    ) -> tuple[asyncio.Task[WorkerJobOutcome] | None, WorkerJobOutcome | None]:
        """Claim Redis + PostgreSQL locks and spawn one bounded call task."""
        await self._semaphore.acquire()
        claim_owner = f"{self._worker_id}:{uuid.uuid4().hex[:12]}"
        self._active_student_ids.add(camp_student_id)

        try:
            if self._queue is not None:
                try:
                    locked = await self._queue.acquire_call_claim(
                        str(camp_student_id),
                        worker_id=claim_owner,
                        ttl_seconds=self._claim_ttl_seconds,
                        fail_closed=self._redis_lock_fail_closed,
                    )
                except RedisQueueUnavailableError as exc:
                    self.metrics.redis_unavailable_events += 1
                    self._active_student_ids.discard(camp_student_id)
                    self._semaphore.release()
                    return None, WorkerJobOutcome(
                        action="redis_unavailable",
                        campaign_id=campaign_id,
                        campaign_student_id=camp_student_id,
                        detail=str(exc),
                    )
                if not locked:
                    self.metrics.total_skipped += 1
                    self._active_student_ids.discard(camp_student_id)
                    self._semaphore.release()
                    return None, WorkerJobOutcome(
                        action="skipped_duplicate",
                        campaign_id=campaign_id,
                        campaign_student_id=camp_student_id,
                        detail="Already claimed by active worker lock.",
                    )

            resolved_call_id: UUID | None = requested_call_id
            attempt_num = 1
            claimed_ok = False
            try:
                async with self._get_campaign_lock(campaign_id):
                    async with self._session_factory() as db:
                        camp = await db.scalar(
                            select(Campaign).where(Campaign.id == campaign_id).with_for_update()
                        )
                        if camp is None:
                            self.metrics.total_skipped += 1
                            return None, WorkerJobOutcome(
                                action="skipped_ineligible",
                                campaign_id=campaign_id,
                                campaign_student_id=camp_student_id,
                                detail="Campaign status is 'missing'.",
                            )
                        if camp.status == "completed":
                            existing_cs = await db.get(CampaignStudent, camp_student_id)
                            if existing_cs is not None and existing_cs.status in ("completed", "in_progress"):
                                self.metrics.total_skipped += 1
                                return None, WorkerJobOutcome(
                                    action="skipped_duplicate",
                                    campaign_id=campaign_id,
                                    campaign_student_id=camp_student_id,
                                    detail=f"CampaignStudent already '{existing_cs.status}'.",
                                )
                        if camp.status not in _ACTIVE_CAMPAIGN_STATUSES:
                            self.metrics.total_skipped += 1
                            return None, WorkerJobOutcome(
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
                                self.metrics.total_skipped += 1
                                return None, WorkerJobOutcome(
                                    action="skipped_ineligible",
                                    campaign_id=campaign_id,
                                    campaign_student_id=camp_student_id,
                                    detail="Campaign scheduled time not yet reached.",
                                )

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
                            .execution_options(synchronize_session=False)
                        )
                        claim_res = await db.execute(claim_stmt)
                        if getattr(claim_res, "rowcount", 0) != 1:
                            await db.rollback()
                            self.metrics.total_skipped += 1
                            return None, WorkerJobOutcome(
                                action="skipped_duplicate",
                                campaign_id=campaign_id,
                                campaign_student_id=camp_student_id,
                                detail="CampaignStudent already claimed or completed.",
                            )

                        if camp.status == "queued":
                            camp.status = "running"

                        claimed_cs = await db.get(CampaignStudent, camp_student_id)
                        attempt_num = claimed_cs.attempt_count if claimed_cs is not None else 1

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
                        claimed_ok = True
            finally:
                if not claimed_ok:
                    if self._queue is not None:
                        await self._queue.release_call_claim(
                            str(camp_student_id), worker_id=claim_owner
                        )
                    self._active_student_ids.discard(camp_student_id)
                    self._semaphore.release()

            assert resolved_call_id is not None
            task = asyncio.create_task(
                self._execute_claimed_candidate(
                    campaign_id=campaign_id,
                    camp_student_id=camp_student_id,
                    requested_call_id=requested_call_id,
                    claim_owner=claim_owner if self._queue is not None else None,
                    resolved_call_id=resolved_call_id,
                    attempt_num=attempt_num,
                ),
                name=f"concurrent-call-{camp_student_id}",
            )
            self._active_tasks.add(task)
            task.add_done_callback(self._active_tasks.discard)
            return task, None
        except Exception as exc:  # noqa: BLE001
            self.metrics.total_failed += 1
            if self._queue is not None:
                await self._queue.release_call_claim(
                    str(camp_student_id), worker_id=claim_owner
                )
            self._active_student_ids.discard(camp_student_id)
            if not self._semaphore.locked():
                pass
            else:
                with contextlib.suppress(ValueError):
                    self._semaphore.release()
            return None, WorkerJobOutcome(
                action="failed",
                campaign_id=campaign_id,
                campaign_student_id=camp_student_id,
                detail=redact_sensitive_text(f"{type(exc).__name__}: {exc}"),
            )

    async def _sample_loop_lag(self, stop_flag: asyncio.Event) -> None:
        interval = 0.02
        while not stop_flag.is_set():
            expected = time.perf_counter() + interval
            await asyncio.sleep(interval)
            lag_ms = max(0.0, (time.perf_counter() - expected) * 1000.0)
            self.metrics.event_loop_lag_samples_ms.append(round(lag_ms, 3))

    async def _collect_done_tasks(
        self,
        tasks: set[asyncio.Task[WorkerJobOutcome]],
        *,
        outcomes: list[WorkerJobOutcome],
        timeout: float | None = None,
    ) -> None:
        if not tasks:
            return
        done, _pending = await asyncio.wait(
            tasks,
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for t in done:
            tasks.discard(t)
            try:
                res = await t
                outcomes.append(res)
            except asyncio.CancelledError:
                outcomes.append(WorkerJobOutcome(action="failed", detail="Task cancelled"))
            except Exception as exc:  # noqa: BLE001
                outcomes.append(
                    WorkerJobOutcome(
                        action="failed",
                        detail=redact_sensitive_text(f"{type(exc).__name__}: {exc}"),
                    )
                )

    async def run_until_idle(self, *, max_jobs: int = 500) -> list[WorkerJobOutcome]:
        """Drain eligible jobs with bounded concurrency up to `max_concurrent_calls`."""
        outcomes: list[WorkerJobOutcome] = []
        lag_stop = asyncio.Event()
        lag_task = asyncio.create_task(self._sample_loop_lag(lag_stop), name="loop-lag-sampler")
        in_flight: set[asyncio.Task[WorkerJobOutcome]] = set()
        dispatched = 0

        try:
            if self._recover_on_poll:
                with contextlib.suppress(Exception):
                    await self.recover_stale_in_progress_jobs()

            while dispatched < max_jobs or in_flight:
                if self._queue is not None:
                    with contextlib.suppress(Exception):
                        self.metrics.queue_depth_latest = await self._queue.call_queue_depth()

                free_slots = self._max_concurrent_calls - len(in_flight)
                if free_slots > 0 and dispatched < max_jobs:
                    try:
                        candidates = await self._pick_batch_candidates(
                            min(free_slots, max_jobs - dispatched)
                        )
                    except RedisQueueUnavailableError as exc:
                        outcomes.append(WorkerJobOutcome(action="redis_unavailable", detail=str(exc)))
                        if not in_flight:
                            break
                        candidates = []

                    spawned_any = False
                    for camp_id, cs_id, call_id in candidates:
                        dispatched += 1
                        task, imm_outcome = await self._try_claim_and_dispatch(
                            campaign_id=camp_id,
                            camp_student_id=cs_id,
                            requested_call_id=call_id,
                        )
                        if task is not None:
                            in_flight.add(task)
                            spawned_any = True
                        elif imm_outcome is not None:
                            outcomes.append(imm_outcome)
                        if dispatched >= max_jobs:
                            break

                    if not in_flight and not spawned_any and not candidates:
                        break
                    if not in_flight and not spawned_any and candidates:
                        continue

                if in_flight:
                    await self._collect_done_tasks(in_flight, outcomes=outcomes, timeout=0.05)
                elif dispatched >= max_jobs:
                    break
        finally:
            lag_stop.set()
            lag_task.cancel()
            await asyncio.gather(lag_task, return_exceptions=True)
            if in_flight:
                for t in in_flight:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*in_flight, return_exceptions=True)
        return outcomes

    async def run_loop(
        self,
        stop_event: asyncio.Event,
    ) -> list[WorkerJobOutcome]:
        """Continuous bounded concurrent polling loop with backoff and graceful shutdown."""
        outcomes: list[WorkerJobOutcome] = []
        lag_stop = asyncio.Event()
        lag_task = asyncio.create_task(self._sample_loop_lag(lag_stop), name="loop-lag-sampler")
        in_flight: set[asyncio.Task[WorkerJobOutcome]] = set()
        consecutive_poll_errors = 0

        try:
            while not stop_event.is_set():
                iteration_error = False

                if self._recover_on_poll:
                    try:
                        await self.recover_stale_in_progress_jobs()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        iteration_error = True
                        logger.warning(
                            "Concurrent worker stale recovery failed during poll: %s",
                            redact_sensitive_text(f"{type(exc).__name__}: {exc}"),
                        )

                free_slots = self._max_concurrent_calls - len(in_flight)
                if free_slots > 0 and not stop_event.is_set():
                    try:
                        candidates = await self._pick_batch_candidates(free_slots)
                    except asyncio.CancelledError:
                        raise
                    except RedisQueueUnavailableError as exc:
                        outcomes.append(WorkerJobOutcome(action="redis_unavailable", detail=str(exc)))
                        candidates = []
                        iteration_error = True
                        logger.warning(
                            "Concurrent worker Redis poll failed: %s",
                            redact_sensitive_text(f"{type(exc).__name__}: {exc}"),
                        )
                    except Exception as exc:  # noqa: BLE001
                        safe_err = redact_sensitive_text(f"{type(exc).__name__}: {exc}")
                        outcomes.append(WorkerJobOutcome(action="failed", detail=safe_err))
                        candidates = []
                        iteration_error = True
                        logger.warning("Concurrent worker DB/poll failed: %s", safe_err)

                    for camp_id, cs_id, call_id in candidates:
                        if stop_event.is_set():
                            break
                        try:
                            task, imm_outcome = await self._try_claim_and_dispatch(
                                campaign_id=camp_id,
                                camp_student_id=cs_id,
                                requested_call_id=call_id,
                            )
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:  # noqa: BLE001
                            safe_err = redact_sensitive_text(f"{type(exc).__name__}: {exc}")
                            outcomes.append(WorkerJobOutcome(action="failed", detail=safe_err))
                            iteration_error = True
                            logger.warning("Concurrent worker dispatch error: %s", safe_err)
                            continue

                        if task is not None:
                            in_flight.add(task)
                        elif imm_outcome is not None:
                            outcomes.append(imm_outcome)
                            if imm_outcome.action in ("redis_unavailable", "failed"):
                                iteration_error = True

                if in_flight:
                    await self._collect_done_tasks(
                        in_flight,
                        outcomes=outcomes,
                        timeout=self._worker_poll_interval_seconds,
                    )

                if iteration_error:
                    consecutive_poll_errors += 1
                    base_backoff = max(self._worker_poll_interval_seconds, 0.5)
                    backoff_s = min(30.0, base_backoff * (2 ** min(consecutive_poll_errors - 1, 6)))
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=backoff_s)
                    except asyncio.TimeoutError:
                        continue
                else:
                    consecutive_poll_errors = 0
                    if not in_flight:
                        try:
                            await asyncio.wait_for(
                                stop_event.wait(),
                                timeout=self._worker_poll_interval_seconds,
                            )
                        except asyncio.TimeoutError:
                            continue

            # Graceful shutdown: give active calls up to grace period, then cancel cleanly
            if in_flight:
                done, pending = await asyncio.wait(
                    in_flight, timeout=self._shutdown_grace_period_seconds
                )
                for t in done:
                    in_flight.discard(t)
                    with contextlib.suppress(Exception, asyncio.CancelledError):
                        outcomes.append(await t)
                if pending:
                    for t in pending:
                        t.cancel()
                    cancelled_res = await asyncio.gather(*pending, return_exceptions=True)
                    in_flight.clear()
                    for item in cancelled_res:
                        if isinstance(item, WorkerJobOutcome):
                            outcomes.append(item)
                        else:
                            outcomes.append(
                                WorkerJobOutcome(
                                    action="failed",
                                    detail=f"Shutdown cancelled: {type(item).__name__}",
                                )
                            )
        finally:
            lag_stop.set()
            lag_task.cancel()
            await asyncio.gather(lag_task, return_exceptions=True)
            if in_flight:
                for t in in_flight:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*in_flight, return_exceptions=True)
        return outcomes
