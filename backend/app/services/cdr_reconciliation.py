"""Idempotent post-call CDR reconciliation service (Stage 5 foundation).

Tolerance for dropped/delayed Vobiz webhooks: fetches authoritative CDRs by
`external_call_id`, updates `Call` carrier telemetry idempotently, and persists
`telephony` `UsageRecord` rows without guessing unknown provider rates.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import REPO_ROOT_DIR
from app.core.security import redact_sensitive_text
from app.models.entities import Call, UsageRecord
from app.services.usage_persistence import persist_telephony_usage_record

if str(REPO_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_DIR))

from telephony.base import (  # noqa: E402
    TelephonyCallRecord,
    TelephonyCallStatus,
    TelephonyProvider,
)

logger = logging.getLogger("cv_platform_backend.cdr_reconciliation")

_TERMINAL_CALL_STATUSES = frozenset(
    {
        "completed",
        "failed",
        "incomplete",
        "busy",
        "no_answer",
        "cancelled",
        "timeout",
        "compliance_blocked",
        "telephony_disabled",
    }
)
_NON_TERMINAL_CALL_STATUSES = frozenset(
    {"pending", "dispatching", "initiated", "ringing", "answered", "in_progress"}
)


def _map_cdr_status_for_unfinalized_call(cdr_status: TelephonyCallStatus) -> str | None:
    """Map carrier terminal CDR status onto non-terminal `Call` without claiming AI success."""
    if cdr_status in (
        TelephonyCallStatus.BUSY,
        TelephonyCallStatus.NO_ANSWER,
        TelephonyCallStatus.CANCELLED,
        TelephonyCallStatus.FAILED,
        TelephonyCallStatus.TIMEOUT,
    ):
        return cdr_status.value
    if cdr_status == TelephonyCallStatus.COMPLETED:
        # Carrier hangup (`NORMAL_CLEARING`) alone does NOT prove AI conversation completed.
        return "incomplete"
    return None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _build_telephony_usage_payload(
    cdr: TelephonyCallRecord,
    *,
    configured_rate_per_minute_inr: float | None,
    number_category: str | None,
) -> dict[str, Any]:
    """Normalize CDR pricing/usage fields into a `persist_telephony_usage_record` payload."""
    payload: dict[str, Any] = {
        "provider_name": cdr.provider_name,
        "external_call_id": cdr.external_call_id,
        "call_direction": cdr.direction.value,
        "duration_seconds": cdr.duration_seconds,
        "billable_seconds": cdr.billable_seconds,
        "codec": cdr.codec,
        "mos_score": cdr.mos_score,
        "jitter_ms": cdr.jitter_ms,
        "packet_loss_pct": cdr.packet_loss_pct,
        "number_category": number_category,
        "timestamp": cdr.ended_at or cdr.started_at,
    }
    if (
        cdr.provider_cost is not None
        and (cdr.currency or "").strip().upper() == "INR"
        and cdr.provider_cost >= 0
    ):
        payload["currency"] = "INR"
        if cdr.provider_cost == 0:
            payload["cost_status"] = "unknown"
        else:
            payload["cost_status"] = "calculated"
            payload["estimated_cost_inr"] = float(cdr.provider_cost)
    elif configured_rate_per_minute_inr is not None and configured_rate_per_minute_inr >= 0:
        payload["rate_per_minute_inr"] = float(configured_rate_per_minute_inr)
        payload["currency"] = "INR"
    else:
        payload["cost_status"] = "unknown"
    return payload


@dataclass(frozen=True)
class CdrReconciliationSummary:
    scanned: int
    reconciled: int
    not_found: int
    failed: int


class CdrReconciliationService:
    """Reconciles `Call` rows against provider CDR records on demand."""

    def __init__(
        self,
        *,
        secrets_to_redact: tuple[str, ...] = (),
    ) -> None:
        self._secrets = secrets_to_redact

    async def find_pending_calls(
        self,
        db: AsyncSession,
        *,
        provider_name: str = "vobiz",
        limit: int = 50,
    ) -> list[Call]:
        stmt = (
            select(Call)
            .where(
                Call.telephony_provider == provider_name,
                Call.external_call_id.is_not(None),
                Call.cdr_reconciliation_status.in_(("pending", "failed")),
            )
            .order_by(Call.created_at.asc())
            .limit(max(1, min(200, int(limit))))
        )
        return list((await db.scalars(stmt)).all())

    async def reconcile_call_with_cdr(
        self,
        db: AsyncSession,
        *,
        call_row: Call,
        cdr: TelephonyCallRecord,
        telephony_profile_id: UUID | str | None = None,
        configured_rate_per_minute_inr: float | None = None,
        number_category: str | None = None,
        commit: bool = True,
    ) -> Call:
        """Apply `TelephonyCallRecord` idempotently onto `Call` and persist usage."""
        call_row.call_direction = call_row.call_direction or cdr.direction.value
        call_row.telephony_provider = call_row.telephony_provider or cdr.provider_name
        if cdr.hangup_cause:
            call_row.hangup_cause = cdr.hangup_cause
        if cdr.hangup_source:
            call_row.hangup_source = cdr.hangup_source
        if cdr.recording_url:
            call_row.recording_url = cdr.recording_url
        if cdr.mos_score is not None:
            call_row.mos_score = float(cdr.mos_score)
        if cdr.jitter_ms is not None:
            call_row.jitter_ms = float(cdr.jitter_ms)
        if cdr.packet_loss_pct is not None:
            call_row.packet_loss_pct = float(cdr.packet_loss_pct)
        if cdr.duration_seconds > 0 and (call_row.duration_seconds or 0) <= 0:
            call_row.duration_seconds = int(cdr.duration_seconds)

        summary_map = dict(call_row.summary or {})
        summary_map["cdr"] = {
            "external_call_id": cdr.external_call_id,
            "sip_call_id": cdr.sip_call_id,
            "status": cdr.status.value,
            "hangup_cause": cdr.hangup_cause,
            "hangup_source": cdr.hangup_source,
            "codec": cdr.codec,
            "duration_seconds": cdr.duration_seconds,
            "billable_seconds": cdr.billable_seconds,
            "mos_score": cdr.mos_score,
            "jitter_ms": cdr.jitter_ms,
            "packet_loss_pct": cdr.packet_loss_pct,
        }
        summary_map.pop("cdr_reconciliation_error", None)
        call_row.summary = summary_map

        # Promote non-terminal Call status to terminal without overwriting established outcomes
        # or falsely marking a carrier-ended call as a successful AI conversation.
        if (call_row.call_status or "").strip().lower() in _NON_TERMINAL_CALL_STATUSES:
            mapped_terminal = _map_cdr_status_for_unfinalized_call(cdr.status)
            if mapped_terminal is not None:
                call_row.call_status = mapped_terminal
                if call_row.ended_at is None:
                    call_row.ended_at = cdr.ended_at or _utcnow()

        call_row.cdr_reconciliation_status = "reconciled"
        call_row.cdr_reconciled_at = _utcnow()

        # Respect strict unknown/calculated/known_zero pricing semantics
        telephony_usage = _build_telephony_usage_payload(
            cdr,
            configured_rate_per_minute_inr=configured_rate_per_minute_inr,
            number_category=number_category,
        )

        await persist_telephony_usage_record(
            db,
            telephony_usage=telephony_usage,
            call_id=call_row.id,
            campaign_id=call_row.campaign_id,
            provider_profile_id=telephony_profile_id,
            commit=False,
        )

        # Recalculate Call.estimated_cost_inr across all known usage records (STT + telephony + etc.)
        all_usage = (
            await db.scalars(
                select(UsageRecord).where(UsageRecord.call_id == call_row.id)
            )
        ).all()
        known_costs = [
            rec.estimated_cost_inr
            for rec in all_usage
            if rec.cost_status != "unknown" and rec.estimated_cost_inr is not None
        ]
        if known_costs:
            call_row.estimated_cost_inr = sum(known_costs, Decimal("0")).quantize(
                Decimal("0.0001")
            )

        if commit:
            await db.commit()
            await db.refresh(call_row)
        return call_row

    async def reconcile_pending_calls(
        self,
        db: AsyncSession,
        *,
        provider: TelephonyProvider,
        telephony_profile_id: UUID | str | None = None,
        configured_rate_per_minute_inr: float | None = None,
        number_category: str | None = None,
        limit: int = 50,
    ) -> CdrReconciliationSummary:
        pending = await self.find_pending_calls(
            db,
            provider_name=provider.provider_name,
            limit=limit,
        )
        reconciled = 0
        not_found = 0
        failed = 0

        # Prefetch recent CDR list once as fallback for bulk calls
        bulk_by_ext: dict[str, TelephonyCallRecord] = {}
        try:
            recent = await provider.list_cdrs(limit=max(len(pending), 50), offset=0)
            bulk_by_ext = {
                r.external_call_id: r for r in recent if r.external_call_id
            }
        except Exception:  # noqa: BLE001
            bulk_by_ext = {}

        for call_row in pending:
            ext_id = (call_row.external_call_id or "").strip()
            if not ext_id:
                not_found += 1
                continue
            try:
                # Preserve per-attempt carrier charges for any archived retry attempts before current attempt
                summary_map = dict(call_row.summary or {})
                prev_attempts = list(summary_map.get("previous_attempts") or [])
                prev_updated = False
                for prev in prev_attempts:
                    if not isinstance(prev, dict):
                        continue
                    prev_ext = str(prev.get("external_call_id") or "").strip()
                    if (
                        not prev_ext
                        or prev_ext == ext_id
                        or prev_ext.startswith(("pending-", "disabled-", "blocked-"))
                        or prev.get("cdr_reconciled") is True
                    ):
                        continue
                    prev_cdr = await provider.get_cdr(prev_ext)
                    if prev_cdr is None:
                        prev_cdr = bulk_by_ext.get(prev_ext)
                    if prev_cdr is not None:
                        prev["cdr_reconciled"] = True
                        prev["cdr"] = {
                            "external_call_id": prev_cdr.external_call_id,
                            "status": prev_cdr.status.value,
                            "duration_seconds": prev_cdr.duration_seconds,
                            "billable_seconds": prev_cdr.billable_seconds,
                            "provider_cost": prev_cdr.provider_cost,
                            "currency": prev_cdr.currency,
                        }
                        prev_usage = _build_telephony_usage_payload(
                            prev_cdr,
                            configured_rate_per_minute_inr=configured_rate_per_minute_inr,
                            number_category=number_category,
                        )
                        await persist_telephony_usage_record(
                            db,
                            telephony_usage=prev_usage,
                            call_id=call_row.id,
                            campaign_id=call_row.campaign_id,
                            provider_profile_id=telephony_profile_id,
                            commit=False,
                        )
                        prev_updated = True
                if prev_updated:
                    summary_map["previous_attempts"] = prev_attempts
                    call_row.summary = summary_map

                cdr = await provider.get_cdr(ext_id)
                if cdr is None:
                    cdr = bulk_by_ext.get(ext_id)
                if cdr is None:
                    if prev_updated:
                        await db.commit()
                    not_found += 1
                    continue
                await self.reconcile_call_with_cdr(
                    db,
                    call_row=call_row,
                    cdr=cdr,
                    telephony_profile_id=telephony_profile_id,
                    configured_rate_per_minute_inr=configured_rate_per_minute_inr,
                    number_category=number_category,
                    commit=True,
                )
                reconciled += 1
            except Exception as exc:  # noqa: BLE001
                failed += 1
                safe_err = redact_sensitive_text(f"{type(exc).__name__}: {exc}")
                for sec in self._secrets:
                    if sec and sec in safe_err:
                        safe_err = safe_err.replace(sec, "[REDACTED]")
                call_row.cdr_reconciliation_status = "failed"
                summary_map = dict(call_row.summary or {})
                summary_map["cdr_reconciliation_error"] = safe_err
                call_row.summary = summary_map
                await db.commit()
                logger.warning(
                    "CDR reconciliation failed for call_id=%s: %s",
                    call_row.id,
                    safe_err,
                )

        return CdrReconciliationSummary(
            scanned=len(pending),
            reconciled=reconciled,
            not_found=not_found,
            failed=failed,
        )
