"""Idempotent Stage 4B/4B.1 STT usage persistence compatible with PostgreSQL & SQLite."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import redact_sensitive_text
from app.models.entities import UsageRecord

logger = logging.getLogger("cv_platform_backend.usage")

VALID_COST_STATUSES = frozenset({"known_zero", "calculated", "unknown"})


def resolve_usage_cost(
    stt_usage: Mapping[str, Any],
    *,
    duration_available: bool,
    effective_duration_seconds: float | None,
) -> tuple[str, Decimal | None]:
    """Determine `(cost_status, estimated_cost_inr)` without ever inventing vendor prices."""
    raw_status = str(stt_usage.get("cost_status") or "").strip().lower()
    raw_cost = stt_usage.get("estimated_cost_inr")
    verified_zero = bool(stt_usage.get("verified_zero_cost", False))

    if raw_status == "known_zero" or verified_zero:
        return "known_zero", Decimal("0")

    if raw_status == "unknown":
        return "unknown", None

    if (
        raw_cost is not None
        and not isinstance(raw_cost, bool)
        and (raw_status == "calculated" or raw_status == "")
    ):
        try:
            cost_dec = Decimal(str(raw_cost)).quantize(Decimal("0.0001"))
        except Exception:  # noqa: BLE001
            return "unknown", None
        if cost_dec >= Decimal("0") and (raw_status == "calculated" or cost_dec > Decimal("0")):
            return "calculated", cost_dec

    # Optional explicit rate card only when caller supplied an actual numeric rate
    rate_per_sec = stt_usage.get("rate_per_second_inr")
    rate_per_min = stt_usage.get("rate_per_minute_inr")
    if duration_available and effective_duration_seconds is not None and effective_duration_seconds >= 0:
        if (
            rate_per_sec is not None
            and not isinstance(rate_per_sec, bool)
            and isinstance(rate_per_sec, (int, float, Decimal))
            and float(rate_per_sec) >= 0
        ):
            calc = (
                Decimal(str(effective_duration_seconds)) * Decimal(str(rate_per_sec))
            ).quantize(Decimal("0.0001"))
            return ("known_zero", Decimal("0")) if calc == Decimal("0") else ("calculated", calc)
        if (
            rate_per_min is not None
            and not isinstance(rate_per_min, bool)
            and isinstance(rate_per_min, (int, float, Decimal))
            and float(rate_per_min) >= 0
        ):
            calc = (
                (Decimal(str(effective_duration_seconds)) / Decimal("60"))
                * Decimal(str(rate_per_min))
            ).quantize(Decimal("0.0001"))
            return ("known_zero", Decimal("0")) if calc == Decimal("0") else ("calculated", calc)

    return "unknown", None


def _parse_timestamp(raw: Any) -> datetime:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    if isinstance(raw, str) and raw.strip():
        text = raw.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def _coerce_uuid(raw: UUID | str | None) -> UUID | None:
    if raw is None or isinstance(raw, UUID):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            return UUID(raw.strip())
        except ValueError:
            return None
    return None


async def persist_stt_usage_record(
    db: AsyncSession,
    *,
    stt_usage: Mapping[str, Any],
    call_id: UUID | str | None = None,
    campaign_id: UUID | str | None = None,
    provider_profile_id: UUID | str | None = None,
    usage_timestamp: datetime | None = None,
    commit: bool = True,
) -> UsageRecord:
    """Persist per-call STT usage into `usage_records` idempotently.

    - No pricing configuration -> `cost_status="unknown"`, `estimated_cost_inr=None`.
    - Explicit verified zero -> `cost_status="known_zero"`, `estimated_cost_inr=Decimal("0")`.
    - Valid rate calculation -> `cost_status="calculated"`, calculated INR Decimal.
    - Deduplicates repeated finalization for the same `(call_id, 'stt')`.
    """
    resolved_call_id = _coerce_uuid(call_id or stt_usage.get("call_id"))
    resolved_campaign_id = _coerce_uuid(campaign_id or stt_usage.get("campaign_id"))
    resolved_profile_id = _coerce_uuid(
        provider_profile_id or stt_usage.get("provider_profile_id")
    )

    if resolved_call_id is not None:
        existing = await db.scalar(
            select(UsageRecord).where(
                UsageRecord.call_id == resolved_call_id,
                UsageRecord.service_type == "stt",
            )
        )
        if existing is not None:
            return existing

    raw_dur = stt_usage.get("audio_duration_seconds")
    dur_available = bool(
        stt_usage.get("audio_duration_available")
        and isinstance(raw_dur, (int, float))
        and not isinstance(raw_dur, bool)
        and float(raw_dur) >= 0.0
    )
    if dur_available:
        effective_dur_float: float | None = float(raw_dur)
        usage_quantity = Decimal(str(round(effective_dur_float, 4)))
        usage_unit = "seconds"
        duration_source = str(stt_usage.get("audio_duration_source") or "submitted_pcm")
    else:
        effective_dur_float = None
        usage_quantity = Decimal("0")
        usage_unit = "unavailable"
        duration_source = "unavailable"

    cost_status, estimated_cost = resolve_usage_cost(
        stt_usage,
        duration_available=dur_available,
        effective_duration_seconds=effective_dur_float,
    )

    provider_name = str(stt_usage.get("provider_name") or "unknown").strip()[:80]
    model_name = str(stt_usage.get("model_name") or "").strip()[:120]
    ts = usage_timestamp or _parse_timestamp(stt_usage.get("timestamp"))

    metadata_payload: dict[str, Any] = {
        "session_id": stt_usage.get("session_id"),
        "audio_duration_seconds": (
            round(float(raw_dur), 6) if dur_available else None
        ),
        "audio_duration_available": dur_available,
        "audio_duration_source": duration_source,
        "submitted_audio_seconds": stt_usage.get("submitted_audio_seconds"),
        "provider_reported_audio_seconds": stt_usage.get("provider_reported_audio_seconds"),
        "provider_reported_utterances": stt_usage.get("provider_reported_utterances"),
        "provider_request_ids": list(stt_usage.get("provider_request_ids") or []),
        "audio_bytes_sent": int(stt_usage.get("audio_bytes_sent") or 0),
        "chunks_sent": int(stt_usage.get("chunks_sent") or 0),
        "transcription_requests": int(stt_usage.get("transcription_requests") or 0),
        "successful_requests": int(stt_usage.get("successful_requests") or 0),
        "failed_requests": int(stt_usage.get("failed_requests") or 0),
        "events_received": int(stt_usage.get("events_received") or 0),
        "final_transcripts": int(stt_usage.get("final_transcripts") or 0),
        "cost_status": cost_status,
    }

    record = UsageRecord(
        provider_profile_id=resolved_profile_id,
        campaign_id=resolved_campaign_id,
        call_id=resolved_call_id,
        service_type="stt",
        provider_name=provider_name,
        model_name=model_name,
        usage_quantity=usage_quantity,
        usage_unit=usage_unit,
        usage_metadata=metadata_payload,
        cost_status=cost_status,
        estimated_cost_inr=estimated_cost,
        invoiced_cost_inr=None,
        usage_timestamp=ts,
    )

    try:
        async with db.begin_nested():
            db.add(record)
            await db.flush()
    except IntegrityError:
        if resolved_call_id is not None:
            existing = await db.scalar(
                select(UsageRecord).where(
                    UsageRecord.call_id == resolved_call_id,
                    UsageRecord.service_type == "stt",
                )
            )
            if existing is not None:
                return existing
        raise

    if commit:
        await db.commit()
        await db.refresh(record)
    return record


async def safe_persist_stt_usage_record(
    db: AsyncSession,
    *,
    stt_usage: Mapping[str, Any],
    call_id: UUID | str | None = None,
    campaign_id: UUID | str | None = None,
    provider_profile_id: UUID | str | None = None,
    usage_timestamp: datetime | None = None,
    commit: bool = True,
) -> UsageRecord | None:
    """Persist STT usage safely so storage errors never crash an active voice call."""
    try:
        return await persist_stt_usage_record(
            db,
            stt_usage=stt_usage,
            call_id=call_id,
            campaign_id=campaign_id,
            provider_profile_id=provider_profile_id,
            usage_timestamp=usage_timestamp,
            commit=commit,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to persist STT usage record safely (call_id=%s): %s",
            call_id,
            redact_sensitive_text(str(exc)),
        )
        return None


async def persist_telephony_usage_record(
    db: AsyncSession,
    *,
    telephony_usage: Mapping[str, Any],
    call_id: UUID | str | None = None,
    campaign_id: UUID | str | None = None,
    provider_profile_id: UUID | str | None = None,
    usage_timestamp: datetime | None = None,
    commit: bool = True,
) -> UsageRecord:
    """Persist telephony `UsageRecord` idempotently while strictly enforcing unknown/calculated/known_zero."""
    resolved_call_id = _coerce_uuid(call_id)
    resolved_campaign_id = _coerce_uuid(campaign_id)
    resolved_profile_id = _coerce_uuid(provider_profile_id)

    if resolved_call_id is not None:
        existing = await db.scalar(
            select(UsageRecord).where(
                UsageRecord.call_id == resolved_call_id,
                UsageRecord.service_type == "telephony",
            )
        )
    else:
        existing = None

    raw_billsec = telephony_usage.get("billable_seconds")
    if raw_billsec is None:
        raw_billsec = telephony_usage.get("duration_seconds")
    billable_available = (
        raw_billsec is not None
        and not isinstance(raw_billsec, bool)
        and isinstance(raw_billsec, (int, float, Decimal))
        and float(raw_billsec) >= 0.0
    )
    if billable_available:
        effective_dur = float(raw_billsec)
        usage_quantity = Decimal(str(round(effective_dur, 4)))
        usage_unit = "seconds"
    else:
        effective_dur = None
        usage_quantity = Decimal("0")
        usage_unit = "unavailable"

    cost_input = dict(telephony_usage)
    # Never guess market INR rates when pricing is unavailable
    cost_status, estimated_cost = resolve_usage_cost(
        cost_input,
        duration_available=billable_available,
        effective_duration_seconds=effective_dur,
    )

    provider_name = str(telephony_usage.get("provider_name") or "vobiz").strip()[:80]
    model_name = str(
        telephony_usage.get("number_category")
        or telephony_usage.get("codec")
        or telephony_usage.get("call_direction")
        or "pstn"
    ).strip()[:120]
    ts = usage_timestamp or _parse_timestamp(telephony_usage.get("timestamp"))
    ext_key = str(telephony_usage.get("external_call_id") or "").strip() or "default"

    attempt_entry: dict[str, Any] = {
        "external_call_id": ext_key,
        "call_direction": telephony_usage.get("call_direction"),
        "billable_seconds": effective_dur,
        "duration_seconds": telephony_usage.get("duration_seconds"),
        "codec": telephony_usage.get("codec"),
        "mos_score": telephony_usage.get("mos_score"),
        "jitter_ms": telephony_usage.get("jitter_ms"),
        "packet_loss_pct": telephony_usage.get("packet_loss_pct"),
        "currency": telephony_usage.get("currency"),
        "cost_status": cost_status,
        "estimated_cost_inr": (
            float(estimated_cost) if estimated_cost is not None else None
        ),
        "timestamp": ts.isoformat(),
    }

    if existing is not None:
        meta = dict(existing.usage_metadata or {})
        raw_attempts = meta.get("attempts")
        attempts_list: list[dict[str, Any]] = (
            [dict(a) for a in raw_attempts if isinstance(a, Mapping)]
            if isinstance(raw_attempts, list)
            else []
        )
        if not attempts_list and meta.get("external_call_id"):
            attempts_list.append(
                {
                    "external_call_id": str(meta.get("external_call_id")),
                    "billable_seconds": meta.get("billable_seconds"),
                    "duration_seconds": meta.get("duration_seconds"),
                    "cost_status": existing.cost_status,
                    "estimated_cost_inr": (
                        float(existing.estimated_cost_inr)
                        if existing.estimated_cost_inr is not None
                        else None
                    ),
                }
            )
        replaced = False
        for idx, prev_att in enumerate(attempts_list):
            if str(prev_att.get("external_call_id") or "") == ext_key:
                attempts_list[idx] = attempt_entry
                replaced = True
                break
        if not replaced:
            attempts_list.append(attempt_entry)

        total_billable = sum(
            float(a["billable_seconds"])
            for a in attempts_list
            if isinstance(a.get("billable_seconds"), (int, float))
            and not isinstance(a.get("billable_seconds"), bool)
        )
        any_billable = any(
            isinstance(a.get("billable_seconds"), (int, float))
            and not isinstance(a.get("billable_seconds"), bool)
            for a in attempts_list
        )
        calc_costs = [
            Decimal(str(a["estimated_cost_inr"]))
            for a in attempts_list
            if a.get("cost_status") == "calculated"
            and a.get("estimated_cost_inr") is not None
        ]
        all_known_zero = bool(attempts_list) and all(
            a.get("cost_status") == "known_zero" for a in attempts_list
        )
        if calc_costs:
            agg_status = "calculated"
            agg_cost: Decimal | None = sum(calc_costs, Decimal("0")).quantize(
                Decimal("0.0001")
            )
        elif all_known_zero:
            agg_status = "known_zero"
            agg_cost = Decimal("0")
        else:
            agg_status = "unknown"
            agg_cost = None

        meta.update(
            {
                "external_call_id": ext_key,
                "call_direction": telephony_usage.get("call_direction"),
                "billable_seconds": total_billable if any_billable else None,
                "duration_seconds": telephony_usage.get("duration_seconds"),
                "codec": telephony_usage.get("codec"),
                "mos_score": telephony_usage.get("mos_score"),
                "jitter_ms": telephony_usage.get("jitter_ms"),
                "packet_loss_pct": telephony_usage.get("packet_loss_pct"),
                "currency": telephony_usage.get("currency"),
                "cost_status": agg_status,
                "attempts": attempts_list,
                "attempt_count": len(attempts_list),
            }
        )
        existing.usage_quantity = (
            Decimal(str(round(total_billable, 4))) if any_billable else Decimal("0")
        )
        existing.usage_unit = "seconds" if any_billable else "unavailable"
        existing.cost_status = agg_status
        existing.estimated_cost_inr = agg_cost
        existing.usage_metadata = meta
        existing.usage_timestamp = ts
        if commit:
            await db.commit()
            await db.refresh(existing)
        return existing

    metadata_payload: dict[str, Any] = {
        "external_call_id": telephony_usage.get("external_call_id"),
        "call_direction": telephony_usage.get("call_direction"),
        "billable_seconds": effective_dur,
        "duration_seconds": telephony_usage.get("duration_seconds"),
        "codec": telephony_usage.get("codec"),
        "mos_score": telephony_usage.get("mos_score"),
        "jitter_ms": telephony_usage.get("jitter_ms"),
        "packet_loss_pct": telephony_usage.get("packet_loss_pct"),
        "currency": telephony_usage.get("currency"),
        "cost_status": cost_status,
        "attempts": [attempt_entry],
        "attempt_count": 1,
    }

    record = UsageRecord(
        provider_profile_id=resolved_profile_id,
        campaign_id=resolved_campaign_id,
        call_id=resolved_call_id,
        service_type="telephony",
        provider_name=provider_name,
        model_name=model_name,
        usage_quantity=usage_quantity,
        usage_unit=usage_unit,
        usage_metadata=metadata_payload,
        cost_status=cost_status,
        estimated_cost_inr=estimated_cost,
        invoiced_cost_inr=None,
        usage_timestamp=ts,
    )

    try:
        async with db.begin_nested():
            db.add(record)
            await db.flush()
    except IntegrityError:
        if resolved_call_id is not None:
            existing = await db.scalar(
                select(UsageRecord).where(
                    UsageRecord.call_id == resolved_call_id,
                    UsageRecord.service_type == "telephony",
                )
            )
            if existing is not None:
                return existing
        raise

    if commit:
        await db.commit()
        await db.refresh(record)
    return record


async def safe_persist_telephony_usage_record(
    db: AsyncSession,
    *,
    telephony_usage: Mapping[str, Any],
    call_id: UUID | str | None = None,
    campaign_id: UUID | str | None = None,
    provider_profile_id: UUID | str | None = None,
    usage_timestamp: datetime | None = None,
    commit: bool = True,
) -> UsageRecord | None:
    try:
        return await persist_telephony_usage_record(
            db,
            telephony_usage=telephony_usage,
            call_id=call_id,
            campaign_id=campaign_id,
            provider_profile_id=provider_profile_id,
            usage_timestamp=usage_timestamp,
            commit=commit,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to persist telephony usage record safely (call_id=%s): %s",
            call_id,
            redact_sensitive_text(str(exc)),
        )
        return None
