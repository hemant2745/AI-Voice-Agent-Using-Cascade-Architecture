from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import get_db
from app.models.entities import PlatformBudget, ProviderProfile, UsageRecord
from app.schemas.platform import (
    BillingSummaryOut,
    BudgetOut,
    PaginatedResponse,
    ProviderBillingStatusOut,
    UsageRecordOut,
)

router = APIRouter(prefix="/api/v1/billing", tags=["Billing"])


def _effective_cost_status(rec: UsageRecord) -> str:
    raw = str(getattr(rec, "cost_status", "") or "").strip().lower()
    if raw in ("known_zero", "calculated", "unknown"):
        if raw == "calculated" and rec.estimated_cost_inr is None:
            return "unknown"
        return raw
    return "unknown" if rec.estimated_cost_inr is None else "calculated"


@router.get("/summary", response_model=BillingSummaryOut)
async def get_billing_summary(
    db: AsyncSession = Depends(get_db),
) -> BillingSummaryOut:
    budgets = (
        await db.scalars(select(PlatformBudget).where(PlatformBudget.is_active.is_(True)))
    ).all()
    allocated = round(sum(float(b.allocated_amount_inr) for b in budgets), 2)

    records = (await db.scalars(select(UsageRecord))).all()
    by_service: dict[str, float] = {"llm": 0.0, "stt": 0.0, "tts": 0.0, "telephony": 0.0}
    unpriced_by_service: dict[str, int] = {"llm": 0, "stt": 0, "tts": 0, "telephony": 0}
    estimated_total = 0.0
    invoiced_total = 0.0
    has_any_invoice = False
    unpriced_usage_count = 0

    for rec in records:
        status = _effective_cost_status(rec)
        if status == "unknown" or rec.estimated_cost_inr is None:
            unpriced_usage_count += 1
            if rec.service_type in unpriced_by_service:
                unpriced_by_service[rec.service_type] += 1
        else:
            est = float(rec.estimated_cost_inr)
            estimated_total += est
            if rec.service_type in by_service:
                by_service[rec.service_type] = round(by_service[rec.service_type] + est, 4)
        if rec.invoiced_cost_inr is not None:
            has_any_invoice = True
            invoiced_total += float(rec.invoiced_cost_inr)

    estimated_total = round(estimated_total, 2)
    remaining = round(max(0.0, allocated - estimated_total), 2)
    utilization = round((estimated_total / allocated) * 100.0, 2) if allocated > 0 else 0.0
    reliable = unpriced_usage_count == 0
    note = (
        None
        if reliable
        else (
            f"Partial spend figure: excludes {unpriced_usage_count} usage record(s) with "
            "unknown cost; remaining allocated budget may be overstated."
        )
    )

    return BillingSummaryOut(
        allocated_budget_inr=allocated,
        estimated_expenditure_inr=estimated_total,
        invoiced_expenditure_inr=round(invoiced_total, 2) if has_any_invoice else None,
        remaining_allocated_budget_inr=remaining,
        utilization_percent=utilization,
        by_service_type_inr={k: round(v, 2) for k, v in by_service.items()},
        unpriced_usage_count=unpriced_usage_count,
        unpriced_by_service_type=unpriced_by_service,
        remaining_budget_is_reliable=reliable,
        budget_reliability_note=note,
    )


@router.get("/usage", response_model=PaginatedResponse[UsageRecordOut])
async def list_usage_records(
    service_type: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> PaginatedResponse[UsageRecordOut]:
    stmt = (
        select(UsageRecord)
        .options(selectinload(UsageRecord.provider_profile))
        .order_by(UsageRecord.usage_timestamp.desc())
    )
    if service_type:
        stmt = stmt.where(UsageRecord.service_type == service_type)
    rows = (await db.scalars(stmt)).all()
    total = len(rows)
    start = (page - 1) * page_size
    items = []
    for r in rows[start : start + page_size]:
        status = _effective_cost_status(r)
        cost_val: float | None = (
            None
            if status == "unknown" or r.estimated_cost_inr is None
            else (0.0 if status == "known_zero" else float(r.estimated_cost_inr))
        )
        items.append(
            UsageRecordOut(
                id=r.id,
                provider_profile_id=r.provider_profile_id,
                provider_name=(
                    r.provider_name
                    or (r.provider_profile.provider_name if r.provider_profile else None)
                ),
                model_name=(
                    r.model_name
                    or (r.provider_profile.model_name if r.provider_profile else None)
                ),
                campaign_id=r.campaign_id,
                call_id=r.call_id,
                service_type=r.service_type,
                usage_quantity=float(r.usage_quantity),
                usage_unit=r.usage_unit,
                usage_metadata=r.usage_metadata,
                cost_status=status,  # type: ignore[arg-type]
                estimated_cost_inr=cost_val,
                invoiced_cost_inr=float(r.invoiced_cost_inr) if r.invoiced_cost_inr is not None else None,
                usage_timestamp=r.usage_timestamp,
            )
        )
    return PaginatedResponse(items=items, total=total, page=page, page_size=page_size)


@router.get("/budgets", response_model=list[BudgetOut])
async def list_budgets(db: AsyncSession = Depends(get_db)) -> list[BudgetOut]:
    rows = (await db.scalars(select(PlatformBudget).order_by(PlatformBudget.created_at.desc()))).all()
    return [
        BudgetOut(
            id=b.id,
            budget_name=b.budget_name,
            allocated_amount_inr=float(b.allocated_amount_inr),
            effective_from=b.effective_from,
            effective_until=b.effective_until,
            is_active=b.is_active,
            created_at=b.created_at,
        )
        for b in rows
    ]


@router.get("/providers", response_model=list[ProviderBillingStatusOut])
async def list_provider_billing_status(
    db: AsyncSession = Depends(get_db),
) -> list[ProviderBillingStatusOut]:
    profiles = (await db.scalars(select(ProviderProfile))).all()
    usage_rows = (await db.scalars(select(UsageRecord))).all()

    est_by_prof: dict[str, float] = {}
    inv_by_prof: dict[str, float] = {}
    unpriced_by_prof: dict[str, int] = {}
    zero_by_prof: dict[str, int] = {}
    calc_by_prof: dict[str, int] = {}
    for row in usage_rows:
        if row.provider_profile_id is None:
            continue
        key = str(row.provider_profile_id)
        status = _effective_cost_status(row)
        if status == "unknown" or row.estimated_cost_inr is None:
            unpriced_by_prof[key] = unpriced_by_prof.get(key, 0) + 1
        elif status == "known_zero":
            zero_by_prof[key] = zero_by_prof.get(key, 0) + 1
            est_by_prof[key] = est_by_prof.get(key, 0.0)
        else:
            calc_by_prof[key] = calc_by_prof.get(key, 0) + 1
            est_by_prof[key] = est_by_prof.get(key, 0.0) + float(row.estimated_cost_inr)
        if row.invoiced_cost_inr is not None:
            inv_by_prof[key] = inv_by_prof.get(key, 0.0) + float(row.invoiced_cost_inr)

    return [
        ProviderBillingStatusOut(
            provider_profile_id=p.id,
            provider_name=p.name,
            provider_type=p.provider_type,
            estimated_cost_inr=round(est_by_prof.get(str(p.id), 0.0), 2),
            unpriced_usage_count=unpriced_by_prof.get(str(p.id), 0),
            known_zero_usage_count=zero_by_prof.get(str(p.id), 0),
            calculated_usage_count=calc_by_prof.get(str(p.id), 0),
            invoiced_cost_inr=(
                round(inv_by_prof[str(p.id)], 2) if str(p.id) in inv_by_prof else None
            ),
            actual_wallet_balance_inr=None,
            wallet_status="unavailable_not_connected",
        )
        for p in profiles
    ]
