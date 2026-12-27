from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import get_db
from app.models.entities import Call
from app.schemas.platform import CallOut, PaginatedResponse
from app.services.student_import import mask_phone_number

router = APIRouter(prefix="/api/v1/calls", tags=["Calls"])


def _to_out(call: Call) -> CallOut:
    masked, _ = mask_phone_number(call.student.phone_number if call.student else None)
    return CallOut(
        id=call.id,
        campaign_id=call.campaign_id,
        agent_id=call.agent_id,
        agent_name=call.agent.display_name if call.agent else None,
        student_id=call.student_id,
        student_name=call.student.student_name if call.student else None,
        phone_masked=masked if call.student else None,
        external_call_id=call.external_call_id,
        call_status=call.call_status,
        started_at=call.started_at,
        ended_at=call.ended_at,
        duration_seconds=call.duration_seconds,
        transcript=list(call.transcript or []),
        summary=call.summary,
        estimated_cost_inr=float(call.estimated_cost_inr or 0),
        created_at=call.created_at,
        updated_at=call.updated_at,
    )


@router.get("", response_model=PaginatedResponse[CallOut])
async def list_calls(
    agent_id: UUID | None = Query(default=None),
    campaign_id: UUID | None = Query(default=None),
    call_status: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> PaginatedResponse[CallOut]:
    stmt = (
        select(Call)
        .options(selectinload(Call.agent), selectinload(Call.student))
        .order_by(Call.created_at.desc())
    )
    if agent_id is not None:
        stmt = stmt.where(Call.agent_id == agent_id)
    if campaign_id is not None:
        stmt = stmt.where(Call.campaign_id == campaign_id)
    if call_status:
        stmt = stmt.where(Call.call_status == call_status)

    rows = (await db.scalars(stmt)).all()
    total = len(rows)
    start = (page - 1) * page_size
    return PaginatedResponse(
        items=[_to_out(c) for c in rows[start : start + page_size]],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{call_id}", response_model=CallOut)
async def get_call(
    call_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> CallOut:
    stmt = (
        select(Call)
        .options(selectinload(Call.agent), selectinload(Call.student))
        .where(Call.id == call_id)
    )
    call = await db.scalar(stmt)
    if call is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Call record not found.")
    return _to_out(call)
