from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import get_db
from app.models.entities import Agent, Prompt, PromptVersion
from app.schemas.platform import (
    PaginatedResponse,
    PromptCreate,
    PromptOut,
    PromptPublishRequest,
    PromptUpdate,
    PromptVersionOut,
)

router = APIRouter(prefix="/api/v1/prompts", tags=["Prompts"])


def _to_prompt_out(prompt: Prompt, agent: Agent | None = None) -> PromptOut:
    latest = prompt.versions[0] if prompt.versions else None
    resolved_agent = agent or prompt.agent
    return PromptOut(
        id=prompt.id,
        agent_id=prompt.agent_id,
        agent_key=resolved_agent.agent_key if resolved_agent else None,
        agent_name=resolved_agent.display_name if resolved_agent else None,
        prompt_name=prompt.prompt_name,
        prompt_category=prompt.prompt_category,
        current_version=prompt.current_version,
        is_active=prompt.is_active,
        latest_status=latest.status if latest else "draft",
        latest_content=latest.prompt_content if latest else "",
        created_at=prompt.created_at,
        updated_at=prompt.updated_at,
    )


@router.get("", response_model=PaginatedResponse[PromptOut])
async def list_prompts(
    agent_id: UUID | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> PaginatedResponse[PromptOut]:
    stmt = (
        select(Prompt)
        .options(selectinload(Prompt.versions), selectinload(Prompt.agent))
        .order_by(Prompt.updated_at.desc())
    )
    if agent_id is not None:
        stmt = stmt.where(Prompt.agent_id == agent_id)
    rows = (await db.scalars(stmt)).all()
    total = len(rows)
    start = (page - 1) * page_size
    return PaginatedResponse(
        items=[_to_prompt_out(p) for p in rows[start : start + page_size]],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{prompt_id}", response_model=PromptOut)
async def get_prompt(
    prompt_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> PromptOut:
    stmt = (
        select(Prompt)
        .options(selectinload(Prompt.versions), selectinload(Prompt.agent))
        .where(Prompt.id == prompt_id)
        .execution_options(populate_existing=True)
    )
    prompt = await db.scalar(stmt)
    if prompt is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prompt not found.")
    return _to_prompt_out(prompt)


@router.post("", response_model=PromptOut, status_code=status.HTTP_201_CREATED)
async def create_prompt(
    payload: PromptCreate,
    db: AsyncSession = Depends(get_db),
) -> PromptOut:
    agent = await db.get(Agent, payload.agent_id)
    if agent is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Target agent not found.")

    prompt = Prompt(
        agent_id=agent.id,
        prompt_name=payload.prompt_name.strip(),
        prompt_category=payload.prompt_category.strip(),
        current_version=1,
        is_active=True,
    )
    db.add(prompt)
    await db.flush()

    ver = PromptVersion(
        prompt_id=prompt.id,
        version_number=1,
        prompt_content=payload.prompt_content,
        status="published" if payload.publish_immediately else "draft",
        change_note=payload.change_note.strip(),
        created_by=payload.created_by.strip(),
    )
    db.add(ver)
    await db.commit()
    return await get_prompt(prompt.id, db)


@router.put("/{prompt_id}", response_model=PromptOut)
async def save_prompt_draft(
    prompt_id: UUID,
    payload: PromptUpdate,
    db: AsyncSession = Depends(get_db),
) -> PromptOut:
    stmt = select(Prompt).options(selectinload(Prompt.versions)).where(Prompt.id == prompt_id)
    prompt = await db.scalar(stmt)
    if prompt is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prompt not found.")

    if payload.prompt_name is not None:
        prompt.prompt_name = payload.prompt_name.strip()
    if payload.prompt_category is not None:
        prompt.prompt_category = payload.prompt_category.strip()

    next_ver_num = (max((v.version_number for v in prompt.versions), default=0)) + 1
    prompt.current_version = next_ver_num
    db.add(
        PromptVersion(
            prompt_id=prompt.id,
            version_number=next_ver_num,
            prompt_content=payload.prompt_content,
            status="draft",
            change_note=payload.change_note.strip(),
            created_by=payload.created_by.strip(),
        )
    )
    await db.commit()
    return await get_prompt(prompt.id, db)


@router.get("/{prompt_id}/versions", response_model=list[PromptVersionOut])
async def list_prompt_versions(
    prompt_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> list[PromptVersionOut]:
    prompt = await db.get(Prompt, prompt_id)
    if prompt is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prompt not found.")
    stmt = (
        select(PromptVersion)
        .where(PromptVersion.prompt_id == prompt_id)
        .order_by(PromptVersion.version_number.desc())
    )
    versions = (await db.scalars(stmt)).all()
    return [PromptVersionOut.model_validate(v) for v in versions]


@router.post("/{prompt_id}/publish", response_model=PromptOut)
async def publish_prompt(
    prompt_id: UUID,
    payload: PromptPublishRequest,
    db: AsyncSession = Depends(get_db),
) -> PromptOut:
    stmt = select(Prompt).options(selectinload(Prompt.versions)).where(Prompt.id == prompt_id)
    prompt = await db.scalar(stmt)
    if prompt is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prompt not found.")

    latest = prompt.versions[0] if prompt.versions else None
    content = payload.prompt_content if payload.prompt_content is not None else (latest.prompt_content if latest else "")
    if not content.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot publish empty prompt content.",
        )

    await db.execute(
        update(PromptVersion)
        .where(PromptVersion.prompt_id == prompt_id, PromptVersion.status == "published")
        .values(status="archived")
    )

    next_ver_num = (max((v.version_number for v in prompt.versions), default=0)) + 1
    prompt.current_version = next_ver_num
    db.add(
        PromptVersion(
            prompt_id=prompt.id,
            version_number=next_ver_num,
            prompt_content=content,
            status="published",
            change_note=payload.change_note.strip(),
            created_by=payload.created_by.strip(),
        )
    )
    await db.commit()
    return await get_prompt(prompt.id, db)


@router.post("/{prompt_id}/restore/{version_id}", response_model=PromptOut)
async def restore_prompt_version(
    prompt_id: UUID,
    version_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> PromptOut:
    stmt = select(Prompt).options(selectinload(Prompt.versions)).where(Prompt.id == prompt_id)
    prompt = await db.scalar(stmt)
    if prompt is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prompt not found.")

    source = await db.get(PromptVersion, version_id)
    if source is None or source.prompt_id != prompt_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prompt version not found.")

    # Never mutate historical published versions — create a new published version instead.
    await db.execute(
        update(PromptVersion)
        .where(PromptVersion.prompt_id == prompt_id, PromptVersion.status == "published")
        .values(status="archived")
    )

    next_ver_num = (max((v.version_number for v in prompt.versions), default=0)) + 1
    prompt.current_version = next_ver_num
    db.add(
        PromptVersion(
            prompt_id=prompt.id,
            version_number=next_ver_num,
            prompt_content=source.prompt_content,
            status="published",
            change_note=f"Restored content from version v{source.version_number}",
            created_by="operator",
        )
    )
    await db.commit()
    return await get_prompt(prompt.id, db)
