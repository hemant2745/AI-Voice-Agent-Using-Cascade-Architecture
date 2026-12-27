from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db
from app.models.entities import Agent
from app.schemas.platform import (
    AgentConfigurationOut,
    AgentOut,
    AgentStudentSchemaOut,
    PaginatedResponse,
)
from app.services.agent_schemas import (
    get_agent_student_schema,
    list_all_agent_student_schemas,
)

router = APIRouter(prefix="/api/v1/agents", tags=["Agents"])


def _to_agent_out(agent: Agent) -> AgentOut:
    return AgentOut(
        id=agent.id,
        agent_key=agent.agent_key,
        display_name=agent.display_name,
        description=agent.description,
        agent_type=agent.agent_type,
        source_directory=agent.source_directory,
        is_active=agent.is_active,
        metadata=agent.metadata_json or {},
        created_at=agent.created_at,
        updated_at=agent.updated_at,
    )


async def _resolve_agent(db: AsyncSession, agent_ref: str) -> Agent:
    try:
        agent_uuid = uuid.UUID(agent_ref)
        stmt = select(Agent).where(Agent.id == agent_uuid)
    except ValueError:
        stmt = select(Agent).where(Agent.agent_key == agent_ref)
    agent = await db.scalar(stmt)
    if agent is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Production agent '{agent_ref}' not found.",
        )
    return agent


@router.get("", response_model=PaginatedResponse[AgentOut])
async def list_agents(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    active_only: bool = Query(default=True),
    db: AsyncSession = Depends(get_db),
) -> PaginatedResponse[AgentOut]:
    stmt = select(Agent).order_by(Agent.display_name.asc())
    if active_only:
        stmt = stmt.where(Agent.is_active.is_(True))
    all_rows = (await db.scalars(stmt)).all()
    total = len(all_rows)
    start = (page - 1) * page_size
    sliced = all_rows[start : start + page_size]
    return PaginatedResponse(
        items=[_to_agent_out(item) for item in sliced],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/schemas", response_model=list[AgentStudentSchemaOut])
async def list_agent_student_schemas(
    db: AsyncSession = Depends(get_db),
) -> list[AgentStudentSchemaOut]:
    rows = (
        await db.scalars(
            select(Agent).where(Agent.is_active.is_(True)).order_by(Agent.display_name.asc())
        )
    ).all()
    if not rows:
        return [
            AgentStudentSchemaOut.model_validate(schema.to_dict())
            for schema in list_all_agent_student_schemas()
        ]
    return [
        AgentStudentSchemaOut.model_validate(
            get_agent_student_schema(
                agent.agent_key,
                display_name=agent.display_name,
                metadata=agent.metadata_json,
            ).to_dict()
        )
        for agent in rows
    ]


@router.get("/{agent_id}", response_model=AgentOut)
async def get_agent(
    agent_id: str,
    db: AsyncSession = Depends(get_db),
) -> AgentOut:
    agent = await _resolve_agent(db, agent_id)
    return _to_agent_out(agent)


@router.get("/{agent_id}/configuration", response_model=AgentConfigurationOut)
async def get_agent_configuration(
    agent_id: str,
    db: AsyncSession = Depends(get_db),
) -> AgentConfigurationOut:
    agent = await _resolve_agent(db, agent_id)
    return AgentConfigurationOut(
        agent_id=agent.id,
        agent_key=agent.agent_key,
        display_name=agent.display_name,
        configuration=agent.metadata_json or {},
    )


@router.get("/{agent_id}/schema", response_model=AgentStudentSchemaOut)
async def get_agent_schema(
    agent_id: str,
    db: AsyncSession = Depends(get_db),
) -> AgentStudentSchemaOut:
    agent = await _resolve_agent(db, agent_id)
    schema = get_agent_student_schema(
        agent.agent_key,
        display_name=agent.display_name,
        metadata=agent.metadata_json,
    )
    return AgentStudentSchemaOut.model_validate(schema.to_dict())
