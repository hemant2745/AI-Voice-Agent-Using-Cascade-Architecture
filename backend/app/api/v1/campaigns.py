from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import get_db, get_redis_manager
from app.core.redis_client import RedisManager
from app.models.entities import (
    Agent,
    Campaign,
    CampaignConfigSnapshot,
    CampaignStudent,
    Prompt,
    PromptVersion,
    ProviderProfile,
    Student,
)
from app.schemas.platform import (
    AgentStudentSchemaOut,
    CampaignCreate,
    CampaignOut,
    CampaignSnapshotOut,
    CampaignStudentsValidateRequest,
    CampaignStudentsValidateResponse,
    CampaignStudentValidationItem,
    CampaignUpdate,
    PaginatedResponse,
)
from app.services.agent_schemas import (
    build_effective_student_payload,
    build_runtime_student_dict,
    get_agent_student_schema,
    schema_from_snapshot,
    validate_and_normalize_agent_data,
)
from app.services.student_import import mask_phone_number
from app.workers.queue import BackgroundJobQueue

router = APIRouter(prefix="/api/v1/campaigns", tags=["Campaigns"])


def _to_out(camp: Campaign) -> CampaignOut:
    snap_out = (
        CampaignSnapshotOut.model_validate(camp.snapshot)
        if camp.snapshot is not None
        else None
    )
    return CampaignOut(
        id=camp.id,
        campaign_name=camp.campaign_name,
        description=camp.description,
        agent_id=camp.agent_id,
        agent_name=camp.agent.display_name if camp.agent else None,
        status=camp.status,
        scheduled_at=camp.scheduled_at,
        created_by=camp.created_by,
        total_students=camp.total_students,
        completed_calls=camp.completed_calls,
        failed_calls=camp.failed_calls,
        pending_calls=camp.pending_calls,
        created_at=camp.created_at,
        updated_at=camp.updated_at,
        snapshot=snap_out,
    )


def _safe_provider_snapshot_entry(prof: ProviderProfile | None) -> dict | None:
    if prof is None:
        return None
    # Strictly exclude encrypted_credentials / plaintext keys from campaign snapshots.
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


@router.get("", response_model=PaginatedResponse[CampaignOut])
async def list_campaigns(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    status_filter: str | None = Query(default=None, alias="status"),
    db: AsyncSession = Depends(get_db),
) -> PaginatedResponse[CampaignOut]:
    stmt = (
        select(Campaign)
        .options(selectinload(Campaign.agent), selectinload(Campaign.snapshot))
        .order_by(Campaign.created_at.desc())
    )
    if status_filter:
        stmt = stmt.where(Campaign.status == status_filter)
    rows = (await db.scalars(stmt)).all()
    total = len(rows)
    start = (page - 1) * page_size
    return PaginatedResponse(
        items=[_to_out(c) for c in rows[start : start + page_size]],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.post("/validate-students", response_model=CampaignStudentsValidateResponse)
async def validate_campaign_students(
    payload: CampaignStudentsValidateRequest,
    db: AsyncSession = Depends(get_db),
) -> CampaignStudentsValidateResponse:
    agent: Agent | None = None
    if payload.agent_id is not None:
        agent = await db.get(Agent, payload.agent_id)
    elif payload.agent_key:
        agent = await db.scalar(select(Agent).where(Agent.agent_key == payload.agent_key.strip()))
    if agent is None:
        raise HTTPException(status_code=404, detail="Selected agent not found.")

    schema = get_agent_student_schema(
        agent.agent_key,
        display_name=agent.display_name,
        metadata=agent.metadata_json,
    )
    unique_ids = list(dict.fromkeys(payload.student_ids))
    students = (
        await db.scalars(
            select(Student)
            .options(selectinload(Student.agent_profiles))
            .where(Student.id.in_(unique_ids))
        )
    ).all()
    if len(students) != len(unique_ids):
        raise HTTPException(
            status_code=400,
            detail="One or more selected student IDs do not exist.",
        )

    students_by_id = {s.id: s for s in students}
    results: list[CampaignStudentValidationItem] = []
    valid_count = 0

    for sid in unique_ids:
        stu = students_by_id[sid]
        prof = next((p for p in stu.agent_profiles if p.agent_key == schema.agent_key), None)
        combined = build_effective_student_payload(
            student_name=stu.student_name,
            phone_number=stu.phone_number,
            email=stu.email,
            course=stu.course,
            university=stu.university,
            qualification=stu.qualification,
            additional_data=stu.additional_data,
            profile_data=prof.profile_data if prof is not None else None,
        )
        normalized, missing_req, errors = validate_and_normalize_agent_data(
            schema,
            combined,
            strict_required=True,
        )
        is_valid = len(errors) == 0 and len(missing_req) == 0
        if is_valid:
            valid_count += 1
        masked_p, _ = mask_phone_number(stu.phone_number)
        missing_labels = [
            schema.field_map[k].label if k in schema.field_map else k for k in missing_req
        ]
        results.append(
            CampaignStudentValidationItem(
                student_id=stu.id,
                student_name=stu.student_name,
                phone_number_masked=masked_p,
                valid=is_valid,
                missing_required_fields=missing_req,
                missing_field_labels=missing_labels,
                errors=errors,
                effective_data=normalized,
            )
        )

    return CampaignStudentsValidateResponse(
        agent_key=schema.agent_key,
        schema_version=schema.schema_version,
        all_valid=valid_count == len(results),
        valid_count=valid_count,
        invalid_count=len(results) - valid_count,
        results=results,
    )


@router.get("/{campaign_id}", response_model=CampaignOut)
async def get_campaign(
    campaign_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> CampaignOut:
    stmt = (
        select(Campaign)
        .options(selectinload(Campaign.agent), selectinload(Campaign.snapshot))
        .where(Campaign.id == campaign_id)
    )
    camp = await db.scalar(stmt)
    if camp is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Campaign not found.")
    return _to_out(camp)


@router.post("", response_model=CampaignOut, status_code=status.HTTP_201_CREATED)
async def create_campaign(
    payload: CampaignCreate,
    db: AsyncSession = Depends(get_db),
    redis_mgr: RedisManager = Depends(get_redis_manager),
) -> CampaignOut:
    # 1. Validate Agent
    agent = await db.get(Agent, payload.agent_id)
    if agent is None or not agent.is_active:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Selected agent not found.")

    # 2. Validate unique Students exist
    unique_student_ids = list(dict.fromkeys(payload.student_ids))
    found_students = (
        await db.scalars(
            select(Student)
            .options(selectinload(Student.agent_profiles))
            .where(Student.id.in_(unique_student_ids))
        )
    ).all()
    if len(found_students) != len(unique_student_ids):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="One or more selected student_ids do not exist.",
        )

    # Authoritative Stage 4E validation against selected agent's student field schema
    agent_schema = get_agent_student_schema(
        agent.agent_key,
        display_name=agent.display_name,
        metadata=agent.metadata_json,
    )
    invalid_students: list[dict] = []
    student_snapshots: dict[UUID, dict] = {}
    for stu in found_students:
        prof = next(
            (p for p in stu.agent_profiles if p.agent_key == agent_schema.agent_key),
            None,
        )
        combined = build_effective_student_payload(
            student_name=stu.student_name,
            phone_number=stu.phone_number,
            email=stu.email,
            course=stu.course,
            university=stu.university,
            qualification=stu.qualification,
            additional_data=stu.additional_data,
            profile_data=prof.profile_data if prof is not None else None,
        )
        _normalized, missing_req, val_errors = validate_and_normalize_agent_data(
            agent_schema,
            combined,
            strict_required=True,
        )
        if val_errors or missing_req:
            masked_p, _ = mask_phone_number(stu.phone_number)
            missing_labels = [
                agent_schema.field_map[k].label if k in agent_schema.field_map else k
                for k in missing_req
            ]
            invalid_students.append(
                {
                    "student_id": str(stu.id),
                    "student_name": stu.student_name,
                    "phone_number_masked": masked_p,
                    "missing_required_fields": missing_req,
                    "missing_field_labels": missing_labels,
                    "errors": val_errors,
                }
            )
            continue

        student_snapshots[stu.id] = build_runtime_student_dict(
            student_id=str(stu.id),
            student_name=stu.student_name,
            phone_number=stu.phone_number,
            email=stu.email,
            course=stu.course,
            university=stu.university,
            qualification=stu.qualification,
            additional_data=stu.additional_data,
            agent_key=agent_schema.agent_key,
            profile_data=prof.profile_data if prof is not None else None,
        )

    if invalid_students:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "message": (
                    f"{len(invalid_students)} student(s) are missing required fields for "
                    f"{agent.display_name}."
                ),
                "agent_key": agent_schema.agent_key,
                "invalid_students": invalid_students,
            },
        )

    # 3. Validate Provider Profiles match expected types
    llm_prof = await db.get(ProviderProfile, payload.llm_profile_id)
    stt_prof = await db.get(ProviderProfile, payload.stt_profile_id)
    tts_prof = await db.get(ProviderProfile, payload.tts_profile_id)
    tel_prof = (
        await db.get(ProviderProfile, payload.telephony_profile_id)
        if payload.telephony_profile_id is not None
        else None
    )
    if llm_prof is None or llm_prof.provider_type != "llm":
        raise HTTPException(status_code=400, detail="Invalid llm_profile_id.")
    if stt_prof is None or stt_prof.provider_type != "stt":
        raise HTTPException(status_code=400, detail="Invalid stt_profile_id.")
    if tts_prof is None or tts_prof.provider_type != "tts":
        raise HTTPException(status_code=400, detail="Invalid tts_profile_id.")
    if payload.telephony_profile_id is not None and (
        tel_prof is None or tel_prof.provider_type != "telephony"
    ):
        raise HTTPException(status_code=400, detail="Invalid telephony_profile_id.")

    # 4. Validate Prompt & Version
    prompt = await db.scalar(
        select(Prompt)
        .options(selectinload(Prompt.versions))
        .where(Prompt.id == payload.prompt_id)
    )
    if prompt is None:
        raise HTTPException(status_code=404, detail="Selected prompt not found.")

    selected_version: PromptVersion | None = None
    if payload.prompt_version_id is not None:
        selected_version = next(
            (v for v in prompt.versions if v.id == payload.prompt_version_id),
            None,
        )
        if selected_version is None:
            raise HTTPException(status_code=404, detail="Selected prompt_version_id not found.")
    elif prompt.versions:
        selected_version = next(
            (v for v in prompt.versions if v.status == "published"),
            prompt.versions[0],
        )

    effective_prompt_content = (
        payload.prompt_override_content.strip()
        if payload.prompt_override_content and payload.prompt_override_content.strip()
        else (selected_version.prompt_content if selected_version else "")
    )
    if not effective_prompt_content:
        raise HTTPException(status_code=400, detail="Resolved prompt content cannot be empty.")

    # 5-8. Transactional creation of Campaign, CampaignStudents, and Immutable Snapshot
    initial_status = "scheduled" if payload.scheduled_at is not None else "queued"
    campaign = Campaign(
        campaign_name=payload.campaign_name.strip(),
        description=payload.description.strip(),
        agent_id=agent.id,
        status=initial_status,
        scheduled_at=payload.scheduled_at,
        created_by=payload.created_by.strip(),
        total_students=len(found_students),
        completed_calls=0,
        failed_calls=0,
        pending_calls=len(found_students),
    )
    db.add(campaign)
    await db.flush()

    for stu in found_students:
        db.add(
            CampaignStudent(
                campaign_id=campaign.id,
                student_id=stu.id,
                status="pending",
                attempt_count=0,
                agent_context_snapshot=student_snapshots.get(stu.id),
                validation_status="valid",
            )
        )

    snapshot = CampaignConfigSnapshot(
        campaign_id=campaign.id,
        provider_configuration_snapshot={
            "llm": _safe_provider_snapshot_entry(llm_prof),
            "stt": _safe_provider_snapshot_entry(stt_prof),
            "tts": _safe_provider_snapshot_entry(tts_prof),
            "telephony": _safe_provider_snapshot_entry(tel_prof),
        },
        prompt_configuration_snapshot={
            "prompt_id": str(prompt.id),
            "prompt_name": prompt.prompt_name,
            "prompt_category": prompt.prompt_category,
            "version_id": str(selected_version.id) if selected_version else None,
            "version_number": selected_version.version_number if selected_version else None,
            "is_campaign_override": bool(
                payload.prompt_override_content and payload.prompt_override_content.strip()
            ),
            "prompt_content": effective_prompt_content,
        },
        campaign_settings_snapshot={
            "agent_key": agent.agent_key,
            "agent_display_name": agent.display_name,
            "agent_metadata": dict(agent.metadata_json or {}),
            "settings_override": dict(payload.settings_override),
            "student_field_schema_version": agent_schema.schema_version,
            "student_field_schema_snapshot": agent_schema.to_dict(),
        },
    )
    db.add(snapshot)
    await db.commit()

    # Safe Redis schedule metadata registration only (does NOT dial or run calls)
    queue = BackgroundJobQueue(redis_mgr.client)
    await queue.enqueue_campaign_schedule_metadata(
        campaign_id=str(campaign.id),
        agent_key=agent.agent_key,
        scheduled_at=payload.scheduled_at.isoformat() if payload.scheduled_at else None,
    )

    return await get_campaign(campaign.id, db)


@router.put("/{campaign_id}", response_model=CampaignOut)
async def update_campaign(
    campaign_id: UUID,
    payload: CampaignUpdate,
    db: AsyncSession = Depends(get_db),
) -> CampaignOut:
    camp = await db.get(Campaign, campaign_id)
    if camp is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Campaign not found.")
    if payload.campaign_name is not None:
        camp.campaign_name = payload.campaign_name.strip()
    if payload.description is not None:
        camp.description = payload.description.strip()
    if payload.scheduled_at is not None:
        camp.scheduled_at = payload.scheduled_at
    await db.commit()
    return await get_campaign(campaign_id, db)


async def _transition_campaign(
    campaign_id: UUID,
    target_status: str,
    allowed_from: set[str],
    db: AsyncSession,
) -> CampaignOut:
    camp = await db.get(Campaign, campaign_id)
    if camp is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Campaign not found.")
    if camp.status not in allowed_from:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot transition campaign from '{camp.status}' to '{target_status}'.",
        )
    camp.status = target_status
    await db.commit()
    return await get_campaign(campaign_id, db)


@router.post("/{campaign_id}/pause", response_model=CampaignOut)
async def pause_campaign(
    campaign_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> CampaignOut:
    return await _transition_campaign(
        campaign_id,
        "paused",
        {"scheduled", "queued", "running"},
        db,
    )


@router.post("/{campaign_id}/resume", response_model=CampaignOut)
async def resume_campaign(
    campaign_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> CampaignOut:
    return await _transition_campaign(
        campaign_id,
        "queued",
        {"paused", "draft"},
        db,
    )


@router.post("/{campaign_id}/stop", response_model=CampaignOut)
async def stop_campaign(
    campaign_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> CampaignOut:
    return await _transition_campaign(
        campaign_id,
        "stopped",
        {"draft", "scheduled", "queued", "running", "paused"},
        db,
    )


@router.get("/{campaign_id}/snapshot", response_model=CampaignSnapshotOut)
async def get_campaign_snapshot(
    campaign_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> CampaignSnapshotOut:
    snap = await db.scalar(
        select(CampaignConfigSnapshot).where(CampaignConfigSnapshot.campaign_id == campaign_id)
    )
    if snap is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Campaign configuration snapshot not found.",
        )
    return CampaignSnapshotOut.model_validate(snap)


@router.get("/{campaign_id}/schema", response_model=AgentStudentSchemaOut)
async def get_campaign_frozen_schema(
    campaign_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> AgentStudentSchemaOut:
    camp = await db.scalar(
        select(Campaign)
        .options(selectinload(Campaign.agent), selectinload(Campaign.snapshot))
        .where(Campaign.id == campaign_id)
    )
    if camp is None or camp.snapshot is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Campaign or snapshot not found.",
        )
    settings_snap = dict(camp.snapshot.campaign_settings_snapshot or {})
    agent_key = str(
        settings_snap.get("agent_key") or (camp.agent.agent_key if camp.agent else "")
    ).strip()
    display_name = str(
        settings_snap.get("agent_display_name")
        or (camp.agent.display_name if camp.agent else agent_key)
    ).strip()
    frozen = schema_from_snapshot(
        settings_snap.get("student_field_schema_snapshot"),
        agent_key=agent_key,
        display_name=display_name,
    )
    return AgentStudentSchemaOut.model_validate(frozen.to_dict())
