from __future__ import annotations

import json
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import get_app_settings, get_db
from app.core.config import BackendSettings
from app.models.entities import Student, StudentAgentProfile
from app.schemas.platform import (
    ImportRowError,
    PaginatedResponse,
    StudentAgentProfileOut,
    StudentAgentProfileUpsert,
    StudentCreate,
    StudentImportPreviewResponse,
    StudentImportPreviewRow,
    StudentImportResult,
    StudentOut,
    StudentUpdate,
    StudentValidationRequest,
    StudentValidationResponse,
)
from app.services.agent_schemas import (
    build_effective_student_payload,
    extract_profile_storage_dict,
    get_agent_student_schema,
    masked_student_log_label,
    validate_and_normalize_agent_data,
)
from app.services.student_import import (
    auto_map_headers_to_schema,
    extract_spreadsheet_headers,
    mask_phone_number,
    normalize_indian_phone,
    parse_uploaded_spreadsheet,
    validate_agent_spreadsheet_row,
    validate_student_row,
)

logger = logging.getLogger("cv_platform_backend.students")

router = APIRouter(prefix="/api/v1/students", tags=["Students"])


def _profile_to_out(prof: StudentAgentProfile) -> StudentAgentProfileOut:
    return StudentAgentProfileOut(
        id=prof.id,
        student_id=prof.student_id,
        agent_key=prof.agent_key,
        schema_version=prof.schema_version,
        profile_data=dict(prof.profile_data or {}),
        is_complete=bool(prof.is_complete),
        missing_required_fields=list(prof.missing_required_fields or []),
        created_at=prof.created_at,
        updated_at=prof.updated_at,
    )


def _to_out(stu: Student) -> StudentOut:
    masked, last4 = mask_phone_number(stu.phone_number)
    profiles_map = {
        prof.agent_key: _profile_to_out(prof)
        for prof in (stu.agent_profiles or [])
    }
    return StudentOut(
        id=stu.id,
        student_name=stu.student_name,
        phone_number_masked=masked,
        phone_last4=last4,
        email=stu.email,
        course=stu.course,
        university=stu.university,
        qualification=stu.qualification,
        additional_data=stu.additional_data or {},
        agent_profiles=profiles_map,
        created_at=stu.created_at,
        updated_at=stu.updated_at,
    )


async def _load_student_with_profiles(db: AsyncSession, student_id: UUID) -> Student | None:
    return await db.scalar(
        select(Student)
        .options(selectinload(Student.agent_profiles))
        .where(Student.id == student_id)
    )


def _sync_legacy_summary_columns(stu: Student, normalized: dict) -> None:
    if normalized.get("email"):
        stu.email = str(normalized["email"]).strip()
    prog = normalized.get("program_name") or normalized.get("course_name")
    if prog and not stu.course:
        stu.course = str(prog).strip()
    uni = normalized.get("university_name") or normalized.get("preferred_university")
    if uni and not stu.university:
        stu.university = str(uni).strip()
    if normalized.get("qualification") and not stu.qualification:
        stu.qualification = str(normalized["qualification"]).strip()


async def _upsert_student_agent_profile(
    db: AsyncSession,
    *,
    stu: Student,
    agent_key: str,
    agent_data: dict,
    strict_required: bool,
) -> StudentAgentProfile:
    schema = get_agent_student_schema(agent_key)
    combined = build_effective_student_payload(
        student_name=stu.student_name,
        phone_number=stu.phone_number,
        email=stu.email,
        course=stu.course,
        university=stu.university,
        qualification=stu.qualification,
        additional_data=stu.additional_data,
        profile_data=agent_data,
    )
    normalized, missing_req, errors = validate_and_normalize_agent_data(
        schema,
        combined,
        strict_required=strict_required,
    )
    if errors:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="; ".join(errors),
        )

    _sync_legacy_summary_columns(stu, normalized)
    profile_payload = extract_profile_storage_dict(schema, normalized)

    existing = await db.scalar(
        select(StudentAgentProfile).where(
            StudentAgentProfile.student_id == stu.id,
            StudentAgentProfile.agent_key == schema.agent_key,
        )
    )
    if existing is None:
        existing = StudentAgentProfile(
            student_id=stu.id,
            agent_key=schema.agent_key,
            schema_version=schema.schema_version,
            profile_data=profile_payload,
            is_complete=len(missing_req) == 0,
            missing_required_fields=missing_req,
        )
        db.add(existing)
    else:
        existing.schema_version = schema.schema_version
        existing.profile_data = profile_payload
        existing.is_complete = len(missing_req) == 0
        existing.missing_required_fields = missing_req
    await db.flush()
    return existing


@router.get("", response_model=PaginatedResponse[StudentOut])
async def list_students(
    search: str | None = Query(default=None),
    agent_key: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> PaginatedResponse[StudentOut]:
    stmt = (
        select(Student)
        .options(selectinload(Student.agent_profiles))
        .order_by(Student.created_at.desc())
    )
    if search and search.strip():
        q = f"%{search.strip()}%"
        stmt = stmt.where(
            or_(
                Student.student_name.ilike(q),
                Student.course.ilike(q),
                Student.university.ilike(q),
            )
        )
    if agent_key and agent_key.strip():
        ak = agent_key.strip()
        stmt = stmt.where(
            Student.agent_profiles.any(StudentAgentProfile.agent_key == ak)
        )
    rows = (await db.scalars(stmt)).all()
    total = len(rows)
    start = (page - 1) * page_size
    return PaginatedResponse(
        items=[_to_out(s) for s in rows[start : start + page_size]],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.post("/validate", response_model=StudentValidationResponse)
async def validate_student_payload(
    request: StudentValidationRequest,
) -> StudentValidationResponse:
    schema = get_agent_student_schema(request.agent_key)
    normalized, missing_req, errors = validate_and_normalize_agent_data(
        schema,
        request.payload,
        strict_required=request.strict_required,
    )
    return StudentValidationResponse(
        agent_key=schema.agent_key,
        schema_version=schema.schema_version,
        valid=len(errors) == 0 and (len(missing_req) == 0 if request.strict_required else True),
        normalized_data=normalized,
        missing_required_fields=missing_req,
        errors=errors,
    )


@router.get("/{student_id}", response_model=StudentOut)
async def get_student(
    student_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> StudentOut:
    stu = await _load_student_with_profiles(db, student_id)
    if stu is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Student not found.")
    return _to_out(stu)


@router.get("/{student_id}/agent-profiles/{agent_key}", response_model=StudentAgentProfileOut)
async def get_student_agent_profile(
    student_id: UUID,
    agent_key: str,
    db: AsyncSession = Depends(get_db),
) -> StudentAgentProfileOut:
    stu = await _load_student_with_profiles(db, student_id)
    if stu is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Student not found.")
    schema = get_agent_student_schema(agent_key)
    existing = next((p for p in stu.agent_profiles if p.agent_key == schema.agent_key), None)
    if existing is not None:
        return _profile_to_out(existing)
    combined = build_effective_student_payload(
        student_name=stu.student_name,
        phone_number=stu.phone_number,
        email=stu.email,
        course=stu.course,
        university=stu.university,
        qualification=stu.qualification,
        additional_data=stu.additional_data,
        profile_data=None,
    )
    normalized, missing_req, _ = validate_and_normalize_agent_data(
        schema,
        combined,
        strict_required=False,
    )
    return StudentAgentProfileOut(
        id=None,
        student_id=stu.id,
        agent_key=schema.agent_key,
        schema_version=schema.schema_version,
        profile_data=extract_profile_storage_dict(schema, normalized),
        is_complete=len(missing_req) == 0,
        missing_required_fields=missing_req,
    )


@router.put("/{student_id}/agent-profiles/{agent_key}", response_model=StudentAgentProfileOut)
async def upsert_student_agent_profile_endpoint(
    student_id: UUID,
    agent_key: str,
    payload: StudentAgentProfileUpsert,
    db: AsyncSession = Depends(get_db),
) -> StudentAgentProfileOut:
    stu = await _load_student_with_profiles(db, student_id)
    if stu is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Student not found.")
    profile = await _upsert_student_agent_profile(
        db,
        stu=stu,
        agent_key=agent_key,
        agent_data=dict(payload.profile_data or {}),
        strict_required=payload.strict_required,
    )
    await db.commit()
    await db.refresh(profile)
    return _profile_to_out(profile)


@router.post("", response_model=StudentOut, status_code=status.HTTP_201_CREATED)
async def create_student(
    payload: StudentCreate,
    db: AsyncSession = Depends(get_db),
) -> StudentOut:
    normalized = normalize_indian_phone(payload.phone_number)
    if not normalized:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid Indian phone number. Provide a 10-digit mobile number.",
        )

    existing = await db.scalar(select(Student).where(Student.phone_number == normalized))
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A student with this normalized phone number already exists.",
        )

    merged_additional = dict(payload.additional_data or {})
    if payload.agent_key:
        schema = get_agent_student_schema(payload.agent_key)
        candidate_input = build_effective_student_payload(
            student_name=payload.student_name.strip(),
            phone_number=normalized,
            email=payload.email.strip() if payload.email else None,
            course=payload.course.strip() if payload.course else None,
            university=payload.university.strip() if payload.university else None,
            qualification=payload.qualification.strip() if payload.qualification else None,
            additional_data=merged_additional,
            profile_data=payload.agent_data,
        )
        norm_data, missing_req, errors = validate_and_normalize_agent_data(
            schema,
            candidate_input,
            strict_required=payload.strict_validation,
        )
        if errors:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="; ".join(errors),
            )
    else:
        schema = None
        norm_data = {}
        missing_req = []

    course_val = (
        payload.course.strip()
        if payload.course and payload.course.strip()
        else (norm_data.get("program_name") or norm_data.get("course_name"))
    )
    univ_val = (
        payload.university.strip()
        if payload.university and payload.university.strip()
        else (norm_data.get("university_name") or norm_data.get("preferred_university"))
    )
    qual_val = (
        payload.qualification.strip()
        if payload.qualification and payload.qualification.strip()
        else norm_data.get("qualification")
    )
    email_val = (
        payload.email.strip()
        if payload.email and payload.email.strip()
        else norm_data.get("email")
    )

    stu = Student(
        student_name=payload.student_name.strip(),
        phone_number=normalized,
        email=email_val,
        course=course_val,
        university=univ_val,
        qualification=qual_val,
        additional_data=merged_additional,
    )
    db.add(stu)
    await db.flush()

    if schema is not None:
        db.add(
            StudentAgentProfile(
                student_id=stu.id,
                agent_key=schema.agent_key,
                schema_version=schema.schema_version,
                profile_data=extract_profile_storage_dict(schema, norm_data),
                is_complete=len(missing_req) == 0,
                missing_required_fields=missing_req,
            )
        )

    await db.commit()
    loaded = await _load_student_with_profiles(db, stu.id)
    assert loaded is not None
    logger.info("Saved student %s", masked_student_log_label(loaded.student_name, loaded.phone_number))
    return _to_out(loaded)


@router.put("/{student_id}", response_model=StudentOut)
async def update_student(
    student_id: UUID,
    payload: StudentUpdate,
    db: AsyncSession = Depends(get_db),
) -> StudentOut:
    stu = await _load_student_with_profiles(db, student_id)
    if stu is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Student not found.")

    if payload.student_name is not None:
        stu.student_name = payload.student_name.strip()
    if payload.phone_number is not None:
        normalized = normalize_indian_phone(payload.phone_number)
        if not normalized:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid Indian phone number.",
            )
        dup = await db.scalar(
            select(Student).where(Student.phone_number == normalized, Student.id != student_id)
        )
        if dup is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Phone number belongs to another student.",
            )
        stu.phone_number = normalized
    if payload.email is not None:
        stu.email = payload.email.strip() or None
    if payload.course is not None:
        stu.course = payload.course.strip() or None
    if payload.university is not None:
        stu.university = payload.university.strip() or None
    if payload.qualification is not None:
        stu.qualification = payload.qualification.strip() or None
    if payload.additional_data is not None:
        stu.additional_data = payload.additional_data

    if payload.agent_key:
        await _upsert_student_agent_profile(
            db,
            stu=stu,
            agent_key=payload.agent_key,
            agent_data=dict(payload.agent_data or {}),
            strict_required=payload.strict_validation,
        )

    await db.commit()
    loaded = await _load_student_with_profiles(db, stu.id)
    assert loaded is not None
    return _to_out(loaded)


@router.delete(
    "/{student_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
async def delete_student(
    student_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> Response:
    stu = await db.get(Student, student_id)
    if stu is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Student not found.")
    await db.delete(stu)
    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _parse_upload_and_mapping(
    filename: str,
    raw_bytes: bytes,
    column_mapping: str,
) -> tuple[list, dict[str, str]]:
    try:
        mapping = json.loads(column_mapping) if column_mapping else {}
        if not isinstance(mapping, dict):
            raise ValueError("column_mapping must be a JSON object.")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid column_mapping: {exc}",
        ) from exc

    try:
        parsed_rows = parse_uploaded_spreadsheet(filename, raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return parsed_rows, mapping


@router.post("/import/preview", response_model=StudentImportPreviewResponse)
async def preview_student_import(
    file: UploadFile = File(...),
    agent_key: str | None = Form(default=None),
    column_mapping: str = Form(default="{}"),
    db: AsyncSession = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> StudentImportPreviewResponse:
    filename = (file.filename or "upload.csv").strip()
    lower = filename.lower()
    if not (lower.endswith(".csv") or lower.endswith(".xlsx")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file format. Only .csv and .xlsx files are allowed.",
        )

    raw_bytes = await file.read(settings.max_upload_bytes + 1)
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Upload exceeds maximum allowed size ({settings.max_upload_bytes} bytes).",
        )

    parsed_rows, mapping = _parse_upload_and_mapping(filename, raw_bytes, column_mapping)
    headers = extract_spreadsheet_headers(parsed_rows)
    existing_phones = set((await db.scalars(select(Student.phone_number))).all())
    seen_in_file: set[str] = set()

    if agent_key:
        schema = get_agent_student_schema(agent_key)
        suggested = auto_map_headers_to_schema(headers, schema)
        applied = {**suggested, **{k: v for k, v in mapping.items() if v}}
    else:
        schema = None
        suggested = {}
        applied = dict(mapping)

    preview_rows: list[StudentImportPreviewRow] = []
    valid_count = 0
    dup_count = 0
    invalid_count = 0

    for row in parsed_rows:
        if schema is not None:
            normalized, missing_req, errors = validate_agent_spreadsheet_row(
                row,
                schema=schema,
                column_map=applied,
            )
            phone = normalized.get("phone_number") if normalized else None
            is_dup = bool(phone and (phone in seen_in_file or phone in existing_phones))
            if phone:
                seen_in_file.add(phone)
            is_valid = normalized is not None and not errors
            safe_preview = dict(normalized or row.raw)
            if safe_preview.get("phone_number"):
                masked_p, _ = mask_phone_number(str(safe_preview["phone_number"]))
                safe_preview["phone_number_masked"] = masked_p
            preview_rows.append(
                StudentImportPreviewRow(
                    row_number=row.row_number,
                    valid=is_valid and not is_dup,
                    is_duplicate=is_dup,
                    missing_required_fields=missing_req,
                    errors=errors,
                    normalized_preview=safe_preview,
                )
            )
        else:
            cleaned, err_reason = validate_student_row(row, applied)
            phone = cleaned.get("phone_number") if cleaned else None
            is_dup = bool(phone and (phone in seen_in_file or phone in existing_phones))
            if phone:
                seen_in_file.add(phone)
            is_valid = cleaned is not None and not err_reason
            missing_req = []
            errors = [err_reason] if err_reason else []
            preview_rows.append(
                StudentImportPreviewRow(
                    row_number=row.row_number,
                    valid=is_valid and not is_dup,
                    is_duplicate=is_dup,
                    missing_required_fields=missing_req,
                    errors=errors,
                    normalized_preview=cleaned or row.raw,
                )
            )

        if not is_valid:
            invalid_count += 1
        elif is_dup:
            dup_count += 1
        else:
            valid_count += 1

    return StudentImportPreviewResponse(
        filename=filename,
        agent_key=schema.agent_key if schema else None,
        headers=headers,
        suggested_mapping=suggested,
        applied_mapping=applied,
        total_rows=len(parsed_rows),
        valid_rows=valid_count,
        duplicate_rows=dup_count,
        invalid_rows=invalid_count,
        rows=preview_rows,
    )


@router.post("/import", response_model=StudentImportResult)
async def import_students(
    file: UploadFile = File(...),
    column_mapping: str = Form(default="{}"),
    agent_key: str | None = Form(default=None),
    update_existing_profiles: bool = Form(default=False),
    db: AsyncSession = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> StudentImportResult:
    filename = (file.filename or "upload.csv").strip()
    lower = filename.lower()
    if not (lower.endswith(".csv") or lower.endswith(".xlsx")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file format. Only .csv and .xlsx files are allowed.",
        )

    raw_bytes = await file.read(settings.max_upload_bytes + 1)
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Upload exceeds maximum allowed size ({settings.max_upload_bytes} bytes).",
        )

    parsed_rows, mapping = _parse_upload_and_mapping(filename, raw_bytes, column_mapping)
    existing_students_by_phone: dict[str, Student] = {
        stu.phone_number: stu
        for stu in (
            await db.scalars(select(Student).options(selectinload(Student.agent_profiles)))
        ).all()
    }
    seen_in_file: set[str] = set()

    inserted = 0
    updated = 0
    skipped = 0
    duplicate = 0
    invalid = 0
    errors: list[ImportRowError] = []
    inserted_ids: list[UUID] = []

    schema = get_agent_student_schema(agent_key) if agent_key else None
    headers = extract_spreadsheet_headers(parsed_rows)
    effective_mapping = (
        {**auto_map_headers_to_schema(headers, schema), **{k: v for k, v in mapping.items() if v}}
        if schema is not None
        else mapping
    )

    for row in parsed_rows:
        if schema is not None:
            normalized, _missing_req, row_errors = validate_agent_spreadsheet_row(
                row,
                schema=schema,
                column_map=effective_mapping,
            )
            if row_errors or normalized is None:
                invalid += 1
                skipped += 1
                errors.append(
                    ImportRowError(
                        row_number=row.row_number,
                        reason="; ".join(row_errors) if row_errors else "Validation failed",
                        raw_preview=row.raw,
                    )
                )
                continue

            phone = normalized["phone_number"]
            if phone in seen_in_file:
                duplicate += 1
                skipped += 1
                errors.append(
                    ImportRowError(
                        row_number=row.row_number,
                        reason="Duplicate phone number inside uploaded file.",
                        raw_preview=row.raw,
                    )
                )
                continue

            seen_in_file.add(phone)
            existing_stu = existing_students_by_phone.get(phone)
            if existing_stu is not None:
                if update_existing_profiles:
                    profile_payload = extract_profile_storage_dict(schema, normalized)
                    existing_prof = next(
                        (
                            p
                            for p in existing_stu.agent_profiles
                            if p.agent_key == schema.agent_key
                        ),
                        None,
                    )
                    if existing_prof is None:
                        db.add(
                            StudentAgentProfile(
                                student_id=existing_stu.id,
                                agent_key=schema.agent_key,
                                schema_version=schema.schema_version,
                                profile_data=profile_payload,
                                is_complete=True,
                                missing_required_fields=[],
                            )
                        )
                    else:
                        existing_prof.profile_data = profile_payload
                        existing_prof.schema_version = schema.schema_version
                        existing_prof.is_complete = True
                        existing_prof.missing_required_fields = []
                    _sync_legacy_summary_columns(existing_stu, normalized)
                    inserted_ids.append(existing_stu.id)
                    updated += 1
                else:
                    duplicate += 1
                    skipped += 1
                    errors.append(
                        ImportRowError(
                            row_number=row.row_number,
                            reason="Duplicate phone number (already exists in database).",
                            raw_preview=row.raw,
                        )
                    )
                continue

            extra = normalized.pop("_extra_columns", {})
            profile_payload = extract_profile_storage_dict(schema, normalized)
            stu = Student(
                student_name=normalized["student_name"],
                phone_number=phone,
                email=normalized.get("email"),
                course=normalized.get("program_name") or normalized.get("course_name"),
                university=normalized.get("university_name")
                or normalized.get("preferred_university"),
                qualification=normalized.get("qualification"),
                additional_data=extra if isinstance(extra, dict) else {},
            )
            db.add(stu)
            await db.flush()
            db.add(
                StudentAgentProfile(
                    student_id=stu.id,
                    agent_key=schema.agent_key,
                    schema_version=schema.schema_version,
                    profile_data=profile_payload,
                    is_complete=True,
                    missing_required_fields=[],
                )
            )
            existing_students_by_phone[phone] = stu
            inserted_ids.append(stu.id)
            inserted += 1
            continue

        # Legacy schema-agnostic spreadsheet import path preserved cleanly
        cleaned, err_reason = validate_student_row(row, mapping)
        if err_reason or cleaned is None:
            invalid += 1
            skipped += 1
            errors.append(
                ImportRowError(
                    row_number=row.row_number,
                    reason=err_reason or "Validation failed",
                    raw_preview=row.raw,
                )
            )
            continue

        phone = cleaned["phone_number"]
        if phone in seen_in_file or phone in existing_students_by_phone:
            duplicate += 1
            skipped += 1
            errors.append(
                ImportRowError(
                    row_number=row.row_number,
                    reason="Duplicate phone number (already exists in batch or database).",
                    raw_preview=row.raw,
                )
            )
            continue

        seen_in_file.add(phone)
        stu = Student(**cleaned)
        db.add(stu)
        await db.flush()
        existing_students_by_phone[phone] = stu
        inserted_ids.append(stu.id)
        inserted += 1

    await db.commit()
    return StudentImportResult(
        filename=filename,
        agent_key=schema.agent_key if schema else None,
        total_rows=len(parsed_rows),
        inserted=inserted,
        updated=updated,
        skipped=skipped,
        duplicate=duplicate,
        invalid=invalid,
        errors=errors,
        inserted_student_ids=inserted_ids,
    )
