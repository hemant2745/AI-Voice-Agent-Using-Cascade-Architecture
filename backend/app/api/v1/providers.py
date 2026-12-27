from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_app_settings, get_db, get_encryptor
from app.core.config import REPO_ROOT_DIR, BackendSettings
from app.core.security import (
    CredentialConfigurationError,
    CredentialEncryptor,
    mask_credential,
    redact_sensitive_text,
)
from app.models.entities import ProviderProfile
from app.schemas.platform import (
    PaginatedResponse,
    ProviderProfileCreate,
    ProviderProfileOut,
    ProviderProfileUpdate,
    ProviderTestOut,
)

router = APIRouter(prefix="/api/v1/providers", tags=["Providers"])


def _to_out(profile: ProviderProfile) -> ProviderProfileOut:
    return ProviderProfileOut(
        id=profile.id,
        name=profile.name,
        provider_type=profile.provider_type,
        provider_name=profile.provider_name,
        model_name=profile.model_name,
        voice_name=profile.voice_name,
        configuration=profile.configuration or {},
        has_credentials=bool(profile.encrypted_credentials),
        masked_credential=profile.credential_hint or ("Configured (encrypted)" if profile.encrypted_credentials else "Not configured"),
        is_default=profile.is_default,
        is_active=profile.is_active,
        created_at=profile.created_at,
        updated_at=profile.updated_at,
    )


@router.get("", response_model=PaginatedResponse[ProviderProfileOut])
async def list_providers(
    provider_type: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> PaginatedResponse[ProviderProfileOut]:
    stmt = select(ProviderProfile).order_by(
        ProviderProfile.provider_type.asc(),
        ProviderProfile.is_default.desc(),
        ProviderProfile.created_at.desc(),
    )
    if provider_type:
        stmt = stmt.where(ProviderProfile.provider_type == provider_type)
    rows = (await db.scalars(stmt)).all()
    total = len(rows)
    start = (page - 1) * page_size
    return PaginatedResponse(
        items=[_to_out(p) for p in rows[start : start + page_size]],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{provider_id}", response_model=ProviderProfileOut)
async def get_provider(
    provider_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> ProviderProfileOut:
    profile = await db.get(ProviderProfile, provider_id)
    if profile is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Provider profile not found.")
    return _to_out(profile)


@router.post("", response_model=ProviderProfileOut, status_code=status.HTTP_201_CREATED)
async def create_provider(
    payload: ProviderProfileCreate,
    db: AsyncSession = Depends(get_db),
    encryptor: CredentialEncryptor = Depends(get_encryptor),
) -> ProviderProfileOut:
    encrypted_secret = ""
    hint = ""
    if payload.api_key and payload.api_key.strip():
        try:
            encrypted_secret = encryptor.encrypt(payload.api_key)
        except CredentialConfigurationError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            ) from exc
        hint = mask_credential(payload.api_key)

    if payload.is_default:
        await db.execute(
            update(ProviderProfile)
            .where(ProviderProfile.provider_type == payload.provider_type)
            .values(is_default=False)
        )

    profile = ProviderProfile(
        name=payload.name.strip(),
        provider_type=payload.provider_type,
        provider_name=payload.provider_name.strip().lower(),
        model_name=payload.model_name.strip(),
        voice_name=payload.voice_name.strip() if payload.voice_name else None,
        configuration=payload.configuration,
        encrypted_credentials=encrypted_secret,
        credential_hint=hint,
        is_default=payload.is_default,
        is_active=payload.is_active,
    )
    db.add(profile)
    await db.commit()
    await db.refresh(profile)
    return _to_out(profile)


@router.put("/{provider_id}", response_model=ProviderProfileOut)
async def update_provider(
    provider_id: UUID,
    payload: ProviderProfileUpdate,
    db: AsyncSession = Depends(get_db),
    encryptor: CredentialEncryptor = Depends(get_encryptor),
) -> ProviderProfileOut:
    profile = await db.get(ProviderProfile, provider_id)
    if profile is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Provider profile not found.")

    if payload.name is not None:
        profile.name = payload.name.strip()
    if payload.model_name is not None:
        profile.model_name = payload.model_name.strip()
    if payload.voice_name is not None:
        profile.voice_name = payload.voice_name.strip() or None
    if payload.configuration is not None:
        profile.configuration = payload.configuration
    if payload.is_active is not None:
        profile.is_active = payload.is_active
    if payload.api_key is not None and payload.api_key.strip():
        try:
            profile.encrypted_credentials = encryptor.encrypt(payload.api_key)
        except CredentialConfigurationError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            ) from exc
        profile.credential_hint = mask_credential(payload.api_key)

    if payload.is_default is True:
        await db.execute(
            update(ProviderProfile)
            .where(ProviderProfile.provider_type == profile.provider_type)
            .values(is_default=False)
        )
        profile.is_default = True
    elif payload.is_default is False:
        profile.is_default = False

    await db.commit()
    await db.refresh(profile)
    return _to_out(profile)


@router.delete(
    "/{provider_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
async def delete_provider(
    provider_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> Response:
    profile = await db.get(ProviderProfile, provider_id)
    if profile is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Provider profile not found.")
    await db.delete(profile)
    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{provider_id}/set-default", response_model=ProviderProfileOut)
async def set_default_provider(
    provider_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> ProviderProfileOut:
    profile = await db.get(ProviderProfile, provider_id)
    if profile is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Provider profile not found.")
    await db.execute(
        update(ProviderProfile)
        .where(ProviderProfile.provider_type == profile.provider_type)
        .values(is_default=False)
    )
    profile.is_default = True
    await db.commit()
    await db.refresh(profile)
    return _to_out(profile)


@router.post("/{provider_id}/test", response_model=ProviderTestOut)
async def test_provider_connection(
    provider_id: UUID,
    request: Request,
    db: AsyncSession = Depends(get_db),
    encryptor: CredentialEncryptor = Depends(get_encryptor),
    settings: BackendSettings = Depends(get_app_settings),
) -> ProviderTestOut:
    profile = await db.get(ProviderProfile, provider_id)
    if profile is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Provider profile not found.")

    now = datetime.now(timezone.utc)
    if profile.provider_type == "telephony":
        cfg = dict(profile.configuration or {})
        missing: list[str] = []
        if profile.provider_name == "vobiz":
            if not profile.encrypted_credentials:
                missing.append("auth_token")
            if not str(cfg.get("auth_id") or "").strip():
                missing.append("auth_id")
            if not str(cfg.get("from_number") or cfg.get("caller_id") or "").strip():
                missing.append("from_number")
            if not str(cfg.get("number_category") or "").strip():
                missing.append("number_category")
            if not str(cfg.get("agent_calling_classification") or "").strip():
                missing.append("agent_calling_classification")
            if not settings.vobiz_public_webhook_base_url.strip().startswith("https://"):
                missing.append("VOBIZ_PUBLIC_WEBHOOK_BASE_URL")
            if not settings.vobiz_public_ws_base_url.strip().startswith("wss://"):
                missing.append("VOBIZ_PUBLIC_WS_BASE_URL")

        if not settings.telephony_enabled:
            detail = (
                f"Missing Vobiz sandbox prerequisites: {', '.join(missing)}."
                if missing
                else "Structural Vobiz configuration is complete (external API skipped while TELEPHONY_ENABLED=false)."
            )
            return ProviderTestOut(
                provider_id=profile.id,
                provider_name=profile.provider_name,
                provider_type=profile.provider_type,
                simulated=True,
                ok=False,
                latency_ms=0,
                message=detail,
                checked_at=now,
            )

        if missing or profile.provider_name != "vobiz":
            return ProviderTestOut(
                provider_id=profile.id,
                provider_name=profile.provider_name,
                provider_type=profile.provider_type,
                simulated=True,
                ok=False,
                latency_ms=0,
                message=(
                    f"Missing Vobiz sandbox prerequisites: {', '.join(missing)}."
                    if missing
                    else f"Live connection check not implemented for telephony provider '{profile.provider_name}'."
                ),
                checked_at=now,
            )

        # Strict read-only Vobiz authentication probe (`GET /Account/{auth_id}/numbers`, zero dialing)
        try:
            auth_token = encryptor.decrypt(profile.encrypted_credentials).strip()
        except CredentialConfigurationError as exc:
            return ProviderTestOut(
                provider_id=profile.id,
                provider_name=profile.provider_name,
                provider_type=profile.provider_type,
                simulated=False,
                ok=False,
                latency_ms=0,
                message=redact_sensitive_text(str(exc)),
                checked_at=now,
            )

        if str(REPO_ROOT_DIR) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT_DIR))
        from telephony.base import TelephonyError
        from telephony.vobiz_client import VobizClientConfig, VobizRestClient

        auth_id = str(cfg.get("auth_id") or "").strip()
        injected_client = getattr(request.app.state, "vobiz_test_http_client", None)
        vobiz_client = VobizRestClient(
            VobizClientConfig(
                auth_id=auth_id,
                auth_token=auth_token,
                api_base_url=str(cfg.get("api_base_url") or settings.vobiz_api_base_url),
            ),
            http_client=injected_client,
        )
        t0 = time.perf_counter()
        try:
            numbers = await vobiz_client.list_numbers()
            elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000.0)))
            return ProviderTestOut(
                provider_id=profile.id,
                provider_name=profile.provider_name,
                provider_type=profile.provider_type,
                simulated=False,
                ok=True,
                latency_ms=elapsed_ms,
                message=f"Authenticated Vobiz read-only API check succeeded (numbers={len(numbers)}).",
                checked_at=datetime.now(timezone.utc),
            )
        except TelephonyError as exc:
            elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000.0)))
            safe_err = redact_sensitive_text(str(exc)).replace(auth_token, "[REDACTED]")
            return ProviderTestOut(
                provider_id=profile.id,
                provider_name=profile.provider_name,
                provider_type=profile.provider_type,
                simulated=False,
                ok=False,
                latency_ms=elapsed_ms,
                message=safe_err,
                checked_at=datetime.now(timezone.utc),
            )
        finally:
            await vobiz_client.close()

    return ProviderTestOut(
        provider_id=profile.id,
        provider_name=profile.provider_name,
        provider_type=profile.provider_type,
        simulated=True,
        ok=True,
        latency_ms=145,
        message=(
            f"SIMULATED DEMO RESULT: Profile '{profile.name}' validated structurally "
            f"(external {profile.provider_name} API was NOT called)."
        ),
        checked_at=now,
    )
