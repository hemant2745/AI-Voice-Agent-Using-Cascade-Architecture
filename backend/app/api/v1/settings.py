from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db
from app.models.entities import PlatformSetting
from app.schemas.platform import PlatformSettingsPayload

router = APIRouter(prefix="/api/v1/settings", tags=["Settings"])

_DEFAULT_PAYLOAD = PlatformSettingsPayload().model_dump()


@router.get("", response_model=PlatformSettingsPayload)
async def get_platform_settings(
    db: AsyncSession = Depends(get_db),
) -> PlatformSettingsPayload:
    row = await db.scalar(select(PlatformSetting).where(PlatformSetting.setting_key == "general"))
    merged = dict(_DEFAULT_PAYLOAD)
    if row and isinstance(row.setting_value, dict):
        merged.update(row.setting_value)
    return PlatformSettingsPayload(**merged)


@router.put("", response_model=PlatformSettingsPayload)
async def update_platform_settings(
    payload: PlatformSettingsPayload,
    db: AsyncSession = Depends(get_db),
) -> PlatformSettingsPayload:
    row = await db.scalar(select(PlatformSetting).where(PlatformSetting.setting_key == "general"))
    data = payload.model_dump()
    if row is None:
        row = PlatformSetting(setting_key="general", setting_value=data)
        db.add(row)
    else:
        row.setting_value = data
    await db.commit()
    return PlatformSettingsPayload(**data)
