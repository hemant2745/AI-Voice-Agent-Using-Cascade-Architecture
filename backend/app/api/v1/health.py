from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from app.api.deps import get_app_settings, get_db_manager, get_redis_manager
from app.core.config import BackendSettings
from app.core.database import DatabaseManager
from app.core.redis_client import RedisManager
from app.schemas.platform import DependencyHealth, HealthResponse

router = APIRouter(tags=["Health"])


async def _build_health(
    settings: BackendSettings,
    db_mgr: DatabaseManager,
    redis_mgr: RedisManager,
) -> HealthResponse:
    db_ok, db_detail = await db_mgr.check_health()
    redis_ok, redis_detail = await redis_mgr.check_health()
    overall = "ok" if (db_ok and redis_ok) else "degraded"
    return HealthResponse(
        status=overall,
        environment=settings.app_env,
        database=DependencyHealth(
            status="healthy" if db_ok else "unhealthy",
            detail=db_detail,
        ),
        redis=DependencyHealth(
            status="healthy" if redis_ok else "unhealthy",
            detail=redis_detail,
        ),
        timestamp=datetime.now(timezone.utc),
    )


@router.get("/health", response_model=HealthResponse)
async def root_health(
    settings: BackendSettings = Depends(get_app_settings),
    db_mgr: DatabaseManager = Depends(get_db_manager),
    redis_mgr: RedisManager = Depends(get_redis_manager),
) -> HealthResponse:
    return await _build_health(settings, db_mgr, redis_mgr)


@router.get("/api/v1/health", response_model=HealthResponse)
async def api_v1_health(
    settings: BackendSettings = Depends(get_app_settings),
    db_mgr: DatabaseManager = Depends(get_db_manager),
    redis_mgr: RedisManager = Depends(get_redis_manager),
) -> HealthResponse:
    return await _build_health(settings, db_mgr, redis_mgr)
