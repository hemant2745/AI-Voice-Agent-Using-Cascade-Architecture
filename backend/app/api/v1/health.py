from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import JSONResponse

from app.api.deps import get_app_settings, get_db_manager, get_redis_manager
from app.core.config import BackendSettings
from app.core.database import DatabaseManager
from app.core.redis_client import RedisManager
from app.schemas.platform import DependencyHealth, HealthResponse

router = APIRouter(tags=["Health"])


def _evaluate_worker_health(
    request: Request,
    settings: BackendSettings,
) -> tuple[bool, DependencyHealth]:
    if not settings.embedded_worker_enabled:
        return True, DependencyHealth(status="healthy", detail="disabled")

    task = getattr(request.app.state, "embedded_worker_task", None)
    if task is None:
        return False, DependencyHealth(
            status="unhealthy",
            detail="embedded worker task missing",
        )
    if task.done():
        detail = "embedded worker terminated"
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                detail = f"embedded worker crashed ({type(exc).__name__})"
        return False, DependencyHealth(status="unhealthy", detail=detail)

    worker_ok = bool(getattr(request.app.state, "embedded_worker_healthy", False))
    worker_detail = str(getattr(request.app.state, "embedded_worker_detail", "") or "starting")
    if not worker_ok:
        return False, DependencyHealth(status="unhealthy", detail=worker_detail)
    return True, DependencyHealth(status="healthy", detail=worker_detail or "running")


async def _build_health(
    request: Request,
    settings: BackendSettings,
    db_mgr: DatabaseManager,
    redis_mgr: RedisManager,
) -> HealthResponse | Response:
    db_ok, db_detail = await db_mgr.check_health()
    redis_ok, redis_detail = await redis_mgr.check_health()
    worker_ok, worker_health = _evaluate_worker_health(request, settings)
    overall_ok = db_ok and redis_ok and worker_ok
    overall = "ok" if overall_ok else "degraded"
    payload = HealthResponse(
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
        worker=worker_health,
        timestamp=datetime.now(timezone.utc),
    )
    if not overall_ok:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(mode="json"),
        )
    return payload


@router.get("/health", response_model=HealthResponse)
async def root_health(
    request: Request,
    settings: BackendSettings = Depends(get_app_settings),
    db_mgr: DatabaseManager = Depends(get_db_manager),
    redis_mgr: RedisManager = Depends(get_redis_manager),
) -> HealthResponse | Response:
    return await _build_health(request, settings, db_mgr, redis_mgr)


@router.get("/api/v1/health", response_model=HealthResponse)
async def api_v1_health(
    request: Request,
    settings: BackendSettings = Depends(get_app_settings),
    db_mgr: DatabaseManager = Depends(get_db_manager),
    redis_mgr: RedisManager = Depends(get_redis_manager),
) -> HealthResponse | Response:
    return await _build_health(request, settings, db_mgr, redis_mgr)
