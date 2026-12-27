from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import (
    agents,
    billing,
    calls,
    campaigns,
    health,
    prompts,
    providers,
    settings as settings_router,
    students,
    telephony,
)
from app.core.config import BackendSettings, get_settings, validate_production_runtime_settings
from app.core.database import DatabaseManager, verify_database_schema_compatibility
from app.core.logging import configure_backend_logging
from app.core.redis_client import RedisManager
from app.core.security import CredentialEncryptor
from app.services.agent_discovery import sync_discovered_agents_and_defaults
from app.api.v1.telephony import get_or_init_telephony_registry


def create_app(custom_settings: BackendSettings | None = None) -> FastAPI:
    app_settings = custom_settings or get_settings()
    if custom_settings is None:
        validate_production_runtime_settings(app_settings)
    logger = configure_backend_logging(app_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db_mgr = DatabaseManager(app_settings.database_url)
        redis_mgr = RedisManager(app_settings.redis_url)
        encryptor = CredentialEncryptor(app_settings.credential_encryption_key)

        app.state.settings = app_settings
        app.state.db_manager = db_mgr
        app.state.redis_manager = redis_mgr
        app.state.encryptor = encryptor
        get_or_init_telephony_registry(app, app_settings)

        db_ok, _ = await db_mgr.check_health()
        if db_ok:
            await verify_database_schema_compatibility(
                db_mgr,
                database_url=app_settings.database_url,
            )
            try:
                async with db_mgr.session_factory() as session:
                    synced = await sync_discovered_agents_and_defaults(
                        session,
                        agents_dir=app_settings.agents_discovery_dir,
                        prompts_dir=app_settings.prompts_dir,
                    )
                    logger.info("Synchronized %d production voice agents on startup.", len(synced))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Agent discovery sync skipped during startup: %s", exc)
        else:
            logger.warning("Database unreachable at startup; discovery sync deferred.")

        try:
            yield
        finally:
            await redis_mgr.close()
            await db_mgr.dispose()

    app = FastAPI(
        title=app_settings.app_name,
        version="0.3.0",
        description="College Vidya AI Voice Calling Platform Control Plane (Phase 3 Foundation).",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(agents.router)
    app.include_router(providers.router)
    app.include_router(prompts.router)
    app.include_router(students.router)
    app.include_router(campaigns.router)
    app.include_router(calls.router)
    app.include_router(billing.router)
    app.include_router(settings_router.router)
    app.include_router(telephony.router)

    return app


app = create_app()
