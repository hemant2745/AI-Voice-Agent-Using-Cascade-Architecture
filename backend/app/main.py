from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import (
    agents,
    billing,
    calls,
    campaigns,
    health,
    playground,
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
from app.core.security import CredentialEncryptor, redact_sensitive_text
from app.services.agent_discovery import sync_discovered_agents_and_defaults
from app.api.v1.playground import get_or_init_playground_manager
from app.api.v1.telephony import get_or_init_telephony_registry
from app.workers.runner import build_concurrent_campaign_worker


def create_app(custom_settings: BackendSettings | None = None) -> FastAPI:
    app_settings = custom_settings or get_settings()
    if custom_settings is None:
        validate_production_runtime_settings(app_settings)
    logger = configure_backend_logging(app_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db_mgr = DatabaseManager(
            app_settings.database_url,
            pool_size=app_settings.db_pool_size,
            max_overflow=app_settings.db_max_overflow,
            pool_timeout=app_settings.db_pool_timeout_seconds,
        )
        redis_mgr = RedisManager(app_settings.redis_url)
        encryptor = CredentialEncryptor(app_settings.credential_encryption_key)

        app.state.settings = app_settings
        app.state.db_manager = db_mgr
        app.state.redis_manager = redis_mgr
        app.state.encryptor = encryptor
        registry = get_or_init_telephony_registry(app, app_settings)
        playground_manager = get_or_init_playground_manager(
            app, settings=app_settings, encryptor=encryptor
        )

        db_ok, db_detail = await db_mgr.check_health()
        redis_ok, redis_detail = await redis_mgr.check_health()
        schema_ready = False
        if db_ok:
            await verify_database_schema_compatibility(
                db_mgr,
                database_url=app_settings.database_url,
            )
            schema_ready = True
            try:
                async with db_mgr.session_factory() as session:
                    synced = await sync_discovered_agents_and_defaults(
                        session,
                        agents_dir=app_settings.agents_discovery_dir,
                        prompts_dir=app_settings.prompts_dir,
                    )
                    logger.info("Synchronized %d production voice agents on startup.", len(synced))
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Agent discovery sync skipped during startup: %s",
                    redact_sensitive_text(f"{type(exc).__name__}: {exc}"),
                )
        else:
            logger.warning("Database unreachable at startup; discovery sync deferred.")

        worker_stop_event = asyncio.Event()
        worker_task: asyncio.Task[Any] | None = None
        single_worker_lock = asyncio.Lock()
        app.state.embedded_worker = None
        app.state.embedded_worker_stop_event = worker_stop_event
        app.state.embedded_worker_task = None
        app.state.embedded_worker_healthy = False
        app.state.embedded_worker_detail = "disabled" if not app_settings.embedded_worker_enabled else "starting"
        app.state.embedded_worker_restarts = 0

        async def _wait_stop_or_backoff(delay_seconds: float) -> bool:
            """Return True if shutdown was signaled during backoff."""
            try:
                await asyncio.wait_for(worker_stop_event.wait(), timeout=delay_seconds)
                return True
            except asyncio.TimeoutError:
                return worker_stop_event.is_set()

        if app_settings.embedded_worker_enabled:
            initial_worker: Any | None = None
            if db_ok and redis_ok and schema_ready:
                initial_worker = build_concurrent_campaign_worker(
                    app_settings,
                    db_mgr=db_mgr,
                    redis_mgr=redis_mgr,
                    encryptor=encryptor,
                    telephony_registry=registry,
                )
                app.state.embedded_worker = initial_worker
                app.state.embedded_worker_healthy = True
                app.state.embedded_worker_detail = "running"
            else:
                app.state.embedded_worker_healthy = False
                app.state.embedded_worker_detail = (
                    f"waiting dependencies (db={db_detail}, redis={redis_detail})"
                )
                logger.warning(
                    "Embedded campaign voice worker waiting for dependencies (db=%s, redis=%s).",
                    db_detail,
                    redis_detail,
                )

            async def _supervise_embedded_worker(
                precreated_worker: Any | None,
                initial_db_ok: bool,
                initial_redis_ok: bool,
                initial_schema_ready: bool,
            ) -> None:
                nonlocal schema_ready
                active_worker = precreated_worker
                cur_db_ok = initial_db_ok
                cur_redis_ok = initial_redis_ok
                cur_db_detail = db_detail
                cur_redis_detail = redis_detail
                schema_ready = initial_schema_ready
                dep_failures = 0
                restart_failures = 0
                first_pass = True

                while not worker_stop_event.is_set():
                    if not first_pass:
                        cur_db_ok, cur_db_detail = await db_mgr.check_health()
                        cur_redis_ok, cur_redis_detail = await redis_mgr.check_health()
                    first_pass = False

                    if not (cur_db_ok and cur_redis_ok):
                        active_worker = None
                        dep_failures += 1
                        app.state.embedded_worker_healthy = False
                        app.state.embedded_worker_detail = (
                            f"waiting dependencies (db={cur_db_detail}, redis={cur_redis_detail})"
                        )
                        backoff_s = min(30.0, 1.0 * (2 ** min(dep_failures - 1, 5)))
                        if await _wait_stop_or_backoff(backoff_s):
                            break
                        continue

                    dep_failures = 0
                    if not schema_ready:
                        try:
                            await verify_database_schema_compatibility(
                                db_mgr,
                                database_url=app_settings.database_url,
                            )
                            async with db_mgr.session_factory() as session:
                                synced = await sync_discovered_agents_and_defaults(
                                    session,
                                    agents_dir=app_settings.agents_discovery_dir,
                                    prompts_dir=app_settings.prompts_dir,
                                )
                                logger.info(
                                    "Deferred startup synced %d production voice agents.",
                                    len(synced),
                                )
                            schema_ready = True
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:  # noqa: BLE001
                            dep_failures += 1
                            app.state.embedded_worker_healthy = False
                            app.state.embedded_worker_detail = (
                                f"schema/startup check failed ({type(exc).__name__})"
                            )
                            logger.warning(
                                "Deferred schema/agent sync failed: %s",
                                redact_sensitive_text(f"{type(exc).__name__}: {exc}"),
                            )
                            backoff_s = min(30.0, 1.0 * (2 ** min(dep_failures - 1, 5)))
                            if await _wait_stop_or_backoff(backoff_s):
                                break
                            continue

                    if active_worker is None:
                        while not worker_stop_event.is_set():
                            active_sessions = await registry.active_session_count()
                            if active_sessions == 0:
                                break
                            app.state.embedded_worker_detail = (
                                f"waiting for {active_sessions} active call session(s) before restart"
                            )
                            logger.warning(
                                "Deferring embedded worker restart while %d call session(s) remain active.",
                                active_sessions,
                            )
                            if await _wait_stop_or_backoff(1.0):
                                break
                        if worker_stop_event.is_set():
                            break
                        active_worker = build_concurrent_campaign_worker(
                            app_settings,
                            db_mgr=db_mgr,
                            redis_mgr=redis_mgr,
                            encryptor=encryptor,
                            telephony_registry=registry,
                        )

                    app.state.embedded_worker = active_worker
                    app.state.embedded_worker_healthy = True
                    app.state.embedded_worker_detail = "running"

                    try:
                        async with single_worker_lock:
                            await active_worker.run_loop(worker_stop_event)
                        if worker_stop_event.is_set():
                            break
                        # Unexpected clean return while stop was not signaled
                        restart_failures += 1
                        app.state.embedded_worker_restarts = restart_failures
                        app.state.embedded_worker_healthy = False
                        app.state.embedded_worker_detail = "exited unexpectedly; restarting"
                        logger.error(
                            "Embedded campaign voice worker exited unexpectedly without stop signal (restart=%d).",
                            restart_failures,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        restart_failures += 1
                        app.state.embedded_worker_restarts = restart_failures
                        app.state.embedded_worker_healthy = False
                        app.state.embedded_worker_detail = (
                            f"restarting after {type(exc).__name__}"
                        )
                        logger.error(
                            "Embedded campaign voice worker crashed (restart=%d): %s",
                            restart_failures,
                            redact_sensitive_text(f"{type(exc).__name__}: {exc}"),
                        )

                    active_worker = None
                    backoff_s = min(
                        30.0,
                        max(float(app_settings.worker_poll_interval_seconds), 0.5)
                        * (2 ** min(max(restart_failures - 1, 0), 6)),
                    )
                    if await _wait_stop_or_backoff(backoff_s):
                        break

            def _on_worker_task_done(done_task: asyncio.Task[Any]) -> None:
                if worker_stop_event.is_set():
                    if not done_task.cancelled():
                        exc = done_task.exception()
                        if exc is not None:
                            logger.warning(
                                "Embedded campaign voice worker finished with error during shutdown: %s",
                                redact_sensitive_text(f"{type(exc).__name__}: {exc}"),
                            )
                    app.state.embedded_worker_healthy = False
                    if app.state.embedded_worker_detail != "shutdown_timeout_stuck":
                        app.state.embedded_worker_detail = "stopped"
                    return
                app.state.embedded_worker_healthy = False
                if done_task.cancelled():
                    app.state.embedded_worker_detail = "cancelled unexpectedly"
                    logger.error("Embedded campaign voice worker supervisor task was cancelled unexpectedly.")
                    return
                exc = done_task.exception()
                if exc is not None:
                    app.state.embedded_worker_detail = f"terminated ({type(exc).__name__})"
                    logger.error(
                        "Embedded campaign voice worker supervisor terminated: %s",
                        redact_sensitive_text(f"{type(exc).__name__}: {exc}"),
                    )
                else:
                    app.state.embedded_worker_detail = "terminated unexpectedly"
                    logger.error("Embedded campaign voice worker supervisor exited unexpectedly.")

            worker_task = asyncio.create_task(
                _supervise_embedded_worker(initial_worker, db_ok, redis_ok, schema_ready),
                name="embedded-campaign-voice-worker",
            )
            worker_task.add_done_callback(_on_worker_task_done)
            app.state.embedded_worker_task = worker_task
            if initial_worker is not None:
                logger.info(
                    "Embedded campaign voice worker started (worker_id=%s, max_concurrent=%d, telephony_enabled=%s).",
                    app_settings.worker_routing_id,
                    app_settings.max_concurrent_calls,
                    app_settings.telephony_enabled,
                )

        try:
            yield
        finally:
            worker_stop_event.set()
            shutdown_timeout = max(1.0, float(app_settings.shutdown_grace_period_seconds) + 5.0)
            worker_still_pending = False
            try:
                if worker_task is not None:
                    done, pending = await asyncio.wait(
                        {worker_task},
                        timeout=shutdown_timeout,
                    )
                    if pending:
                        logger.error(
                            "Embedded campaign voice worker did not stop within %.1fs; cancelling task.",
                            shutdown_timeout,
                        )
                        worker_task.cancel()
                        done, pending = await asyncio.wait(
                            {worker_task},
                            timeout=3.0,
                        )
                        if pending:
                            worker_still_pending = True
                            logger.error(
                                "Embedded campaign voice worker remains cancellation-stuck after 3.0s; "
                                "proceeding directly to Redis and DB cleanup."
                            )
                    if done:
                        for finished_task in done:
                            if not finished_task.cancelled():
                                exc = finished_task.exception()
                                if exc is not None:
                                    logger.warning(
                                        "Embedded campaign voice worker stopped with error: %s",
                                        redact_sensitive_text(f"{type(exc).__name__}: {exc}"),
                                    )
            finally:
                app.state.embedded_worker_healthy = False
                app.state.embedded_worker_detail = (
                    "shutdown_timeout_stuck" if worker_still_pending else "stopped"
                )
                try:
                    await playground_manager.shutdown()
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Playground manager shutdown warning: %s",
                        redact_sensitive_text(f"{type(exc).__name__}: {exc}"),
                    )
                try:
                    await redis_mgr.close()
                finally:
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
    app.include_router(playground.router)

    return app


app = create_app()
