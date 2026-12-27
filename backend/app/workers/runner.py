"""Standalone persistent worker entrypoint for Stage 8 containerized/AWS deployments."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from pathlib import Path
from typing import Any

from app.core.config import BackendSettings, REPO_ROOT_DIR, get_settings, validate_production_runtime_settings
from app.core.database import DatabaseManager, verify_database_schema_compatibility
from app.core.logging import configure_backend_logging
from app.core.redis_client import RedisManager
from app.core.security import CredentialEncryptor
from app.services.agent_discovery import sync_discovered_agents_and_defaults
from app.services.telephony_registry import RedisWorkerRouteStore, TelephonySessionRegistry
from app.services.voice_execution import VoiceExecutionService
from app.workers.concurrent_campaign_worker import ConcurrentCampaignWorker
from app.workers.queue import BackgroundJobQueue

if str(REPO_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_DIR))

logger = logging.getLogger("cv_platform_backend.worker_runner")


def build_concurrent_campaign_worker(
    settings: BackendSettings,
    *,
    db_mgr: DatabaseManager,
    encryptor: CredentialEncryptor,
    telephony_registry: TelephonySessionRegistry,
    redis_mgr: RedisManager | None = None,
    redis_client: Any | None = None,
) -> ConcurrentCampaignWorker:
    """Construct `BackgroundJobQueue`, `VoiceExecutionService`, and `ConcurrentCampaignWorker` using shared managers."""
    resolved_redis_client = (
        redis_client if redis_client is not None else getattr(redis_mgr, "client", None)
    )
    queue = BackgroundJobQueue(resolved_redis_client)

    execution_service = VoiceExecutionService(
        session_factory=db_mgr.session_factory,
        encryptor=encryptor,
        telephony_enabled=settings.telephony_enabled,
        telephony_registry=telephony_registry,
        public_webhook_base_url=settings.vobiz_public_webhook_base_url,
        public_ws_base_url=settings.vobiz_public_ws_base_url,
        ring_timeout_seconds=settings.vobiz_ring_timeout_seconds,
    )

    return ConcurrentCampaignWorker(
        session_factory=db_mgr.session_factory,
        execution_service=execution_service,
        queue=queue,
        worker_id=settings.worker_routing_id,
        max_concurrent_calls=settings.max_concurrent_calls,
        claim_ttl_seconds=settings.claim_ttl_seconds,
        stale_in_progress_seconds=settings.stale_in_progress_seconds,
        worker_poll_interval_seconds=settings.worker_poll_interval_seconds,
        shutdown_grace_period_seconds=settings.shutdown_grace_period_seconds,
        redis_lock_fail_closed=True,
        recover_on_poll=True,
        telephony_registry=telephony_registry,
        public_webhook_base_url=settings.vobiz_public_webhook_base_url,
        public_ws_base_url=settings.vobiz_public_ws_base_url,
        ring_timeout_seconds=settings.vobiz_ring_timeout_seconds,
    )


def build_worker_components(
    settings: BackendSettings,
) -> tuple[DatabaseManager, RedisManager, ConcurrentCampaignWorker]:
    """Construct persistent DB/Redis managers, VoiceExecutionService, and ConcurrentCampaignWorker."""
    validate_production_runtime_settings(settings)

    db_mgr = DatabaseManager(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout_seconds,
    )
    redis_mgr = RedisManager(settings.redis_url)
    encryptor = CredentialEncryptor(settings.credential_encryption_key)
    route_store = RedisWorkerRouteStore(redis_mgr.client)
    registry = TelephonySessionRegistry(
        worker_id=settings.worker_routing_id,
        default_ws_base_url=settings.vobiz_public_ws_base_url,
        route_store=route_store,
        require_route_store=settings.telephony_multi_worker_routing_required,
        route_ttl_seconds=settings.vobiz_route_ttl_seconds,
    )
    worker = build_concurrent_campaign_worker(
        settings,
        db_mgr=db_mgr,
        redis_mgr=redis_mgr,
        encryptor=encryptor,
        telephony_registry=registry,
    )
    return db_mgr, redis_mgr, worker


async def run_persistent_worker(
    settings: BackendSettings | None = None,
    *,
    stop_event: asyncio.Event | None = None,
    install_signal_handlers: bool = True,
) -> None:
    """Run the concurrent campaign worker until shutdown signal or `stop_event`."""
    resolved_settings = settings or get_settings()
    configure_backend_logging(resolved_settings.log_level)

    db_mgr, redis_mgr, worker = build_worker_components(resolved_settings)
    active_stop = stop_event or asyncio.Event()

    if install_signal_handlers:
        loop = asyncio.get_running_loop()
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                loop.add_signal_handler(sig, active_stop.set)
            except NotImplementedError:  # Windows event loop compatibility
                signal.signal(sig, lambda *_args: loop.call_soon_threadsafe(active_stop.set))

    try:
        db_ok, db_detail = await db_mgr.check_health()
        redis_ok, redis_detail = await redis_mgr.check_health()
        if not db_ok:
            raise RuntimeError(f"Worker startup aborted: PostgreSQL unavailable ({db_detail}).")
        if not redis_ok:
            raise RuntimeError(f"Worker startup aborted: Redis unavailable ({redis_detail}).")

        await verify_database_schema_compatibility(
            db_mgr,
            database_url=resolved_settings.database_url,
        )

        async with db_mgr.session_factory() as session:
            synced = await sync_discovered_agents_and_defaults(
                session,
                agents_dir=Path(resolved_settings.agents_discovery_dir),
                prompts_dir=Path(resolved_settings.prompts_dir),
            )
            logger.info(
                "Campaign voice worker ready (worker_id=%s, app_env=%s, max_concurrent=%d, telephony_enabled=%s, agents=%d).",
                resolved_settings.worker_routing_id,
                resolved_settings.app_env,
                resolved_settings.max_concurrent_calls,
                resolved_settings.telephony_enabled,
                len(synced),
            )

        await worker.run_loop(active_stop)
    finally:
        logger.info("Shutting down campaign voice worker (worker_id=%s)...", resolved_settings.worker_routing_id)
        await redis_mgr.close()
        await db_mgr.dispose()


def main() -> int:
    try:
        asyncio.run(run_persistent_worker())
        return 0
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
