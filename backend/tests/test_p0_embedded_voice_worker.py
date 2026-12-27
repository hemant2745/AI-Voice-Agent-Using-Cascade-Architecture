"""Offline P0 tests for embedded voice worker, shared TelephonySessionRegistry, and shutdown lifecycle."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from app.core.config import REPO_ROOT_DIR, BackendSettings
from app.core.database import Base, DatabaseManager
from app.core.security import CredentialEncryptor
from app.main import create_app
from app.models.entities import (
    Agent,
    Call,
    Campaign,
    CampaignConfigSnapshot,
    Prompt,
    PromptVersion,
    ProviderProfile,
    Student,
)
from telephony.vobiz_client import compute_vobiz_signature_v3


class _InMemoryAsyncRedis:
    """Minimal async Redis stub supporting nonce replay, worker routing, and queue locks."""

    def __init__(self, events: list[str] | None = None) -> None:
        self._kv: dict[str, str] = {}
        self._lists: dict[str, list[str]] = {}
        self._events = events

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> str | None:
        return self._kv.get(key)

    async def set(
        self,
        key: str,
        value: str,
        *,
        nx: bool = False,
        ex: int | None = None,
    ) -> bool:
        _ = ex
        if nx and key in self._kv:
            return False
        self._kv[key] = value
        return True

    async def delete(self, *keys: str) -> int:
        deleted = 0
        for key in keys:
            if key in self._kv:
                del self._kv[key]
                deleted += 1
        return deleted

    async def rpush(self, key: str, value: str) -> int:
        self._lists.setdefault(key, []).append(value)
        return len(self._lists[key])

    async def lpop(self, key: str) -> str | None:
        bucket = self._lists.get(key) or []
        return bucket.pop(0) if bucket else None

    async def llen(self, key: str) -> int:
        return len(self._lists.get(key, []))

    async def lrange(self, key: str, start: int, end: int) -> list[str]:
        bucket = self._lists.get(key, [])
        return bucket[start : None if end < 0 else end + 1]

    async def eval(self, script: str, numkeys: int, *args: str) -> int:
        _ = (script, numkeys)
        if len(args) >= 3:
            route_key, owner_key, expected_owner = args[0], args[1], args[2]
            if self._kv.get(owner_key) == expected_owner:
                self._kv.pop(owner_key, None)
                self._kv.pop(route_key, None)
                return 1
        return 0

    async def aclose(self) -> None:
        if self._events is not None:
            self._events.append("redis_closed")


class _DummyMediaBridge:
    """In-memory media bridge test double verifying WS attachment."""

    def __init__(self) -> None:
        self.ws_ran = False
        self.closed = False

    async def handle_websocket(self, websocket: Any) -> None:
        self.ws_ran = True
        try:
            await websocket.receive_text()
        except Exception:
            pass

    async def close(self) -> None:
        self.closed = True


def _build_test_settings(
    db_file: Path,
    fernet_key: str,
    *,
    embedded_worker_enabled: bool = True,
) -> BackendSettings:
    return BackendSettings(
        app_env="development",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6379/15",
        credential_encryption_key=fernet_key,
        embedded_worker_enabled=embedded_worker_enabled,
        worker_poll_interval_seconds=0.05,
        shutdown_grace_period_seconds=2.0,
        vobiz_public_webhook_base_url="http://testserver",
        vobiz_public_ws_base_url="wss://voice.collegevidya.example.com",
        vobiz_require_redis_replay_cache=True,
        telephony_multi_worker_routing_required=False,
        worker_routing_id="worker-prod-1",
        agents_discovery_dir=REPO_ROOT_DIR / "agents",
        prompts_dir=REPO_ROOT_DIR / "prompts",
    )


def _v3_headers(url: str, token: str, nonce: str) -> dict[str, str]:
    base = url.split("?", 1)[0]
    sig = compute_vobiz_signature_v3(base_url=base, nonce=nonce, auth_token=token)
    return {
        "X-Vobiz-Signature-V3": sig,
        "X-Vobiz-Signature-V3-Nonce": nonce,
    }


def test_embedded_worker_shares_registry_and_handles_answer_and_websocket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as app_main

    db_file = tmp_path / "p0_embedded_shared.db"
    fernet_key = Fernet.generate_key().decode("utf-8")
    encryptor = CredentialEncryptor(fernet_key)
    vobiz_token = "vobiz-p0-secret-token"

    # Pre-create SQLite tables before FastAPI lifespan starts
    bootstrap_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")

    async def _init_schema() -> None:
        async with bootstrap_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        await bootstrap_mgr.dispose()

    asyncio.run(_init_schema())

    shared_fake_redis = _InMemoryAsyncRedis()

    class _FakeRedisManager:
        def __init__(self, _redis_url: str) -> None:
            self.client = shared_fake_redis

        async def check_health(self) -> tuple[bool, str]:
            return True, "connected (mock)"

        async def close(self) -> None:
            await self.client.aclose()

    monkeypatch.setattr(app_main, "RedisManager", _FakeRedisManager)

    settings = _build_test_settings(db_file, fernet_key, embedded_worker_enabled=True)
    app = create_app(settings)
    call_id = uuid.uuid4()
    bridge = _DummyMediaBridge()

    with TestClient(app) as client:
        assert app.state.embedded_worker is not None
        assert app.state.embedded_worker_task is not None
        assert not app.state.embedded_worker_task.done()

        # Worker execution service and FastAPI routes share the exact same in-memory registry
        worker_registry = app.state.embedded_worker._execution_service._telephony_registry
        assert worker_registry is app.state.telephony_registry

        async def _seed_and_register() -> None:
            async with app.state.db_manager.session_factory() as session:
                agent = Agent(
                    agent_key="p0_test_agent",
                    display_name="P0 Agent",
                    agent_type="specialized",
                )
                prompt = Prompt(agent=agent, prompt_name="p0-prompt")
                pv = PromptVersion(
                    prompt=prompt,
                    version_number=1,
                    prompt_content="Namaste",
                    status="published",
                )
                tel_profile = ProviderProfile(
                    name="vobiz-p0",
                    provider_type="telephony",
                    provider_name="vobiz",
                    model_name="vobiz-pstn",
                    encrypted_credentials=encryptor.encrypt(vobiz_token),
                    configuration={"auth_id": "AUTH_P0"},
                    is_active=True,
                    is_default=True,
                )
                student = Student(student_name="Demo Student", phone_number="+919876543210")
                campaign = Campaign(
                    campaign_name="P0 Campaign",
                    agent=agent,
                    status="running",
                    total_students=1,
                )
                session.add_all([agent, prompt, pv, tel_profile, student, campaign])
                await session.flush()

                snapshot = CampaignConfigSnapshot(
                    campaign_id=campaign.id,
                    provider_configuration_snapshot={
                        "telephony": {
                            "profile_id": str(tel_profile.id),
                            "provider_name": "vobiz",
                            "configuration": {},
                        }
                    },
                    prompt_configuration_snapshot={"agent_key": "p0_test_agent", "prompt_text": "Namaste"},
                    campaign_settings_snapshot={},
                )
                call_row = Call(
                    id=call_id,
                    campaign_id=campaign.id,
                    agent_id=agent.id,
                    student_id=student.id,
                    telephony_provider="vobiz",
                    external_call_id="vobiz-p0-uuid-1",
                    call_status="initiated",
                    summary={"active_attempt_id": "att-p0-1"},
                )
                session.add_all([snapshot, call_row])
                await session.commit()

            # Register pending call via worker's registry (simulating execute_telephony_call)
            await worker_registry.register_pending_call(
                call_id=str(call_id),
                bridge=bridge,
                signing_secret=vobiz_token,
                external_call_id="vobiz-p0-uuid-1",
                attempt_id="att-p0-1",
            )

        client.portal.call(_seed_and_register)

        # Signed Vobiz /answer webhook served by FastAPI resolves worker's pending call
        answer_url = f"http://testserver/api/v1/telephony/vobiz/answer?call_id={call_id}&attempt_id=att-p0-1"
        r_answer = client.post(
            answer_url,
            headers=_v3_headers(answer_url, vobiz_token, "91000000000000000001"),
            json={"CallUUID": "vobiz-p0-uuid-1"},
        )
        assert r_answer.status_code == 200
        assert f"wss://voice.collegevidya.example.com/ws/telephony/vobiz/{call_id}?token=" in r_answer.text

        stream_token = r_answer.text.split("?token=")[1].split("</Stream>")[0]

        # WebSocket attaches to the exact bridge registered by the worker
        with client.websocket_connect(f"/ws/telephony/vobiz/{call_id}?token={stream_token}") as ws:
            ws.send_text('{"event": "stop"}')
            # Single-use token / duplicate attachment must fail closed
            with pytest.raises(Exception):
                with client.websocket_connect(f"/ws/telephony/vobiz/{call_id}?token={stream_token}"):
                    pass

        assert bridge.ws_ran is True
        assert bridge.closed is True

    # Lifespan teardown stopped and awaited worker cleanly
    assert app.state.embedded_worker_stop_event.is_set() is True
    assert app.state.embedded_worker_task.done() is True


@pytest.mark.asyncio
async def test_embedded_worker_graceful_shutdown_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as app_main

    db_file = tmp_path / "p0_shutdown_order.db"
    fernet_key = Fernet.generate_key().decode("utf-8")
    events: list[str] = []

    bootstrap_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    async with bootstrap_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await bootstrap_mgr.dispose()

    class _TrackedDatabaseManager(DatabaseManager):
        async def dispose(self) -> None:
            events.append("db_disposed")
            await super().dispose()

    class _TrackedRedisManager:
        def __init__(self, _redis_url: str) -> None:
            self.client = _InMemoryAsyncRedis(events=events)

        async def check_health(self) -> tuple[bool, str]:
            return True, "connected (mock)"

        async def close(self) -> None:
            await self.client.aclose()

    class _FakeWorker:
        async def run_loop(self, stop_event: asyncio.Event) -> list[Any]:
            events.append("worker_started")
            await stop_event.wait()
            await asyncio.sleep(0.02)
            events.append("worker_stopped")
            return []

    monkeypatch.setattr(app_main, "DatabaseManager", _TrackedDatabaseManager)
    monkeypatch.setattr(app_main, "RedisManager", _TrackedRedisManager)
    monkeypatch.setattr(app_main, "build_concurrent_campaign_worker", lambda *_a, **_kw: _FakeWorker())

    settings = _build_test_settings(db_file, fernet_key, embedded_worker_enabled=True)
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        await asyncio.sleep(0.01)
        assert "worker_started" in events
        assert app.state.embedded_worker_task is not None
        assert not app.state.embedded_worker_task.done()

    assert app.state.embedded_worker_stop_event.is_set() is True
    assert app.state.embedded_worker_task.done() is True
    assert "worker_stopped" in events
    assert "redis_closed" in events
    assert "db_disposed" in events
    assert events.index("worker_stopped") < events.index("redis_closed")
    assert events.index("worker_stopped") < events.index("db_disposed")


def test_embedded_worker_disabled_switch_and_p0_production_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as app_main

    db_file = tmp_path / "p0_disabled_worker.db"
    fernet_key = Fernet.generate_key().decode("utf-8")

    bootstrap_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")

    async def _init_schema() -> None:
        async with bootstrap_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        await bootstrap_mgr.dispose()

    asyncio.run(_init_schema())

    class _FakeRedisManager:
        def __init__(self, _redis_url: str) -> None:
            self.client = _InMemoryAsyncRedis()

        async def check_health(self) -> tuple[bool, str]:
            return True, "connected (mock)"

        async def close(self) -> None:
            return None

    monkeypatch.setattr(app_main, "RedisManager", _FakeRedisManager)

    settings = _build_test_settings(db_file, fernet_key, embedded_worker_enabled=False)
    app = create_app(settings)

    with TestClient(app):
        assert app.state.embedded_worker is None
        assert app.state.embedded_worker_task is None
        assert app.state.telephony_registry is not None

    # Verify default single-process & conservative 2 GB VM pool settings
    defaults = BackendSettings(
        app_env="development",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        credential_encryption_key=fernet_key,
    )
    assert defaults.embedded_worker_enabled is True
    assert defaults.db_pool_size == 5
    assert defaults.db_max_overflow == 5
    assert defaults.telephony_multi_worker_routing_required is False

    prod_env_txt = (REPO_ROOT_DIR / "backend" / ".env.production.example").read_text(encoding="utf-8")
    assert "EMBEDDED_WORKER_ENABLED=true" in prod_env_txt
    assert "TELEPHONY_MULTI_WORKER_ROUTING_REQUIRED=false" in prod_env_txt
    assert "DB_POOL_SIZE=5" in prod_env_txt
    assert "DB_MAX_OVERFLOW=5" in prod_env_txt
    assert "VOBIZ_REQUIRE_REDIS_REPLAY_CACHE=true" in prod_env_txt


@pytest.mark.asyncio
async def test_concurrent_worker_run_loop_retries_transient_db_errors_and_stops_cleanly(
    tmp_path: Path,
) -> None:
    from app.services.telephony_registry import TelephonySessionRegistry
    from app.workers.runner import build_concurrent_campaign_worker

    db_file = tmp_path / "p0_transient_poll.db"
    fernet_key = Fernet.generate_key().decode("utf-8")
    settings = _build_test_settings(db_file, fernet_key, embedded_worker_enabled=True)
    db_mgr = DatabaseManager(settings.database_url)
    async with db_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    fake_redis = _InMemoryAsyncRedis()

    class _FakeRedisMgr:
        client = fake_redis

    reg = TelephonySessionRegistry(worker_id="worker-prod-1")
    worker = build_concurrent_campaign_worker(
        settings,
        db_mgr=db_mgr,
        redis_mgr=_FakeRedisMgr(),  # type: ignore[arg-type]
        encryptor=CredentialEncryptor(fernet_key),
        telephony_registry=reg,
    )

    attempts = 0
    stop_ev = asyncio.Event()

    async def _flaky_pick(_limit: int):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise RuntimeError("transient Postgres connection reset")
        stop_ev.set()
        return []

    worker._pick_batch_candidates = _flaky_pick  # type: ignore[method-assign]
    outcomes = await worker.run_loop(stop_ev)
    await db_mgr.dispose()

    assert attempts == 3
    assert any(
        o.action == "failed" and "transient Postgres connection reset" in o.detail
        for o in outcomes
    )


@pytest.mark.asyncio
async def test_supervisor_restarts_worker_reusing_registry_and_blocks_duplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as app_main

    db_file = tmp_path / "p0_supervisor_restart.db"
    fernet_key = Fernet.generate_key().decode("utf-8")

    bootstrap_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    async with bootstrap_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await bootstrap_mgr.dispose()

    class _FlakyBootRedisManager:
        def __init__(self, _url: str) -> None:
            self.client = _InMemoryAsyncRedis()
            self.health_checks = 0

        async def check_health(self) -> tuple[bool, str]:
            self.health_checks += 1
            if self.health_checks == 1:
                return False, "starting up"
            return True, "connected (mock)"

        async def close(self) -> None:
            await self.client.aclose()

    run_calls = 0
    active_loops = 0
    max_concurrent_loops = 0
    seen_registries: list[Any] = []
    recovered_event = asyncio.Event()

    class _SupervisedWorker:
        def __init__(self, registry: Any) -> None:
            self._registry = registry

        async def run_loop(self, stop_event: asyncio.Event) -> list[Any]:
            nonlocal run_calls, active_loops, max_concurrent_loops
            run_calls += 1
            active_loops += 1
            max_concurrent_loops = max(max_concurrent_loops, active_loops)
            seen_registries.append(self._registry)
            try:
                if run_calls == 1:
                    raise RuntimeError("unexpected worker crash")
                recovered_event.set()
                await stop_event.wait()
                return []
            finally:
                active_loops -= 1

    monkeypatch.setattr(app_main, "RedisManager", _FlakyBootRedisManager)
    monkeypatch.setattr(
        app_main,
        "build_concurrent_campaign_worker",
        lambda _s, *, telephony_registry, **_kw: _SupervisedWorker(telephony_registry),
    )

    settings = _build_test_settings(db_file, fernet_key, embedded_worker_enabled=True)
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        await asyncio.wait_for(recovered_event.wait(), timeout=5.0)
        assert max_concurrent_loops == 1
        assert run_calls == 2
        assert len(seen_registries) == 2
        assert seen_registries[0] is app.state.telephony_registry
        assert seen_registries[1] is app.state.telephony_registry
        assert app.state.embedded_worker_restarts == 1
        assert app.state.embedded_worker_healthy is True

    # After shutdown, supervisor must not restart again
    assert run_calls == 2
    assert app.state.embedded_worker_stop_event.is_set() is True


@pytest.mark.asyncio
async def test_health_reports_worker_running_terminated_and_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as app_main
    from httpx import ASGITransport, AsyncClient

    db_file = tmp_path / "p0_health_worker.db"
    fernet_key = Fernet.generate_key().decode("utf-8")

    bootstrap_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    async with bootstrap_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await bootstrap_mgr.dispose()

    class _FakeRedisMgr:
        def __init__(self, _url: str) -> None:
            self.client = _InMemoryAsyncRedis()

        async def check_health(self) -> tuple[bool, str]:
            return True, "connected (mock)"

        async def close(self) -> None:
            await self.client.aclose()

    monkeypatch.setattr(app_main, "RedisManager", _FakeRedisMgr)

    # 1. Worker enabled + running => 200 ok
    settings_on = _build_test_settings(db_file, fernet_key, embedded_worker_enabled=True)
    app_on = create_app(settings_on)
    async with app_on.router.lifespan_context(app_on):
        async with AsyncClient(
            transport=ASGITransport(app=app_on),
            base_url="http://testserver",
        ) as client:
            ok_resp = await client.get("/health")
            assert ok_resp.status_code == 200
            ok_body = ok_resp.json()
            assert ok_body["status"] == "ok"
            assert ok_body["worker"]["status"] == "healthy"

            # 2. Unexpectedly terminated worker task => 503 degraded for Docker healthcheck
            app_on.state.embedded_worker_task.cancel()
            await asyncio.gather(app_on.state.embedded_worker_task, return_exceptions=True)

            bad_resp = await client.get("/api/v1/health")
            assert bad_resp.status_code == 503
            bad_body = bad_resp.json()
            assert bad_body["status"] == "degraded"
            assert bad_body["worker"]["status"] == "unhealthy"

    # 3. Worker disabled => 200 ok with worker disabled detail
    settings_off = _build_test_settings(db_file, fernet_key, embedded_worker_enabled=False)
    app_off = create_app(settings_off)
    async with app_off.router.lifespan_context(app_off):
        async with AsyncClient(
            transport=ASGITransport(app=app_off),
            base_url="http://testserver",
        ) as client:
            off_resp = await client.get("/health")
            assert off_resp.status_code == 200
            off_body = off_resp.json()
            assert off_body["status"] == "ok"
            assert off_body["worker"]["status"] == "healthy"
            assert off_body["worker"]["detail"] == "disabled"


@pytest.mark.asyncio
async def test_bounded_shutdown_cancels_stalled_worker_and_closes_db_and_redis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as app_main

    db_file = tmp_path / "p0_stalled_shutdown.db"
    fernet_key = Fernet.generate_key().decode("utf-8")
    events: list[str] = []

    bootstrap_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    async with bootstrap_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await bootstrap_mgr.dispose()

    class _TrackedDbMgr(DatabaseManager):
        async def dispose(self) -> None:
            events.append("db_disposed")
            await super().dispose()

    class _TrackedRedisMgr:
        def __init__(self, _url: str) -> None:
            self.client = _InMemoryAsyncRedis(events=events)

        async def check_health(self) -> tuple[bool, str]:
            return True, "connected (mock)"

        async def close(self) -> None:
            await self.client.aclose()

    class _StalledWorker:
        async def run_loop(self, _stop_event: asyncio.Event) -> list[Any]:
            events.append("stalled_worker_started")
            try:
                # Deliberately ignore stop_event until cancelled by bounded timeout
                await asyncio.sleep(60.0)
            except asyncio.CancelledError:
                events.append("stalled_worker_cancelled")
                raise
            return []

    monkeypatch.setattr(app_main, "DatabaseManager", _TrackedDbMgr)
    monkeypatch.setattr(app_main, "RedisManager", _TrackedRedisMgr)
    monkeypatch.setattr(app_main, "build_concurrent_campaign_worker", lambda *_a, **_kw: _StalledWorker())

    # Fast bounded shutdown timeout check (0.1 + 5.0 = 5.1s real timeout)
    settings = BackendSettings(
        app_env="development",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6379/15",
        credential_encryption_key=fernet_key,
        embedded_worker_enabled=True,
        shutdown_grace_period_seconds=0.1,
        agents_discovery_dir=REPO_ROOT_DIR / "agents",
        prompts_dir=REPO_ROOT_DIR / "prompts",
    )
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        await asyncio.sleep(0.02)
        assert "stalled_worker_started" in events

    assert "stalled_worker_cancelled" in events
    assert "redis_closed" in events
    assert "db_disposed" in events
    assert events.index("stalled_worker_cancelled") < events.index("redis_closed")
    assert events.index("stalled_worker_cancelled") < events.index("db_disposed")


@pytest.mark.asyncio
async def test_cancellation_resistant_worker_does_not_block_redis_or_db_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import logging
    import app.main as app_main

    captured_messages: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_messages.append(record.getMessage())

    db_file = tmp_path / "p0_resistant_shutdown.db"
    fernet_key = Fernet.generate_key().decode("utf-8")
    events: list[str] = []
    unblock_resistant = asyncio.Event()

    bootstrap_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    async with bootstrap_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await bootstrap_mgr.dispose()

    class _TrackedDbMgr(DatabaseManager):
        async def dispose(self) -> None:
            events.append("db_disposed")
            await super().dispose()

    class _TrackedRedisMgr:
        def __init__(self, _url: str) -> None:
            self.client = _InMemoryAsyncRedis(events=events)

        async def check_health(self) -> tuple[bool, str]:
            return True, "connected (mock)"

        async def close(self) -> None:
            await self.client.aclose()

    class _ResistantWorker:
        async def run_loop(self, _stop_event: asyncio.Event) -> list[Any]:
            events.append("resistant_worker_started")
            try:
                await asyncio.sleep(60.0)
            except asyncio.CancelledError:
                events.append("resistant_worker_cancelled")
                # Simulate cleanup that resists cancellation longer than the 3.0s grace period
                await unblock_resistant.wait()
            return []

    monkeypatch.setattr(app_main, "DatabaseManager", _TrackedDbMgr)
    monkeypatch.setattr(app_main, "RedisManager", _TrackedRedisMgr)
    monkeypatch.setattr(app_main, "build_concurrent_campaign_worker", lambda *_a, **_kw: _ResistantWorker())

    settings = BackendSettings(
        app_env="development",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6379/15",
        credential_encryption_key=fernet_key,
        embedded_worker_enabled=True,
        shutdown_grace_period_seconds=0.1,
        agents_discovery_dir=REPO_ROOT_DIR / "agents",
        prompts_dir=REPO_ROOT_DIR / "prompts",
    )
    app = create_app(settings)

    backend_logger = logging.getLogger("cv_platform_backend")
    capture_handler = _CaptureHandler()
    backend_logger.addHandler(capture_handler)

    async def _run_lifespan() -> None:
        async with app.router.lifespan_context(app):
            await asyncio.sleep(0.02)
            assert "resistant_worker_started" in events

    try:
        await asyncio.wait_for(_run_lifespan(), timeout=15.0)

        assert "resistant_worker_cancelled" in events
        assert "redis_closed" in events
        assert "db_disposed" in events
        assert events.index("resistant_worker_cancelled") < events.index("redis_closed")
        assert events.index("resistant_worker_cancelled") < events.index("db_disposed")
        assert app.state.embedded_worker_detail == "shutdown_timeout_stuck"
        assert any("cancellation-stuck" in msg for msg in captured_messages)
    finally:
        backend_logger.removeHandler(capture_handler)
        # Release background task cleanly so pytest loop teardown finishes without pending task warnings
        unblock_resistant.set()
        if app.state.embedded_worker_task is not None and not app.state.embedded_worker_task.done():
            app.state.embedded_worker_task.cancel()
            await asyncio.gather(app.state.embedded_worker_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_supervisor_defers_restart_while_active_sessions_exist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as app_main

    db_file = tmp_path / "p0_active_session_deferral.db"
    fernet_key = Fernet.generate_key().decode("utf-8")

    bootstrap_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    async with bootstrap_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await bootstrap_mgr.dispose()

    class _FakeRedisMgr:
        def __init__(self, _url: str) -> None:
            self.client = _InMemoryAsyncRedis()

        async def check_health(self) -> tuple[bool, str]:
            return True, "connected (mock)"

        async def close(self) -> None:
            await self.client.aclose()

    run_calls = 0
    active_loops = 0
    max_concurrent_loops = 0
    seen_registries: list[Any] = []
    first_crashed = asyncio.Event()
    restarted_after_release = asyncio.Event()

    class _DeferralWorker:
        def __init__(self, registry: Any) -> None:
            self._registry = registry

        async def run_loop(self, stop_event: asyncio.Event) -> list[Any]:
            nonlocal run_calls, active_loops, max_concurrent_loops
            run_calls += 1
            active_loops += 1
            max_concurrent_loops = max(max_concurrent_loops, active_loops)
            seen_registries.append(self._registry)
            try:
                if run_calls == 1:
                    first_crashed.set()
                    raise RuntimeError("transient supervisor exit during active call")
                restarted_after_release.set()
                await stop_event.wait()
                return []
            finally:
                active_loops -= 1

    monkeypatch.setattr(app_main, "RedisManager", _FakeRedisMgr)
    monkeypatch.setattr(
        app_main,
        "build_concurrent_campaign_worker",
        lambda _s, *, telephony_registry, **_kw: _DeferralWorker(telephony_registry),
    )

    settings = _build_test_settings(db_file, fernet_key, embedded_worker_enabled=True)
    app = create_app(settings)
    active_call_id = str(uuid.uuid4())

    async with app.router.lifespan_context(app):
        # Register an active in-memory telephony session before/during worker failure
        await app.state.telephony_registry.register_pending_call(
            call_id=active_call_id,
            bridge=_DummyMediaBridge(),
            signing_secret="test-secret-123",
        )
        await asyncio.wait_for(first_crashed.wait(), timeout=2.0)

        # Wait across the restart backoff (~0.5s) + deferral check: restart MUST remain blocked
        await asyncio.sleep(1.2)
        assert run_calls == 1
        assert await app.state.telephony_registry.active_session_count() == 1
        assert app.state.embedded_worker_healthy is False
        assert "active call session" in app.state.embedded_worker_detail

        # Release the active call session and verify prompt restart with exact same registry
        await app.state.telephony_registry.release_call(active_call_id)
        await asyncio.wait_for(restarted_after_release.wait(), timeout=3.0)

        assert run_calls == 2
        assert max_concurrent_loops == 1
        assert len(seen_registries) == 2
        assert seen_registries[0] is app.state.telephony_registry
        assert seen_registries[1] is app.state.telephony_registry
        assert app.state.embedded_worker_healthy is True
