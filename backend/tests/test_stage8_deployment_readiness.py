"""Offline Stage 8 deployment readiness verification tests."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from cryptography.fernet import Fernet

from app.core.config import BackendSettings, validate_production_runtime_settings

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_production_config_fails_closed_on_missing_or_dev_defaults() -> None:
    fernet_key = Fernet.generate_key().decode("utf-8")

    # 1. Missing CREDENTIAL_ENCRYPTION_KEY in production -> ValueError
    with pytest.raises(ValueError, match="CREDENTIAL_ENCRYPTION_KEY"):
        BackendSettings(
            app_env="production",
            database_url="postgresql+asyncpg://cv_admin:strongpass@postgres:5432/cv_voice_platform",
            alembic_database_url="postgresql+psycopg://cv_admin:strongpass@postgres:5432/cv_voice_platform",
            redis_url="redis://:strongredis@redis:6379/0",
            credential_encryption_key="",
        )

    # 2. Placeholder or dev password in production DB URL -> ValueError
    with pytest.raises(ValueError, match="development passwords|placeholder"):
        BackendSettings(
            app_env="production",
            database_url="postgresql+asyncpg://cv_admin:cv_local_dev_password@postgres:5432/cv_voice_platform",
            alembic_database_url="postgresql+psycopg://cv_admin:strongpass@postgres:5432/cv_voice_platform",
            redis_url="redis://:strongredis@redis:6379/0",
            credential_encryption_key=fernet_key,
        )

    # 3. Omitting DATABASE_URL in production -> ValueError (never falls back silently)
    with pytest.raises(ValueError, match="database_url"):
        BackendSettings(
            app_env="production",
            alembic_database_url="postgresql+psycopg://cv_admin:strongpass@postgres:5432/cv_voice_platform",
            redis_url="redis://:strongredis@redis:6379/0",
            credential_encryption_key=fernet_key,
        )

    # 4. Runtime check rejects localhost URLs, localhost CORS, wildcard CORS, V2 fallback
    prod_bad_cors = BackendSettings(
        app_env="production",
        database_url="postgresql+asyncpg://cv_admin:strongpass@postgres:5432/cv_voice_platform",
        alembic_database_url="postgresql+psycopg://cv_admin:strongpass@postgres:5432/cv_voice_platform",
        redis_url="redis://:strongredis@redis:6379/0",
        credential_encryption_key=fernet_key,
        cors_origins="http://localhost:3000",
        vobiz_require_redis_replay_cache=True,
    )
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        validate_production_runtime_settings(prod_bad_cors)

    prod_bad_db_host = BackendSettings(
        app_env="production",
        database_url="postgresql+asyncpg://cv_admin:strongpass@localhost:5432/cv_voice_platform",
        alembic_database_url="postgresql+psycopg://cv_admin:strongpass@postgres:5432/cv_voice_platform",
        redis_url="redis://:strongredis@redis:6379/0",
        credential_encryption_key=fernet_key,
        cors_origins="https://app.collegevidya.example.com",
        vobiz_require_redis_replay_cache=True,
    )
    with pytest.raises(ValueError, match="DATABASE_URL"):
        validate_production_runtime_settings(prod_bad_db_host)

    # 5. Valid production settings pass cleanly with TELEPHONY_ENABLED=false default
    prod_ok = BackendSettings(
        app_env="production",
        database_url="postgresql+asyncpg://cv_admin:strongpass@postgres:5432/cv_voice_platform",
        alembic_database_url="postgresql+psycopg://cv_admin:strongpass@postgres:5432/cv_voice_platform",
        redis_url="redis://:strongredis@redis:6379/0",
        credential_encryption_key=fernet_key,
        cors_origins="https://main.d123.amplifyapp.com",
        vobiz_require_redis_replay_cache=True,
        vobiz_allow_v2_signature_fallback=False,
    )
    assert prod_ok.telephony_enabled is False
    validate_production_runtime_settings(prod_ok)


@pytest.mark.asyncio
async def test_persistent_worker_runner_builds_components_and_stops_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.workers import runner

    db_file = tmp_path / "stage8_worker.db"
    fernet_key = Fernet.generate_key().decode("utf-8")
    settings = BackendSettings(
        app_env="staging",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6379/1",
        credential_encryption_key=fernet_key,
        telephony_enabled=False,
        worker_poll_interval_seconds=0.05,
        agents_discovery_dir=REPO_ROOT / "agents",
        prompts_dir=REPO_ROOT / "prompts",
    )
    db_mgr, redis_mgr, worker = runner.build_worker_components(settings)

    async def _ok_health() -> tuple[bool, str]:
        return True, "ok"

    async def _noop_close() -> None:
        return None

    async def _no_idle(*_args, **_kwargs) -> None:
        return None

    async def _run_briefly(stop_ev: asyncio.Event):
        await stop_ev.wait()
        return []

    from app.core.database import Base

    async with db_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    monkeypatch.setattr(db_mgr, "check_health", _ok_health)
    monkeypatch.setattr(redis_mgr, "check_health", _ok_health)
    monkeypatch.setattr(redis_mgr, "close", _noop_close)
    monkeypatch.setattr(worker, "recover_stale_in_progress_jobs", _no_idle)
    monkeypatch.setattr(worker, "run_loop", _run_briefly)
    monkeypatch.setattr(runner, "build_worker_components", lambda _s: (db_mgr, redis_mgr, worker))

    stop_ev = asyncio.Event()

    async def _trigger_stop() -> None:
        await asyncio.sleep(0.05)
        stop_ev.set()

    stopper = asyncio.create_task(_trigger_stop())
    await runner.run_persistent_worker(settings, stop_event=stop_ev, install_signal_handlers=False)
    await stopper
    assert worker._execution_service.telephony_enabled is False


def test_deployment_artifacts_and_gitignore_consistency() -> None:
    gitignore_txt = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (
        ".env.*",
        "!.env.example",
        "!.env.production.example",
        "!backend/.env.production.example",
        "deploy/*.conf",
        "!deploy/*.conf.example",
        "*.pem",
        "*.key",
    ):
        assert pattern in gitignore_txt

    amplify_txt = (REPO_ROOT / "amplify.yml").read_text(encoding="utf-8")
    assert "appRoot: frontend" in amplify_txt
    assert "baseDirectory: .next" in amplify_txt
    assert "NEXT_PUBLIC_API_BASE_URL" in amplify_txt

    compose_txt = (REPO_ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8")
    assert "backend_api:" in compose_txt
    assert "voice_worker:" not in compose_txt
    assert 'profiles: ["migrate"]' in compose_txt
    assert "service_completed_successfully" not in compose_txt
    assert "backend/.env.production:/app/backend/.env.production" not in compose_txt
    assert "CV_BACKEND_ENV_FILE" not in compose_txt
    assert '"80:80"' in compose_txt and '"443:443"' in compose_txt
    assert "5432:5432" not in compose_txt
    assert "6379:6379" not in compose_txt
    assert "8000:8000" not in compose_txt

    alembic_ini_txt = (REPO_ROOT / "backend" / "alembic.ini").read_text(encoding="utf-8")
    assert "script_location = %(here)s/migrations" in alembic_ini_txt
    assert "cv_local_dev_password" not in alembic_ini_txt

    dockerfile_txt = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "uv export --frozen" in dockerfile_txt
    assert "--forwarded-allow-ips" in dockerfile_txt
    assert "127.0.0.1,172.16.0.0/12" in dockerfile_txt

    deploy_doc_txt = (REPO_ROOT / "DEPLOYMENT.md").read_text(encoding="utf-8")
    assert "D:\\post admission" not in deploy_doc_txt
    assert "--profile migrate run --rm migrate" in deploy_doc_txt
    assert "pg_dump" in deploy_doc_txt
    assert "pg_restore" in deploy_doc_txt

    prod_env_txt = (REPO_ROOT / "backend" / ".env.production.example").read_text(encoding="utf-8")
    assert "TELEPHONY_ENABLED=false" in prod_env_txt
    assert "VOBIZ_ALLOW_V2_SIGNATURE_FALLBACK=false" in prod_env_txt
    assert "VOBIZ_REQUIRE_REDIS_REPLAY_CACHE=true" in prod_env_txt


def test_pure_env_production_settings_without_container_env_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import get_settings

    fernet_key = Fernet.generate_key().decode("utf-8")
    monkeypatch.delenv("CV_BACKEND_ENV_FILE", raising=False)
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://cv_admin:prodpass123@postgres:5432/cv_voice_platform")
    monkeypatch.setenv("ALEMBIC_DATABASE_URL", "postgresql+psycopg://cv_admin:prodpass123@postgres:5432/cv_voice_platform")
    monkeypatch.setenv("REDIS_URL", "redis://:prodredis123@redis:6379/0")
    monkeypatch.setenv("CREDENTIAL_ENCRYPTION_KEY", fernet_key)
    monkeypatch.setenv("CORS_ORIGINS", "https://main.d123.amplifyapp.com")
    monkeypatch.setenv("VOBIZ_REQUIRE_REDIS_REPLAY_CACHE", "true")
    monkeypatch.setenv("TELEPHONY_ENABLED", "false")
    get_settings.cache_clear()
    try:
        s = get_settings()
        assert s.app_env == "production"
        assert s.telephony_enabled is False
        validate_production_runtime_settings(s)
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_schema_version_compatibility_validation() -> None:
    from app.core.database import (
        SchemaCompatibilityError,
        get_expected_alembic_heads,
        verify_database_schema_compatibility,
    )

    heads = get_expected_alembic_heads(REPO_ROOT / "backend" / "alembic.ini")
    assert "20261226_0005" in heads

    class _FakeScalarResult:
        def __init__(self, vals: list[str]) -> None:
            self._vals = vals

        def scalars(self) -> "_FakeScalarResult":
            return self

        def all(self) -> list[str]:
            return self._vals

    class _FakeConn:
        def __init__(self, vals: list[str] | Exception) -> None:
            self._vals = vals

        async def __aenter__(self) -> "_FakeConn":
            return self

        async def __aexit__(self, *_args) -> None:
            return None

        async def execute(self, _stmt):
            if isinstance(self._vals, Exception):
                raise self._vals
            return _FakeScalarResult(self._vals)

    class _FakeDbMgr:
        def __init__(self, vals: list[str] | Exception) -> None:
            self._vals = vals
            self.engine = self

        def connect(self) -> _FakeConn:
            return _FakeConn(self._vals)

    # 1. SQLite skips Alembic version table check cleanly
    assert (
        await verify_database_schema_compatibility(
            _FakeDbMgr([]),  # type: ignore[arg-type]
            database_url="sqlite+aiosqlite:///tmp/test.db",
        )
        == set()
    )

    # 2. Matching head succeeds
    matched = await verify_database_schema_compatibility(
        _FakeDbMgr(sorted(heads)),  # type: ignore[arg-type]
        database_url="postgresql+asyncpg://cv_admin:secretpass@postgres:5432/cv_voice_platform",
        alembic_ini_path=REPO_ROOT / "backend" / "alembic.ini",
    )
    assert matched == heads

    # 3. Behind, ahead, empty, or missing alembic_version all fail closed without leaking DB password
    for bad_vals in (
        ["20261226_0004"],
        ["99999999_9999"],
        [],
        RuntimeError("relation alembic_version does not exist"),
    ):
        with pytest.raises(SchemaCompatibilityError) as exc_info:
            await verify_database_schema_compatibility(
                _FakeDbMgr(bad_vals),  # type: ignore[arg-type]
                database_url="postgresql+asyncpg://cv_admin:secretpass@postgres:5432/cv_voice_platform",
                alembic_ini_path=REPO_ROOT / "backend" / "alembic.ini",
            )
        assert "secretpass" not in str(exc_info.value)
