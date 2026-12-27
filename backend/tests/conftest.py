from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from cryptography.fernet import Fernet
from httpx import ASGITransport, AsyncClient

from app.core.config import BackendSettings
from app.core.database import Base
from app.main import create_app


class _FakeRedisClient:
    def __init__(self) -> None:
        self.lists: dict[str, list[str]] = {}

    async def ping(self) -> bool:
        return True

    async def rpush(self, key: str, value: str) -> int:
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    async def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    async def aclose(self) -> None:
        return None


@pytest.fixture(scope="session")
def test_fernet_key() -> str:
    return Fernet.generate_key().decode("utf-8")


@pytest_asyncio.fixture()
async def api_client(tmp_path: Path, test_fernet_key: str) -> AsyncIterator[AsyncClient]:
    db_file = tmp_path / "test_cv_platform.db"
    repo_root = Path(__file__).resolve().parents[2]

    settings = BackendSettings(
        app_env="development",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6379/15",
        credential_encryption_key=test_fernet_key,
        embedded_worker_enabled=False,
        max_upload_bytes=128 * 1024,
        agents_discovery_dir=repo_root / "agents",
        prompts_dir=repo_root / "prompts",
    )

    app = create_app(settings)
    # Create schema cleanly on the isolated test DB
    from app.core.database import DatabaseManager
    from app.core.security import CredentialEncryptor
    from app.services.agent_discovery import sync_discovered_agents_and_defaults

    db_mgr = DatabaseManager(settings.database_url)
    async with db_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    fake_redis = _FakeRedisClient()

    class _FakeRedisMgr:
        client = fake_redis

        async def check_health(self) -> tuple[bool, str]:
            return True, "connected (mocked_test_redis)"

        async def close(self) -> None:
            return None

    app.state.settings = settings
    app.state.db_manager = db_mgr
    app.state.redis_manager = _FakeRedisMgr()
    app.state.encryptor = CredentialEncryptor(test_fernet_key)

    async with db_mgr.session_factory() as session:
        await sync_discovered_agents_and_defaults(
            session,
            agents_dir=settings.agents_discovery_dir,
            prompts_dir=settings.prompts_dir,
        )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client

    await db_mgr.dispose()
    if db_file.exists():
        os.remove(db_file)
