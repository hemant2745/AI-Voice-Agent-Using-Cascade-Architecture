from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from alembic.config import Config as AlembicConfig
from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase


class SchemaCompatibilityError(RuntimeError):
    """Raised when the connected PostgreSQL schema revision does not match repository head."""


def get_expected_alembic_heads(alembic_ini_path: Path | None = None) -> set[str]:
    """Return expected Alembic migration head revision IDs without connecting to any DB."""
    ini_path = alembic_ini_path or (Path(__file__).resolve().parents[2] / "alembic.ini")
    cfg = AlembicConfig(str(ini_path))
    script = ScriptDirectory.from_config(cfg)
    return set(script.get_heads())


async def verify_database_schema_compatibility(
    db_mgr: "DatabaseManager",
    *,
    database_url: str,
    alembic_ini_path: Path | None = None,
) -> set[str]:
    """Verify PostgreSQL `alembic_version` equals repository Alembic head (read-only).

    SQLite test/in-memory databases skip Alembic version checks because test suites
    provision schema via `Base.metadata.create_all`. Never creates or alters tables,
    never runs migrations automatically, and never exposes database credentials.
    """
    if database_url.strip().lower().startswith("sqlite"):
        return set()

    expected_heads = get_expected_alembic_heads(alembic_ini_path)
    try:
        async with db_mgr.engine.connect() as conn:
            rows = (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalars().all()
    except Exception as exc:  # noqa: BLE001
        raise SchemaCompatibilityError(
            f"Database schema compatibility check failed ({type(exc).__name__}): "
            "alembic_version is missing or unreadable. Run explicit migrations first."
        ) from exc

    db_revisions = {str(r).strip() for r in rows if str(r).strip()}
    if not db_revisions:
        raise SchemaCompatibilityError(
            "Database schema is uninitialized (alembic_version is empty). Run explicit migrations first."
        )
    if db_revisions != expected_heads:
        raise SchemaCompatibilityError(
            f"Incompatible database schema revision: database={sorted(db_revisions)}, "
            f"expected_head={sorted(expected_heads)}. Run explicit migrations before starting."
        )
    return db_revisions


class Base(DeclarativeBase):
    """Declarative base for all platform PostgreSQL ORM entities."""


class DatabaseManager:
    """Manages async SQLAlchemy engine and session lifecycle with bounded pooling."""

    def __init__(
        self,
        database_url: str,
        *,
        pool_size: int = 10,
        max_overflow: int = 15,
        pool_timeout: float = 30.0,
    ) -> None:
        engine_kwargs: dict[str, object] = {
            "pool_pre_ping": True,
            "future": True,
        }
        if not database_url.lower().startswith("sqlite"):
            engine_kwargs.update(
                {
                    "pool_size": max(2, int(pool_size)),
                    "max_overflow": max(0, int(max_overflow)),
                    "pool_timeout": max(1.0, float(pool_timeout)),
                }
            )
        self.engine: AsyncEngine = create_async_engine(database_url, **engine_kwargs)
        self.session_factory = async_sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )

    async def dispose(self) -> None:
        await self.engine.dispose()

    async def check_health(self) -> tuple[bool, str]:
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True, "connected"
        except Exception as exc:  # noqa: BLE001
            return False, f"unavailable ({type(exc).__name__})"

    async def session_dependency(self) -> AsyncIterator[AsyncSession]:
        async with self.session_factory() as session:
            yield session
