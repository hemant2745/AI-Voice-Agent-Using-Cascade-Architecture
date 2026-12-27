from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import BackendSettings
from app.core.database import DatabaseManager
from app.core.redis_client import RedisManager
from app.core.security import CredentialEncryptor


def get_app_settings(request: Request) -> BackendSettings:
    return request.app.state.settings


def get_db_manager(request: Request) -> DatabaseManager:
    return request.app.state.db_manager


def get_redis_manager(request: Request) -> RedisManager:
    return request.app.state.redis_manager


def get_encryptor(request: Request) -> CredentialEncryptor:
    return request.app.state.encryptor


async def get_db(request: Request) -> AsyncIterator[AsyncSession]:
    db_mgr: DatabaseManager = request.app.state.db_manager
    async with db_mgr.session_factory() as session:
        yield session
