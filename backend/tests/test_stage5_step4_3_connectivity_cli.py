"""Offline tests for Stage 5 Step 4.3 Vobiz sandbox connectivity utility."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from cryptography.fernet import Fernet
from sqlalchemy import select

from app.core.config import BackendSettings
from app.core.database import Base, DatabaseManager
from app.core.security import CredentialEncryptor
from app.models.entities import ProviderProfile
from vobiz_sandbox_connectivity_test import run_staging_vobiz_connectivity_probe


async def _sqlite_staging_db_verifier(conn, expected_db: str) -> str:
    # SQLite does not support PostgreSQL SELECT current_database(); simulate verified staging identity in offline tests.
    return expected_db


@pytest.mark.asyncio
async def test_step4_3_cli_reuses_profile_encrypts_secrets_and_sends_single_get_numbers(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "step43_cli.db"
    fernet_key = Fernet.generate_key().decode("utf-8")
    settings = BackendSettings(
        app_env="staging",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6379/1",
        credential_encryption_key=fernet_key,
        telephony_enabled=False,
    )
    db_mgr = DatabaseManager(settings.database_url)
    async with db_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await db_mgr.dispose()

    secret_auth_id = "MA_TEST_AUTH_ID_999"
    secret_token = "vobiz-super-secret-token-value-12345"
    secret_from = "911408009999"
    requests_seen: list[tuple[str, str]] = []

    def _mock_200(request: httpx.Request) -> httpx.Response:
        requests_seen.append((request.method, request.url.path))
        assert request.headers["x-auth-id"] == secret_auth_id
        assert request.headers["x-auth-token"] == secret_token
        return httpx.Response(200, json={"objects": [{"number": secret_from}, {"number": "911408008888"}]})

    report1 = await run_staging_vobiz_connectivity_probe(
        settings=settings,
        auth_id=secret_auth_id,
        auth_token=secret_token,
        from_number=secret_from,
        number_category="1601_service",
        calling_classification="service_transactional",
        verify_db_identity=_sqlite_staging_db_verifier,
        http_transport=httpx.MockTransport(_mock_200),
    )
    assert report1.confirmed_database == "cv_voice_platform_staging"
    assert report1.telephony_enabled is False
    assert report1.profile_action == "created"
    assert report1.credentials_encrypted_in_db is True
    assert report1.http_status_code == 200
    assert report1.auth_succeeded is True
    assert report1.request_succeeded is True
    assert report1.numbers_count == 2
    assert secret_token not in str(report1)
    assert secret_auth_id not in str(report1)
    assert requests_seen == [("GET", f"/api/v1/Account/{secret_auth_id}/numbers")]

    # Second run reuses/updates existing Vobiz profile instead of duplicating, and never retries 401
    requests_seen.clear()

    def _mock_401(request: httpx.Request) -> httpx.Response:
        requests_seen.append((request.method, request.url.path))
        return httpx.Response(401, json={"error": f"invalid token {secret_token} for {secret_auth_id}"})

    report2 = await run_staging_vobiz_connectivity_probe(
        settings=settings,
        auth_id=secret_auth_id,
        auth_token=secret_token,
        from_number=secret_from,
        number_category="1601_service",
        calling_classification="service_transactional",
        verify_db_identity=_sqlite_staging_db_verifier,
        http_transport=httpx.MockTransport(_mock_401),
    )
    assert report2.profile_action == "reused_and_updated"
    assert report2.profile_id == report1.profile_id
    assert report2.http_status_code == 401
    assert report2.auth_succeeded is False
    assert report2.request_succeeded is False
    assert report2.sanitized_error is not None
    assert secret_token not in report2.sanitized_error
    assert secret_auth_id not in report2.sanitized_error
    assert len(requests_seen) == 1  # No automatic retry!

    # Verify DB holds encrypted secret only & exactly 1 Vobiz row
    chk_mgr = DatabaseManager(settings.database_url)
    encryptor = CredentialEncryptor(fernet_key)
    async with chk_mgr.session_factory() as sess:
        vobiz_rows = (
            await sess.scalars(
                select(ProviderProfile).where(
                    ProviderProfile.provider_type == "telephony",
                    ProviderProfile.provider_name == "vobiz",
                )
            )
        ).all()
        assert len(vobiz_rows) == 1
        assert secret_token not in vobiz_rows[0].encrypted_credentials
        assert encryptor.decrypt(vobiz_rows[0].encrypted_credentials) == secret_token
        assert vobiz_rows[0].configuration["number_category"] == "1601_service"
        assert vobiz_rows[0].configuration["agent_calling_classification"] == "service_transactional"
    await chk_mgr.dispose()


@pytest.mark.asyncio
async def test_step4_3_cli_blocks_wrong_db_identity_and_telephony_enabled(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "step43_guard.db"
    fernet_key = Fernet.generate_key().decode("utf-8")

    # 1. Fails closed when TELEPHONY_ENABLED=true
    settings_enabled = BackendSettings(
        app_env="staging",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        credential_encryption_key=fernet_key,
        telephony_enabled=True,
    )
    with pytest.raises(RuntimeError, match="TELEPHONY_ENABLED"):
        await run_staging_vobiz_connectivity_probe(
            settings=settings_enabled,
            auth_id="A1",
            auth_token="T1",
            from_number="911408001234",
            number_category="1601_service",
            calling_classification="service_transactional",
            verify_db_identity=_sqlite_staging_db_verifier,
        )

    # 2. Fails closed when DB identity != cv_voice_platform_staging
    settings_ok = BackendSettings(
        app_env="staging",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        credential_encryption_key=fernet_key,
        telephony_enabled=False,
    )

    async def _wrong_db(_conn, _expected):
        raise RuntimeError("Database identity check failed: expected 'cv_voice_platform_staging', got 'cv_voice_platform'.")

    with pytest.raises(RuntimeError, match="Database identity check failed"):
        await run_staging_vobiz_connectivity_probe(
            settings=settings_ok,
            auth_id="A1",
            auth_token="T1",
            from_number="911408001234",
            number_category="1601_service",
            calling_classification="service_transactional",
            verify_db_identity=_wrong_db,
        )
