"""Backend offline REST + WS security tests for Agent Playground (no numpy dependency)."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from starlette.websockets import WebSocketDisconnect

from app.api.v1.playground import get_or_init_playground_manager
from app.core.config import REPO_ROOT_DIR, BackendSettings
from app.core.database import Base, DatabaseManager
from app.core.security import CredentialEncryptor
from app.main import create_app
from app.models.entities import (
    Call,
    Campaign,
    ProviderProfile,
    Student,
    UsageRecord,
)
from app.services.agent_discovery import sync_discovered_agents_and_defaults


async def _setup_seeded_db(
    db_path: str,
    *,
    encryptor: CredentialEncryptor,
) -> DatabaseManager:
    db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_path}")
    async with db_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with db_mgr.session_factory() as session:
        await sync_discovered_agents_and_defaults(
            session,
            agents_dir=REPO_ROOT_DIR / "agents",
            prompts_dir=REPO_ROOT_DIR / "prompts",
        )
        session.add_all(
            [
                ProviderProfile(
                    id=uuid.uuid4(),
                    name="Test Gemini",
                    provider_type="llm",
                    provider_name="gemini",
                    model_name="gemini-3.5-flash-lite",
                    configuration={},
                    encrypted_credentials=encryptor.encrypt("AIzaTestFakeGeminiKey12345"),
                    credential_hint="AIza••••45",
                    is_default=True,
                    is_active=True,
                ),
                ProviderProfile(
                    id=uuid.uuid4(),
                    name="Test Sarvam STT",
                    provider_type="stt",
                    provider_name="sarvam",
                    model_name="saaras:v4",
                    configuration={},
                    encrypted_credentials=encryptor.encrypt("sarvam_test_stt_key_123"),
                    credential_hint="sarv••••23",
                    is_default=True,
                    is_active=True,
                ),
                ProviderProfile(
                    id=uuid.uuid4(),
                    name="Test Sarvam TTS",
                    provider_type="tts",
                    provider_name="sarvam",
                    model_name="bulbul:v4-flash",
                    voice_name="aparna_hi_customer",
                    configuration={},
                    encrypted_credentials=encryptor.encrypt("sarvam_test_tts_key_123"),
                    credential_hint="sarv••••23",
                    is_default=True,
                    is_active=True,
                ),
            ]
        )
        await session.commit()
    return db_mgr


def _build_test_settings(tmp_path: Any, fernet_key: str, *, app_env: str = "development") -> BackendSettings:
    db_file = (tmp_path / "playground_test.db").as_posix()
    return BackendSettings(
        app_env=app_env,
        database_url=f"sqlite+aiosqlite:///{db_file}",
        alembic_database_url=f"sqlite+pysqlite:///{db_file}",
        redis_url="redis://localhost:6379/0",
        credential_encryption_key=fernet_key,
        cors_origins="https://ai-voice-agent-using-cascade-architectur.amplify.app,http://localhost:3000",
        embedded_worker_enabled=False,
        telephony_enabled=False,
        playground_enabled=True,
        playground_max_concurrent_sessions=2,
        playground_max_session_seconds=120,
        playground_stream_token_ttl_seconds=60,
    )


def test_playground_session_validation_capacity_and_zero_db_pollution(tmp_path: Any) -> None:
    fernet_key = Fernet.generate_key().decode("utf-8")
    encryptor = CredentialEncryptor(fernet_key)
    settings = _build_test_settings(tmp_path, fernet_key)
    db_file = (tmp_path / "playground_test.db").as_posix()
    asyncio.run(_setup_seeded_db(db_file, encryptor=encryptor))

    app = create_app(custom_settings=settings)
    with TestClient(app) as client:
        bad_resp = client.post(
            "/api/v1/playground/sessions",
            json={
                "agent_key": "sara_post_admission",
                "student_data": {"student_name": "Aarav Sharma"},
            },
        )
        assert bad_resp.status_code == 422

        ok_post = client.post(
            "/api/v1/playground/sessions",
            json={
                "agent_key": "sara_post_admission",
                "student_data": {
                    "student_name": "Aarav Sharma",
                    "phone_number": "9876543210",
                    "university_name": "Amity University Online",
                    "course_name": "Online MBA",
                    "mentor_name": "Priya Verma",
                },
            },
        )
        assert ok_post.status_code == 201, ok_post.text
        body = ok_post.json()
        assert body["agent_key"] == "sara_post_admission"
        assert "/ws/playground/sessions/" in body["ws_url"]
        assert body["normalized_student"]["phone_number"] == "+919876543210"
        assert body["active_session_count"] == 1

        ok_pre = client.post(
            "/api/v1/playground/sessions",
            json={
                "agent_key": "sara_pre_admission",
                "student_data": {
                    "student_name": "Meera Nair",
                    "phone_number": "+919811112222",
                    "program_name": "Online BBA",
                    "preferred_university": "Manipal University Jaipur",
                },
            },
        )
        assert ok_pre.status_code == 201, ok_pre.text
        assert ok_pre.json()["agent_key"] == "pre_admission"
        assert ok_pre.json()["active_session_count"] == 2

        cap_resp = client.post(
            "/api/v1/playground/sessions",
            json={
                "agent_key": "btech_qualification",
                "student_data": {
                    "student_name": "Rohan Das",
                    "phone_number": "9822223333",
                    "course_name": "B.Tech Work Integrated",
                },
            },
        )
        assert cap_resp.status_code == 429

        del_resp = client.delete(f"/api/v1/playground/sessions/{body['session_id']}")
        assert del_resp.status_code == 200
        assert del_resp.json()["closed"] is True

        ok_btech = client.post(
            "/api/v1/playground/sessions",
            json={
                "agent_key": "btech_qualification",
                "student_data": {
                    "student_name": "Rohan Das",
                    "phone_number": "9822223333",
                    "course_name": "B.Tech Work Integrated",
                },
            },
        )
        assert ok_btech.status_code == 201

    async def _verify_zero_writes() -> None:
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_file}")
        async with db_mgr.session_factory() as s:
            assert (await s.scalar(select(func.count(Call.id)))) == 0
            assert (await s.scalar(select(func.count(Campaign.id)))) == 0
            assert (await s.scalar(select(func.count(Student.id)))) == 0
            assert (await s.scalar(select(func.count(UsageRecord.id)))) == 0
        await db_mgr.dispose()

    asyncio.run(_verify_zero_writes())


def test_playground_ws_auth_origin_and_operator_header(tmp_path: Any) -> None:
    fernet_key = Fernet.generate_key().decode("utf-8")
    encryptor = CredentialEncryptor(fernet_key)
    settings = _build_test_settings(tmp_path, fernet_key, app_env="production")
    settings.playground_access_token = "operator-secret-123"
    db_file = (tmp_path / "playground_test.db").as_posix()
    asyncio.run(_setup_seeded_db(db_file, encryptor=encryptor))

    app = create_app(custom_settings=settings)
    with TestClient(app) as client:
        _ = get_or_init_playground_manager(app, settings=settings, encryptor=encryptor)
        no_hdr = client.post(
            "/api/v1/playground/sessions",
            json={"agent_key": "sara_post_admission", "student_data": {}},
        )
        assert no_hdr.status_code == 403

        resp = client.post(
            "/api/v1/playground/sessions",
            headers={"X-Playground-Token": "operator-secret-123"},
            json={
                "agent_key": "sara_post_admission",
                "student_data": {
                    "student_name": "Aarav Sharma",
                    "phone_number": "9876543210",
                    "university_name": "Amity University Online",
                    "course_name": "Online MBA",
                    "mentor_name": "Priya Verma",
                },
            },
        )
        assert resp.status_code == 201
        created = resp.json()
        sid = created["session_id"]
        tok = created["ws_token"]

        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(
                f"/ws/playground/sessions/{sid}?token={tok}",
                headers={"Origin": "https://evil.example.com"},
            ):
                pass

        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(
                f"/ws/playground/sessions/{sid}?token=wrong-token",
                headers={"Origin": "https://ai-voice-agent-using-cascade-architectur.amplify.app"},
            ):
                pass
