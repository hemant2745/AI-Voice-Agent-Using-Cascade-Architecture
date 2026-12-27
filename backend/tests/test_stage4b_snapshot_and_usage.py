"""Stage 4B backend tests for immutable snapshot resolution & idempotent STT usage persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from uuid import UUID

import pytest
from cryptography.fernet import Fernet
from httpx import AsyncClient
from sqlalchemy import select

from app.core.security import CredentialEncryptor
from app.models.entities import Call, CampaignConfigSnapshot, ProviderProfile, UsageRecord
from app.services.snapshot_context import (
    BackendSnapshotError,
    resolve_campaign_runtime_bundle,
)
from app.services.usage_persistence import (
    persist_stt_usage_record,
    safe_persist_stt_usage_record,
)


@pytest.mark.asyncio
async def test_snapshot_runtime_bundle_ignores_global_edits_and_protects_secrets(
    api_client: AsyncClient,
) -> None:
    app = api_client._transport.app  # type: ignore[attr-defined]
    encryptor: CredentialEncryptor = app.state.encryptor

    llm_secret = "AIzaCampaignSnapshotGeminiKey12345"
    stt_secret = "srv-campaign-snapshot-stt-key-67890"
    tts_secret = "srv-campaign-snapshot-tts-key-54321"

    llm_prof = (
        await api_client.post(
            "/api/v1/providers",
            json={
                "name": "Snapshot Gemini",
                "provider_type": "llm",
                "provider_name": "gemini",
                "model_name": "gemini-snap-1.0",
                "api_key": llm_secret,
                "configuration": {"timeout_seconds": 28},
            },
        )
    ).json()
    stt_prof = (
        await api_client.post(
            "/api/v1/providers",
            json={
                "name": "Snapshot Sarvam STT",
                "provider_type": "stt",
                "provider_name": "sarvam",
                "model_name": "saaras:v4-snap",
                "api_key": stt_secret,
                "configuration": {"language": "hi-IN"},
            },
        )
    ).json()
    tts_prof = (
        await api_client.post(
            "/api/v1/providers",
            json={
                "name": "Snapshot Sarvam TTS",
                "provider_type": "tts",
                "provider_name": "sarvam",
                "model_name": "bulbul:v4-snap",
                "voice_name": "aparna_hi_customer",
                "api_key": tts_secret,
            },
        )
    ).json()

    agents = (await api_client.get("/api/v1/agents")).json()["items"]
    agent = next(a for a in agents if a["agent_key"] == "btech_qualification")

    prompt = (
        await api_client.post(
            "/api/v1/prompts",
            json={
                "agent_id": agent["id"],
                "prompt_name": "Immutable Campaign Prompt",
                "prompt_content": "FROZEN CAMPAIGN PROMPT CONTENT V1",
                "publish_immediately": True,
            },
        )
    ).json()

    stu = (
        await api_client.post(
            "/api/v1/students",
            json={"student_name": "Rohan Snap", "phone_number": "9812345678"},
        )
    ).json()

    camp = (
        await api_client.post(
            "/api/v1/campaigns",
            json={
                "campaign_name": "Stage 4B Snapshot Isolation",
                "agent_id": agent["id"],
                "student_ids": [stu["id"]],
                "llm_profile_id": llm_prof["id"],
                "stt_profile_id": stt_prof["id"],
                "tts_profile_id": tts_prof["id"],
                "prompt_id": prompt["id"],
                "settings_override": {"silence_timeout_seconds": 19},
            },
        )
    ).json()
    campaign_uuid = UUID(camp["id"])

    # Mutate global provider model/voice & publish a brand new prompt version AFTER campaign creation!
    await api_client.put(
        f"/api/v1/providers/{llm_prof['id']}",
        json={"model_name": "mutated-global-llm-later"},
    )
    await api_client.put(
        f"/api/v1/providers/{tts_prof['id']}",
        json={"voice_name": "mutated_global_voice"},
    )
    await api_client.post(
        f"/api/v1/prompts/{prompt['id']}/publish",
        json={"prompt_content": "MUTATED GLOBAL PROMPT V2 AFTER CAMPAIGN"},
    )

    async with app.state.db_manager.session_factory() as db:
        bundle = await resolve_campaign_runtime_bundle(
            db,
            campaign_id=campaign_uuid,
            encryptor=encryptor,
            student_id=UUID(stu["id"]),
        )

    assert bundle.llm.model_name == "gemini-snap-1.0"
    assert bundle.tts.voice_name == "aparna_hi_customer"
    assert bundle.prompt_configuration_snapshot["prompt_content"] == "FROZEN CAMPAIGN PROMPT CONTENT V1"
    assert bundle.llm.api_key == llm_secret
    assert bundle.stt.api_key == stt_secret
    assert bundle.tts.api_key == tts_secret
    assert bundle.student_data is not None and bundle.student_data["student_name"] == "Rohan Snap"

    # repr() and DB snapshot must NEVER contain plaintext secrets
    bundle_repr = repr(bundle)
    for sec in (llm_secret, stt_secret, tts_secret):
        assert sec not in bundle_repr
        assert sec not in str(camp["snapshot"])


@pytest.mark.asyncio
async def test_snapshot_resolution_fails_closed_on_missing_or_bad_key(
    api_client: AsyncClient,
) -> None:
    app = api_client._transport.app  # type: ignore[attr-defined]
    encryptor: CredentialEncryptor = app.state.encryptor

    provs = (await api_client.get("/api/v1/providers")).json()["items"]
    # Seeded default profiles have empty encrypted_credentials -> must fail closed!
    llm_default = next(p for p in provs if p["provider_type"] == "llm")
    stt_default = next(p for p in provs if p["provider_type"] == "stt")
    tts_default = next(p for p in provs if p["provider_type"] == "tts")

    agents = (await api_client.get("/api/v1/agents")).json()["items"]
    agent = agents[0]
    prompt = (await api_client.get(f"/api/v1/prompts?agent_id={agent['id']}")).json()["items"][0]
    stu = (
        await api_client.post(
            "/api/v1/students",
            json={"student_name": "Fail Closed", "phone_number": "9812349999"},
        )
    ).json()

    camp = (
        await api_client.post(
            "/api/v1/campaigns",
            json={
                "campaign_name": "Missing Creds Campaign",
                "agent_id": agent["id"],
                "student_ids": [stu["id"]],
                "llm_profile_id": llm_default["id"],
                "stt_profile_id": stt_default["id"],
                "tts_profile_id": tts_default["id"],
                "prompt_id": prompt["id"],
            },
        )
    ).json()

    async with app.state.db_manager.session_factory() as db:
        with pytest.raises(BackendSnapshotError):
            await resolve_campaign_runtime_bundle(
                db, campaign_id=UUID(camp["id"]), encryptor=encryptor
            )

        # Also test wrong Fernet key decryption failure on encrypted profile
        with pytest.raises(BackendSnapshotError):
            bad_encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))
            enc_p = ProviderProfile(
                name="Encrypted",
                provider_type="llm",
                provider_name="gemini",
                model_name="gemini-3.5-flash-lite",
                encrypted_credentials=encryptor.encrypt("AIzaRealSecret"),
            )
            db.add(enc_p)
            await db.flush()
            snap = await db.scalar(
                select(CampaignConfigSnapshot).where(
                    CampaignConfigSnapshot.campaign_id == UUID(camp["id"])
                )
            )
            assert snap is not None
            snap.provider_configuration_snapshot = {
                **snap.provider_configuration_snapshot,
                "llm": {
                    **snap.provider_configuration_snapshot["llm"],
                    "profile_id": str(enc_p.id),
                },
            }
            await db.commit()
            await resolve_campaign_runtime_bundle(
                db, campaign_id=UUID(camp["id"]), encryptor=bad_encryptor
            )


@pytest.mark.asyncio
async def test_backend_stt_usage_persistence_idempotent_and_safe(
    api_client: AsyncClient,
) -> None:
    app = api_client._transport.app  # type: ignore[attr-defined]
    agents = (await api_client.get("/api/v1/agents")).json()["items"]
    agent = agents[0]
    provs = (await api_client.get("/api/v1/providers")).json()["items"]
    stt_p = next(p for p in provs if p["provider_type"] == "stt")

    async with app.state.db_manager.session_factory() as db:
        call_ok = Call(agent_id=UUID(agent["id"]), call_status="completed")
        call_fail = Call(agent_id=UUID(agent["id"]), call_status="failed")
        db.add_all([call_ok, call_fail])
        await db.commit()
        await db.refresh(call_ok)
        await db.refresh(call_fail)

        # 1. Exact duration available + duplicate finalization calls produce 1 row only!
        r1 = await persist_stt_usage_record(
            db,
            call_id=call_ok.id,
            provider_profile_id=stt_p["id"],
            stt_usage={
                "session_id": "s-backend-1",
                "provider_name": "sarvam",
                "model_name": "saaras:v4",
                "audio_duration_seconds": 12.345,
                "audio_duration_available": True,
                "audio_duration_source": "provider_reported",
                "transcription_requests": 1,
                "successful_requests": 1,
                "failed_requests": 0,
            },
        )
        r2 = await persist_stt_usage_record(
            db,
            call_id=call_ok.id,
            provider_profile_id=stt_p["id"],
            stt_usage={
                "session_id": "s-backend-1",
                "provider_name": "sarvam",
                "model_name": "saaras:v4",
                "audio_duration_seconds": 99.9,
                "audio_duration_available": True,
            },
        )
        assert r1.id == r2.id
        assert r1.usage_unit == "seconds"
        assert r1.usage_quantity == Decimal("12.3450")
        assert r1.cost_status == "unknown"
        assert r1.estimated_cost_inr is None

        # 2. Failed STT with unavailable duration -> recorded as "unavailable" (0 cost, not estimated)
        r_fail = await persist_stt_usage_record(
            db,
            call_id=call_fail.id,
            provider_profile_id=stt_p["id"],
            stt_usage={
                "session_id": "s-backend-fail",
                "provider_name": "gnani",
                "model_name": "prisma-v3.0",
                "audio_duration_seconds": None,
                "audio_duration_available": False,
                "audio_duration_source": "unavailable",
                "transcription_requests": 2,
                "successful_requests": 0,
                "failed_requests": 2,
            },
        )
        assert r_fail.usage_unit == "unavailable"
        assert r_fail.usage_quantity == Decimal("0")
        assert r_fail.provider_name == "gnani"
        assert r_fail.model_name == "prisma-v3.0"
        assert r_fail.usage_metadata is not None
        assert r_fail.usage_metadata["failed_requests"] == 2

        rows = (
            await db.scalars(select(UsageRecord).where(UsageRecord.service_type == "stt"))
        ).all()
        assert len(rows) == 2

        # 3. Safe wrapper catches persistence errors cleanly without raising
        class _BrokenDB:
            async def scalar(self, *_a: object, **_kw: object) -> None:
                raise RuntimeError("DB failure Bearer secret-token-abc")

        res_none = await safe_persist_stt_usage_record(
            _BrokenDB(),  # type: ignore[arg-type]
            stt_usage={"provider_name": "sarvam"},
            call_id=call_ok.id,
        )
        assert res_none is None

    # Verify /api/v1/billing/usage exposes model_name & usage_metadata cleanly
    usage_resp = await api_client.get("/api/v1/billing/usage?service_type=stt")
    assert usage_resp.status_code == 200
    assert usage_resp.json()["total"] == 2
