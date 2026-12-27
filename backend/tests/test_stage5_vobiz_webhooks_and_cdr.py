"""Offline Stage 5 tests for Vobiz webhooks, WS auth, compliance gate, and CDR reconciliation."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import BackendSettings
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
    UsageRecord,
)
from app.services.cdr_reconciliation import CdrReconciliationService
from app.services.compliance_gate import PreDialComplianceGate, TelecomCompliancePolicy
from app.services.telephony_registry import (
    DuplicateStreamAttachmentError,
    InMemoryReplayNonceCache,
    RedisReplayNonceCache,
    RedisWorkerRouteStore,
    ReplayCacheUnavailableError,
    StreamTokenValidationError,
    TelephonySessionRegistry,
    WorkerRoutingDescriptor,
    WorkerRouteUnavailableError,
    WrongWorkerRouteError,
)
from app.services.usage_persistence import persist_stt_usage_record
from telephony.base import TelephonyCallDirection, TelephonyCallRecord, TelephonyCallStatus
from telephony.vobiz_client import (
    compute_vobiz_signature_v2,
    compute_vobiz_signature_v3,
    verify_vobiz_webhook_request,
)


def _v3_headers(url: str, token: str, nonce: str) -> dict[str, str]:
    base = url.split("?", 1)[0]
    sig = compute_vobiz_signature_v3(base_url=base, nonce=nonce, auth_token=token)
    return {
        "X-Vobiz-Signature-V3": sig,
        "X-Vobiz-Signature-V3-Nonce": nonce,
    }


def _v2_headers(url: str, token: str, nonce: str) -> dict[str, str]:
    base = url.split("?", 1)[0]
    sig = compute_vobiz_signature_v2(base_url=base, nonce=nonce, auth_token=token)
    return {
        "X-Vobiz-Signature-V2": sig,
        "X-Vobiz-Signature-V2-Nonce": nonce,
    }


class _FakeRouteStore:
    def __init__(self, remote: WorkerRoutingDescriptor | None = None) -> None:
        self._routes: dict[str, WorkerRoutingDescriptor] = {}
        if remote:
            self._routes[remote.call_id] = remote

    async def register_route(self, route: WorkerRoutingDescriptor, *, ttl_seconds: int = 3600) -> None:
        self._routes[route.call_id] = route

    async def get_route(self, call_id: str) -> WorkerRoutingDescriptor | None:
        return self._routes.get(call_id)

    async def delete_route(self, call_id: str) -> None:
        self._routes.pop(call_id, None)


class _DummyBridge:
    def __init__(self) -> None:
        self.closed = False
        self.ws_ran = False

    async def handle_websocket(self, websocket: Any) -> None:
        self.ws_ran = True
        try:
            await websocket.receive_text()
        except Exception:
            pass

    async def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Signature, Replay & Trusted Proxy Header Verification
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vobiz_webhook_signature_v3_v2_replay_and_trusted_proxy() -> None:
    token = "test-vobiz-token-secret"
    replay = InMemoryReplayNonceCache()
    pub_url = "https://voice.collegevidya.com/api/v1/telephony/vobiz/answer?call_id=abc"

    # Valid V3
    h_v3 = _v3_headers(pub_url, token, "12345678901234567890")
    res_ok = await verify_vobiz_webhook_request(
        request_url=pub_url,
        headers=h_v3,
        auth_token=token,
        replay_store=replay,
    )
    assert res_ok.valid is True
    assert res_ok.version == "v3"

    # Nonce replay rejected fail-closed
    res_replay = await verify_vobiz_webhook_request(
        request_url=pub_url,
        headers=h_v3,
        auth_token=token,
        replay_store=replay,
    )
    assert res_replay.valid is False
    assert res_replay.reason == "replayed_nonce"

    # V2 rejected by default; succeeds only with explicit allow_v2_fallback=True
    h_v2 = _v2_headers(pub_url, token, "98765432109876543210")
    res_v2_blocked = await verify_vobiz_webhook_request(
        request_url=pub_url,
        headers=h_v2,
        auth_token=token,
        replay_store=replay,
    )
    assert res_v2_blocked.valid is False
    assert res_v2_blocked.reason == "v2_fallback_disabled"

    res_v2 = await verify_vobiz_webhook_request(
        request_url=pub_url,
        headers=h_v2,
        auth_token=token,
        replay_store=replay,
        allow_v2_fallback=True,
    )
    assert res_v2.valid is True
    assert res_v2.version == "v2"

    # Invalid V3 with otherwise valid V2 MUST FAIL (never falls back to V2!)
    h_bad_v3_good_v2 = {
        "X-Vobiz-Signature-V3": "forged-v3",
        "X-Vobiz-Signature-V3-Nonce": "77777777777777777777",
        **_v2_headers(pub_url, token, "88888888888888888888"),
    }
    res_no_downgrade = await verify_vobiz_webhook_request(
        request_url=pub_url,
        headers=h_bad_v3_good_v2,
        auth_token=token,
        replay_store=replay,
        allow_v2_fallback=True,
    )
    assert res_no_downgrade.valid is False
    assert res_no_downgrade.reason == "signature_mismatch"

    # Tampered URL rejected
    h_tamper = _v3_headers(pub_url, token, "11111111111111111111")
    res_tamper = await verify_vobiz_webhook_request(
        request_url="https://voice.collegevidya.com/api/v1/telephony/vobiz/hangup",
        headers=h_tamper,
        auth_token=token,
        replay_store=replay,
    )
    assert res_tamper.valid is False
    assert res_tamper.reason == "signature_mismatch"

    # Untrusted forwarded proxy headers ignored vs trusted proxy headers honored
    internal_url = "http://10.0.1.5:8000/api/v1/telephony/vobiz/answer"
    spoofed_headers = {
        **_v3_headers("https://voice.collegevidya.com/api/v1/telephony/vobiz/answer", token, "22222222222222222222"),
        "X-Forwarded-Proto": "https",
        "X-Forwarded-Host": "voice.collegevidya.com",
    }
    res_untrusted = await verify_vobiz_webhook_request(
        request_url=internal_url,
        headers=spoofed_headers,
        auth_token=token,
        trust_proxy_headers=True,
        trusted_proxy_ips=("127.0.0.1",),
        client_host="203.0.113.9",  # Not in trusted proxy list
    )
    assert res_untrusted.valid is False

    res_trusted = await verify_vobiz_webhook_request(
        request_url=internal_url,
        headers=spoofed_headers,
        auth_token=token,
        trust_proxy_headers=True,
        trusted_proxy_ips=("127.0.0.1", "203.0.113.9"),
        client_host="203.0.113.9",
    )
    assert res_trusted.valid is True


# ---------------------------------------------------------------------------
# 2. FastAPI Webhook Endpoints & WebSocket Security Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_telephony_webhooks_and_websocket_security(tmp_path: Path) -> None:
    db_file = tmp_path / "stage5_webhooks.db"
    fernet_key = Fernet.generate_key().decode("utf-8")
    encryptor = CredentialEncryptor(fernet_key)
    vobiz_token = "vobiz-live-token-xyz-999"

    settings = BackendSettings(
        app_env="development",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6379/15",
        credential_encryption_key=fernet_key,
        vobiz_public_webhook_base_url="http://testserver",
        vobiz_public_ws_base_url="wss://voice.collegevidya.com",
        worker_routing_id="worker-1",
    )
    app = create_app(settings)
    db_mgr = DatabaseManager(settings.database_url)
    async with db_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    app.state.settings = settings
    app.state.db_manager = db_mgr
    app.state.encryptor = encryptor
    app.state.telephony_registry = TelephonySessionRegistry(
        worker_id="worker-1",
        default_ws_base_url="wss://voice.collegevidya.com",
    )

    # Seed Call + Snapshot + Vobiz ProviderProfile
    call_id = uuid.uuid4()
    async with db_mgr.session_factory() as session:
        agent = Agent(agent_key="sara_post_admission", display_name="Sara", agent_type="specialized")
        prompt = Prompt(agent=agent, prompt_name="p1")
        pv = PromptVersion(prompt=prompt, version_number=1, prompt_content="Hi", status="published")
        tel_p = ProviderProfile(
            name="vobiz-default",
            provider_type="telephony",
            provider_name="vobiz",
            model_name="vobiz-pstn",
            encrypted_credentials=encryptor.encrypt(vobiz_token),
            configuration={"auth_id": "AUTH_1"},
            is_active=True,
            is_default=True,
        )
        student = Student(student_name="Aarav Sharma", phone_number="+919876543210")
        campaign = Campaign(campaign_name="Camp1", agent=agent, status="running", total_students=1)
        session.add_all([agent, prompt, pv, tel_p, student, campaign])
        await session.flush()

        snap = CampaignConfigSnapshot(
            campaign_id=campaign.id,
            provider_configuration_snapshot={
                "telephony": {"profile_id": str(tel_p.id), "provider_name": "vobiz", "configuration": {}}
            },
            prompt_configuration_snapshot={"agent_key": "sara_post_admission", "prompt_text": "Hi"},
            campaign_settings_snapshot={},
        )
        call_row = Call(
            id=call_id,
            campaign_id=campaign.id,
            agent_id=agent.id,
            student_id=student.id,
            telephony_provider="vobiz",
            external_call_id="vobiz-ext-100",
            call_status="initiated",
            summary={"active_attempt_id": "att-1"},
        )
        session.add_all([snap, call_row])
        await session.commit()

    dummy_bridge = _DummyBridge()
    await app.state.telephony_registry.register_pending_call(
        call_id=str(call_id),
        bridge=dummy_bridge,
        signing_secret=vobiz_token,
        external_call_id="vobiz-ext-100",
        attempt_id="att-1",
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        answer_url = f"http://testserver/api/v1/telephony/vobiz/answer?call_id={call_id}&attempt_id=att-1"

        # Missing signature -> 403
        r_missing = await client.post(answer_url, json={"CallUUID": "vobiz-ext-100"})
        assert r_missing.status_code == 403

        # Invalid signature -> 403
        r_bad = await client.post(
            answer_url,
            headers={"X-Vobiz-Signature-V3": "invalid", "X-Vobiz-Signature-V3-Nonce": "111"},
            json={"CallUUID": "vobiz-ext-100"},
        )
        assert r_bad.status_code == 403

        # Valid signed answer webhook -> 200 XML with wss:// stream URL & NO raw token
        r_ok = await client.post(
            answer_url,
            headers=_v3_headers(answer_url, vobiz_token, "90000000000000000001"),
            json={"CallUUID": "vobiz-ext-100"},
        )
        assert r_ok.status_code == 200
        assert "application/xml" in r_ok.headers["content-type"]
        assert "<Response>" in r_ok.text
        assert "<Stream " in r_ok.text
        assert f"wss://voice.collegevidya.com/ws/telephony/vobiz/{call_id}?token=" in r_ok.text
        assert vobiz_token not in r_ok.text

        # Nonce replay on answer -> 403
        r_replay = await client.post(
            answer_url,
            headers=_v3_headers(answer_url, vobiz_token, "90000000000000000001"),
            json={"CallUUID": "vobiz-ext-100"},
        )
        assert r_replay.status_code == 403

        # Signed ring webhook + duplicate idempotency (new nonce, same event key)
        ring_url = f"http://testserver/api/v1/telephony/vobiz/ring?call_id={call_id}&attempt_id=att-1"
        r_ring1 = await client.post(
            ring_url,
            headers=_v3_headers(ring_url, vobiz_token, "90000000000000000002"),
            json={"CallUUID": "vobiz-ext-100", "CallStatus": "ringing"},
        )
        assert r_ring1.status_code == 200
        assert r_ring1.json()["duplicate"] is False

        r_ring2 = await client.post(
            ring_url,
            headers=_v3_headers(ring_url, vobiz_token, "90000000000000000003"),
            json={"CallUUID": "vobiz-ext-100", "CallStatus": "ringing"},
        )
        assert r_ring2.status_code == 200
        assert r_ring2.json()["duplicate"] is True

        # Recording webhook
        rec_url = f"http://testserver/api/v1/telephony/vobiz/recording?call_id={call_id}&attempt_id=att-1"
        r_rec = await client.post(
            rec_url,
            headers=_v3_headers(rec_url, vobiz_token, "90000000000000000004"),
            json={"CallUUID": "vobiz-ext-100", "RecordUrl": "https://cdn.vobiz.ai/rec/1.wav", "RecordingID": "r1"},
        )
        assert r_rec.status_code == 200
        assert r_rec.json()["duplicate"] is False

        # Hangup webhook updates hangup telemetry
        hang_url = f"http://testserver/api/v1/telephony/vobiz/hangup?call_id={call_id}&attempt_id=att-1"
        r_hang = await client.post(
            hang_url,
            headers=_v3_headers(hang_url, vobiz_token, "90000000000000000005"),
            json={
                "CallUUID": "vobiz-ext-100",
                "CallStatus": "completed",
                "HangupCause": "NORMAL_CLEARING",
                "HangupSource": "callee",
                "Duration": 62,
            },
        )
        assert r_hang.status_code == 200
        assert r_hang.json()["status"] == "completed"

    # Extract issued token from answer XML and test WS attachment security via Starlette TestClient
    token_part = r_ok.text.split("?token=")[1].split("&amp;")[0].split('"')[0]
    with TestClient(app) as sync_client:
        # Unknown/bad token -> closed cleanly (cannot upgrade)
        with pytest.raises(Exception):
            with sync_client.websocket_connect(f"/ws/telephony/vobiz/{call_id}?token=bad.123.jti.sig"):
                pass

        # Because hangup already marked registry closed, test fresh pending call for WS attach & duplicate reject
    call2 = uuid.uuid4()
    bridge2 = _DummyBridge()
    await app.state.telephony_registry.register_pending_call(
        call_id=str(call2),
        bridge=bridge2,
        signing_secret=vobiz_token,
    )
    tok2, _ = await app.state.telephony_registry.issue_stream_token(call_id=str(call2), ttl_seconds=120)

    with TestClient(app) as sync_client:
        with sync_client.websocket_connect(f"/ws/telephony/vobiz/{call2}?token={tok2}") as ws_conn:
            ws_conn.send_text('{"event": "stop"}')
            # Second concurrent / duplicate attachment must fail closed
            with pytest.raises(Exception):
                with sync_client.websocket_connect(f"/ws/telephony/vobiz/{call2}?token={tok2}"):
                    pass

    assert bridge2.ws_ran is True
    assert bridge2.closed is True

    await db_mgr.engine.dispose()


# ---------------------------------------------------------------------------
# 3. Registry Wrong-Worker & Token Expiry Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_telephony_registry_expiry_and_wrong_worker_rejection() -> None:
    route_store = _FakeRouteStore(
        WorkerRoutingDescriptor(
            worker_id="worker-2",
            call_id="remote-call-9",
            public_ws_base_url="wss://w2.example.com",
        )
    )
    reg_w1 = TelephonySessionRegistry(worker_id="worker-1", route_store=route_store)
    with pytest.raises(WrongWorkerRouteError):
        await reg_w1.consume_stream_token_and_attach(call_id="remote-call-9", token="worker-2.9999999999.a.b")

    reg = TelephonySessionRegistry(worker_id="worker-1")
    await reg.register_pending_call(call_id="c-exp", bridge=_DummyBridge(), signing_secret="sec")
    tok, _ = await reg.issue_stream_token(call_id="c-exp", ttl_seconds=10)
    # Tamper expiry check via WrongWorker & Duplicate coverage
    sess = reg._sessions["c-exp"]
    jti = next(iter(sess.issued_jtis))
    expired_exp = 1000
    import hashlib, hmac
    bad_sig = hmac.new(b"sec", f"c-exp:worker-1:{expired_exp}:{jti}".encode(), hashlib.sha256).hexdigest()
    with pytest.raises(StreamTokenValidationError, match="expired"):
        await reg.consume_stream_token_and_attach(
            call_id="c-exp",
            token=f"worker-1.{expired_exp}.{jti}.{bad_sig}",
        )

    await reg.notify_call_terminal(call_id="c-exp", outcome="busy", reason="USER_BUSY")
    with pytest.raises(StreamTokenValidationError, match="closed"):
        await reg.consume_stream_token_and_attach(call_id="c-exp", token=tok)


# ---------------------------------------------------------------------------
# 4. Pre-Dial Compliance Gate Tests
# ---------------------------------------------------------------------------


def test_pre_dial_compliance_gate_fail_closed_and_allow_cases() -> None:
    gate = PreDialComplianceGate()
    ist_noon_utc = datetime(2026, 12, 26, 6, 30, tzinfo=timezone.utc)  # 12:00 IST
    ist_night_utc = datetime(2026, 12, 26, 16, 30, tzinfo=timezone.utc)  # 22:00 IST

    # Missing config -> blocked
    r1 = gate.evaluate(
        campaign_status="running",
        agent_key="sara_post_admission",
        destination_phone="9876543210",
        policy=TelecomCompliancePolicy(),
        now_utc=ist_noon_utc,
    )
    assert r1.allowed is False
    assert len(r1.blocking_reasons) >= 3

    # Promotional agent on 1601_service -> blocked
    r2 = gate.evaluate(
        campaign_status="running",
        agent_key="pre_admission",
        destination_phone="9876543210",
        policy=TelecomCompliancePolicy(
            number_category="1601_service",
            agent_calling_classification="promotional",
            consent_verified=True,
            deployment_region="ap-south-1",
        ),
        now_utc=ist_noon_utc,
    )
    assert r2.allowed is False
    assert any("1601_service" in reason for reason in r2.blocking_reasons)

    # DND on promotional -> blocked
    r3 = gate.evaluate(
        campaign_status="running",
        agent_key="pre_admission",
        destination_phone="9876543210",
        policy=TelecomCompliancePolicy(
            number_category="140_promotional",
            agent_calling_classification="promotional",
            consent_verified=True,
            dnd_scrubbed=True,
            dlt_entity_id="DLT123",
            deployment_region="ap-south-1",
        ),
        student_dnd_status="registered",
        now_utc=ist_noon_utc,
    )
    assert r3.allowed is False
    assert any("DND" in reason for reason in r3.blocking_reasons)

    # Outside IST calling window -> blocked
    r4 = gate.evaluate(
        campaign_status="running",
        agent_key="sara_post_admission",
        destination_phone="9876543210",
        policy=TelecomCompliancePolicy(
            number_category="1601_service",
            agent_calling_classification="service_transactional",
            consent_verified=True,
            deployment_region="ap-south-1",
        ),
        now_utc=ist_night_utc,
    )
    assert r4.allowed is False
    assert any("IST" in reason for reason in r4.blocking_reasons)

    # Non-India region -> blocked
    r5 = gate.evaluate(
        campaign_status="running",
        agent_key="sara_post_admission",
        destination_phone="9876543210",
        policy=TelecomCompliancePolicy(
            number_category="1601_service",
            agent_calling_classification="service_transactional",
            consent_verified=True,
            deployment_region="eu-west-1",
        ),
        now_utc=ist_noon_utc,
    )
    assert r5.allowed is False

    # Valid compliant call -> allowed
    r_ok = gate.evaluate(
        campaign_status="running",
        agent_key="sara_post_admission",
        destination_phone="9876543210",
        policy=TelecomCompliancePolicy(
            number_category="1601_service",
            agent_calling_classification="service_transactional",
            consent_verified=True,
            deployment_region="ap-south-1",
        ),
        now_utc=ist_noon_utc,
    )
    assert r_ok.allowed is True
    assert r_ok.blocking_reasons == ()


# ---------------------------------------------------------------------------
# 5. CDR Reconciliation & Unknown-vs-Calculated Cost Status Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cdr_reconciliation_idempotent_and_cost_status_semantics(tmp_path: Path) -> None:
    db_file = tmp_path / "stage5_cdr.db"
    settings = BackendSettings(
        app_env="development",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6379/15",
    )
    db_mgr = DatabaseManager(settings.database_url)
    async with db_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with db_mgr.session_factory() as session:
        agent = Agent(agent_key="sara_post_admission", display_name="Sara", agent_type="specialized")
        tel_p = ProviderProfile(
            name="vobiz-main",
            provider_type="telephony",
            provider_name="vobiz",
            model_name="vobiz-pstn",
            configuration={"auth_id": "A1"},
        )
        student = Student(student_name="Priya", phone_number="+919988776655")
        campaign = Campaign(campaign_name="CampCDR", agent=agent, status="running", total_students=1)
        session.add_all([agent, tel_p, student, campaign])
        await session.flush()

        c1 = Call(
            campaign_id=campaign.id,
            agent_id=agent.id,
            student_id=student.id,
            telephony_provider="vobiz",
            external_call_id="cdr-unknown-1",
            call_status="completed",
            cdr_reconciliation_status="pending",
        )
        c2 = Call(
            campaign_id=campaign.id,
            agent_id=agent.id,
            student_id=student.id,
            telephony_provider="vobiz",
            external_call_id="cdr-calc-2",
            call_status="completed",
            cdr_reconciliation_status="pending",
        )
        session.add_all([c1, c2])
        await session.commit()
        c1_id, c2_id, tel_p_id = c1.id, c2.id, tel_p.id

    class _FakeCdrProvider:
        provider_name = "vobiz"

        async def get_cdr(self, external_call_id: str) -> TelephonyCallRecord | None:
            if external_call_id == "cdr-unknown-1":
                return TelephonyCallRecord(
                    provider_name="vobiz",
                    external_call_id="cdr-unknown-1",
                    status=TelephonyCallStatus.COMPLETED,
                    direction=TelephonyCallDirection.OUTBOUND,
                    duration_seconds=80,
                    billable_seconds=75,
                    hangup_cause="NORMAL_CLEARING",
                    hangup_source="caller",
                    codec="audio/x-l16",
                    mos_score=4.1,
                    jitter_ms=2.5,
                    packet_loss_pct=0.0,
                    provider_cost=None,
                )
            if external_call_id == "cdr-calc-2":
                return TelephonyCallRecord(
                    provider_name="vobiz",
                    external_call_id="cdr-calc-2",
                    status=TelephonyCallStatus.COMPLETED,
                    direction=TelephonyCallDirection.OUTBOUND,
                    duration_seconds=120,
                    billable_seconds=120,
                    hangup_cause="NORMAL_CLEARING",
                    hangup_source="callee",
                    mos_score=4.4,
                    provider_cost=2.40,
                    currency="INR",
                )
            return None

        async def list_cdrs(self, **kwargs):
            return []

    svc = CdrReconciliationService()
    async with db_mgr.session_factory() as session:
        summary = await svc.reconcile_pending_calls(
            session,
            provider=_FakeCdrProvider(),  # type: ignore[arg-type]
            telephony_profile_id=tel_p_id,
        )
        assert summary.scanned == 2
        assert summary.reconciled == 2
        assert summary.failed == 0

        # Idempotent re-application on already-reconciled call creates zero duplicate UsageRecord
        c1_row = await session.get(Call, c1_id)
        assert c1_row is not None
        assert c1_row.cdr_reconciliation_status == "reconciled"
        assert c1_row.mos_score == 4.1
        await svc.reconcile_call_with_cdr(
            session,
            call_row=c1_row,
            cdr=(await _FakeCdrProvider().get_cdr("cdr-unknown-1")),  # type: ignore[arg-type]
            telephony_profile_id=tel_p_id,
            commit=True,
        )

        u1 = (await session.scalars(select(UsageRecord).where(UsageRecord.call_id == c1_id))).all()
        u2 = (await session.scalars(select(UsageRecord).where(UsageRecord.call_id == c2_id))).all()
        assert len(u1) == 1
        assert u1[0].cost_status == "unknown"
        assert u1[0].estimated_cost_inr is None

        assert len(u2) == 1
        assert u2[0].cost_status == "calculated"
        assert u2[0].estimated_cost_inr == Decimal("2.4000")

    await db_mgr.engine.dispose()


# ---------------------------------------------------------------------------
# 6. Stage 5 Step 2.2 Regression Tests (Findings 2, 3, 4, 5, 6)
# ---------------------------------------------------------------------------


class _FakeRedisKV:
    """In-memory Redis test double supporting EX TTL, NX, Lua/owner delete, and failure injection."""

    def __init__(self, *, fail_exc: Exception | None = None) -> None:
        self._data: dict[str, tuple[str, float | None]] = {}
        self.now: float = 1000.0
        self.fail_exc = fail_exc

    def advance(self, seconds: float) -> None:
        self.now += seconds

    async def set(self, key: str, value: str, *, ex: int | None = None, nx: bool = False) -> bool:
        if self.fail_exc is not None:
            raise self.fail_exc
        self._purge_if_expired(key)
        if nx and key in self._data:
            return False
        exp = (self.now + ex) if ex is not None else None
        self._data[key] = (value, exp)
        return True

    async def get(self, key: str) -> str | None:
        if self.fail_exc is not None:
            raise self.fail_exc
        self._purge_if_expired(key)
        item = self._data.get(key)
        return item[0] if item is not None else None

    async def delete(self, key: str) -> int:
        if self.fail_exc is not None:
            raise self.fail_exc
        return 1 if self._data.pop(key, None) is not None else 0

    def _purge_if_expired(self, key: str) -> None:
        item = self._data.get(key)
        if item is not None and item[1] is not None and self.now >= item[1]:
            self._data.pop(key, None)


@pytest.mark.asyncio
async def test_finding2_redis_worker_routing_shared_lifecycle_and_fail_closed(tmp_path: Path) -> None:
    fake_redis = _FakeRedisKV()
    db_file = tmp_path / "stage5_routing.db"
    fernet_key = Fernet.generate_key().decode("utf-8")

    settings = BackendSettings(
        app_env="development",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6379/15",
        credential_encryption_key=fernet_key,
        vobiz_public_ws_base_url="wss://w1.voice.example.com",
        worker_routing_id="worker-1",
        telephony_multi_worker_routing_required=True,
    )
    app = create_app(settings)

    class _RedisMgr:
        client = fake_redis

    app.state.settings = settings
    app.state.redis_manager = _RedisMgr()

    from app.api.v1.telephony import get_or_init_telephony_registry

    reg_w1 = get_or_init_telephony_registry(app, settings)
    assert reg_w1.has_route_store is True
    # Calling again returns same process singleton
    assert get_or_init_telephony_registry(app, settings) is reg_w1

    await reg_w1.register_pending_call(
        call_id="call-route-1",
        bridge=_DummyBridge(),
        signing_secret="secret-w1",
    )
    # RedisWorkerRouteStore recorded route with TTL
    store = RedisWorkerRouteStore(fake_redis)
    stored = await store.get_route("call-route-1")
    assert stored is not None
    assert stored.worker_id == "worker-1"

    # Second worker registry sharing same Redis store sees WrongWorkerRouteError
    reg_w2 = TelephonySessionRegistry(
        worker_id="worker-2",
        default_ws_base_url="wss://w2.voice.example.com",
        route_store=store,
        require_route_store=True,
    )
    with pytest.raises(WrongWorkerRouteError):
        await reg_w2.issue_stream_token(call_id="call-route-1")
    with pytest.raises(WrongWorkerRouteError):
        await reg_w2.consume_stream_token_and_attach(call_id="call-route-1", token="worker-2.9999999999.a.b")

    # Wrong worker cannot delete w1's route
    await store.delete_route("call-route-1", expected_worker_id="worker-2")
    assert await store.get_route("call-route-1") is not None

    # Correct worker issues & attaches once; duplicate rejected
    tok, _ = await reg_w1.issue_stream_token(call_id="call-route-1", ttl_seconds=60)
    await reg_w1.consume_stream_token_and_attach(call_id="call-route-1", token=tok)
    with pytest.raises(DuplicateStreamAttachmentError):
        await reg_w1.consume_stream_token_and_attach(call_id="call-route-1", token=tok)

    # Unregistered call does NOT falsely raise WrongWorkerRouteError
    with pytest.raises(StreamTokenValidationError):
        await reg_w2.consume_stream_token_and_attach(call_id="never-registered", token="worker-2.9999999999.a.b")

    # Route expiration removes ownership -> StreamTokenValidationError (not WrongWorkerRouteError)
    fake_redis.advance(4000)
    assert await store.get_route("call-route-1") is None
    with pytest.raises(StreamTokenValidationError):
        await reg_w2.consume_stream_token_and_attach(call_id="call-route-1", token="worker-2.9999999999.a.b")

    # Redis unavailable with multi_worker_routing_required=True fails closed
    down_reg = TelephonySessionRegistry(
        worker_id="worker-3",
        route_store=None,
        require_route_store=True,
    )
    with pytest.raises(WorkerRouteUnavailableError):
        await down_reg.register_pending_call(call_id="c-down", bridge=_DummyBridge(), signing_secret="sec")

    # Redis exception during register fails closed cleanly
    err_reg = TelephonySessionRegistry(
        worker_id="worker-3",
        route_store=RedisWorkerRouteStore(_FakeRedisKV(fail_exc=ConnectionError("redis down"))),
        require_route_store=True,
    )
    with pytest.raises(WorkerRouteUnavailableError):
        await err_reg.register_pending_call(call_id="c-err", bridge=_DummyBridge(), signing_secret="sec")

    # Local single-worker mode without Redis succeeds
    local_reg = TelephonySessionRegistry(worker_id="worker-local", require_route_store=False)
    await local_reg.register_pending_call(call_id="c-local", bridge=_DummyBridge(), signing_secret="sec")


@pytest.mark.asyncio
async def test_finding3_and_finding6_webhooks_strict_v3_correlation_and_redis_replay_fail_closed(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "stage5_f3_f6.db"
    fernet_key = Fernet.generate_key().decode("utf-8")
    encryptor = CredentialEncryptor(fernet_key)
    vobiz_token = "vobiz-token-strict-v3"
    fake_redis = _FakeRedisKV()

    settings = BackendSettings(
        app_env="production",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6379/15",
        credential_encryption_key=fernet_key,
        vobiz_public_webhook_base_url="https://voice.collegevidya.com",
        vobiz_public_ws_base_url="wss://voice.collegevidya.com",
        vobiz_allow_v2_signature_fallback=False,
        vobiz_require_redis_replay_cache=True,
        vobiz_webhook_replay_ttl_seconds=120,
    )
    app = create_app(settings)
    db_mgr = DatabaseManager(settings.database_url)
    async with db_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    class _RedisMgr:
        client = fake_redis

    app.state.settings = settings
    app.state.db_manager = db_mgr
    app.state.encryptor = encryptor
    app.state.redis_manager = _RedisMgr()

    call_id = uuid.uuid4()
    other_call_id = uuid.uuid4()
    async with db_mgr.session_factory() as s:
        agent = Agent(agent_key="sara_post_admission", display_name="Sara", agent_type="specialized")
        tel_p = ProviderProfile(
            name="vobiz-prod",
            provider_type="telephony",
            provider_name="vobiz",
            model_name="vobiz-pstn",
            encrypted_credentials=encryptor.encrypt(vobiz_token),
            configuration={"auth_id": "A1"},
            is_active=True,
            is_default=True,
        )
        stu = Student(student_name="Aarav", phone_number="+919876543210")
        camp = Campaign(campaign_name="CampV3", agent=agent, status="running", total_students=1)
        s.add_all([agent, tel_p, stu, camp])
        await s.flush()
        c1 = Call(
            id=call_id,
            campaign_id=camp.id,
            agent_id=agent.id,
            student_id=stu.id,
            telephony_provider="vobiz",
            external_call_id="ext-strict-1",
            call_status="initiated",
            summary={"active_attempt_id": "att-strict-1"},
        )
        c2 = Call(
            id=other_call_id,
            campaign_id=camp.id,
            agent_id=agent.id,
            student_id=stu.id,
            telephony_provider="vobiz",
            external_call_id="ext-other-2",
            call_status="initiated",
            summary={"active_attempt_id": "att-other-2"},
        )
        s.add_all([c1, c2])
        await s.commit()

    from app.api.v1.telephony import get_or_init_telephony_registry

    reg = get_or_init_telephony_registry(app, settings)
    await reg.register_pending_call(
        call_id=str(call_id),
        bridge=_DummyBridge(),
        signing_secret=vobiz_token,
        external_call_id="ext-strict-1",
        attempt_id="att-strict-1",
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="https://voice.collegevidya.com") as client:
        hang_url = f"https://voice.collegevidya.com/api/v1/telephony/vobiz/hangup?call_id={call_id}&attempt_id=att-strict-1"

        # V2 signature rejected when v2 fallback disabled
        r_v2_rej = await client.post(
            hang_url,
            headers=_v2_headers(hang_url, vobiz_token, "10000000000000000001"),
            json={"CallUUID": "ext-strict-1", "CallStatus": "completed"},
        )
        assert r_v2_rej.status_code == 403

        # Wrong CallUUID paired with call_id rejected (403)
        r_wrong_uuid = await client.post(
            hang_url,
            headers=_v3_headers(hang_url, vobiz_token, "10000000000000000002"),
            json={"CallUUID": "ext-other-2", "CallStatus": "completed"},
        )
        assert r_wrong_uuid.status_code == 403

        # Modified unknown call_id query param paired with valid CallUUID of another call rejected (403)
        tampered_url = f"https://voice.collegevidya.com/api/v1/telephony/vobiz/hangup?call_id={uuid.uuid4()}&attempt_id=att-strict-1"
        r_tamper_q = await client.post(
            tampered_url,
            headers=_v3_headers(tampered_url, vobiz_token, "10000000000000000003"),
            json={"CallUUID": "ext-strict-1", "CallStatus": "completed"},
        )
        assert r_tamper_q.status_code == 403

        # Unknown call safely makes zero modifications and rejects with 404
        unknown_url = f"https://voice.collegevidya.com/api/v1/telephony/vobiz/hangup?call_id={uuid.uuid4()}&attempt_id=att-unknown-99"
        r_unknown = await client.post(
            unknown_url,
            headers=_v3_headers(unknown_url, vobiz_token, "10000000000000000004"),
            json={"CallUUID": "unknown-uuid-999", "CallStatus": "busy"},
        )
        assert r_unknown.status_code == 404

        # Valid V3 succeeds + replay nonce rejects + TTL expiry allows reuse if fresh
        r_ok = await client.post(
            hang_url,
            headers=_v3_headers(hang_url, vobiz_token, "10000000000000000005"),
            json={"CallUUID": "ext-strict-1", "CallStatus": "busy"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["duplicate"] is False

        r_replay = await client.post(
            hang_url,
            headers=_v3_headers(hang_url, vobiz_token, "10000000000000000005"),
            json={"CallUUID": "ext-strict-1", "CallStatus": "busy"},
        )
        assert r_replay.status_code == 403

        # Duplicate webhook event (new nonce, same event key) -> idempotent duplicate=True
        r_dup = await client.post(
            hang_url,
            headers=_v3_headers(hang_url, vobiz_token, "10000000000000000006"),
            json={"CallUUID": "ext-strict-1", "CallStatus": "busy"},
        )
        assert r_dup.status_code == 200
        assert r_dup.json()["duplicate"] is True

        # Nonce expiration allows fresh nonce after TTL
        fake_redis.advance(125)
        cache_obj = RedisReplayNonceCache(fake_redis)
        assert await cache_obj.check_and_mark_nonce("v3:10000000000000000005", ttl_seconds=120) is True

        # Redis timeout/failure -> fail closed with 503 (never 500, never accepts unverified)
        fake_redis.fail_exc = TimeoutError("redis timed out")
        r_timeout = await client.post(
            hang_url,
            headers=_v3_headers(hang_url, vobiz_token, "10000000000000000007"),
            json={"CallUUID": "ext-strict-1", "CallStatus": "busy"},
        )
        assert r_timeout.status_code == 503

        # Missing Redis in production -> fail closed with 503 (no silent in-memory fallback!)
        app.state.telephony_replay_cache = None
        app.state.redis_manager = None
        r_no_redis = await client.post(
            hang_url,
            headers=_v3_headers(hang_url, vobiz_token, "10000000000000000008"),
            json={"CallUUID": "ext-strict-1", "CallStatus": "busy"},
        )
        assert r_no_redis.status_code == 503

        # Explicit V2 compatibility mode works when configured
        app.state.redis_manager = _RedisMgr()
        fake_redis.fail_exc = None
        settings.vobiz_allow_v2_signature_fallback = True
        ring_url = f"https://voice.collegevidya.com/api/v1/telephony/vobiz/ring?call_id={other_call_id}&attempt_id=att-other-2"
        r_v2_ok = await client.post(
            ring_url,
            headers=_v2_headers(ring_url, vobiz_token, "20000000000000000001"),
            json={"CallUUID": "ext-other-2", "CallStatus": "ringing"},
        )
        assert r_v2_ok.status_code == 200

    await db_mgr.engine.dispose()


@pytest.mark.asyncio
async def test_finding4_cdr_terminal_status_cost_aggregation_and_worker_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "stage5_f4_cdr.db"
    db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    async with db_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with db_mgr.session_factory() as s:
        agent = Agent(agent_key="sara_post_admission", display_name="Sara", agent_type="specialized")
        stt_p = ProviderProfile(name="stt", provider_type="stt", provider_name="sarvam", model_name="saaras:v4")
        tel_p = ProviderProfile(name="tel", provider_type="telephony", provider_name="vobiz", model_name="vobiz-pstn")
        stu = Student(student_name="Priya", phone_number="+919988776655")
        camp = Campaign(campaign_name="CampF4", agent=agent, status="running", total_students=1)
        s.add_all([agent, stt_p, tel_p, stu, camp])
        await s.flush()

        c_init = Call(campaign_id=camp.id, agent_id=agent.id, student_id=stu.id, telephony_provider="vobiz", external_call_id="ext-init", call_status="initiated", cdr_reconciliation_status="pending")
        c_ring = Call(campaign_id=camp.id, agent_id=agent.id, student_id=stu.id, telephony_provider="vobiz", external_call_id="ext-ring", call_status="ringing", cdr_reconciliation_status="pending")
        c_prog = Call(campaign_id=camp.id, agent_id=agent.id, student_id=stu.id, telephony_provider="vobiz", external_call_id="ext-prog", call_status="in_progress", cdr_reconciliation_status="pending")
        c_term = Call(campaign_id=camp.id, agent_id=agent.id, student_id=stu.id, telephony_provider="vobiz", external_call_id="ext-term", call_status="completed", cdr_reconciliation_status="pending", summary={"finalized": True})
        s.add_all([c_init, c_ring, c_prog, c_term])
        await s.flush()

        # Pre-existing STT usage on c_init (0.5000 INR) -> telephony cost must aggregate, not overwrite!
        await persist_stt_usage_record(
            s,
            stt_usage={"provider_name": "sarvam", "model_name": "saaras:v4", "audio_duration_seconds": 30.0, "audio_duration_available": True, "cost_status": "calculated", "estimated_cost_inr": 0.5},
            call_id=c_init.id,
            campaign_id=camp.id,
            provider_profile_id=stt_p.id,
            commit=False,
        )
        await s.commit()
        ids = (c_init.id, c_ring.id, c_prog.id, c_term.id, tel_p.id)

    c_init_id, c_ring_id, c_prog_id, c_term_id, tel_p_id = ids

    class _ProviderF4:
        provider_name = "vobiz"
        async def get_cdr(self, ext_id: str) -> TelephonyCallRecord | None:
            data = {
                "ext-init": TelephonyCallRecord(provider_name="vobiz", external_call_id="ext-init", status=TelephonyCallStatus.COMPLETED, direction=TelephonyCallDirection.OUTBOUND, duration_seconds=60, billable_seconds=60, provider_cost=2.40, currency="INR"),
                "ext-ring": TelephonyCallRecord(provider_name="vobiz", external_call_id="ext-ring", status=TelephonyCallStatus.NO_ANSWER, direction=TelephonyCallDirection.OUTBOUND, duration_seconds=0, billable_seconds=0),
                "ext-prog": TelephonyCallRecord(provider_name="vobiz", external_call_id="ext-prog", status=TelephonyCallStatus.BUSY, direction=TelephonyCallDirection.OUTBOUND, duration_seconds=0, billable_seconds=0),
                "ext-term": TelephonyCallRecord(provider_name="vobiz", external_call_id="ext-term", status=TelephonyCallStatus.FAILED, direction=TelephonyCallDirection.OUTBOUND, duration_seconds=45, billable_seconds=45, provider_cost=1.20, currency="INR"),
            }
            return data.get(ext_id)
        async def list_cdrs(self, **kwargs):
            return []

    svc = CdrReconciliationService()
    async with db_mgr.session_factory() as s:
        summary = await svc.reconcile_pending_calls(s, provider=_ProviderF4(), telephony_profile_id=tel_p_id)  # type: ignore[arg-type]
        assert summary.reconciled == 4

        row_init = await s.get(Call, c_init_id)
        row_ring = await s.get(Call, c_ring_id)
        row_prog = await s.get(Call, c_prog_id)
        row_term = await s.get(Call, c_term_id)
        assert row_init is not None and row_init.call_status == "incomplete"  # Carrier completed != AI completed!
        assert row_init.estimated_cost_inr == Decimal("2.9000")  # STT 0.50 + Telephony 2.40
        assert row_ring is not None and row_ring.call_status == "no_answer"
        assert row_ring.estimated_cost_inr == Decimal("0")
        assert row_prog is not None and row_prog.call_status == "busy"
        assert row_term is not None and row_term.call_status == "completed"  # Terminal preserved despite conflicting CDR!

        # Simulate worker restart + duplicate reconciliation
        svc_restarted = CdrReconciliationService()
        await svc_restarted.reconcile_call_with_cdr(
            s,
            call_row=row_init,
            cdr=(await _ProviderF4().get_cdr("ext-init")),  # type: ignore[arg-type]
            telephony_profile_id=tel_p_id,
            commit=True,
        )
        all_usage_init = (await s.scalars(select(UsageRecord).where(UsageRecord.call_id == c_init_id))).all()
        assert sorted(r.service_type for r in all_usage_init) == ["stt", "telephony"]
        assert len(all_usage_init) == 2

        row_ring_u = (await s.scalars(select(UsageRecord).where(UsageRecord.call_id == c_ring_id))).all()
        assert len(row_ring_u) == 1 and row_ring_u[0].cost_status == "unknown" and row_ring_u[0].estimated_cost_inr is None

    await db_mgr.engine.dispose()


def test_finding5_explicit_opt_out_and_compliance_matrix_across_all_categories() -> None:
    gate = PreDialComplianceGate()
    ist_noon = datetime(2026, 12, 26, 6, 30, tzinfo=timezone.utc)  # 12:00 IST

    for category, cls_type in (
        ("140_promotional", "promotional"),
        ("1601_service", "service_transactional"),
        ("92_mobile_consent", "service_transactional"),
    ):
        # 1. Explicit opt-out ALWAYS blocks even when campaign consent_verified=True & student_consent_granted=True
        res_opt_out = gate.evaluate(
            campaign_status="running",
            agent_key="sara_post_admission",
            destination_phone="9876543210",
            policy=TelecomCompliancePolicy(
                number_category=category,
                agent_calling_classification=cls_type,
                consent_verified=True,
                dnd_scrubbed=True,
                dlt_entity_id="DLT-1",
                deployment_region="ap-south-1",
            ),
            student_consent_granted=True,
            student_dnd_status="opt_out",
            now_utc=ist_noon,
        )
        assert res_opt_out.allowed is False
        assert any("opted out" in r for r in res_opt_out.blocking_reasons)

        # 2. Missing consent blocks
        res_missing = gate.evaluate(
            campaign_status="running",
            agent_key="sara_post_admission",
            destination_phone="9876543210",
            policy=TelecomCompliancePolicy(
                number_category=category,
                agent_calling_classification=cls_type,
                consent_verified=False,
                dnd_scrubbed=True,
                dlt_entity_id="DLT-1",
                deployment_region="ap-south-1",
            ),
            now_utc=ist_noon,
        )
        assert res_missing.allowed is False

        # 3. Unverified student consent (False) overrides policy True
        res_unverified = gate.evaluate(
            campaign_status="running",
            agent_key="sara_post_admission",
            destination_phone="9876543210",
            policy=TelecomCompliancePolicy(
                number_category=category,
                agent_calling_classification=cls_type,
                consent_verified=True,
                dnd_scrubbed=True,
                dlt_entity_id="DLT-1",
                deployment_region="ap-south-1",
            ),
            student_consent_granted=False,
            now_utc=ist_noon,
        )
        assert res_unverified.allowed is False

        # 4. Invalid/ambiguous DND status fails closed
        res_bad_dnd = gate.evaluate(
            campaign_status="running",
            agent_key="sara_post_admission",
            destination_phone="9876543210",
            policy=TelecomCompliancePolicy(
                number_category=category,
                agent_calling_classification=cls_type,
                consent_verified=True,
                dnd_scrubbed=True,
                dlt_entity_id="DLT-1",
                deployment_region="ap-south-1",
            ),
            student_dnd_status="unrecognized_value",
            now_utc=ist_noon,
        )
        assert res_bad_dnd.allowed is False

        # 5. Verified consent + clear DND allows
        res_ok = gate.evaluate(
            campaign_status="running",
            agent_key="sara_post_admission",
            destination_phone="9876543210",
            policy=TelecomCompliancePolicy(
                number_category=category,
                agent_calling_classification=cls_type,
                consent_verified=True,
                dnd_scrubbed=True,
                dlt_entity_id="DLT-1",
                deployment_region="ap-south-1",
            ),
            student_consent_granted=True,
            student_dnd_status="clear",
            now_utc=ist_noon,
        )
        assert res_ok.allowed is True

    # Missing DND screening on 140_promotional blocks
    res_no_scrub = gate.evaluate(
        campaign_status="running",
        agent_key="pre_admission",
        destination_phone="9876543210",
        policy=TelecomCompliancePolicy(
            number_category="140_promotional",
            agent_calling_classification="promotional",
            consent_verified=True,
            dnd_scrubbed=False,
            dlt_entity_id="DLT-1",
            deployment_region="ap-south-1",
        ),
        now_utc=ist_noon,
    )
    assert res_no_scrub.allowed is False


@pytest.mark.asyncio
async def test_step4_readiness_endpoint_provider_check_and_stale_attempt_webhooks(
    tmp_path: Path,
) -> None:
    import asyncio
    from types import SimpleNamespace
    from app.api.v1.telephony import get_or_init_telephony_registry

    db_file = tmp_path / "step4_webhook_readiness.db"
    fernet_key = Fernet.generate_key().decode("utf-8")
    encryptor = CredentialEncryptor(fernet_key)
    settings = BackendSettings(
        app_env="staging",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6379/15",
        credential_encryption_key=fernet_key,
        telephony_enabled=False,
        vobiz_public_webhook_base_url="https://staging-voice.example.com",
        vobiz_public_ws_base_url="wss://staging-voice.example.com",
        vobiz_require_redis_replay_cache=True,
        telephony_multi_worker_routing_required=False,
    )
    app = create_app(settings)
    db_mgr = DatabaseManager(settings.database_url)
    async with db_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    fake_redis = _FakeRedisKV()
    app.state.settings = settings
    app.state.db_manager = db_mgr
    app.state.encryptor = encryptor
    app.state.redis_manager = SimpleNamespace(
        client=fake_redis,
        check_health=lambda: asyncio.sleep(0, result=(True, "ok")),
        close=lambda: asyncio.sleep(0),
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="https://staging-voice.example.com") as client:
        # 1. Initially missing Vobiz profile -> readiness lists active_vobiz_provider_profile
        r0 = await client.get("/api/v1/telephony/vobiz/readiness")
        assert r0.status_code == 200
        d0 = r0.json()
        assert d0["telephony_enabled"] is False
        assert d0["ready_for_sandbox_enable"] is False
        assert "active_vobiz_provider_profile" in d0["missing_prerequisites"]

        # 2. Seed Vobiz profile + active Call on Attempt 2 ('pending-...' window) with Attempt 1 archived
        vobiz_token = "vobiz-step4-signing-secret"
        async with db_mgr.session_factory() as s:
            agent = Agent(agent_key="sara_post_admission", display_name="Sara", agent_type="specialized")
            v_prof = ProviderProfile(
                name="Vobiz Sandbox",
                provider_type="telephony",
                provider_name="vobiz",
                model_name="vobiz-pstn",
                encrypted_credentials=encryptor.encrypt(vobiz_token),
                configuration={
                    "auth_id": "VOBIZ_AUTH_STG",
                    "from_number": "911408001234",
                    "number_category": "1601_service",
                    "agent_calling_classification": "service_transactional",
                },
                is_default=True,
                is_active=True,
            )
            stu = Student(student_name="Test Stu", phone_number="+919876543210")
            camp = Campaign(campaign_name="C4", agent=agent, status="running", total_students=1)
            s.add_all([agent, v_prof, stu, camp])
            await s.flush()
            call_id = uuid.uuid4()
            call_row = Call(
                id=call_id,
                campaign_id=camp.id,
                agent_id=agent.id,
                student_id=stu.id,
                external_call_id="pending-att2-rpc-window",
                telephony_provider="vobiz",
                call_status="dispatching",
                summary={
                    "active_attempt_id": "attempt-2-active",
                    "previous_attempts": [
                        {"attempt_id": "attempt-1-old", "external_call_id": "ext-att-1", "call_status": "no_answer"}
                    ],
                },
            )
            s.add(call_row)
            await s.commit()
            v_prof_id = v_prof.id

        r1 = await client.get("/api/v1/telephony/vobiz/readiness")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["ready_for_sandbox_enable"] is True
        assert d1["telephony_enabled"] is False
        assert vobiz_token not in str(d1)

        # Provider connection test reports structural pass without calling Vobiz externally when disabled
        t_resp = await client.post(f"/api/v1/providers/{v_prof_id}/test")
        assert t_resp.status_code == 200
        td = t_resp.json()
        assert td["simulated"] is True and td["ok"] is False
        assert "TELEPHONY_ENABLED=false" in td["message"]

        # 3. Late Attempt-1 hangup webhook during Attempt-2 pending window MUST be ignored safely
        reg = get_or_init_telephony_registry(app, settings)
        bridge = _DummyBridge()
        await reg.register_pending_call(
            call_id=str(call_id),
            bridge=bridge,
            signing_secret=vobiz_token,
            attempt_id="attempt-2-active",
        )
        hang_url = (
            f"https://staging-voice.example.com/api/v1/telephony/vobiz/hangup"
            f"?call_id={call_id}&attempt_id=attempt-1-old"
        )
        res_stale = await client.post(
            hang_url,
            headers=_v3_headers(hang_url, vobiz_token, "n-stale-1"),
            data={"CallUUID": "ext-att-1", "CallStatus": "busy", "HangupCause": "USER_BUSY"},
        )
        assert res_stale.status_code == 409
        assert "archived" in res_stale.json()["detail"].lower()
        assert bridge.closed is False

        async with db_mgr.session_factory() as s:
            row_after = await s.get(Call, call_id)
            assert row_after is not None and row_after.call_status == "dispatching"

    await db_mgr.engine.dispose()


@pytest.mark.asyncio
async def test_step4_3_vobiz_provider_connection_probe_auth_error_timeout_and_success(
    tmp_path: Path,
) -> None:
    import asyncio
    from types import SimpleNamespace
    import httpx

    db_file = tmp_path / "step43_probe.db"
    fernet_key = Fernet.generate_key().decode("utf-8")
    encryptor = CredentialEncryptor(fernet_key)
    settings = BackendSettings(
        app_env="staging",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6379/15",
        credential_encryption_key=fernet_key,
        telephony_enabled=True,
        vobiz_public_webhook_base_url="https://staging-voice.example.com",
        vobiz_public_ws_base_url="wss://staging-voice.example.com",
        vobiz_require_redis_replay_cache=True,
    )
    app = create_app(settings)
    db_mgr = DatabaseManager(settings.database_url)
    async with db_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    app.state.settings = settings
    app.state.db_manager = db_mgr
    app.state.encryptor = encryptor
    app.state.redis_manager = SimpleNamespace(
        client=_FakeRedisKV(),
        check_health=lambda: asyncio.sleep(0, result=(True, "ok")),
        close=lambda: asyncio.sleep(0),
    )

    secret_token = "vobiz-live-auth-secret-xyz"
    async with db_mgr.session_factory() as s:
        prof_incomplete = ProviderProfile(
            name="Vobiz Incomplete",
            provider_type="telephony",
            provider_name="vobiz",
            model_name="vobiz-pstn",
            encrypted_credentials=encryptor.encrypt(secret_token),
            configuration={"auth_id": "AID_1"},  # Missing from_number, category, classification
        )
        prof_ok = ProviderProfile(
            name="Vobiz Valid",
            provider_type="telephony",
            provider_name="vobiz",
            model_name="vobiz-pstn",
            encrypted_credentials=encryptor.encrypt(secret_token),
            configuration={
                "auth_id": "AID_VALID",
                "from_number": "911408001234",
                "number_category": "1601_service",
                "agent_calling_classification": "service_transactional",
            },
        )
        s.add_all([prof_incomplete, prof_ok])
        await s.commit()
        incomplete_id = prof_incomplete.id
        ok_id = prof_ok.id

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="https://staging-voice.example.com") as client:
        # 1. Incomplete config fails pre-check cleanly without hitting Vobiz
        r_inc = await client.post(f"/api/v1/providers/{incomplete_id}/test")
        assert r_inc.status_code == 200
        assert r_inc.json()["ok"] is False and r_inc.json()["simulated"] is True
        assert "from_number" in r_inc.json()["message"]

        # 2. 401 Auth failure -> simulated=False, ok=False, secret scrubbed
        def _handler_401(req: httpx.Request) -> httpx.Response:
            assert req.headers["x-auth-id"] == "AID_VALID"
            assert req.headers["x-auth-token"] == secret_token
            return httpx.Response(401, json={"error": f"bad token {secret_token}"})

        app.state.vobiz_test_http_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler_401))
        r_401 = await client.post(f"/api/v1/providers/{ok_id}/test")
        assert r_401.status_code == 200
        d_401 = r_401.json()
        assert d_401["simulated"] is False and d_401["ok"] is False
        assert secret_token not in str(d_401)
        await app.state.vobiz_test_http_client.aclose()

        # 3. Timeout -> simulated=False, ok=False cleanly
        def _handler_to(req: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timeout", request=req)

        app.state.vobiz_test_http_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler_to))
        r_to = await client.post(f"/api/v1/providers/{ok_id}/test")
        assert r_to.status_code == 200
        assert r_to.json()["simulated"] is False and r_to.json()["ok"] is False
        await app.state.vobiz_test_http_client.aclose()

        # 4. 200 Read-only numbers lookup -> simulated=False, ok=True
        def _handler_200(req: httpx.Request) -> httpx.Response:
            assert req.url.path.endswith("/Account/AID_VALID/numbers")
            return httpx.Response(200, json={"objects": [{"number": "911408001234"}]})

        app.state.vobiz_test_http_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler_200))
        r_ok = await client.post(f"/api/v1/providers/{ok_id}/test")
        assert r_ok.status_code == 200
        d_ok = r_ok.json()
        assert d_ok["simulated"] is False and d_ok["ok"] is True
        assert "numbers=1" in d_ok["message"]
        await app.state.vobiz_test_http_client.aclose()

    await db_mgr.engine.dispose()


def test_step4_2_1_explicit_cv_backend_env_file_selector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import BACKEND_DIR, get_settings, resolve_backend_env_file

    # 1. Unset or empty -> defaults to backend/.env
    monkeypatch.delenv("CV_BACKEND_ENV_FILE", raising=False)
    assert resolve_backend_env_file() == BACKEND_DIR / ".env"

    monkeypatch.setenv("CV_BACKEND_ENV_FILE", "   ")
    assert resolve_backend_env_file() == BACKEND_DIR / ".env"

    # 2. Valid relative path resolves against BACKEND_DIR
    monkeypatch.setenv("CV_BACKEND_ENV_FILE", ".env.staging.example")
    resolved_rel = resolve_backend_env_file()
    assert resolved_rel == (BACKEND_DIR / ".env.staging.example").resolve()
    rel_settings = BackendSettings()
    assert rel_settings.telephony_enabled is False

    # 3. Valid absolute isolated env file -> both get_settings() and direct BackendSettings() use it
    custom_env = tmp_path / "custom.env.staging"
    custom_env.write_text(
        "\n".join(
            [
                "APP_ENV=staging",
                "TELEPHONY_ENABLED=false",
                "DATABASE_URL=postgresql+asyncpg://u:p@localhost:5432/custom_staging_db",
                "ALEMBIC_DATABASE_URL=postgresql+psycopg://u:p@localhost:5432/custom_staging_db",
                "REDIS_URL=redis://localhost:6379/7",
                "VOBIZ_REQUIRE_REDIS_REPLAY_CACHE=true",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CV_BACKEND_ENV_FILE", str(custom_env))
    get_settings.cache_clear()
    try:
        loaded = get_settings()
        loaded_direct = BackendSettings()
        for cfg in (loaded, loaded_direct):
            assert cfg.app_env == "staging"
            assert cfg.telephony_enabled is False
            assert cfg.database_url.endswith("/custom_staging_db")
            assert cfg.alembic_database_url.endswith("/custom_staging_db")
            assert cfg.redis_url.endswith("/7")
            assert cfg.vobiz_require_redis_replay_cache is True

        # 4. Fail closed on missing relative, missing absolute, and directory paths (never falls back)
        for bad_selector in (
            "nonexistent_relative_staging.env",
            str(tmp_path / "does_not_exist.env"),
            str(tmp_path),
        ):
            monkeypatch.setenv("CV_BACKEND_ENV_FILE", bad_selector)
            get_settings.cache_clear()
            with pytest.raises(FileNotFoundError):
                resolve_backend_env_file()
            with pytest.raises(FileNotFoundError):
                get_settings()
            with pytest.raises(FileNotFoundError):
                BackendSettings()

        # 5. Switching to another valid file isolates settings cleanly
        custom_env_2 = tmp_path / "custom2.env.staging"
        custom_env_2.write_text(
            "\n".join(
                [
                    "APP_ENV=staging",
                    "TELEPHONY_ENABLED=false",
                    "DATABASE_URL=postgresql+asyncpg://u:p@localhost:5432/custom_staging_db_two",
                    "ALEMBIC_DATABASE_URL=postgresql+psycopg://u:p@localhost:5432/custom_staging_db_two",
                    "REDIS_URL=redis://localhost:6379/8",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("CV_BACKEND_ENV_FILE", str(custom_env_2))
        get_settings.cache_clear()
        loaded_two = BackendSettings()
        assert loaded_two.database_url.endswith("/custom_staging_db_two")
        assert loaded_two.redis_url.endswith("/8")
    finally:
        monkeypatch.delenv("CV_BACKEND_ENV_FILE", raising=False)
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_step4_2_4_mandatory_calluuid_and_attempt_correlation_tampering(
    tmp_path: Path,
) -> None:
    import asyncio
    from types import SimpleNamespace
    from app.api.v1.telephony import get_or_init_telephony_registry

    db_file = tmp_path / "step4_2_4_wh_security.db"
    fernet_key = Fernet.generate_key().decode("utf-8")
    encryptor = CredentialEncryptor(fernet_key)
    settings = BackendSettings(
        app_env="staging",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6379/15",
        credential_encryption_key=fernet_key,
        telephony_enabled=False,
        vobiz_public_webhook_base_url="https://staging-voice.example.com",
        vobiz_public_ws_base_url="wss://staging-voice.example.com",
        vobiz_require_redis_replay_cache=True,
        telephony_multi_worker_routing_required=False,
    )
    app = create_app(settings)
    db_mgr = DatabaseManager(settings.database_url)
    async with db_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    fake_redis = _FakeRedisKV()
    app.state.settings = settings
    app.state.db_manager = db_mgr
    app.state.encryptor = encryptor
    app.state.redis_manager = SimpleNamespace(
        client=fake_redis,
        check_health=lambda: asyncio.sleep(0, result=(True, "ok")),
        close=lambda: asyncio.sleep(0),
    )

    vobiz_token = "vobiz-step424-secret"
    call_id = uuid.uuid4()
    other_call_id = uuid.uuid4()
    pending_call_id = uuid.uuid4()

    async with db_mgr.session_factory() as s:
        agent = Agent(agent_key="sara_post_admission", display_name="Sara", agent_type="specialized")
        v_prof = ProviderProfile(
            name="Vobiz Sandbox",
            provider_type="telephony",
            provider_name="vobiz",
            model_name="vobiz-pstn",
            encrypted_credentials=encryptor.encrypt(vobiz_token),
            configuration={"auth_id": "VOBIZ_AUTH", "from_number": "911408001234"},
            is_default=True,
            is_active=True,
        )
        stu = Student(student_name="Test Stu", phone_number="+919876543210")
        camp = Campaign(campaign_name="C424", agent=agent, status="running", total_students=3)
        s.add_all([agent, v_prof, stu, camp])
        await s.flush()

        active_call = Call(
            id=call_id,
            campaign_id=camp.id,
            agent_id=agent.id,
            student_id=stu.id,
            telephony_provider="vobiz",
            external_call_id="ext-cur-424",
            call_status="initiated",
            summary={
                "active_attempt_id": "att-cur-424",
                "previous_attempts": [
                    {"attempt_id": "att-old-424", "external_call_id": "ext-old-424", "call_status": "no_answer"}
                ],
            },
        )
        other_call = Call(
            id=other_call_id,
            campaign_id=camp.id,
            agent_id=agent.id,
            student_id=stu.id,
            telephony_provider="vobiz",
            external_call_id="ext-other-424",
            call_status="initiated",
            summary={"active_attempt_id": "att-other-424"},
        )
        pending_call = Call(
            id=pending_call_id,
            campaign_id=camp.id,
            agent_id=agent.id,
            student_id=stu.id,
            telephony_provider="vobiz",
            external_call_id="pending-window-424",
            call_status="dispatching",
            summary={"active_attempt_id": "att-pend-424"},
        )
        s.add_all([active_call, other_call, pending_call])
        await s.commit()

    reg = get_or_init_telephony_registry(app, settings)
    bridge = _DummyBridge()
    await reg.register_pending_call(
        call_id=str(call_id),
        bridge=bridge,
        signing_secret=vobiz_token,
        external_call_id="ext-cur-424",
        attempt_id="att-cur-424",
    )

    transport = ASGITransport(app=app)
    nonce_seq = 0

    def _next_hdr(url: str) -> dict[str, str]:
        nonlocal nonce_seq
        nonce_seq += 1
        return _v3_headers(url, vobiz_token, f"nonce-424-{nonce_seq}")

    async with AsyncClient(transport=transport, base_url="https://staging-voice.example.com") as client:
        # 1. Missing CallUUID rejected (403) across all 4 webhooks even with valid call_id + attempt_id + valid sig
        for ep in ("answer", "ring", "hangup", "recording"):
            url = f"https://staging-voice.example.com/api/v1/telephony/vobiz/{ep}?call_id={call_id}&attempt_id=att-cur-424"
            res = await client.post(url, headers=_next_hdr(url), json={"CallStatus": "ringing"})
            assert res.status_code == 403, f"expected 403 on /{ep} without CallUUID, got {res.status_code}"

        # 2. Placeholder CallUUID (pending-/disabled-/blocked-) rejected (403)
        for prefix in ("pending-window-424", "disabled-x", "blocked-x"):
            url = f"https://staging-voice.example.com/api/v1/telephony/vobiz/ring?call_id={pending_call_id}&attempt_id=att-pend-424"
            res = await client.post(url, headers=_next_hdr(url), json={"CallUUID": prefix, "CallStatus": "ringing"})
            assert res.status_code == 403

        # 3. Unknown CallUUID (without existing call_id) rejected (404); unbound CallUUID paired with existing call_id rejected (403)
        u_url = f"https://staging-voice.example.com/api/v1/telephony/vobiz/ring?call_id={uuid.uuid4()}&attempt_id=att-cur-424"
        res_unk = await client.post(u_url, headers=_next_hdr(u_url), json={"CallUUID": "ext-never-existed", "CallStatus": "ringing"})
        assert res_unk.status_code == 404

        unbound_url = f"https://staging-voice.example.com/api/v1/telephony/vobiz/ring?call_id={call_id}&attempt_id=att-cur-424"
        res_unbound = await client.post(unbound_url, headers=_next_hdr(unbound_url), json={"CallUUID": "ext-never-existed", "CallStatus": "ringing"})
        assert res_unbound.status_code == 403

        # 4. Mismatched call_id + CallUUID rejected (403), and unsigned call_id substitution rejected (403)
        m_url = f"https://staging-voice.example.com/api/v1/telephony/vobiz/hangup?call_id={other_call_id}&attempt_id=att-other-424"
        res_mis = await client.post(m_url, headers=_next_hdr(m_url), json={"CallUUID": "ext-cur-424", "CallStatus": "busy"})
        assert res_mis.status_code == 403

        # 5. Missing attempt_id rejected (403) across all 4 webhooks even with valid CallUUID
        for ep in ("answer", "ring", "hangup", "recording"):
            url = f"https://staging-voice.example.com/api/v1/telephony/vobiz/{ep}?call_id={call_id}"
            res = await client.post(url, headers=_next_hdr(url), json={"CallUUID": "ext-cur-424", "CallStatus": "ringing"})
            assert res.status_code == 403, f"expected 403 on /{ep} without attempt_id, got {res.status_code}"

        # 6. Wrong attempt_id rejected (409)
        w_url = f"https://staging-voice.example.com/api/v1/telephony/vobiz/ring?call_id={call_id}&attempt_id=att-wrong-424"
        res_wrong_att = await client.post(w_url, headers=_next_hdr(w_url), json={"CallUUID": "ext-cur-424", "CallStatus": "ringing"})
        assert res_wrong_att.status_code == 409

        # 7. Archived attempt_id rejected (409), archived CallUUID rejected (409)
        old_att_url = f"https://staging-voice.example.com/api/v1/telephony/vobiz/hangup?call_id={call_id}&attempt_id=att-old-424"
        res_old_att = await client.post(old_att_url, headers=_next_hdr(old_att_url), json={"CallUUID": "ext-cur-424", "CallStatus": "busy"})
        assert res_old_att.status_code == 409

        old_ext_url = f"https://staging-voice.example.com/api/v1/telephony/vobiz/hangup?call_id={call_id}&attempt_id=att-old-424"
        res_old_ext = await client.post(old_ext_url, headers=_next_hdr(old_ext_url), json={"CallUUID": "ext-old-424", "CallStatus": "busy"})
        assert res_old_ext.status_code == 409

        # 8. Valid current CallUUID + active attempt_id succeeds without query call_id or with matching call_id
        ok_no_q_url = "https://staging-voice.example.com/api/v1/telephony/vobiz/ring"
        res_ok_no_q = await client.post(
            ok_no_q_url,
            headers=_next_hdr(ok_no_q_url),
            json={"CallUUID": "ext-cur-424", "attempt_id": "att-cur-424", "CallStatus": "ringing"},
        )
        assert res_ok_no_q.status_code == 200

        # Registry notify_call_terminal rejects missing or mismatched attempt_id when attempt_id is registered
        assert await reg.notify_call_terminal(call_id=str(call_id), outcome="failed", attempt_id=None) is False
        assert await reg.notify_call_terminal(call_id=str(call_id), outcome="failed", attempt_id="att-wrong-424") is False
        assert bridge.closed is False

        ok_hang_url = f"https://staging-voice.example.com/api/v1/telephony/vobiz/hangup?call_id={call_id}&attempt_id=att-cur-424"
        hang_hdrs = _next_hdr(ok_hang_url)
        res_ok_hang = await client.post(
            ok_hang_url,
            headers=hang_hdrs,
            json={"CallUUID": "ext-cur-424", "CallStatus": "completed", "Duration": 12},
        )
        assert res_ok_hang.status_code == 200
        assert bridge.closed is True

        # 9. Nonce replay on signed valid webhook rejected (403)
        res_replay = await client.post(
            ok_hang_url,
            headers=hang_hdrs,
            json={"CallUUID": "ext-cur-424", "CallStatus": "completed", "Duration": 12},
        )
        assert res_replay.status_code == 403

    await db_mgr.engine.dispose()
