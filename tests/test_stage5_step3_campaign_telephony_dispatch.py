"""Stage 5 Step 3 offline tests: Campaign worker integration with telephony execution."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from cryptography.fernet import Fernet
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import BackendSettings
from app.core.database import Base, DatabaseManager
from app.core.security import CredentialEncryptor
from app.models.entities import (
    Agent,
    Call,
    Campaign,
    CampaignConfigSnapshot,
    CampaignStudent,
    Prompt,
    PromptVersion,
    ProviderProfile,
    Student,
    UsageRecord,
)
from app.services.cdr_reconciliation import CdrReconciliationService
from app.services.telephony_registry import TelephonySessionRegistry
from app.services.voice_execution import VoiceExecutionResult, VoiceExecutionService
from app.workers.campaign_worker import SingleCallCampaignWorker
from app.workers.concurrent_campaign_worker import ConcurrentCampaignWorker
from app.workers.queue import BackgroundJobQueue, RedisQueueUnavailableError
from llm import LLMResponse
from services.sarvam_stt import TranscriptEvent
from services.sarvam_tts import TTSResult
from telephony.base import (
    TelephonyCallDirection,
    TelephonyCallRecord,
    TelephonyCallStatus,
    TelephonyPermanentError,
    TelephonyRetryableError,
)


# ---------------------------------------------------------------------------
# Offline Test Doubles (zero real Vobiz / Sarvam / Gemini / PSTN activity)
# ---------------------------------------------------------------------------


class _FakeWebSocket:
    def __init__(self) -> None:
        self._inbound: asyncio.Queue[str | None] = asyncio.Queue()
        self.sent_messages: list[dict[str, Any]] = []
        self.closed = False

    def push_inbound(self, msg: dict[str, Any]) -> None:
        self._inbound.put_nowait(json.dumps(msg))

    async def send_text(self, data: str) -> None:
        msg = json.loads(data)
        self.sent_messages.append(msg)
        if msg.get("event") == "checkpoint":
            name = msg.get("name", "")
            if name:
                self.push_inbound({"event": "playedStream", "name": name})

    async def receive_text(self) -> str:
        item = await self._inbound.get()
        if item is None:
            raise RuntimeError("closed")
        return item

    async def close(self, code: int = 1000) -> None:
        self.closed = True
        self._inbound.put_nowait(None)


class _CasRedisDouble:
    def __init__(self, *, unavailable: bool = False) -> None:
        self.unavailable = unavailable
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}

    async def rpush(self, key: str, value: str) -> int:
        if self.unavailable:
            raise ConnectionError("redis down")
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    async def lpop(self, key: str) -> str | None:
        if self.unavailable:
            raise ConnectionError("redis down")
        items = self.lists.get(key, [])
        return items.pop(0) if items else None

    async def llen(self, key: str) -> int:
        if self.unavailable:
            raise ConnectionError("redis down")
        return len(self.lists.get(key, []))

    async def set(self, key: str, value: str, *, nx: bool = False, ex: int | None = None) -> bool:
        if self.unavailable:
            raise ConnectionError("redis down")
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def get(self, key: str) -> str | None:
        if self.unavailable:
            raise ConnectionError("redis down")
        return self.kv.get(key)

    async def delete(self, key: str) -> int:
        if self.unavailable:
            raise ConnectionError("redis down")
        return 1 if self.kv.pop(key, None) is not None else 0


def _compliant_tel_config(**overrides: Any) -> dict[str, Any]:
    cfg = {
        "auth_id": "VOBIZ_MOCK_ID",
        "from_number": "911408001234",
        "number_category": "1601_service",
        "agent_calling_classification": "service_transactional",
        "consent_verified": True,
        "dnd_scrubbed": True,
        "dlt_entity_id": "DLT-ENT-99",
        "allow_outside_promotional_hours_if_service": True,
        "deployment_region": "ap-south-1",
    }
    cfg.update(overrides)
    return cfg


def _build_mock_cascade_factories(probe_store: dict[str, Any]):
    """Construct isolated per-call STT/TTS/LLM factories without external network calls."""

    def stt_factory(settings: Any) -> Any:
        agent_id = getattr(settings, "agent_id", "unknown")
        stt_key = getattr(settings, "sarvam_api_key", "")
        probe_store.setdefault("stt_keys", []).append(stt_key)
        probe_store.setdefault("agents", []).append(agent_id)

        class _MockSTT:
            chunks_sent = 0
            events_received = 0

            def __init__(self) -> None:
                self._stop = asyncio.Event()

            async def connect(self) -> None:
                return None

            async def stream_audio(self, q, *, stop_event, on_chunk_sent=None) -> None:
                while not stop_event.is_set():
                    try:
                        chunk = await asyncio.wait_for(q.get(), timeout=0.05)
                    except asyncio.TimeoutError:
                        continue
                    if chunk is None:
                        return
                    self.chunks_sent += 1
                    if on_chunk_sent:
                        on_chunk_sent(chunk, self.chunks_sent)

            async def receive_transcripts(self, on_event) -> None:
                self.events_received += 1
                await asyncio.sleep(0.05)
                on_event(TranscriptEvent(kind="final", text="not interested thanks", utterance_idx=0))
                await self._stop.wait()

            async def close(self) -> None:
                self._stop.set()

        return _MockSTT()

    def tts_factory(settings: Any) -> Any:
        class _MockTTS:
            async def synthesize(self, *args, **kwargs) -> TTSResult:
                return TTSResult(
                    samples=np.full(2205, 500, dtype=np.int16),
                    sample_rate=22050,
                    channels=1,
                    language_code="hi-IN",
                    duration_seconds=0.1,
                )

            async def close(self) -> None:
                return None

        return _MockTTS()

    def llm_factory(settings: Any, prompt_text: str | None) -> Any:
        probe_store.setdefault("prompts", []).append(prompt_text)

        class _MockLLM:
            def reset_conversation_history(self) -> None:
                return None

            async def generate_stream(self, *args, **kwargs):
                yield "Dhanyavaad!"

            async def close(self) -> None:
                return None

        return _MockLLM()

    return {
        "stt_factory": stt_factory,
        "tts_factory": tts_factory,
        "llm_router_factory": llm_factory,
    }


async def _seed_telephony_campaign(
    session_factory: Any,
    encryptor: CredentialEncryptor,
    *,
    students_spec: list[dict[str, Any]],
    agent_key: str = "sara_post_admission",
    tel_config: dict[str, Any] | None = None,
    include_snapshot: bool = True,
    campaign_status: str = "queued",
) -> dict[str, Any]:
    cfg = _compliant_tel_config() if tel_config is None else tel_config
    async with session_factory() as db:
        agent = await db.scalar(select(Agent).where(Agent.agent_key == agent_key))
        if agent is None:
            agent = Agent(
                agent_key=agent_key,
                display_name=f"Agent {agent_key}",
                agent_type="specialized",
            )
            db.add(agent)
            await db.flush()
        llm_p = ProviderProfile(
            name=f"llm-{uuid.uuid4().hex[:6]}",
            provider_type="llm",
            provider_name="gemini",
            model_name="gemini-3.5-flash-lite",
            encrypted_credentials=encryptor.encrypt("AIzaFrozenKey123456"),
        )
        stt_p = ProviderProfile(
            name=f"stt-{uuid.uuid4().hex[:6]}",
            provider_type="stt",
            provider_name="sarvam",
            model_name="saaras:v4",
            encrypted_credentials=encryptor.encrypt("sarvam-stt-frozen-key"),
        )
        tts_p = ProviderProfile(
            name=f"tts-{uuid.uuid4().hex[:6]}",
            provider_type="tts",
            provider_name="sarvam",
            model_name="bulbul:v4",
            voice_name="aparna_hi_customer",
            encrypted_credentials=encryptor.encrypt("sarvam-tts-frozen-key"),
        )
        tel_p = ProviderProfile(
            name=f"tel-{uuid.uuid4().hex[:6]}",
            provider_type="telephony",
            provider_name="vobiz",
            model_name="vobiz-pstn",
            encrypted_credentials=encryptor.encrypt("vobiz-frozen-auth-token-999"),
            configuration=cfg,
        )
        prompt = Prompt(agent=agent, prompt_name="main")
        pv = PromptVersion(
            prompt=prompt,
            version_number=1,
            prompt_content="FROZEN_CAMPAIGN_PROMPT_V1",
            status="published",
        )
        db.add_all([llm_p, stt_p, tts_p, tel_p, prompt, pv])
        await db.flush()

        camp = Campaign(
            campaign_name=f"Telephony Campaign {uuid.uuid4().hex[:6]}",
            agent_id=agent.id,
            status=campaign_status,
            total_students=len(students_spec),
            pending_calls=len(students_spec),
        )
        db.add(camp)
        await db.flush()

        cs_ids: list[uuid.UUID] = []
        stu_ids: list[uuid.UUID] = []
        for idx, spec in enumerate(students_spec):
            stu = Student(
                student_name=spec.get("name", f"Student_{idx}"),
                phone_number=spec.get("phone", f"+91987654321{idx}"),
                university="Amity University",
                course="Online MBA",
                additional_data=spec.get("additional_data", {"consent_granted": True, "mentor_name": "Riya"}),
            )
            db.add(stu)
            await db.flush()
            stu_ids.append(stu.id)
            cs = CampaignStudent(
                campaign_id=camp.id,
                student_id=stu.id,
                status="pending",
                agent_context_snapshot=spec.get("context_snapshot"),
            )
            db.add(cs)
            await db.flush()
            cs_ids.append(cs.id)

        if include_snapshot:
            snap = CampaignConfigSnapshot(
                campaign_id=camp.id,
                provider_configuration_snapshot={
                    "llm": {"profile_id": str(llm_p.id), "provider_type": "llm", "provider_name": "gemini", "model_name": "gemini-3.5-flash-lite", "configuration": {}},
                    "stt": {"profile_id": str(stt_p.id), "provider_type": "stt", "provider_name": "sarvam", "model_name": "saaras:v4", "configuration": {}},
                    "tts": {"profile_id": str(tts_p.id), "provider_type": "tts", "provider_name": "sarvam", "model_name": "bulbul:v4", "voice_name": "aparna_hi_customer", "configuration": {"speaker": "aparna_hi_customer"}},
                    "telephony": {"profile_id": str(tel_p.id), "provider_type": "telephony", "provider_name": "vobiz", "model_name": "vobiz-pstn", "configuration": cfg},
                },
                prompt_configuration_snapshot={"prompt_id": str(prompt.id), "version_id": str(pv.id), "prompt_content": "FROZEN_CAMPAIGN_PROMPT_V1"},
                campaign_settings_snapshot={
                    "agent_key": agent_key,
                    "agent_display_name": agent.display_name,
                    "settings_override": {"vad_enabled": False},
                },
            )
            db.add(snap)

        await db.commit()
        return {
            "campaign_id": camp.id,
            "agent_id": agent.id,
            "cs_ids": cs_ids,
            "student_ids": stu_ids,
            "tel_profile_id": tel_p.id,
            "prompt_id": prompt.id,
            "pv_id": pv.id,
        }


# ---------------------------------------------------------------------------
# 1. Core End-to-End Campaign Worker -> execute_telephony_call -> Cascade Tests
# ---------------------------------------------------------------------------


def test_step3_telephony_disabled_fails_closed_without_provider_or_completion(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def _run() -> None:
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'disabled.db').as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))
        seeded = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            students_spec=[{"name": "Aarav Disabled"}],
        )

        # Default BackendSettings has telephony_enabled=False
        disabled_settings = BackendSettings(
            app_env="development",
            database_url=f"sqlite+aiosqlite:///{(tmp_path / 'disabled.db').as_posix()}",
            alembic_database_url=f"sqlite:///{(tmp_path / 'disabled.db').as_posix()}",
            telephony_enabled=False,
        )
        svc = VoiceExecutionService(
            session_factory=db_mgr.session_factory,
            encryptor=encryptor,
            backend_settings=disabled_settings,
        )
        assert svc.telephony_enabled is False

        class _FailIfCalledProvider:
            provider_name = "vobiz"
            called = False

            async def initiate_call(self, **kwargs):
                self.called = True
                raise AssertionError("Provider MUST NOT be called when telephony_enabled=False")

        bad_prov = _FailIfCalledProvider()
        worker = ConcurrentCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_concurrent_calls=2,
            recover_on_poll=False,
            telephony_provider=bad_prov,
        )
        with caplog.at_level(logging.INFO):
            outcomes = await worker.run_until_idle(max_jobs=10)

        assert bad_prov.called is False
        assert len(outcomes) == 1
        assert outcomes[0].action == "failed"
        assert outcomes[0].execution_result is not None
        assert outcomes[0].execution_result.execution_status == "telephony_disabled"

        async with db_mgr.session_factory() as db:
            camp = await db.get(Campaign, seeded["campaign_id"])
            cs = await db.get(CampaignStudent, seeded["cs_ids"][0])
            call_row = await db.scalar(select(Call).where(Call.campaign_id == seeded["campaign_id"]))
            assert camp is not None and camp.status == "paused" and camp.completed_calls == 0 and camp.failed_calls == 1
            assert cs is not None and cs.status == "telephony_disabled"
            assert call_row is not None and call_row.call_status == "telephony_disabled"

        # Logs never expose raw credentials or phone numbers
        log_text = caplog.text
        assert "vobiz-frozen-auth-token-999" not in log_text
        assert "+919876543210" not in log_text
        await db_mgr.dispose()

    asyncio.run(_run())



def test_step3_worker_dispatches_snapshot_compliance_and_concurrent_isolation_and_cdr(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def _run() -> None:
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'step3_concurrent.db').as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))

        # 3 concurrent calls: 2 completed/answered + 1 compliance opt-out blocked
        seeded = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            students_spec=[
                {"name": "Rohan Valid1", "phone": "+919811111111"},
                {"name": "Sneha Valid2", "phone": "+919822222222"},
                {
                    "name": "Kabir OptOut",
                    "phone": "+919833333333",
                    "additional_data": {"consent_granted": True, "dnd_status": "opt_out"},
                },
            ],
        )

        # Mutate global ProviderProfile & PromptVersion AFTER snapshot creation -> snapshot must win!
        async with db_mgr.session_factory() as db:
            tel_p = await db.get(ProviderProfile, seeded["tel_profile_id"])
            pv = await db.get(PromptVersion, seeded["pv_id"])
            assert tel_p is not None and pv is not None
            tel_p.configuration = {"from_number": "9999999999", "number_category": "140_promotional"}
            pv.prompt_content = "MUTATED_GLOBAL_PROMPT_SHOULD_NOT_BE_USED"
            await db.commit()

        settings = BackendSettings(
            app_env="development",
            database_url=f"sqlite+aiosqlite:///{(tmp_path / 'step3_concurrent.db').as_posix()}",
            alembic_database_url=f"sqlite:///{(tmp_path / 'step3_concurrent.db').as_posix()}",
            telephony_enabled=True,
            vobiz_public_webhook_base_url="https://voice.example.com",
            vobiz_public_ws_base_url="wss://voice.example.com",
            vobiz_ring_timeout_seconds=5.0,
        )
        reg = TelephonySessionRegistry(worker_id="w-step3", default_ws_base_url="wss://voice.example.com")
        svc = VoiceExecutionService(
            session_factory=db_mgr.session_factory,
            encryptor=encryptor,
            backend_settings=settings,
            telephony_registry=reg,
        )

        initiated_phones: list[str] = []
        ws_tasks: list[asyncio.Task[Any]] = []
        probe_store: dict[str, Any] = {}
        cascade_factories = _build_mock_cascade_factories(probe_store)

        class _MockVobizProvider:
            provider_name = "vobiz"

            async def initiate_call(self, *, from_number, to_number, answer_url, **kwargs):
                assert "+919833333333" not in to_number  # Opt-out student MUST NEVER reach provider
                initiated_phones.append(to_number)
                ext_id = f"vobiz-step3-{uuid.uuid4().hex[:8]}"
                call_id_str = answer_url.split("call_id=")[1].split("&")[0]

                async def _simulate_carrier_answer_and_hangup() -> None:
                    for _ in range(30):
                        if await reg.resolve_call_id_by_external(ext_id):
                            break
                        await asyncio.sleep(0.01)
                    tok, _ = await reg.issue_stream_token(call_id=call_id_str, ttl_seconds=60)
                    bridge = await reg.consume_stream_token_and_attach(call_id=call_id_str, token=tok)
                    ws = _FakeWebSocket()
                    t = asyncio.create_task(bridge.handle_websocket(ws))
                    ws_tasks.append(t)
                    ws.push_inbound(
                        {
                            "event": "start",
                            "streamId": f"str-{ext_id}",
                            "callId": ext_id,
                            "mediaFormat": {"encoding": "audio/x-l16", "sampleRate": 16000},
                        }
                    )
                    # Let mocked STT emit final transcript + reply audio play, then hang up cleanly
                    await asyncio.sleep(0.25)
                    ws.push_inbound({"event": "stop"})

                asyncio.create_task(_simulate_carrier_answer_and_hangup())
                return SimpleNamespace(
                    provider_name="vobiz",
                    external_call_id=ext_id,
                    status=TelephonyCallStatus.INITIATED,
                )

            async def hangup_call(self, external_call_id: str) -> bool:
                return True

        redis_double = _CasRedisDouble()
        queue = BackgroundJobQueue(redis_double)
        for cs_id in seeded["cs_ids"]:
            await queue.enqueue_campaign_call(
                campaign_id=str(seeded["campaign_id"]),
                campaign_student_id=str(cs_id),
            )

        worker = ConcurrentCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            queue=queue,
            max_concurrent_calls=2,
            max_attempts=1,
            recover_on_poll=False,
            telephony_provider=_MockVobizProvider(),
            telephony_registry=reg,
            execution_kwargs_factory=lambda _c, _cs: dict(cascade_factories),
        )

        with caplog.at_level(logging.INFO):
            outcomes = await worker.run_until_idle(max_jobs=10)
        if ws_tasks:
            await asyncio.gather(*ws_tasks, return_exceptions=True)

        assert len(outcomes) == 3
        assert sorted(initiated_phones) == ["+919811111111", "+919822222222"]
        assert worker.metrics.peak_active_calls <= 2

        # Snapshot isolation verified
        assert all(p == "FROZEN_CAMPAIGN_PROMPT_V1" for p in probe_store.get("prompts", []))

        # Logs contain structured IDs and zero unmasked PII/secrets
        log_text = caplog.text
        assert str(seeded["campaign_id"]) in log_text
        assert "+919811111111" not in log_text
        assert "+919833333333" not in log_text
        assert "vobiz-frozen-auth-token-999" not in log_text

        async with db_mgr.session_factory() as db:
            camp = await db.get(Campaign, seeded["campaign_id"])
            assert camp is not None
            assert camp.status == "completed"
            assert camp.completed_calls == 0  # Mocked STT/LLM didn't set role_adapter verified/closed -> incomplete (not error/failed!)
            assert camp.pending_calls == 0

            cs_optout = await db.get(CampaignStudent, seeded["cs_ids"][2])
            assert cs_optout is not None and cs_optout.status == "compliance_blocked"
            call_optout = await db.scalar(select(Call).where(Call.campaign_student_id == cs_optout.id))
            assert call_optout is not None and call_optout.call_status == "compliance_blocked"

            # Verify CDR reconciliation & webhook CallUUID correlation remain intact after on_call_started
            calls_valid = (
                await db.scalars(
                    select(Call).where(Call.campaign_student_id.in_(seeded["cs_ids"][:2]))
                )
            ).all()
            assert len(calls_valid) == 2
            assert all(c.telephony_provider == "vobiz" and c.call_direction == "outbound" for c in calls_valid)
            assert all(str(c.external_call_id or "").startswith("vobiz-step3-") for c in calls_valid)
            assert all((c.summary or {}).get("session_id") != c.external_call_id for c in calls_valid)

            from app.api.v1.telephony import _lookup_and_correlate_call

            for c_row in calls_valid:
                corr = await _lookup_and_correlate_call(
                    db,
                    call_id_str=str(c_row.id),
                    external_call_id=c_row.external_call_id,
                )
                assert corr is not None and corr.id == c_row.id

            vobiz_uuids = {c_row.id: str(c_row.external_call_id) for c_row in calls_valid}
            cdr_svc = CdrReconciliationService()
            for c_row in calls_valid:
                await cdr_svc.reconcile_call_with_cdr(
                    db,
                    call_row=c_row,
                    cdr=TelephonyCallRecord(
                        provider_name="vobiz",
                        external_call_id=vobiz_uuids[c_row.id],
                        status=TelephonyCallStatus.COMPLETED,
                        direction=TelephonyCallDirection.OUTBOUND,
                        duration_seconds=30,
                        billable_seconds=30,
                        provider_cost=0.80,
                        currency="INR",
                    ),
                    telephony_profile_id=seeded["tel_profile_id"],
                    commit=True,
                )
            u_rows = (
                await db.scalars(
                    select(UsageRecord).where(UsageRecord.call_id == calls_valid[0].id)
                )
            ).all()
            assert sorted(r.service_type for r in u_rows) == ["stt", "telephony"]
            assert calls_valid[0].estimated_cost_inr > 0

        await db_mgr.dispose()

    asyncio.run(_run())



def test_step3_failures_missing_compliance_duplicate_lease_loss_redis_and_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'step3_failures.db').as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))

        settings = BackendSettings(
            app_env="development",
            database_url=f"sqlite+aiosqlite:///{(tmp_path / 'step3_failures.db').as_posix()}",
            alembic_database_url=f"sqlite:///{(tmp_path / 'step3_failures.db').as_posix()}",
            telephony_enabled=True,
            vobiz_public_webhook_base_url="https://voice.example.com",
            vobiz_public_ws_base_url="wss://voice.example.com",
            vobiz_ring_timeout_seconds=0.15,  # Wait overridden below via arg
        ) if False else BackendSettings(
            app_env="development",
            database_url=f"sqlite+aiosqlite:///{(tmp_path / 'step3_failures.db').as_posix()}",
            alembic_database_url=f"sqlite:///{(tmp_path / 'step3_failures.db').as_posix()}",
            telephony_enabled=True,
            vobiz_public_webhook_base_url="https://voice.example.com",
            vobiz_public_ws_base_url="wss://voice.example.com",
            vobiz_ring_timeout_seconds=5.0,
        )
        reg = TelephonySessionRegistry(worker_id="w-fail", default_ws_base_url="wss://voice.example.com")
        svc = VoiceExecutionService(
            session_factory=db_mgr.session_factory,
            encryptor=encryptor,
            backend_settings=settings,
            telephony_registry=reg,
            ring_timeout_seconds=0.15,
        )

        # 1. Missing compliance metadata fails closed (no initiate_call)
        s_missing_comp = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            students_spec=[{"name": "NoCompliance"}],
            tel_config={"auth_id": "A1", "from_number": "911408001234"},  # Missing category/consent/etc.
        )
        called_flag = {"v": False}

        class _AssertNeverCalledProvider:
            provider_name = "vobiz"
            async def initiate_call(self, **kwargs):
                called_flag["v"] = True
                raise AssertionError("Must fail compliance before initiate_call")

        w_comp = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_attempts=3,
            recover_on_poll=False,
            telephony_provider=_AssertNeverCalledProvider(),
            telephony_registry=reg,
        )
        res_comp = await w_comp.process_next_job()
        assert called_flag["v"] is False
        assert res_comp.action == "failed"
        async with db_mgr.session_factory() as db:
            cs_c = await db.get(CampaignStudent, s_missing_comp["cs_ids"][0])
            assert cs_c is not None and cs_c.status == "compliance_blocked" and cs_c.attempt_count == 1
            camp_c = await db.get(Campaign, s_missing_comp["campaign_id"])
            assert camp_c is not None and camp_c.status == "completed" and camp_c.failed_calls == 1 and camp_c.completed_calls == 0

        # 2. Provider permanent error + no_answer timeout + accurate counters
        s_tel = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            students_spec=[
                {"name": "TimeoutStudent", "phone": "+919844444441"},
                {"name": "PermErrStudent", "phone": "+919844444442"},
            ],
        )

        class _FailureProvider:
            provider_name = "vobiz"
            async def initiate_call(self, *, to_number, **kwargs):
                if to_number.endswith("42"):
                    raise TelephonyPermanentError("Invalid destination format")
                return SimpleNamespace(
                    provider_name="vobiz",
                    external_call_id="vobiz-timeout-ext",
                    status=TelephonyCallStatus.INITIATED,
                )
            async def hangup_call(self, ext_id: str) -> bool:
                return True

        w_tel = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_attempts=1,
            recover_on_poll=False,
            telephony_provider=_FailureProvider(),
            telephony_registry=reg,
            ring_timeout_seconds=0.15,
        )
        outcomes_tel = await w_tel.run_until_idle(max_jobs=5)
        assert len(outcomes_tel) == 2
        async with db_mgr.session_factory() as db:
            cs_to = await db.get(CampaignStudent, s_tel["cs_ids"][0])
            cs_pe = await db.get(CampaignStudent, s_tel["cs_ids"][1])
            camp_t = await db.get(Campaign, s_tel["campaign_id"])
            assert cs_to is not None and cs_to.status == "no_answer"
            assert cs_pe is not None and cs_pe.status == "failed"
            assert camp_t is not None and camp_t.completed_calls == 0 and camp_t.failed_calls == 2

        # 3. Duplicate dispatch prevented via Redis lock + DB atomic claim
        s_dup = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            students_spec=[{"name": "DupStudent", "phone": "+919855555555"}],
        )
        redis_dup = _CasRedisDouble()
        q_dup = BackgroundJobQueue(redis_dup)
        await q_dup.enqueue_campaign_call(campaign_id=str(s_dup["campaign_id"]), campaign_student_id=str(s_dup["cs_ids"][0]))
        await q_dup.enqueue_campaign_call(campaign_id=str(s_dup["campaign_id"]), campaign_student_id=str(s_dup["cs_ids"][0]))
        dial_count = {"n": 0}

        class _SlowOkProvider:
            provider_name = "vobiz"
            async def initiate_call(self, **kwargs):
                dial_count["n"] += 1
                raise TelephonyRetryableError("transient 503")
            async def hangup_call(self, ext_id: str) -> bool:
                return True

        cw_dup = ConcurrentCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            queue=q_dup,
            max_concurrent_calls=2,
            max_attempts=1,
            recover_on_poll=False,
            telephony_provider=_SlowOkProvider(),
            telephony_registry=reg,
        )
        dup_outcomes = await cw_dup.run_until_idle(max_jobs=4)
        assert dial_count["n"] == 1  # Never dialed twice concurrently
        assert any(o.action == "skipped_duplicate" for o in dup_outcomes)

        # 4. Redis outage fails closed
        redis_down = _CasRedisDouble(unavailable=True)
        q_down = BackgroundJobQueue(redis_down)
        cw_down = ConcurrentCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            queue=q_down,
            redis_lock_fail_closed=True,
            recover_on_poll=False,
        )
        down_outcomes = await cw_down.run_until_idle(max_jobs=2)
        assert len(down_outcomes) == 1 and down_outcomes[0].action == "redis_unavailable"

        # 5. Persistence failure in execute_call never reports success
        s_persist = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            students_spec=[{"name": "PersistFail", "phone": "+919866666666"}],
        )

        async def _fail_persist(*args, **kwargs):
            from app.services.voice_execution import VoiceExecutionError
            raise VoiceExecutionError("Mandatory PostgreSQL persistence failed", retryable=True)

        monkeypatch.setattr(svc, "execute_telephony_call", _fail_persist)
        cw_pf = ConcurrentCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_concurrent_calls=1,
            max_attempts=1,
            recover_on_poll=False,
            dispatch_mode="telephony",
        )
        pf_outcomes = await cw_pf.run_until_idle(max_jobs=2)
        assert pf_outcomes[0].action == "failed"
        async with db_mgr.session_factory() as db:
            cs_pf = await db.get(CampaignStudent, s_persist["cs_ids"][0])
            assert cs_pf is not None and cs_pf.status == "failed"

        # 6. Worker lease loss never marks student completed
        monkeypatch.undo()
        s_lease = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            students_spec=[{"name": "LeaseLoss", "phone": "+919877777777"}],
        )
        lease_redis = _CasRedisDouble()
        q_lease = BackgroundJobQueue(lease_redis)
        await q_lease.enqueue_campaign_call(campaign_id=str(s_lease["campaign_id"]), campaign_student_id=str(s_lease["cs_ids"][0]))

        async def _fake_complete_slow(**kwargs):
            # Simulate external lock expiration while call executes
            lease_redis.kv.clear()
            await asyncio.sleep(0.08)
            return VoiceExecutionResult(
                campaign_id=kwargs["campaign_id"],
                campaign_student_id=kwargs["campaign_student_id"],
                call_id=kwargs["call_id"],
                session_id="s-lease",
                runner_rc=0,
                call_status="completed",
                usage_persisted=True,
                execution_status="completed",
            )

        monkeypatch.setattr(svc, "execute_telephony_call", _fake_complete_slow)
        cw_lease = ConcurrentCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            queue=q_lease,
            max_concurrent_calls=1,
            max_attempts=1,
            claim_ttl_seconds=10,
            lease_renew_interval_seconds=0.02,
            recover_on_poll=False,
            dispatch_mode="telephony",
        )
        lease_outcomes = await cw_lease.run_until_idle(max_jobs=2)
        assert lease_outcomes[0].action == "failed"
        assert "lease" in (lease_outcomes[0].detail or "").lower()
        async with db_mgr.session_factory() as db:
            cs_l = await db.get(CampaignStudent, s_lease["cs_ids"][0])
            assert cs_l is not None and cs_l.status == "failed"

        await db_mgr.dispose()

    asyncio.run(_run())



def test_step3_worker_call_cancellation_and_timeout_cleanup(tmp_path: Path) -> None:
    async def _run() -> None:
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'step3_cancel.db').as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))
        seeded = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            students_spec=[{"name": "CancelStu", "phone": "+919888888888"}],
        )
        reg = TelephonySessionRegistry(worker_id="w-step3-c", default_ws_base_url="wss://voice.example.com")
        svc = VoiceExecutionService(
            session_factory=db_mgr.session_factory,
            encryptor=encryptor,
            telephony_enabled=True,
            public_webhook_base_url="https://voice.example.com",
            public_ws_base_url="wss://voice.example.com",
            ring_timeout_seconds=10.0,
            telephony_registry=reg,
        )

        dialed = asyncio.Event()
        hung_up = asyncio.Event()

        class _SlowRingProvider:
            provider_name = "vobiz"
            async def initiate_call(self, **kwargs):
                dialed.set()
                return SimpleNamespace(provider_name="vobiz", external_call_id="ext-step3-cancel", status=TelephonyCallStatus.INITIATED)
            async def hangup_call(self, external_call_id: str) -> bool:
                hung_up.set()
                return True

        worker = ConcurrentCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_concurrent_calls=1,
            max_attempts=1,
            recover_on_poll=False,
            shutdown_grace_period_seconds=0.1,
            telephony_provider=_SlowRingProvider(),
            telephony_registry=reg,
        )
        stop_ev = asyncio.Event()
        loop_task = asyncio.create_task(worker.run_loop(stop_ev))
        await asyncio.wait_for(dialed.wait(), timeout=2.0)
        stop_ev.set()
        outcomes = await asyncio.wait_for(loop_task, timeout=3.0)
        assert hung_up.is_set()
        assert outcomes and outcomes[0].action == "failed"

        async with db_mgr.session_factory() as db:
            cs = await db.get(CampaignStudent, seeded["cs_ids"][0])
            call_row = await db.scalar(select(Call).where(Call.campaign_student_id == seeded["cs_ids"][0]))
            assert cs is not None and cs.status == "retry_scheduled"
            assert call_row is not None and call_row.call_status == "cancelled" and call_row.ended_at is not None

        await db_mgr.dispose()

    asyncio.run(_run())



def test_step3_2_feature_flag_explicit_dispatch_both_workers_and_mixed_pause(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        db_url = f"sqlite+aiosqlite:///{(tmp_path / 'step32_flag.db').as_posix()}"
        db_mgr = DatabaseManager(db_url)
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))

        # Mixed campaign: 1 pre-completed student + 2 pending students -> disabled flag must PAUSE campaign
        seeded = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            students_spec=[
                {"name": "Already Done", "phone": "+919800000001"},
                {"name": "Pending Single", "phone": "+919800000002"},
                {"name": "Pending Concurrent", "phone": "+919800000003"},
            ],
        )
        async with db_mgr.session_factory() as db:
            cs_done = await db.get(CampaignStudent, seeded["cs_ids"][0])
            assert cs_done is not None
            cs_done.status = "completed"
            await db.commit()

        disabled_settings = BackendSettings(
            app_env="development",
            database_url=db_url,
            alembic_database_url=db_url.replace("+aiosqlite", ""),
            telephony_enabled=False,
        )
        svc = VoiceExecutionService(
            session_factory=db_mgr.session_factory,
            encryptor=encryptor,
            backend_settings=disabled_settings,
        )

        class _BoomProvider:
            provider_name = "vobiz"
            called = False

            async def initiate_call(self, **kwargs):
                self.called = True
                raise AssertionError("Provider must never be invoked when telephony_enabled=False")

        prov = _BoomProvider()
        # 1) SingleCallCampaignWorker with explicit dispatch_mode="telephony"
        w_single = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            recover_on_poll=False,
            dispatch_mode="telephony",
            telephony_provider=prov,
        )
        out_single = await w_single.process_next_job()
        assert out_single.action == "failed"
        assert out_single.execution_result is not None
        assert out_single.execution_result.execution_status == "telephony_disabled"

        # 2) ConcurrentCampaignWorker with explicit dispatch_mode="telephony"
        w_conc = ConcurrentCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_concurrent_calls=2,
            recover_on_poll=False,
            dispatch_mode="telephony",
            telephony_provider=prov,
        )
        out_conc = await w_conc.run_until_idle(max_jobs=5)
        assert prov.called is False
        assert len(out_conc) == 1
        assert out_conc[0].execution_result is not None
        assert out_conc[0].execution_result.execution_status == "telephony_disabled"

        async with db_mgr.session_factory() as db:
            camp = await db.get(Campaign, seeded["campaign_id"])
            assert camp is not None
            assert camp.status == "paused"
            assert camp.completed_calls == 1
            assert camp.failed_calls == 2
            assert camp.pending_calls == 0

        await db_mgr.dispose()

    asyncio.run(_run())



def test_step3_2_stale_recovery_and_abandoned_cdr_reconciliation_idempotency(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        from datetime import datetime, timedelta, timezone

        db_url = f"sqlite+aiosqlite:///{(tmp_path / 'step32_recovery_cdr.db').as_posix()}"
        db_mgr = DatabaseManager(db_url)
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))

        # 8 students: 5 non-terminal abandoned states + 3 terminal protected states
        specs = [{"name": f"RecStu_{i}", "phone": f"+91981000000{i}"} for i in range(8)]
        seeded = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            students_spec=specs,
            campaign_status="running",
        )
        stale_ts = datetime.now(timezone.utc) - timedelta(minutes=30)
        initial_call_states = [
            ("dispatching", "ext-rec-disp", True),
            ("initiated", "ext-rec-init", False),
            ("ringing", "ext-rec-ring", False),
            ("answered", "ext-rec-ans", True),
            ("in_progress", "ext-rec-prog", False),
            ("completed", "ext-rec-comp", False),
            ("busy", "ext-rec-busy", False),
            ("compliance_blocked", "ext-rec-compblk", False),
        ]
        call_ids: list[uuid.UUID] = []
        async with db_mgr.session_factory() as db:
            for idx, (c_status, ext_id, leave_for_cdr_test) in enumerate(initial_call_states):
                cs = await db.get(CampaignStudent, seeded["cs_ids"][idx])
                assert cs is not None
                cs.status = "pending" if leave_for_cdr_test else "in_progress"
                cs.attempt_count = 1
                cs.last_attempt_at = stale_ts
                summary_val = {"finalized": True} if c_status == "completed" else {}
                c_row = Call(
                    id=uuid.uuid4(),
                    campaign_id=seeded["campaign_id"],
                    campaign_student_id=cs.id,
                    agent_id=seeded["agent_id"],
                    student_id=seeded["student_ids"][idx],
                    external_call_id=ext_id,
                    call_direction="outbound",
                    telephony_provider="vobiz",
                    cdr_reconciliation_status="pending",
                    call_status=c_status,
                    transcript=[],
                    summary=summary_val,
                )
                db.add(c_row)
                call_ids.append(c_row.id)
            await db.commit()

        # Run stale recovery with max_attempts=1 so terminal synchronization is directly tested
        svc = VoiceExecutionService(
            session_factory=db_mgr.session_factory,
            encryptor=encryptor,
            telephony_enabled=False,
        )
        worker = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_attempts=1,
            stale_in_progress_seconds=60.0,
            recover_on_poll=False,
        )
        reclaimed = await worker.recover_stale_in_progress_jobs()
        assert reclaimed == 6  # idx 1,2,4,5,6,7 (idx 0,3 intentionally left pending for CDR test)

        async with db_mgr.session_factory() as db:
            # Non-terminal initiated/ringing/in_progress -> incomplete
            for idx in (1, 2, 4):
                c_row = await db.get(Call, call_ids[idx])
                cs_row = await db.get(CampaignStudent, seeded["cs_ids"][idx])
                assert c_row is not None and c_row.call_status == "incomplete" and c_row.ended_at is not None
                assert cs_row is not None and cs_row.status == "failed"

            # Terminal completed / busy / compliance_blocked must stay protected & synchronized
            c_comp = await db.get(Call, call_ids[5])
            cs_comp = await db.get(CampaignStudent, seeded["cs_ids"][5])
            c_busy = await db.get(Call, call_ids[6])
            cs_busy = await db.get(CampaignStudent, seeded["cs_ids"][6])
            c_blk = await db.get(Call, call_ids[7])
            cs_blk = await db.get(CampaignStudent, seeded["cs_ids"][7])
            assert c_comp is not None and c_comp.call_status == "completed"
            assert cs_comp is not None and cs_comp.status == "completed"
            assert c_busy is not None and c_busy.call_status == "busy"
            assert cs_busy is not None and cs_busy.status == "busy"
            assert c_blk is not None and c_blk.call_status == "compliance_blocked"
            assert cs_blk is not None and cs_blk.status == "compliance_blocked"

            # Now test CDR reconciliation on abandoned dispatching & answered + terminal completed (idempotency)
            cdr_map = {
                "ext-rec-disp": TelephonyCallRecord(
                    provider_name="vobiz",
                    external_call_id="ext-rec-disp",
                    status=TelephonyCallStatus.NO_ANSWER,
                    direction=TelephonyCallDirection.OUTBOUND,
                    duration_seconds=0,
                    billable_seconds=0,
                ),
                "ext-rec-ans": TelephonyCallRecord(
                    provider_name="vobiz",
                    external_call_id="ext-rec-ans",
                    status=TelephonyCallStatus.COMPLETED,
                    direction=TelephonyCallDirection.OUTBOUND,
                    duration_seconds=42,
                    billable_seconds=42,
                    provider_cost=1.25,
                    currency="INR",
                ),
                "ext-rec-comp": TelephonyCallRecord(
                    provider_name="vobiz",
                    external_call_id="ext-rec-comp",
                    status=TelephonyCallStatus.FAILED,
                    direction=TelephonyCallDirection.OUTBOUND,
                    duration_seconds=50,
                    billable_seconds=50,
                    provider_cost=1.50,
                    currency="INR",
                ),
            }

            class _FakeCdrProvider:
                provider_name = "vobiz"

                async def list_cdrs(self, *, limit: int = 50, offset: int = 0):
                    return list(cdr_map.values())

                async def get_cdr(self, external_call_id: str):
                    return cdr_map.get(external_call_id)

            cdr_svc = CdrReconciliationService()
            summary1 = await cdr_svc.reconcile_pending_calls(
                db,
                provider=_FakeCdrProvider(),  # type: ignore[arg-type]
                telephony_profile_id=seeded["tel_profile_id"],
                limit=50,
            )
            assert summary1.reconciled == 3
            assert summary1.scanned == 8
            # Re-running reconcile_pending_calls must NOT re-reconcile already reconciled calls (idempotent)
            summary2 = await cdr_svc.reconcile_pending_calls(
                db,
                provider=_FakeCdrProvider(),  # type: ignore[arg-type]
                telephony_profile_id=seeded["tel_profile_id"],
                limit=50,
            )
            assert summary2.scanned == 5  # Only the 5 recovered rows with no CDR match remain pending
            assert summary2.reconciled == 0

            c_disp = await db.get(Call, call_ids[0])
            c_ans = await db.get(Call, call_ids[3])
            c_comp_after = await db.get(Call, call_ids[5])
            assert c_disp is not None and c_disp.call_status == "no_answer" and c_disp.cdr_reconciliation_status == "reconciled"
            assert c_ans is not None and c_ans.call_status == "incomplete" and c_ans.cdr_reconciliation_status == "reconciled"
            assert float(c_ans.estimated_cost_inr) == pytest.approx(1.25)
            assert c_comp_after is not None and c_comp_after.call_status == "completed" and c_comp_after.cdr_reconciliation_status == "reconciled"
            assert float(c_comp_after.estimated_cost_inr) == pytest.approx(1.50)

        await db_mgr.dispose()

    asyncio.run(_run())



def test_step3_2_retry_timestamps_compliance_reeval_busy_cancelled_and_cancel_db_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        db_url = f"sqlite+aiosqlite:///{(tmp_path / 'step32_retry_outcomes.db').as_posix()}"
        db_mgr = DatabaseManager(db_url)
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))
        reg = TelephonySessionRegistry(worker_id="w-32", default_ws_base_url="wss://voice.example.com")
        svc = VoiceExecutionService(
            session_factory=db_mgr.session_factory,
            encryptor=encryptor,
            telephony_enabled=True,
            public_webhook_base_url="https://voice.example.com",
            public_ws_base_url="wss://voice.example.com",
            ring_timeout_seconds=0.5,
            telephony_registry=reg,
        )

        # A. Retry clears stale ended_at + archives previous_attempts + re-evaluates student opt-out
        s_retry = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            students_spec=[{"name": "RetryStu", "phone": "+919820000001"}],
        )
        dial_attempts: list[str] = []

        class _RetryThenBusyProvider:
            provider_name = "vobiz"

            async def initiate_call(self, *, answer_url="", **kwargs):
                ext = f"vobiz-retry-{len(dial_attempts) + 1}"
                dial_attempts.append(ext)
                att_id = dict(kv.split("=", 1) for kv in answer_url.split("?", 1)[1].split("&")).get("attempt_id") if "?" in answer_url else None
                if len(dial_attempts) == 1:
                    async def _send_busy() -> None:
                        await asyncio.sleep(0.03)
                        await reg.notify_call_terminal(external_call_id=ext, attempt_id=att_id, outcome="busy", reason="USER_BUSY")

                    asyncio.create_task(_send_busy())
                return SimpleNamespace(provider_name="vobiz", external_call_id=ext, status=TelephonyCallStatus.INITIATED)

            async def hangup_call(self, external_call_id: str) -> bool:
                return True

        w_retry = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_attempts=2,
            recover_on_poll=False,
            telephony_provider=_RetryThenBusyProvider(),
            telephony_registry=reg,
        )
        out1 = await w_retry.process_next_job()
        assert out1.action == "failed"
        assert out1.execution_result is not None and out1.execution_result.call_status == "busy"
        async with db_mgr.session_factory() as db:
            cs_r = await db.get(CampaignStudent, s_retry["cs_ids"][0])
            c_r = await db.scalar(select(Call).where(Call.campaign_student_id == s_retry["cs_ids"][0]))
            stu_r = await db.get(Student, s_retry["student_ids"][0])
            assert cs_r is not None and cs_r.status == "retry_scheduled"
            assert c_r is not None and c_r.call_status == "busy" and c_r.ended_at is not None
            assert stu_r is not None
            # Student opts out before attempt 2 -> compliance gate MUST block before initiate_call
            stu_r.additional_data = {"consent_granted": True, "dnd_status": "opt_out"}
            await db.commit()

        out2 = await w_retry.process_next_job()
        assert out2.action == "failed"
        assert len(dial_attempts) == 1  # Attempt 2 never reached initiate_call!
        async with db_mgr.session_factory() as db:
            cs_r2 = await db.get(CampaignStudent, s_retry["cs_ids"][0])
            c_r2 = await db.scalar(select(Call).where(Call.campaign_student_id == s_retry["cs_ids"][0]))
            assert cs_r2 is not None and cs_r2.status == "compliance_blocked"
            assert c_r2 is not None and c_r2.call_status == "compliance_blocked"

        # B. Reuse Call after ended_at on a real second dial attempt clears ended_at & archives attempt 1,
        #    and separate carrier 'cancelled' preserves distinct 'cancelled' status
        s_reattempt = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            students_spec=[
                {"name": "ReattemptStu", "phone": "+919820000002"},
                {"name": "CarrierCancelStu", "phone": "+919820000004"},
            ],
        )
        attempt_calls = {"n": 0}
        probe_ended_during_attempt2: list[Any] = []

        class _TwoAttemptProvider:
            provider_name = "vobiz"

            async def initiate_call(self, *, to_number, answer_url, **kwargs):
                attempt_calls["n"] += 1
                ext = f"vobiz-reatt-{attempt_calls['n']}"
                att_id = dict(kv.split("=", 1) for kv in answer_url.split("?", 1)[1].split("&")).get("attempt_id") if "?" in answer_url else None
                if to_number == "+919820000004":
                    async def _term_cancel() -> None:
                        await asyncio.sleep(0.03)
                        await reg.notify_call_terminal(external_call_id=ext, attempt_id=att_id, outcome="cancelled", reason="ORIGINATOR_CANCEL")
                    asyncio.create_task(_term_cancel())
                elif attempt_calls["n"] == 1:
                    async def _term_no_answer() -> None:
                        await asyncio.sleep(0.03)
                        await reg.notify_call_terminal(external_call_id=ext, attempt_id=att_id, outcome="no_answer", reason="NO_ANSWER")
                    asyncio.create_task(_term_no_answer())
                else:
                    async def _inspect_and_busy() -> None:
                        await asyncio.sleep(0.03)
                        async with db_mgr.session_factory() as chk_db:
                            c_now = await chk_db.scalar(
                                select(Call).where(Call.campaign_student_id == s_reattempt["cs_ids"][0])
                            )
                            probe_ended_during_attempt2.append(c_now.ended_at if c_now else "missing")
                        await reg.notify_call_terminal(external_call_id=ext, attempt_id=att_id, outcome="busy", reason="USER_BUSY")
                    asyncio.create_task(_inspect_and_busy())
                return SimpleNamespace(provider_name="vobiz", external_call_id=ext, status=TelephonyCallStatus.INITIATED)

            async def hangup_call(self, external_call_id: str) -> bool:
                return True

        w_two = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_attempts=2,
            recover_on_poll=False,
            telephony_provider=_TwoAttemptProvider(),
            telephony_registry=reg,
        )
        await w_two.run_until_idle(max_jobs=6)
        assert probe_ended_during_attempt2 == [None]  # Stale ended_at cleared cleanly before attempt 2 finished!
        async with db_mgr.session_factory() as db:
            cs_two = await db.get(CampaignStudent, s_reattempt["cs_ids"][0])
            c_two = await db.scalar(select(Call).where(Call.campaign_student_id == s_reattempt["cs_ids"][0]))
            cs_cc = await db.get(CampaignStudent, s_reattempt["cs_ids"][1])
            c_cc = await db.scalar(select(Call).where(Call.campaign_student_id == s_reattempt["cs_ids"][1]))
            assert cs_two is not None and cs_two.status == "busy"
            assert c_two is not None and isinstance(c_two.summary, dict)
            prevs = c_two.summary.get("previous_attempts") or []
            assert len(prevs) == 1 and prevs[0]["external_call_id"] == "vobiz-reatt-1" and prevs[0]["call_status"] == "no_answer"
            assert cs_cc is not None and cs_cc.status == "cancelled"
            assert c_cc is not None and c_cc.call_status == "cancelled"

        # C. Duplicate cancellation + DB error during cancellation still runs hangup & releases registry
        s_cancel = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            students_spec=[{"name": "CancelDbFail", "phone": "+919820000003"}],
        )
        dial_started = asyncio.Event()
        hangup_calls = {"n": 0}

        class _HangupCheckProvider:
            provider_name = "vobiz"

            async def initiate_call(self, **kwargs):
                dial_started.set()
                return SimpleNamespace(provider_name="vobiz", external_call_id="vobiz-dup-cancel", status=TelephonyCallStatus.INITIATED)

            async def hangup_call(self, external_call_id: str) -> bool:
                hangup_calls["n"] += 1
                return True

        task = asyncio.create_task(
            svc.execute_telephony_call(
                campaign_id=s_cancel["campaign_id"],
                campaign_student_id=s_cancel["cs_ids"][0],
                telephony_provider=_HangupCheckProvider(),
                telephony_registry=reg,
                ring_timeout_seconds=10.0,
            )
        )
        await asyncio.wait_for(dial_started.wait(), timeout=2.0)
        for _ in range(30):
            if await reg.resolve_call_id_by_external("vobiz-dup-cancel"):
                break
            await asyncio.sleep(0.01)

        # Simulate DB error when cancellation tries to update Call row
        orig_sf = svc._session_factory

        def _failing_session_factory():
            class _Ctx:
                async def __aenter__(self):
                    raise RuntimeError("simulated DB outage during cancel")

                async def __aexit__(self, *args):
                    return False

            return _Ctx()

        svc._session_factory = _failing_session_factory  # type: ignore[assignment]
        task.cancel()
        task.cancel()  # Duplicate cancel
        with pytest.raises(asyncio.CancelledError):
            await task
        svc._session_factory = orig_sf
        assert hangup_calls["n"] == 1
        assert await reg.resolve_call_id_by_external("vobiz-dup-cancel") is None

        await db_mgr.dispose()

    asyncio.run(_run())



def test_step3_2_end_to_end_telephony_cascade_completed_verified_campaign(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        db_url = f"sqlite+aiosqlite:///{(tmp_path / 'step32_e2e_ok.db').as_posix()}"
        db_mgr = DatabaseManager(db_url)
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))

        # Seed btech_qualification campaign (unverified gate bypassed via snapshot metadata, closes cleanly on 'not_interested')
        seeded = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            agent_key="btech_qualification",
            students_spec=[{"name": "Ananya Completed", "phone": "+919821111111"}],
        )
        async with db_mgr.session_factory() as db:
            snap = await db.scalar(
                select(CampaignConfigSnapshot).where(
                    CampaignConfigSnapshot.campaign_id == seeded["campaign_id"]
                )
            )
            assert snap is not None
            snap.campaign_settings_snapshot = {
                "agent_key": "btech_qualification",
                "agent_display_name": "Sara — B.Tech Qualification",
                "agent_metadata": {
                    "agent_name": "Sara",
                    "role_adapter": "generic",
                    "require_identity_verification": False,
                    "context_fields": ["student_name"],
                    "close_on": ["not_interested"],
                    "opening_greeting": "Namaste {student_name}.",
                },
                "settings_override": {"vad_enabled": False},
            }
            await db.commit()

        settings = BackendSettings(
            app_env="development",
            database_url=db_url,
            alembic_database_url=db_url.replace("+aiosqlite", ""),
            telephony_enabled=True,
            vobiz_public_webhook_base_url="https://voice.example.com",
            vobiz_public_ws_base_url="wss://voice.example.com",
            vobiz_ring_timeout_seconds=5.0,
        )
        reg = TelephonySessionRegistry(worker_id="w-e2e-ok", default_ws_base_url="wss://voice.example.com")
        svc = VoiceExecutionService(
            session_factory=db_mgr.session_factory,
            encryptor=encryptor,
            backend_settings=settings,
            telephony_registry=reg,
        )

        probe_store: dict[str, Any] = {}
        reply_done = asyncio.Event()

        def e2e_stt_factory(settings: Any) -> Any:
            class _VerifiedSTT:
                chunks_sent = 0
                events_received = 0
                def __init__(self) -> None:
                    self._stop = asyncio.Event()
                async def connect(self) -> None:
                    return None
                async def stream_audio(self, q, *, stop_event, on_chunk_sent=None) -> None:
                    while not stop_event.is_set():
                        try:
                            chunk = await asyncio.wait_for(q.get(), timeout=0.05)
                        except asyncio.TimeoutError:
                            continue
                        if chunk is None:
                            return
                        self.chunks_sent += 1
                        if on_chunk_sent:
                            on_chunk_sent(chunk, self.chunks_sent)
                async def receive_transcripts(self, on_event) -> None:
                    self.events_received += 1
                    await asyncio.sleep(0.15)
                    on_event(TranscriptEvent(kind="final", text="not interested thanks", utterance_idx=0))
                    await self._stop.wait()
                async def close(self) -> None:
                    self._stop.set()
            return _VerifiedSTT()

        def e2e_tts_factory(settings: Any) -> Any:
            class _VerifiedTTS:
                async def synthesize(self, *args, **kwargs) -> TTSResult:
                    return TTSResult(
                        samples=np.full(1600, 500, dtype=np.int16),
                        sample_rate=16000,
                        channels=1,
                        language_code="hi-IN",
                        duration_seconds=0.1,
                    )
                async def close(self) -> None:
                    return None
            return _VerifiedTTS()

        def e2e_llm_factory(settings: Any, prompt_text: str | None) -> Any:
            from llm import FallbackLLMRouter

            probe_store.setdefault("prompts", []).append(prompt_text)

            async def _gen(req):
                reply_done.set()
                return LLMResponse(
                    text="Theek hai, dhanyavaad.",
                    provider="gemini",
                    model=settings.primary_llm_model,
                    latency_seconds=0.01,
                )

            return FallbackLLMRouter(
                primary=SimpleNamespace(
                    provider_name="gemini",
                    model_name=settings.primary_llm_model,
                    generate=_gen,
                    close=lambda: asyncio.sleep(0),
                ),
                fallback=None,
                fallback_enabled=False,
                system_prompt=prompt_text or "",
            )

        ws_tasks: list[asyncio.Task[Any]] = []
        vobiz_uuid = "vobiz-verified-uuid-1"

        class _VerifiedMockVobizProvider:
            provider_name = "vobiz"

            async def initiate_call(self, *, answer_url, **kwargs):
                call_id_str = answer_url.split("call_id=")[1].split("&")[0]

                async def _answer_and_hangup() -> None:
                    for _ in range(30):
                        if await reg.resolve_call_id_by_external(vobiz_uuid):
                            break
                        await asyncio.sleep(0.01)
                    tok, _ = await reg.issue_stream_token(call_id=call_id_str, ttl_seconds=60)
                    bridge = await reg.consume_stream_token_and_attach(call_id=call_id_str, token=tok)
                    ws = _FakeWebSocket()
                    t = asyncio.create_task(bridge.handle_websocket(ws))
                    ws_tasks.append(t)
                    ws.push_inbound(
                        {
                            "event": "start",
                            "streamId": "str-verified-1",
                            "callId": vobiz_uuid,
                            "mediaFormat": {"encoding": "audio/x-l16", "sampleRate": 16000},
                        }
                    )
                    await asyncio.wait_for(reply_done.wait(), timeout=5.0)
                    await asyncio.sleep(0.35)
                    ws.push_inbound({"event": "stop"})

                asyncio.create_task(_answer_and_hangup())
                return SimpleNamespace(
                    provider_name="vobiz",
                    external_call_id=vobiz_uuid,
                    status=TelephonyCallStatus.INITIATED,
                )

            async def hangup_call(self, external_call_id: str) -> bool:
                return True

        worker = ConcurrentCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_concurrent_calls=1,
            max_attempts=1,
            recover_on_poll=False,
            telephony_provider=_VerifiedMockVobizProvider(),
            telephony_registry=reg,
            execution_kwargs_factory=lambda _c, _cs: {
                "stt_factory": e2e_stt_factory,
                "tts_factory": e2e_tts_factory,
                "llm_router_factory": e2e_llm_factory,
            },
        )
        outcomes = await worker.run_until_idle(max_jobs=3)
        if ws_tasks:
            await asyncio.gather(*ws_tasks, return_exceptions=True)

        assert len(outcomes) == 1
        assert outcomes[0].action == "executed"
        assert outcomes[0].execution_result is not None
        assert outcomes[0].execution_result.call_status == "completed"

        async with db_mgr.session_factory() as db:
            camp = await db.get(Campaign, seeded["campaign_id"])
            cs = await db.get(CampaignStudent, seeded["cs_ids"][0])
            c_row = await db.scalar(select(Call).where(Call.campaign_student_id == seeded["cs_ids"][0]))
            assert camp is not None and camp.status == "completed" and camp.completed_calls == 1 and camp.failed_calls == 0
            assert cs is not None and cs.status == "completed"
            assert c_row is not None and c_row.call_status == "completed"
            assert c_row.external_call_id == vobiz_uuid
            assert (c_row.summary or {}).get("session_id") != vobiz_uuid

        await db_mgr.dispose()

    asyncio.run(_run())



def test_step4_attempt_correlation_guards_late_webhook_race_and_per_attempt_billing(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        db_url = f"sqlite+aiosqlite:///{(tmp_path / 'step4_late_webhook_billing.db').as_posix()}"
        db_mgr = DatabaseManager(db_url)
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))
        seeded = await _seed_telephony_campaign(
            db_mgr.session_factory,
            encryptor,
            students_spec=[{"name": "RetryRaceStu", "phone": "+919822222220"}],
        )
        reg = TelephonySessionRegistry(worker_id="w-race", default_ws_base_url="wss://voice.example.com")
        svc = VoiceExecutionService(
            session_factory=db_mgr.session_factory,
            encryptor=encryptor,
            telephony_enabled=True,
            public_webhook_base_url="https://voice.example.com",
            public_ws_base_url="wss://voice.example.com",
            ring_timeout_seconds=0.8,
            telephony_registry=reg,
        )

        captured_attempt1_params: dict[str, str] = {}
        attempt_counter = {"n": 0}
        stale_signal_ignored: list[bool] = []

        class _RaceTestProvider:
            provider_name = "vobiz"

            async def initiate_call(self, *, answer_url, **kwargs):
                attempt_counter["n"] += 1
                q_part = answer_url.split("?", 1)[1]
                params = dict(kv.split("=", 1) for kv in q_part.split("&"))
                ext = f"vobiz-race-ext-{attempt_counter['n']}"

                if attempt_counter["n"] == 1:
                    captured_attempt1_params.update(params)
                    async def _finish_no_answer() -> None:
                        await asyncio.sleep(0.03)
                        await reg.notify_call_terminal(
                            call_id=params["call_id"],
                            external_call_id=ext,
                            attempt_id=params["attempt_id"],
                            outcome="no_answer",
                            reason="NO_ANSWER",
                        )
                    asyncio.create_task(_finish_no_answer())
                else:
                    # Simulate stale Attempt-1 terminal webhook arriving mid-Attempt-2 -> MUST NOT terminate Attempt 2!
                    ignored = await reg.notify_call_terminal(
                        call_id=params["call_id"],
                        external_call_id="vobiz-race-ext-1",
                        attempt_id=captured_attempt1_params["attempt_id"],
                        outcome="busy",
                        reason="LATE_ATTEMPT_1_WEBHOOK",
                    )
                    stale_signal_ignored.append(ignored is False)
                    async def _finish_attempt2() -> None:
                        await asyncio.sleep(0.05)
                        await reg.notify_call_terminal(
                            call_id=params["call_id"],
                            external_call_id=ext,
                            attempt_id=params["attempt_id"],
                            outcome="busy",
                            reason="ATTEMPT_2_BUSY",
                        )
                    asyncio.create_task(_finish_attempt2())

                return SimpleNamespace(
                    provider_name="vobiz",
                    external_call_id=ext,
                    status=TelephonyCallStatus.INITIATED,
                )

            async def hangup_call(self, external_call_id: str) -> bool:
                return True

        worker = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_attempts=2,
            recover_on_poll=False,
            telephony_provider=_RaceTestProvider(),
            telephony_registry=reg,
        )
        await worker.run_until_idle(max_jobs=4)
        assert stale_signal_ignored == [True]

        # Reconcile CDRs where Attempt 1 incurred partial INR 0.40 and Attempt 2 incurred INR 1.10
        cdr_by_ext = {
            "vobiz-race-ext-1": TelephonyCallRecord(
                provider_name="vobiz",
                external_call_id="vobiz-race-ext-1",
                status=TelephonyCallStatus.NO_ANSWER,
                direction=TelephonyCallDirection.OUTBOUND,
                duration_seconds=8,
                billable_seconds=8,
                provider_cost=0.40,
                currency="INR",
            ),
            "vobiz-race-ext-2": TelephonyCallRecord(
                provider_name="vobiz",
                external_call_id="vobiz-race-ext-2",
                status=TelephonyCallStatus.BUSY,
                direction=TelephonyCallDirection.OUTBOUND,
                duration_seconds=15,
                billable_seconds=15,
                provider_cost=1.10,
                currency="INR",
            ),
        }

        class _BillingCdrProvider:
            provider_name = "vobiz"

            async def list_cdrs(self, *, limit: int = 50, offset: int = 0):
                return list(cdr_by_ext.values())

            async def get_cdr(self, external_call_id: str):
                return cdr_by_ext.get(external_call_id)

        async with db_mgr.session_factory() as db:
            cdr_svc = CdrReconciliationService()
            summary = await cdr_svc.reconcile_pending_calls(
                db,
                provider=_BillingCdrProvider(),  # type: ignore[arg-type]
                telephony_profile_id=seeded["tel_profile_id"],
                limit=50,
            )
            assert summary.reconciled == 1

            c_row = await db.scalar(select(Call).where(Call.campaign_student_id == seeded["cs_ids"][0]))
            assert c_row is not None
            assert float(c_row.estimated_cost_inr) == pytest.approx(1.50)

            tel_u = await db.scalar(
                select(UsageRecord).where(
                    UsageRecord.call_id == c_row.id,
                    UsageRecord.service_type == "telephony",
                )
            )
            assert tel_u is not None
            assert tel_u.cost_status == "calculated"
            assert float(tel_u.estimated_cost_inr or 0) == pytest.approx(1.50)
            assert float(tel_u.usage_quantity) == pytest.approx(23.0)
            assert (tel_u.usage_metadata or {}).get("attempt_count") == 2

            # Force a repeat reconciliation of the same Call -> idempotent (no double counting)
            await cdr_svc.reconcile_call_with_cdr(
                db,
                call_row=c_row,
                cdr=cdr_by_ext["vobiz-race-ext-2"],
                telephony_profile_id=seeded["tel_profile_id"],
                commit=True,
            )
            await db.refresh(tel_u)
            await db.refresh(c_row)
            assert float(tel_u.estimated_cost_inr or 0) == pytest.approx(1.50)
            assert float(c_row.estimated_cost_inr) == pytest.approx(1.50)

        await db_mgr.dispose()

    asyncio.run(_run())




def test_step4_4_and_4_5_chained_webhook_xml_to_bidirectional_wss_media_and_barge_in(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        import base64
        from fastapi.testclient import TestClient
        from httpx import ASGITransport, AsyncClient
        from app.api.v1.telephony import get_or_init_telephony_registry
        from app.main import create_app
        from telephony.vobiz_client import compute_vobiz_signature_v3
        from telephony.vobiz_transport import VobizCallSessionBridge

        class _ChainFakeRedis:
            def __init__(self) -> None:
                self.kv: dict[str, str] = {}

            async def set(self, key: str, value: str, *, nx: bool = False, ex: int | None = None) -> bool:
                if nx and key in self.kv:
                    return False
                self.kv[key] = value
                return True

            async def get(self, key: str) -> str | None:
                return self.kv.get(key)

            async def delete(self, key: str) -> int:
                return 1 if self.kv.pop(key, None) is not None else 0

        db_file = tmp_path / "step44_45_chain.db"
        fernet_key = Fernet.generate_key().decode("utf-8")
        encryptor = CredentialEncryptor(fernet_key)
        vobiz_token = "vobiz-chain-secret-token"
        settings = BackendSettings(
            app_env="staging",
            database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
            alembic_database_url=f"sqlite:///{db_file.as_posix()}",
            redis_url="redis://localhost:6379/15",
            credential_encryption_key=fernet_key,
            vobiz_public_webhook_base_url="",  # Test trusted-proxy X-Forwarded-* verification
            vobiz_public_ws_base_url="wss://edge.collegevidya.example.com",
            vobiz_trust_proxy_headers=True,
            vobiz_trusted_proxy_ips="127.0.0.1,testclient",
            vobiz_require_redis_replay_cache=True,
        )
        app = create_app(settings)
        db_mgr = DatabaseManager(settings.database_url)
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        app.state.settings = settings
        app.state.db_manager = db_mgr
        app.state.encryptor = encryptor
        app.state.redis_manager = SimpleNamespace(client=_ChainFakeRedis())

        call_id = uuid.uuid4()
        async with db_mgr.session_factory() as s:
            agent = Agent(agent_key="sara_post_admission", display_name="Sara", agent_type="specialized")
            v_prof = ProviderProfile(
                name="Vobiz Chain",
                provider_type="telephony",
                provider_name="vobiz",
                model_name="vobiz-pstn",
                encrypted_credentials=encryptor.encrypt(vobiz_token),
                configuration={"auth_id": "AID_C"},
                is_active=True,
                is_default=True,
            )
            stu = Student(student_name="Chain Stu", phone_number="+919876543219")
            camp = Campaign(campaign_name="ChainCamp", agent=agent, status="running", total_students=1)
            s.add_all([agent, v_prof, stu, camp])
            await s.flush()
            call_row = Call(
                id=call_id,
                campaign_id=camp.id,
                agent_id=agent.id,
                student_id=stu.id,
                telephony_provider="vobiz",
                external_call_id="vobiz-chain-uuid-1",
                call_status="initiated",
                summary={"active_attempt_id": "att-chain-1"},
            )
            s.add(call_row)
            await s.commit()

        reg = get_or_init_telephony_registry(app, settings)
        bridge = VobizCallSessionBridge(call_id=str(call_id), realtime_pacing=False)
        await reg.register_pending_call(
            call_id=str(call_id),
            bridge=bridge,
            signing_secret=vobiz_token,
            external_call_id="vobiz-chain-uuid-1",
            attempt_id="att-chain-1",
        )

        def _hdr(fwd_url: str, nonce: str) -> dict[str, str]:
            base = fwd_url.split("?", 1)[0]
            return {
                "X-Vobiz-Signature-V3": compute_vobiz_signature_v3(
                    base_url=base, nonce=nonce, auth_token=vobiz_token
                ),
                "X-Vobiz-Signature-V3-Nonce": nonce,
                "X-Forwarded-Proto": "https",
                "X-Forwarded-Host": "edge.collegevidya.example.com",
            }

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://internal-backend:8000") as client:
            forwarded_url = f"https://edge.collegevidya.example.com/api/v1/telephony/vobiz/answer?call_id={call_id}&attempt_id=att-chain-1"
            local_url = f"http://internal-backend:8000/api/v1/telephony/vobiz/answer?call_id={call_id}&attempt_id=att-chain-1"
            r_ans = await client.post(
                local_url,
                headers=_hdr(forwarded_url, "chain-nonce-1"),
                json={"CallUUID": "vobiz-chain-uuid-1"},
            )
            assert r_ans.status_code == 200
            assert f"wss://edge.collegevidya.example.com/ws/telephony/vobiz/{call_id}?token=" in r_ans.text

            token_val = r_ans.text.split("?token=")[1].split("</Stream>")[0]

        def _run_sync_ws() -> None:
            with TestClient(app) as sync_client:
                with sync_client.websocket_connect(f"/ws/telephony/vobiz/{call_id}?token={token_val}") as ws:
                    assert reg._sessions[str(call_id)].attached is True
                    in_pcm = np.full(320, 1200, dtype=np.int16).tobytes()
                    ws.send_text(
                        '{"event":"start","streamId":"str-c1","callId":"vobiz-chain-uuid-1",'
                        '"mediaFormat":{"encoding":"audio/x-l16","sampleRate":16000}}'
                    )
                    ws.send_text(
                        '{"event":"media","media":{"payload":"'
                        + base64.b64encode(in_pcm).decode("ascii")
                        + '","contentType":"audio/x-l16;rate=16000"}}'
                    )
                    ws.send_text('{"event":"dtmf","dtmf":{"digit":"1"}}')
                    ws.send_text('{"event":"stop"}')

        audio_q = bridge.audio_in.start(asyncio.get_running_loop())
        await asyncio.to_thread(_run_sync_ws)

        got_audio = await asyncio.wait_for(audio_q.get(), timeout=1.0)
        assert got_audio == np.full(320, 1200, dtype=np.int16).tobytes()
        assert [e.digit for e in bridge.audio_in.dtmf_events] == ["1"]
        assert bridge.closed_event.is_set() is True

        async with AsyncClient(transport=transport, base_url="http://internal-backend:8000") as client:
            async with db_mgr.session_factory() as s:
                row = await s.get(Call, call_id)
                assert row is not None
                row.call_status = "completed"
                await s.commit()

            hang_fwd = f"https://edge.collegevidya.example.com/api/v1/telephony/vobiz/hangup?call_id={call_id}&attempt_id=att-chain-1"
            hang_local = f"http://internal-backend:8000/api/v1/telephony/vobiz/hangup?call_id={call_id}&attempt_id=att-chain-1"
            r_hang = await client.post(
                hang_local,
                headers=_hdr(hang_fwd, "chain-nonce-2"),
                json={"CallUUID": "vobiz-chain-uuid-1", "CallStatus": "completed", "Duration": 25},
            )
            assert r_hang.status_code == 200
            async with db_mgr.session_factory() as s:
                row_fin = await s.get(Call, call_id)
                assert row_fin is not None and row_fin.call_status == "completed" and row_fin.duration_seconds == 25

        await db_mgr.dispose()

    asyncio.run(_run())
