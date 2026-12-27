"""Stage 4C.1 production reliability hardening & failure-injection tests."""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from cryptography.fernet import Fernet
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.core.database import Base, DatabaseManager
from app.core.redis_client import RedisManager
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
from app.services.postgres_event_sink import (
    MandatoryPersistenceError,
    PostgresCallEventSink,
)
from app.services.voice_execution import (
    PermanentVoiceExecutionError,
    VoiceExecutionError,
    VoiceExecutionService,
)
from app.workers.campaign_worker import SingleCallCampaignWorker
from app.workers.queue import (
    CAMPAIGN_CALL_CLAIM_PREFIX,
    BackgroundJobQueue,
)
from llm import FallbackLLMRouter, LLMResponse
from runtime import CascadeCallRunner
from runtime.snapshot_builder import build_call_session_context_from_snapshot
from runtime.testing_transports import SyntheticAudioInput, SyntheticAudioOutput
from services.sarvam_tts import TTSResult


class _CasFakeRedis:
    """In-memory Redis double supporting Lua compare-and-delete semantics or disconnect simulation."""

    def __init__(self, *, disconnect: bool = False) -> None:
        self.lists: dict[str, list[str]] = {}
        self.kv: dict[str, str] = {}
        self.disconnect = disconnect

    async def rpush(self, key: str, value: str) -> int:
        if self.disconnect:
            raise ConnectionError("redis down")
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    async def lpop(self, key: str) -> str | None:
        if self.disconnect:
            raise ConnectionError("redis down")
        q = self.lists.get(key)
        return q.pop(0) if q else None

    async def llen(self, key: str) -> int:
        if self.disconnect:
            raise ConnectionError("redis down")
        return len(self.lists.get(key, []))

    async def get(self, key: str) -> str | None:
        if self.disconnect:
            raise ConnectionError("redis down")
        return self.kv.get(key)

    async def set(
        self,
        key: str,
        value: str,
        *,
        nx: bool = False,
        ex: int | None = None,
    ) -> bool:
        del ex
        if self.disconnect:
            raise ConnectionError("redis down")
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def delete(self, key: str) -> int:
        if self.disconnect:
            raise ConnectionError("redis down")
        return 1 if self.kv.pop(key, None) is not None else 0

    async def eval(self, _script: str, numkeys: int, key: str, expected_val: str) -> int:
        assert numkeys == 1
        if self.disconnect:
            raise ConnectionError("redis down")
        if self.kv.get(key) == expected_val:
            self.kv.pop(key, None)
            return 1
        return 0


async def _seed_fixture(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    encryptor: CredentialEncryptor,
    include_snapshot: bool = True,
    with_encrypted_creds: bool = True,
    phone_suffix: str = "0001",
    last_attempt_at: datetime | None = None,
    cs_status: str = "pending",
    attempt_count: int = 0,
    initial_call_status: str | None = None,
) -> dict[str, Any]:
    async with session_factory() as db:
        ephemeral_agent_key = f"btech_4c1_{phone_suffix}_{uuid.uuid4().hex[:6]}"
        agent = Agent(
            agent_key=ephemeral_agent_key,
            display_name="Sara — B.Tech Qualification",
            agent_type="generic",
            metadata_json={
                "agent_name": "Sara",
                "mode_label": "Sara — B.Tech Qualification",
                "role_adapter": "generic",
                "require_identity_verification": False,
                "context_fields": ["student_name"],
                "close_on": ["not_interested"],
                "opening_greeting": "Namaste {student_name}.",
            },
        )
        db.add(agent)
        await db.flush()

        llm_p = ProviderProfile(
            name=f"Hardening LLM {phone_suffix}",
            provider_type="llm",
            provider_name="gemini",
            model_name="gemini-3.5-flash-lite",
            configuration={},
            encrypted_credentials=encryptor.encrypt("AIzaHardeningSecretLLM") if with_encrypted_creds else "",
            credential_hint="AIza••••LM",
        )
        stt_p = ProviderProfile(
            name=f"Hardening STT {phone_suffix}",
            provider_type="stt",
            provider_name="sarvam",
            model_name="saaras:v4",
            configuration={},
            encrypted_credentials=encryptor.encrypt("srv-HardeningSecretSTT") if with_encrypted_creds else "",
            credential_hint="srv-••••TT",
        )
        tts_p = ProviderProfile(
            name=f"Hardening TTS {phone_suffix}",
            provider_type="tts",
            provider_name="sarvam",
            model_name="bulbul:v4",
            voice_name="ishita_enhi_customer",
            configuration={},
            encrypted_credentials=encryptor.encrypt("srv-HardeningSecretTTS") if with_encrypted_creds else "",
            credential_hint="srv-••••TS",
        )
        db.add_all([llm_p, stt_p, tts_p])

        prompt = Prompt(agent_id=agent.id, prompt_name=f"Prompt {phone_suffix}", current_version=1)
        db.add(prompt)
        await db.flush()
        ver = PromptVersion(
            prompt_id=prompt.id,
            version_number=1,
            prompt_content="SNAPSHOT PROMPT 4C1",
            status="published",
        )
        db.add(ver)

        student = Student(
            student_name=f"Student {phone_suffix}",
            phone_number=f"+919899{phone_suffix}_{uuid.uuid4().hex[:4]}",
            course="B.Tech",
        )
        db.add(student)
        await db.flush()

        camp = Campaign(
            campaign_name=f"Campaign {phone_suffix}",
            agent_id=agent.id,
            status="running" if cs_status == "in_progress" else "queued",
            total_students=1,
            completed_calls=0,
            failed_calls=0,
            pending_calls=1,
        )
        db.add(camp)
        await db.flush()

        cs = CampaignStudent(
            campaign_id=camp.id,
            student_id=student.id,
            status=cs_status,
            attempt_count=attempt_count,
            last_attempt_at=last_attempt_at,
        )
        db.add(cs)
        await db.flush()

        call_row: Call | None = None
        if initial_call_status is not None:
            call_row = Call(
                id=uuid.uuid4(),
                campaign_id=camp.id,
                campaign_student_id=cs.id,
                agent_id=agent.id,
                student_id=student.id,
                external_call_id=f"seed-sess-{uuid.uuid4().hex[:8]}",
                call_status=initial_call_status,
                transcript=[],
                summary={},
            )
            db.add(call_row)

        if include_snapshot:
            snap = CampaignConfigSnapshot(
                campaign_id=camp.id,
                provider_configuration_snapshot={
                    "llm": {
                        "profile_id": str(llm_p.id),
                        "name": llm_p.name,
                        "provider_type": "llm",
                        "provider_name": "gemini",
                        "model_name": "gemini-3.5-flash-lite",
                        "configuration": {},
                        "credential_hint": llm_p.credential_hint,
                    },
                    "stt": {
                        "profile_id": str(stt_p.id),
                        "name": stt_p.name,
                        "provider_type": "stt",
                        "provider_name": "sarvam",
                        "model_name": "saaras:v4",
                        "configuration": {},
                        "credential_hint": stt_p.credential_hint,
                    },
                    "tts": {
                        "profile_id": str(tts_p.id),
                        "name": tts_p.name,
                        "provider_type": "tts",
                        "provider_name": "sarvam",
                        "model_name": "bulbul:v4",
                        "voice_name": "ishita_enhi_customer",
                        "configuration": {},
                        "credential_hint": tts_p.credential_hint,
                    },
                    "telephony": None,
                },
                prompt_configuration_snapshot={
                    "prompt_id": str(prompt.id),
                    "version_id": str(ver.id),
                    "version_number": 1,
                    "prompt_content": "SNAPSHOT PROMPT 4C1",
                },
                campaign_settings_snapshot={
                    "agent_key": ephemeral_agent_key,
                    "agent_display_name": agent.display_name,
                    "agent_metadata": dict(agent.metadata_json),
                    "settings_override": {"vad_enabled": False},
                },
            )
            db.add(snap)

        await db.commit()
        return {
            "campaign_id": camp.id,
            "campaign_student_id": cs.id,
            "agent_id": agent.id,
            "student_id": student.id,
            "stt_profile_id": stt_p.id,
            "call_id": call_row.id if call_row else None,
        }


def _passing_execution_kwargs(
    *,
    stt_delay: float = 0.05,
    on_connect_hook: Any = None,
) -> dict[str, Any]:
    class _PassSTT:
        chunks_sent = 0
        events_received = 0

        async def connect(self) -> None:
            if callable(on_connect_hook):
                res = on_connect_hook()
                if asyncio.iscoroutine(res):
                    await res

        async def stream_audio(self, q: asyncio.Queue[bytes | None], stop_event: Any = None, on_chunk_sent: Any = None) -> None:
            del on_chunk_sent
            while stop_event is None or not stop_event.is_set():
                try:
                    c = await asyncio.wait_for(q.get(), timeout=0.05)
                except asyncio.TimeoutError:
                    continue
                if c is None:
                    break

        async def receive_transcripts(self, on_event: Any) -> None:
            from services.sarvam_stt import TranscriptEvent

            await asyncio.sleep(stt_delay)
            on_event(TranscriptEvent(kind="final", text="not interested thanks", utterance_idx=0))
            await asyncio.sleep(0.25)

        async def close(self) -> None:
            return None

    return {
        "audio_in": SyntheticAudioInput(),
        "audio_out": SyntheticAudioOutput(simulated_playback_delay_seconds=0.002),
        "stt_factory": lambda _s: _PassSTT(),
        "tts_factory": lambda _s: SimpleNamespace(
            synthesize=lambda *_a, **_kw: asyncio.sleep(
                0.001,
                result=TTSResult(
                    samples=np.full(160, 100, dtype=np.int16),
                    sample_rate=16000,
                    channels=1,
                    language_code="en-IN",
                    duration_seconds=0.01,
                ),
            ),
            close=lambda: asyncio.sleep(0),
        ),
        "llm_router_factory": lambda s, p: FallbackLLMRouter(
            primary=SimpleNamespace(
                provider_name="gemini",
                model_name=s.primary_llm_model,
                generate=lambda req: asyncio.sleep(
                    0.001,
                    result=LLMResponse(
                        text=req.user_text,
                        provider="gemini",
                        model=s.primary_llm_model,
                        latency_seconds=0.01,
                    ),
                ),
                close=lambda: asyncio.sleep(0),
            ),
            system_prompt=p or "",
        ),
    }


def test_atomic_completion_usage_rollback_secret_guard_and_cross_instance_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Covers tests #1 (DB commit fail), #2 (secret validation), #3/#4 (usage fail & atomic rollback), #5 (dup sink)."""

    async def _run() -> None:
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'atomic.db').as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))

        # Test #1: on_call_completed DB commit failure fails explicitly & does NOT mark student completed
        s1 = await _seed_fixture(db_mgr.session_factory, encryptor=encryptor, phone_suffix="1001")
        call1 = Call(
            id=uuid.uuid4(),
            campaign_id=s1["campaign_id"],
            campaign_student_id=s1["campaign_student_id"],
            agent_id=s1["agent_id"],
            student_id=s1["student_id"],
            call_status="in_progress",
            transcript=[],
            summary={},
        )
        async with db_mgr.session_factory() as db:
            db.add(call1)
            await db.commit()

        async def _broken_persist(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("simulated usage DB outage")

        # Test #3 & #4: usage persistence failure rolls back BOTH Call finalization and UsageRecord atomically
        import app.services.postgres_event_sink as sink_mod

        sink_broken = PostgresCallEventSink(
            session_factory=db_mgr.session_factory,
            call_id=call1.id,
            campaign_id=s1["campaign_id"],
            campaign_student_id=s1["campaign_student_id"],
            agent_id=s1["agent_id"],
            student_id=s1["student_id"],
        )
        monkeypatch.setattr(sink_mod, "persist_stt_usage_record", _broken_persist)
        with pytest.raises(MandatoryPersistenceError):
            await sink_broken.on_call_completed(
                session_id="sess-atomic-1",
                outcome="completed_verified",
                duration_seconds=12.0,
                completed_normally=True,
                call_telemetry={
                    "stt_usage": {
                        "provider_name": "sarvam",
                        "model_name": "saaras:v4",
                        "audio_duration_seconds": 1.0,
                        "audio_duration_available": True,
                    }
                },
            )
        assert sink_broken.completion_persisted is False
        assert sink_broken.final_call_status is None
        assert sink_broken.usage_persisted is False

        async with db_mgr.session_factory() as db:
            reloaded_call = await db.get(Call, call1.id)
            assert reloaded_call is not None
            assert reloaded_call.call_status == "in_progress"  # Rolled back! NOT completed!
            assert (await db.scalars(select(UsageRecord).where(UsageRecord.call_id == call1.id))).all() == []

        # Now prove VoiceExecutionService + Worker NEVER marks student completed on mandatory persistence failure
        svc = VoiceExecutionService(session_factory=db_mgr.session_factory, encryptor=encryptor)
        worker = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_attempts=1,
            execution_kwargs_factory=lambda _c, _cs: _passing_execution_kwargs(),
        )
        outcome = await worker.process_next_job()
        assert outcome.action == "failed"
        async with db_mgr.session_factory() as db:
            cs1 = await db.get(CampaignStudent, s1["campaign_student_id"])
            assert cs1 is not None and cs1.status == "failed"

        monkeypatch.undo()

        # Test #1b: Direct DB commit failure on on_call_completed
        s1b = await _seed_fixture(db_mgr.session_factory, encryptor=encryptor, phone_suffix="1002")

        class _FailingCommitSession:
            def __init__(self, real_cm: Any) -> None:
                self._real_cm = real_cm
                self._real: Any = None

            async def __aenter__(self) -> Any:
                self._real = await self._real_cm.__aenter__()
                real_commit = self._real.commit

                async def _fail_commit() -> None:
                    raise RuntimeError("disk full on commit")

                self._real.commit = _fail_commit
                self._real._orig_commit = real_commit
                return self._real

            async def __aexit__(self, *args: Any) -> Any:
                return await self._real_cm.__aexit__(*args)

        def _failing_sf() -> _FailingCommitSession:
            return _FailingCommitSession(db_mgr.session_factory())

        sink_commit_fail = PostgresCallEventSink(
            session_factory=_failing_sf,  # type: ignore[arg-type]
            call_id=uuid.uuid4(),
            campaign_id=s1b["campaign_id"],
            campaign_student_id=s1b["campaign_student_id"],
            agent_id=s1b["agent_id"],
            student_id=s1b["student_id"],
        )
        with pytest.raises(MandatoryPersistenceError, match="disk full on commit"):
            await sink_commit_fail.on_call_completed(
                session_id="sess-cf",
                outcome="completed_verified",
                duration_seconds=3.0,
                completed_normally=True,
            )
        assert sink_commit_fail.final_call_status is None
        assert sink_commit_fail.completion_persisted is False

        # Test #2: Secret-validation failure before commit (must mask secret & abort commit)
        s2 = await _seed_fixture(db_mgr.session_factory, encryptor=encryptor, phone_suffix="1003")

        class _MockMapping:
            pass

        # Bypass normal _redact_nested via raw object whose __str__ leaks secret only in json.dumps(default=str)
        class _LeakyObj:
            def __str__(self) -> str:
                return "TOP_SECRET_VALUE_999"

        sink_secret = PostgresCallEventSink(
            session_factory=db_mgr.session_factory,
            call_id=uuid.uuid4(),
            campaign_id=s2["campaign_id"],
            campaign_student_id=s2["campaign_student_id"],
            agent_id=s2["agent_id"],
            student_id=s2["student_id"],
            secrets_to_redact=("TOP_SECRET_VALUE_999",),
        )
        with pytest.raises(MandatoryPersistenceError) as exc_info:
            await sink_secret.on_call_completed(
                session_id="sess-sec",
                outcome="completed_verified",
                duration_seconds=2.0,
                completed_normally=True,
                workflow_progress={"nested": _LeakyObj()},  # type: ignore[dict-item]
            )
        assert "TOP_SECRET_VALUE_999" not in str(exc_info.value)
        assert sink_secret.final_call_status is None

        # Test #5: Duplicate completion across SEPARATE sink instances must NOT overwrite finalized Call
        call5_id = uuid.uuid4()
        sink_a = PostgresCallEventSink(
            session_factory=db_mgr.session_factory,
            call_id=call5_id,
            campaign_id=s2["campaign_id"],
            campaign_student_id=s2["campaign_student_id"],
            agent_id=s2["agent_id"],
            student_id=s2["student_id"],
        )
        await sink_a.on_call_completed(
            session_id="sess-5a",
            outcome="completed_verified",
            duration_seconds=42.0,
            completed_normally=True,
            call_telemetry={
                "stt_usage": {
                    "provider_name": "sarvam",
                    "model_name": "saaras:v4",
                    "audio_duration_seconds": 1.5,
                    "audio_duration_available": True,
                }
            },
        )
        sink_b = PostgresCallEventSink(
            session_factory=db_mgr.session_factory,
            call_id=call5_id,
            campaign_id=s2["campaign_id"],
            campaign_student_id=s2["campaign_student_id"],
            agent_id=s2["agent_id"],
            student_id=s2["student_id"],
        )
        # Separate instance attempts overwrite with different duration/outcome -> MUST be ignored!
        await sink_b.on_call_completed(
            session_id="sess-5b-dup",
            outcome="error",
            duration_seconds=1.0,
            completed_normally=False,
            call_telemetry={
                "stt_usage": {
                    "provider_name": "sarvam",
                    "model_name": "saaras:v4",
                    "audio_duration_seconds": 99.0,
                    "audio_duration_available": True,
                }
            },
        )
        async with db_mgr.session_factory() as db:
            final_c = await db.get(Call, call5_id)
            assert final_c is not None
            assert final_c.call_status == "completed"
            assert final_c.duration_seconds == 42
            urs = (await db.scalars(select(UsageRecord).where(UsageRecord.call_id == call5_id))).all()
            assert len(urs) == 1

        await db_mgr.dispose()

    asyncio.run(_run())


def test_transcript_retry_after_commit_failure(tmp_path: Path) -> None:
    """Test #6: Failed transcript commit does not poison _seen_turn_keys; retry succeeds."""

    async def _run() -> None:
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'tr_retry.db').as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))
        seeded = await _seed_fixture(db_mgr.session_factory, encryptor=encryptor, phone_suffix="2001")

        fail_next = {"flag": True}

        class _ToggleSessionFactory:
            def __call__(self) -> Any:
                cm = db_mgr.session_factory()

                class _Wrap:
                    def __init__(self) -> None:
                        self._real: Any = None

                    async def __aenter__(self) -> Any:
                        self._real = await cm.__aenter__()
                        orig_commit = self._real.commit

                        async def _maybe_fail() -> None:
                            if fail_next["flag"]:
                                raise RuntimeError("transient transcript commit glitch")
                            await orig_commit()

                        self._real.commit = _maybe_fail
                        return self._real

                    async def __aexit__(self, *args: Any) -> Any:
                        return await cm.__aexit__(*args)

                return _Wrap()

        call_id = uuid.uuid4()
        sink = PostgresCallEventSink(
            session_factory=_ToggleSessionFactory(),  # type: ignore[arg-type]
            call_id=call_id,
            campaign_id=seeded["campaign_id"],
            campaign_student_id=seeded["campaign_student_id"],
            agent_id=seeded["agent_id"],
            student_id=seeded["student_id"],
        )
        # Attempt 1 fails commit -> does not crash & does not poison _seen_turn_keys
        await sink.on_transcript_turn(
            session_id="s-tr",
            turn_number=1,
            speaker="student",
            message_text="Haan baat ho rahi hai",
            workflow_stage="stage_1",
            response_source="stt",
        )
        assert len(sink.persistence_errors) == 1

        # Attempt 2 succeeds -> exact same turn_number/speaker/text IS persisted cleanly!
        fail_next["flag"] = False
        await sink.on_transcript_turn(
            session_id="s-tr",
            turn_number=1,
            speaker="student",
            message_text="Haan baat ho rahi hai",
            workflow_stage="stage_1",
            response_source="stt",
        )
        async with db_mgr.session_factory() as db:
            c = await db.get(Call, call_id)
            assert c is not None and len(c.transcript) == 1
            assert c.transcript[0]["message_text"] == "Haan baat ho rahi hai"

        await db_mgr.dispose()

    asyncio.run(_run())


def test_redis_owner_safe_locks_expiry_disconnect_and_stale_recovery(
    tmp_path: Path,
) -> None:
    """Covers tests #7 (expiry during Worker A), #8 (no foreign delete), #9 (Redis outage), #10 (crash recovery)."""

    async def _run() -> None:
        # Tests #7 & #8: Owner-safe Lua CAS release & expiry isolation
        redis_mem = _CasFakeRedis()
        q = BackgroundJobQueue(redis_mem)
        cs_key = str(uuid.uuid4())
        assert await q.acquire_call_claim(cs_key, worker_id="worker-a:tok1", ttl_seconds=10) is True
        # Simulate TTL expiry of Worker A's lock and Worker B acquiring fresh lock
        redis_mem.kv.pop(f"{CAMPAIGN_CALL_CLAIM_PREFIX}{cs_key}", None)
        assert await q.acquire_call_claim(cs_key, worker_id="worker-b:tok2", ttl_seconds=60) is True

        # Worker A's finally cleanup MUST NOT delete Worker B's active lock!
        released_by_a = await q.release_call_claim(cs_key, worker_id="worker-a:tok1")
        assert released_by_a is False
        assert redis_mem.kv.get(f"{CAMPAIGN_CALL_CLAIM_PREFIX}{cs_key}") == "worker-b:tok2"
        assert await q.release_call_claim(cs_key, worker_id="worker-b:tok2") is True
        assert f"{CAMPAIGN_CALL_CLAIM_PREFIX}{cs_key}" not in redis_mem.kv

        # Test #9: Redis disconnect fails closed during worker queue processing
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'worker_hardening.db').as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))
        seeded_disc = await _seed_fixture(db_mgr.session_factory, encryptor=encryptor, phone_suffix="3001")

        disc_redis = _CasFakeRedis(disconnect=True)
        disc_queue = BackgroundJobQueue(disc_redis)
        svc = VoiceExecutionService(session_factory=db_mgr.session_factory, encryptor=encryptor)
        worker_disc = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            queue=disc_queue,
            redis_lock_fail_closed=True,
            recover_on_poll=False,
        )
        disc_outcome = await worker_disc.process_next_job()
        assert disc_outcome.action == "redis_unavailable"
        # Student MUST still be pending (never claimed or called without lock!)
        async with db_mgr.session_factory() as db:
            cs_d = await db.get(CampaignStudent, seeded_disc["campaign_student_id"])
            assert cs_d is not None and cs_d.status == "pending"
            cs_d.status = "completed"  # retire fixture before crash recovery test
            c_d = await db.get(Campaign, seeded_disc["campaign_id"])
            if c_d:
                c_d.status = "completed"
            await db.commit()

        # Test #10: Worker crash after DB claim & stale in_progress recovery
        old_ts = datetime.now(timezone.utc) - timedelta(seconds=900)
        fresh_ts = datetime.now(timezone.utc) - timedelta(seconds=30)
        stale_seed = await _seed_fixture(
            db_mgr.session_factory,
            encryptor=encryptor,
            phone_suffix="3002",
            last_attempt_at=old_ts,
            cs_status="in_progress",
            attempt_count=1,
            initial_call_status="in_progress",
        )
        live_seed = await _seed_fixture(
            db_mgr.session_factory,
            encryptor=encryptor,
            phone_suffix="3003",
            last_attempt_at=fresh_ts,
            cs_status="in_progress",
            attempt_count=1,
            initial_call_status="in_progress",
        )
        # Also lock a stale-timestamp row via active Redis lock to prove live lock prevents theft
        locked_stale = await _seed_fixture(
            db_mgr.session_factory,
            encryptor=encryptor,
            phone_suffix="3004",
            last_attempt_at=old_ts,
            cs_status="in_progress",
            attempt_count=1,
            initial_call_status="in_progress",
        )
        rec_redis = _CasFakeRedis()
        rec_queue = BackgroundJobQueue(rec_redis)
        await rec_queue.acquire_call_claim(str(locked_stale["campaign_student_id"]), worker_id="live-w")

        recovery_worker = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            queue=rec_queue,
            max_attempts=2,
            claim_ttl_seconds=120,
            stale_in_progress_seconds=300.0,
        )
        reclaimed_count = await recovery_worker.recover_stale_in_progress_jobs()
        assert reclaimed_count == 1  # ONLY stale_seed reclaimed; live_seed and locked_stale untouched!
        assert await recovery_worker.recover_stale_in_progress_jobs() == 0  # Idempotent!

        async with db_mgr.session_factory() as db:
            cs_stale = await db.get(CampaignStudent, stale_seed["campaign_student_id"])
            c_stale = await db.get(Call, stale_seed["call_id"])
            cs_live = await db.get(CampaignStudent, live_seed["campaign_student_id"])
            cs_locked = await db.get(CampaignStudent, locked_stale["campaign_student_id"])
            assert cs_stale is not None and cs_stale.status == "retry_scheduled" and cs_stale.attempt_count == 1
            assert c_stale is not None and c_stale.call_status == "incomplete"
            assert c_stale.summary is not None and c_stale.summary.get("recovery_reason") == "stale_in_progress_reclaimed"
            assert cs_live is not None and cs_live.status == "in_progress"
            assert cs_locked is not None and cs_locked.status == "in_progress"

        await db_mgr.dispose()

    asyncio.run(_run())


def test_worker_resilience_final_attempt_cancel_permanent_errors_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Covers tests #11 (post-call DB commit fail), #12 (cancel on final attempt), #13 (no retry on config fail), #14 (cleanup on init fail), #15 (Call status reset on retry)."""

    async def _run() -> None:
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'resilience.db').as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))
        svc = VoiceExecutionService(session_factory=db_mgr.session_factory, encryptor=encryptor)

        # Test #13: Permanent snapshot error does NOT retry even when max_attempts=5
        perm_seed = await _seed_fixture(
            db_mgr.session_factory, encryptor=encryptor, include_snapshot=False, phone_suffix="4001"
        )
        perm_worker = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_attempts=5,
            recover_on_poll=False,
        )
        res_perm = await perm_worker.process_next_job()
        assert res_perm.action == "failed"
        async with db_mgr.session_factory() as db:
            cs_perm = await db.get(CampaignStudent, perm_seed["campaign_student_id"])
            assert cs_perm is not None and cs_perm.status == "failed" and cs_perm.attempt_count == 1

        # Test #11: Post-call CampaignStudent DB commit failure does NOT crash run_loop
        post_fail_seed = await _seed_fixture(
            db_mgr.session_factory, encryptor=encryptor, phone_suffix="4002"
        )
        resilient_worker = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_attempts=2,
            recover_on_poll=False,
            execution_kwargs_factory=lambda _c, _cs: _passing_execution_kwargs(),
        )

        async def _fail_finalize(**_kw: Any) -> str:
            return "simulated post-call DB write outage"

        monkeypatch.setattr(resilient_worker, "_finalize_student_state", _fail_finalize)
        stop_ev = asyncio.Event()
        seen_actions: list[str] = []
        orig_proc = resilient_worker.process_next_job

        async def _one_then_stop() -> Any:
            out = await orig_proc()
            seen_actions.append(out.action)
            stop_ev.set()
            return out

        monkeypatch.setattr(resilient_worker, "process_next_job", _one_then_stop)
        await resilient_worker.run_loop(stop_ev, poll_interval_seconds=0.05)
        assert seen_actions == ["failed"]
        monkeypatch.undo()
        async with db_mgr.session_factory() as db:
            cs_pf = await db.get(CampaignStudent, post_fail_seed["campaign_student_id"])
            c_pf = await db.get(Campaign, post_fail_seed["campaign_id"])
            if cs_pf:
                cs_pf.status = "failed"
            if c_pf:
                c_pf.status = "stopped"
            await db.commit()

        # Test #12: Cancellation during FINAL allowed attempt restores retry_scheduled (not permanently failed)
        cancel_seed = await _seed_fixture(
            db_mgr.session_factory, encryptor=encryptor, phone_suffix="4003"
        )

        class _SlowConnectSTT:
            chunks_sent = 0
            events_received = 0

            async def connect(self) -> None:
                await asyncio.sleep(5.0)

            async def stream_audio(self, *_a: Any, **_kw: Any) -> None:
                return None

            async def receive_transcripts(self, *_a: Any) -> None:
                return None

            async def close(self) -> None:
                return None

        cancel_worker = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_attempts=1,  # Final allowed attempt!
            recover_on_poll=False,
            execution_kwargs_factory=lambda _c, _cs: {
                "audio_in": SyntheticAudioInput(),
                "audio_out": SyntheticAudioOutput(),
                "stt_factory": lambda _s: _SlowConnectSTT(),
                "tts_factory": lambda _s: SimpleNamespace(close=lambda: asyncio.sleep(0)),
                "llm_router_factory": lambda _s, _p: SimpleNamespace(
                    reset_conversation_history=lambda: None,
                    close=lambda: asyncio.sleep(0),
                ),
            },
        )
        t = asyncio.create_task(cancel_worker.process_next_job())
        await asyncio.sleep(0.08)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t

        async with db_mgr.session_factory() as db:
            cs_c = await db.get(CampaignStudent, cancel_seed["campaign_student_id"])
            camp_c = await db.get(Campaign, cancel_seed["campaign_id"])
            assert cs_c is not None
            assert cs_c.status == "retry_scheduled"
            assert cs_c.attempt_count == 0  # Operational shutdown did not burn final attempt
            if camp_c:
                camp_c.status = "stopped"
            await db.commit()

        # Test #14: Audio input/output cleanup when provider factory fails before runner.run()
        init_seed = await _seed_fixture(
            db_mgr.session_factory, encryptor=encryptor, phone_suffix="4004"
        )
        syn_in = SyntheticAudioInput()
        syn_out = SyntheticAudioOutput()
        init_res = await svc.execute_call(
            campaign_id=init_seed["campaign_id"],
            campaign_student_id=init_seed["campaign_student_id"],
            audio_in=syn_in,
            audio_out=syn_out,
            stt_factory=lambda _s: (_ for _ in ()).throw(RuntimeError("stt factory boom")),
        )
        assert init_res.runner_rc == 1
        assert init_res.call_status == "failed"
        assert syn_in.closed is True
        assert syn_out.stop_calls >= 1

        # Also check _execute_call_session cleanup when TTS factory fails directly on CascadeCallRunner
        prompt_p = tmp_path / "p14.txt"
        prompt_p.write_text("You are Sara.", encoding="utf-8")
        runner_in = SyntheticAudioInput()
        runner_out = SyntheticAudioOutput()
        ctx = build_call_session_context_from_snapshot(
            session_id="sess-tts-fail",
            provider_configuration_snapshot={
                "llm": {"provider_name": "gemini", "model_name": "gemini-3.5-flash-lite"},
                "stt": {"provider_name": "sarvam", "model_name": "saaras:v4"},
                "tts": {"provider_name": "sarvam", "model_name": "bulbul:v4"},
            },
            prompt_configuration_snapshot={"prompt_content": "You are Sara."},
            campaign_settings_snapshot={"agent_key": "btech_qualification"},
            decrypted_credentials={"llm": "k1", "stt": "k2", "tts": "k3"},
        )
        from services.sarvam_tts import TTSAuthenticationError

        def _bad_tts_builder(*_a: Any, **_kw: Any) -> Any:
            raise TTSAuthenticationError("bad tts")

        import runtime.call_loop as cl_mod

        monkeypatch.setattr(cl_mod, "build_tts_provider", _bad_tts_builder)
        runner = CascadeCallRunner(
            ctx,
            audio_in=runner_in,
            audio_out=runner_out,
            event_sink=None,
            logger=logging.getLogger("test_4c1_cleanup"),
            llm_router=SimpleNamespace(reset_conversation_history=lambda: None, close=lambda: asyncio.sleep(0)),  # type: ignore[arg-type]
            show_terminal_output=False,
            resolve_from_main=False,
        )
        rc = await runner.run()
        assert rc == 1
        assert runner_in.closed is True
        assert runner_out.stop_calls >= 1
        monkeypatch.undo()

        # Test #15: Reused Call row resets Call.call_status to "in_progress" mid-retry
        async with db_mgr.session_factory() as db:
            c_init = await db.get(Campaign, init_seed["campaign_id"])
            if c_init:
                c_init.status = "stopped"
            await db.commit()

        retry_seed = await _seed_fixture(
            db_mgr.session_factory, encryptor=encryptor, phone_suffix="4005"
        )
        mid_call_statuses: list[str] = []
        attempt_n = {"n": 0}

        def _retry_exec_factory(_cid: Any, _csid: Any) -> dict[str, Any]:
            attempt_n["n"] += 1
            if attempt_n["n"] == 1:
                return _passing_execution_kwargs(
                    on_connect_hook=lambda: (_ for _ in ()).throw(RuntimeError("attempt 1 net drop"))
                )

            async def _capture_mid_status() -> None:
                async with db_mgr.session_factory() as check_db:
                    c_row = await check_db.scalar(
                        select(Call).where(Call.campaign_student_id == retry_seed["campaign_student_id"])
                    )
                    if c_row is not None:
                        mid_call_statuses.append(c_row.call_status)

            return _passing_execution_kwargs(on_connect_hook=_capture_mid_status)

        retry_worker = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            max_attempts=2,
            recover_on_poll=False,
            execution_kwargs_factory=_retry_exec_factory,
        )
        r1 = await retry_worker.process_next_job()
        r2 = await retry_worker.process_next_job()
        assert r1.action == "failed" and r2.action == "executed"
        assert mid_call_statuses == ["in_progress"]

        await db_mgr.dispose()

    asyncio.run(_run())


def test_live_postgres_and_redis_transaction_integration_non_destructive() -> None:
    """Rolled-back real PostgreSQL `cv_voice_platform` transaction + real Redis owner-safe CAS lock check."""

    async def _run() -> None:
        settings = get_settings()
        db_mgr = DatabaseManager(settings.database_url)
        rm = RedisManager(settings.redis_url)
        try:
            try:
                async with db_mgr.engine.connect() as test_conn:
                    await test_conn.execute(text("SELECT 1"))
            except Exception as exc:  # noqa: BLE001
                pytest.skip(f"Local PostgreSQL unavailable: {type(exc).__name__}")

            health_ok, _ = await rm.check_health()
            if not health_ok:
                pytest.skip("Local Redis unavailable.")

            # Real Redis owner-safe CAS Lua verification on ephemeral key only
            q = BackgroundJobQueue(rm.client)
            ephemeral_cs = f"stage4c1-live-{uuid.uuid4()}"
            assert await q.acquire_call_claim(ephemeral_cs, worker_id="w1:a", ttl_seconds=15) is True
            assert await q.release_call_claim(ephemeral_cs, worker_id="w2:b") is False  # wrong owner rejected
            assert await q.release_call_claim(ephemeral_cs, worker_id="w1:a") is True

            # Real PostgreSQL transaction using savepoints; rolled back completely at exit (0 committed rows!)
            async with db_mgr.engine.connect() as conn:
                outer_trans = await conn.begin()
                sf = async_sessionmaker(
                    bind=conn,
                    class_=AsyncSession,
                    expire_on_commit=False,
                    join_transaction_mode="create_savepoint",
                )
                try:
                    encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))
                    seeded = await _seed_fixture(sf, encryptor=encryptor, phone_suffix="9991")
                    svc = VoiceExecutionService(session_factory=sf, encryptor=encryptor)
                    worker = SingleCallCampaignWorker(
                        session_factory=sf,
                        execution_service=svc,
                        queue=None,
                        max_attempts=1,
                        recover_on_poll=False,
                        execution_kwargs_factory=lambda _c, _cs: _passing_execution_kwargs(),
                    )
                    outcome = await worker.process_next_job()
                    assert outcome.action == "executed"
                    async with sf() as check_db:
                        c_pg = await check_db.get(Call, outcome.call_id)
                        assert c_pg is not None and c_pg.call_status == "completed"
                        ur_pg = (
                            await check_db.scalars(
                                select(UsageRecord).where(UsageRecord.call_id == outcome.call_id)
                            )
                        ).all()
                        assert len(ur_pg) == 1
                        assert ur_pg[0].cost_status == "unknown"
                        assert ur_pg[0].estimated_cost_inr is None
                finally:
                    await outer_trans.rollback()
        finally:
            await rm.close()
            await db_mgr.dispose()

    asyncio.run(_run())
