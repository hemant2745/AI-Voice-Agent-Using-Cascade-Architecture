"""Stage 4C synthetic E2E tests: Worker -> VoiceExecutionService -> Snapshot -> CascadeCallRunner -> DB."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import numpy as np
import pytest
from cryptography.fernet import Fernet
from sqlalchemy import select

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
from app.services.postgres_event_sink import PostgresCallEventSink
from app.services.voice_execution import VoiceExecutionError, VoiceExecutionService
from app.workers.campaign_worker import SingleCallCampaignWorker
from app.workers.queue import BackgroundJobQueue
from llm import FallbackLLMRouter, LLMRequest, LLMResponse, LLMRouterResult
from runtime.testing_transports import SyntheticAudioInput, SyntheticAudioOutput
from services.sarvam_stt import SarvamSTT
from services.sarvam_tts import SarvamTTS, TTSResult


class _FakeRedis:
    """In-memory Redis double supporting list queues and NX expiring claim locks."""

    def __init__(self) -> None:
        self.lists: dict[str, list[str]] = {}
        self.kv: dict[str, str] = {}

    async def rpush(self, key: str, value: str) -> int:
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    async def lpop(self, key: str) -> str | None:
        q = self.lists.get(key)
        if not q:
            return None
        return q.pop(0)

    async def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def eval(self, _script: str, numkeys: int, key: str, expected_val: str) -> int:
        assert numkeys == 1
        if self.kv.get(key) == expected_val:
            self.kv.pop(key, None)
            return 1
        return 0

    async def set(
        self,
        key: str,
        value: str,
        *,
        nx: bool = False,
        ex: int | None = None,
    ) -> bool:
        del ex
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def delete(self, key: str) -> int:
        return 1 if self.kv.pop(key, None) is not None else 0


async def _seed_campaign_fixture(
    db_mgr: DatabaseManager,
    *,
    encryptor: CredentialEncryptor,
    llm_secret: str = "AIzaSnapshotE2EGeminiSecretKey_01",
    stt_secret: str = "srv-snapshot-e2e-stt-secret-02",
    tts_secret: str = "srv-snapshot-e2e-tts-secret-03",
    campaign_status: str = "queued",
    include_snapshot: bool = True,
    with_encrypted_creds: bool = True,
    student_phone: str = "+919876543210",
) -> dict[str, Any]:
    async with db_mgr.session_factory() as db:
        agent = await db.scalar(
            select(Agent).where(Agent.agent_key == "btech_qualification")
        )
        if agent is None:
            agent = Agent(
                agent_key="btech_qualification",
                display_name="Sara — B.Tech Qualification",
                agent_type="generic",
                metadata_json={
                    "agent_name": "Sara",
                    "mode_label": "Sara — B.Tech Qualification",
                    "role_adapter": "generic",
                    "require_identity_verification": False,
                    "context_fields": ["student_name"],
                    "close_on": ["not_interested", "wrong_person"],
                    "opening_greeting": "Namaste {student_name}, main Sara bol rahi hoon.",
                },
            )
            db.add(agent)
            await db.flush()

        llm_p = ProviderProfile(
            name="E2E Snapshot Gemini",
            provider_type="llm",
            provider_name="gemini",
            model_name="gemini-snapshot-e2e",
            configuration={"timeout_seconds": 30},
            encrypted_credentials=encryptor.encrypt(llm_secret) if with_encrypted_creds else "",
            credential_hint="AIza••••01",
        )
        stt_p = ProviderProfile(
            name="E2E Snapshot Sarvam STT",
            provider_type="stt",
            provider_name="sarvam",
            model_name="saaras:v4-e2e",
            configuration={"language": "hi-IN", "mode": "codemix"},
            encrypted_credentials=encryptor.encrypt(stt_secret) if with_encrypted_creds else "",
            credential_hint="srv-••••02",
        )
        tts_p = ProviderProfile(
            name="E2E Snapshot Sarvam TTS",
            provider_type="tts",
            provider_name="sarvam",
            model_name="bulbul:v4-e2e",
            voice_name="ishita_enhi_customer",
            configuration={"language_mode": "hi-IN"},
            encrypted_credentials=encryptor.encrypt(tts_secret) if with_encrypted_creds else "",
            credential_hint="srv-••••03",
        )
        db.add_all([llm_p, stt_p, tts_p])

        prompt = Prompt(
            agent_id=agent.id,
            prompt_name="BTech Qualification Prompt",
            current_version=1,
        )
        db.add(prompt)
        await db.flush()

        ver = PromptVersion(
            prompt_id=prompt.id,
            version_number=1,
            prompt_content="FROZEN SNAPSHOT PROMPT FOR BTECH E2E",
            status="published",
        )
        db.add(ver)

        student = Student(
            student_name="Vikram E2E",
            phone_number=student_phone,
            course="B.Tech",
        )
        db.add(student)
        await db.flush()

        campaign = Campaign(
            campaign_name="Stage 4C E2E Campaign",
            agent_id=agent.id,
            status=campaign_status,
            total_students=1,
            completed_calls=0,
            failed_calls=0,
            pending_calls=1,
        )
        db.add(campaign)
        await db.flush()

        camp_stu = CampaignStudent(
            campaign_id=campaign.id,
            student_id=student.id,
            status="pending",
            attempt_count=0,
        )
        db.add(camp_stu)

        if include_snapshot:
            snap = CampaignConfigSnapshot(
                campaign_id=campaign.id,
                provider_configuration_snapshot={
                    "llm": {
                        "profile_id": str(llm_p.id),
                        "name": llm_p.name,
                        "provider_type": "llm",
                        "provider_name": "gemini",
                        "model_name": "gemini-snapshot-e2e",
                        "voice_name": None,
                        "configuration": {"timeout_seconds": 30},
                        "credential_hint": llm_p.credential_hint,
                    },
                    "stt": {
                        "profile_id": str(stt_p.id),
                        "name": stt_p.name,
                        "provider_type": "stt",
                        "provider_name": "sarvam",
                        "model_name": "saaras:v4-e2e",
                        "voice_name": None,
                        "configuration": {"language": "hi-IN"},
                        "credential_hint": stt_p.credential_hint,
                    },
                    "tts": {
                        "profile_id": str(tts_p.id),
                        "name": tts_p.name,
                        "provider_type": "tts",
                        "provider_name": "sarvam",
                        "model_name": "bulbul:v4-e2e",
                        "voice_name": "ishita_enhi_customer",
                        "configuration": {"language_mode": "hi-IN"},
                        "credential_hint": tts_p.credential_hint,
                    },
                    "telephony": None,
                },
                prompt_configuration_snapshot={
                    "prompt_id": str(prompt.id),
                    "prompt_name": prompt.prompt_name,
                    "prompt_category": prompt.prompt_category,
                    "version_id": str(ver.id),
                    "version_number": 1,
                    "is_campaign_override": False,
                    "prompt_content": "FROZEN SNAPSHOT PROMPT FOR BTECH E2E",
                },
                campaign_settings_snapshot={
                    "agent_key": "btech_qualification",
                    "agent_display_name": agent.display_name,
                    "agent_metadata": dict(agent.metadata_json),
                    "settings_override": {"vad_enabled": False},
                },
            )
            db.add(snap)

        await db.commit()
        return {
            "campaign_id": campaign.id,
            "campaign_student_id": camp_stu.id,
            "agent_id": agent.id,
            "student_id": student.id,
            "llm_profile_id": llm_p.id,
            "stt_profile_id": stt_p.id,
            "tts_profile_id": tts_p.id,
            "prompt_id": prompt.id,
            "llm_secret": llm_secret,
            "stt_secret": stt_secret,
            "tts_secret": tts_secret,
        }


def test_stage4c_synthetic_e2e_worker_cascade_and_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full path: queued campaign -> worker -> VoiceExecutionService -> snapshot -> CascadeCallRunner -> DB."""

    async def _run() -> None:
        db_file = tmp_path / "stage4c_e2e.db"
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        fernet_key = Fernet.generate_key().decode("utf-8")
        encryptor = CredentialEncryptor(fernet_key)
        seeded = await _seed_campaign_fixture(db_mgr, encryptor=encryptor)

        # Mutate global provider model, global prompt, AND global env AFTER snapshot creation
        monkeypatch.setenv("SARVAM_API_KEY", "GLOBAL-ENV-SARVAM-MUST-NOT-LEAK")
        monkeypatch.setenv("GEMINI_API_KEY", "GLOBAL-ENV-GEMINI-MUST-NOT-LEAK")
        env_snapshot = dict(os.environ)
        root_handlers_before = list(logging.getLogger().handlers)

        async with db_mgr.session_factory() as db:
            llm_row = await db.get(ProviderProfile, seeded["llm_profile_id"])
            assert llm_row is not None
            llm_row.model_name = "mutated-global-model-later"
            db.add(
                PromptVersion(
                    prompt_id=seeded["prompt_id"],
                    version_number=2,
                    prompt_content="MUTATED GLOBAL PROMPT V2",
                    status="published",
                )
            )
            await db.commit()

        fake_redis = _FakeRedis()
        queue = BackgroundJobQueue(fake_redis)
        # Enqueue TWO duplicate jobs for the same campaign student to verify deduplication!
        await queue.enqueue_campaign_call(
            campaign_id=str(seeded["campaign_id"]),
            campaign_student_id=str(seeded["campaign_student_id"]),
        )
        await queue.enqueue_campaign_call(
            campaign_id=str(seeded["campaign_id"]),
            campaign_student_id=str(seeded["campaign_student_id"]),
        )

        pcm_frame = np.full(1600, 450, dtype="<i2").tobytes()
        audio_in = SyntheticAudioInput(frames=[pcm_frame, pcm_frame])
        audio_out = SyntheticAudioOutput(simulated_playback_delay_seconds=0.005)
        observed_stt_keys: list[str] = []
        observed_tts_keys: list[str] = []
        observed_llm_cfg: list[tuple[str, str, str]] = []

        def _make_stt(settings: Any) -> SarvamSTT:
            class _Socket:
                async def send_realtime_audio_input(self, _msg: Any) -> None:
                    return None

                async def send_realtime_end(self, _msg: Any) -> None:
                    return None

                def __aiter__(self) -> AsyncIterator[Any]:
                    return self._events()

                async def _events(self) -> AsyncIterator[Any]:
                    yield {"event": "session.begin", "request_id": "req-e2e-1"}
                    # Wait until opening playback finishes before delivering user turn
                    for _ in range(40):
                        if len(audio_out.captured_clips) >= 1:
                            break
                        await asyncio.sleep(0.02)
                    # Trigger deterministic close_on = ["not_interested"]
                    yield {
                        "event": "transcript.final",
                        "text": "Nahi mujhe interest nahi hai",
                        "utterance_idx": 0,
                    }
                    # Wait until closing response finishes playback before session_end
                    for _ in range(60):
                        if len(audio_out.captured_clips) >= 2:
                            break
                        await asyncio.sleep(0.02)
                    yield {
                        "event": "session.end",
                        "request_id": "req-e2e-1",
                        "audio_duration_s": 0.25,
                        "total_utterances": 1,
                    }
                    await asyncio.sleep(0.1)

            class _Ctx:
                async def __aenter__(self) -> _Socket:
                    return _Socket()

                async def __aexit__(self, *_a: Any) -> None:
                    return None

            return SarvamSTT(
                settings,
                client_factory=lambda key: (
                    observed_stt_keys.append(key)
                    or SimpleNamespace(
                        speech_to_text_realtime_streaming=SimpleNamespace(
                            connect=lambda **_kw: _Ctx()
                        )
                    )
                ),
            )

        def _make_tts(settings: Any) -> SarvamTTS:
            class _FakeSarvamTTSClient:
                pass

            tts = SarvamTTS(
                settings,
                client_factory=lambda key: (observed_tts_keys.append(key) or _FakeSarvamTTSClient()),
            )

            async def _synth(text: str, **_kw: Any) -> TTSResult:
                del text
                return TTSResult(
                    samples=np.full(320, 500, dtype=np.int16),
                    sample_rate=16000,
                    channels=1,
                    language_code="hi-IN",
                    duration_seconds=0.02,
                )

            tts.synthesize = _synth  # type: ignore[method-assign]
            return tts

        def _make_llm(settings: Any, prompt_text: str | None) -> Any:
            observed_llm_cfg.append(
                (
                    settings.primary_llm_model,
                    prompt_text or "",
                    settings.resolved_primary_llm_api_key(),
                )
            )

            class _FakeProvider:
                provider_name = settings.primary_llm_provider
                model_name = settings.primary_llm_model

                async def generate(self, request: LLMRequest) -> LLMResponse:
                    return LLMResponse(
                        text=f"Ack: {request.user_text}",
                        provider=self.provider_name,
                        model=self.model_name,
                        latency_seconds=0.01,
                        metadata={
                            "input_tokens": 12,
                            "output_tokens": 8,
                            "total_tokens": 20,
                        },
                    )

                async def close(self) -> None:
                    return None

            return FallbackLLMRouter(
                primary=_FakeProvider(),
                system_prompt=prompt_text or "",
            )

        service = VoiceExecutionService(
            session_factory=db_mgr.session_factory,
            encryptor=encryptor,
        )
        worker = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=service,
            queue=queue,
            execution_kwargs_factory=lambda _cid, _csid: {
                "audio_in": audio_in,
                "audio_out": audio_out,
                "stt_factory": _make_stt,
                "tts_factory": _make_tts,
                "llm_router_factory": _make_llm,
            },
        )

        outcomes = await worker.run_until_idle(max_jobs=10)
        # First job executes; duplicate second job in queue MUST be skipped!
        assert [o.action for o in outcomes] == ["executed", "skipped_duplicate"]
        first = outcomes[0]
        assert first.execution_result is not None
        assert first.execution_result.runner_rc == 0
        assert first.execution_result.call_status == "completed"
        assert first.execution_result.usage_persisted is True

        # Immutable snapshot config + decrypted keys were used (never env/mutated DB globals)
        assert observed_stt_keys == [seeded["stt_secret"]]
        assert observed_tts_keys == [seeded["tts_secret"]]
        assert observed_llm_cfg == [
            (
                "gemini-snapshot-e2e",
                "FROZEN SNAPSHOT PROMPT FOR BTECH E2E",
                seeded["llm_secret"],
            )
        ]
        assert dict(os.environ) == env_snapshot
        assert list(logging.getLogger().handlers) == root_handlers_before
        assert "sounddevice" not in sys.modules or audio_out.total_samples_captured >= 320
        assert audio_out.total_samples_captured >= 320
        assert len(audio_in.frames_pushed) >= 2

        # Verify persisted PostgreSQL/SQLAlchemy tables
        async with db_mgr.session_factory() as db:
            calls = (await db.scalars(select(Call))).all()
            assert len(calls) == 1
            call = calls[0]
            assert call.call_status == "completed"
            assert call.started_at is not None and call.ended_at is not None
            assert len(call.transcript) >= 2  # opening + student + rebuttal/close turns
            assert call.summary is not None
            assert len(call.summary.get("latency_turns") or []) >= 1
            assert call.summary.get("stt_usage", {}).get("provider_name") == "sarvam"

            usage_rows = (
                await db.scalars(select(UsageRecord).where(UsageRecord.call_id == call.id))
            ).all()
            assert len(usage_rows) == 1
            u = usage_rows[0]
            assert u.service_type == "stt"
            assert u.provider_name == "sarvam"
            assert u.model_name == "saaras:v4-e2e"
            assert u.cost_status == "unknown"
            assert u.estimated_cost_inr is None  # Unknown cost MUST stay NULL!

            camp = await db.get(Campaign, seeded["campaign_id"])
            assert camp is not None
            assert camp.status == "completed"
            assert camp.completed_calls == 1
            assert camp.pending_calls == 0

            # Duplicate on_call_completed call must NOT duplicate UsageRecord
            dup_sink = PostgresCallEventSink(
                session_factory=db_mgr.session_factory,
                call_id=call.id,
                campaign_id=seeded["campaign_id"],
                campaign_student_id=seeded["campaign_student_id"],
                agent_id=seeded["agent_id"],
                student_id=seeded["student_id"],
                provider_profile_ids={"stt": str(seeded["stt_profile_id"])},
                secrets_to_redact=(seeded["stt_secret"], seeded["llm_secret"], seeded["tts_secret"]),
            )
            await dup_sink.on_call_completed(
                session_id="dup-session",
                outcome="completed_verified",
                duration_seconds=5.0,
                completed_normally=True,
                call_telemetry={"stt_usage": call.summary["stt_usage"]},
            )
            usage_rows_after = (
                await db.scalars(select(UsageRecord).where(UsageRecord.call_id == call.id))
            ).all()
            assert len(usage_rows_after) == 1

            # Zero secrets anywhere in persisted records
            dumped = f"{call.transcript} {call.summary} {u.usage_metadata}"
            for sec in (seeded["llm_secret"], seeded["stt_secret"], seeded["tts_secret"]):
                assert sec not in dumped

        await db_mgr.dispose()

    asyncio.run(_run())


def test_stage4c_fail_closed_snapshot_paused_campaign_retry_and_cancellation(
    tmp_path: Path,
) -> None:
    """Verify paused campaigns, missing snapshot/creds, retries without duplicates, and cancellation."""

    async def _run() -> None:
        db_file = tmp_path / "stage4c_failures.db"
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))
        service = VoiceExecutionService(
            session_factory=db_mgr.session_factory,
            encryptor=encryptor,
        )

        # 1. Paused campaign is skipped by worker AND rejected directly by VoiceExecutionService
        paused_seed = await _seed_campaign_fixture(
            db_mgr, encryptor=encryptor, campaign_status="paused", student_phone="+919876540001"
        )
        worker_idle = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=service,
        )
        assert (await worker_idle.process_next_job()).action == "idle"
        with pytest.raises(VoiceExecutionError):
            await service.execute_call(
                campaign_id=paused_seed["campaign_id"],
                campaign_student_id=paused_seed["campaign_student_id"],
                audio_in=SyntheticAudioInput(),
                audio_out=SyntheticAudioOutput(),
            )

        # 2. Missing snapshot / missing encrypted credentials fail closed without leaking secrets
        no_snap = await _seed_campaign_fixture(
            db_mgr, encryptor=encryptor, include_snapshot=False, student_phone="+919876540002"
        )
        with pytest.raises(VoiceExecutionError):
            await service.execute_call(
                campaign_id=no_snap["campaign_id"],
                campaign_student_id=no_snap["campaign_student_id"],
                audio_in=SyntheticAudioInput(),
                audio_out=SyntheticAudioOutput(),
            )

        no_creds = await _seed_campaign_fixture(
            db_mgr, encryptor=encryptor, with_encrypted_creds=False, student_phone="+919876540003"
        )
        with pytest.raises(VoiceExecutionError):
            await service.execute_call(
                campaign_id=no_creds["campaign_id"],
                campaign_student_id=no_creds["campaign_student_id"],
                audio_in=SyntheticAudioInput(),
                audio_out=SyntheticAudioOutput(),
            )

        # 3. Retry after transient STT failure reuses same Call and creates 1 UsageRecord cleanly
        # Clean out old queued ineligible rows first by marking them failed
        async with db_mgr.session_factory() as db:
            for cid in (no_snap["campaign_id"], no_creds["campaign_id"]):
                c = await db.get(Campaign, cid)
                if c:
                    c.status = "stopped"
            await db.commit()

        retry_seed = await _seed_campaign_fixture(
            db_mgr, encryptor=encryptor, student_phone="+919876540004"
        )
        attempt_counter = {"n": 0}

        def _flaky_stt_factory(_settings: Any) -> Any:
            attempt_counter["n"] += 1
            if attempt_counter["n"] == 1:
                class _FailSTT:
                    chunks_sent = 0
                    events_received = 0
                    async def connect(self) -> None:
                        from services.sarvam_stt import SarvamAuthenticationError
                        raise SarvamAuthenticationError("bad stt key")
                    async def stream_audio(self, *_a: Any, **_kw: Any) -> None:
                        return None
                    async def receive_transcripts(self, *_a: Any) -> None:
                        return None
                    async def close(self) -> None:
                        return None
                return _FailSTT()

            class _PassSTT:
                chunks_sent = 0
                events_received = 0
                async def connect(self) -> None:
                    return None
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
                    await asyncio.sleep(0.1)
                    on_event(TranscriptEvent(kind="final", text="not interested thanks", utterance_idx=0))
                    await asyncio.sleep(0.35)
                async def close(self) -> None:
                    return None
            return _PassSTT()

        retry_worker = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=service,
            max_attempts=2,
            execution_kwargs_factory=lambda _c, _cs: {
                "audio_in": SyntheticAudioInput(),
                "audio_out": SyntheticAudioOutput(simulated_playback_delay_seconds=0.002),
                "stt_factory": _flaky_stt_factory,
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
            },
        )
        res1 = await retry_worker.process_next_job()
        assert res1.action == "failed"
        res2 = await retry_worker.process_next_job()
        assert res2.action == "executed"
        assert res1.call_id == res2.call_id

        async with db_mgr.session_factory() as db:
            calls_for_cs = (
                await db.scalars(
                    select(Call).where(Call.campaign_student_id == retry_seed["campaign_student_id"])
                )
            ).all()
            assert len(calls_for_cs) == 1
            usage_for_call = (
                await db.scalars(select(UsageRecord).where(UsageRecord.call_id == calls_for_cs[0].id))
            ).all()
            assert len(usage_for_call) == 1

        # 4. CancelledError during worker execution releases lock and keeps DB consistent
        cancel_seed = await _seed_campaign_fixture(
            db_mgr, encryptor=encryptor, student_phone="+919876540005"
        )
        cancel_queue = BackgroundJobQueue(_FakeRedis())
        await cancel_queue.enqueue_campaign_call(
            campaign_id=str(cancel_seed["campaign_id"]),
            campaign_student_id=str(cancel_seed["campaign_student_id"]),
        )

        class _SlowSTT:
            chunks_sent = 0
            events_received = 0
            async def connect(self) -> None:
                await asyncio.sleep(10.0)
            async def stream_audio(self, *_a: Any, **_kw: Any) -> None:
                return None
            async def receive_transcripts(self, *_a: Any) -> None:
                return None
            async def close(self) -> None:
                return None

        cancel_worker = SingleCallCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=service,
            queue=cancel_queue,
            execution_kwargs_factory=lambda _c, _cs: {
                "audio_in": SyntheticAudioInput(),
                "audio_out": SyntheticAudioOutput(),
                "stt_factory": lambda _s: _SlowSTT(),
                "tts_factory": lambda _s: SimpleNamespace(close=lambda: asyncio.sleep(0)),
                "llm_router_factory": lambda _s, _p: SimpleNamespace(
                    reset_conversation_history=lambda: None,
                    close=lambda: asyncio.sleep(0),
                ),
            },
        )
        task = asyncio.create_task(cancel_worker.process_next_job())
        await asyncio.sleep(0.08)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Redis lock released and CampaignStudent not stuck forever in_progress
        assert await cancel_queue.acquire_call_claim(
            str(cancel_seed["campaign_student_id"]), worker_id="other"
        ) is True
        async with db_mgr.session_factory() as db:
            cs_after = await db.get(CampaignStudent, cancel_seed["campaign_student_id"])
            assert cs_after is not None and cs_after.status == "retry_scheduled"

        await db_mgr.dispose()

    asyncio.run(_run())
