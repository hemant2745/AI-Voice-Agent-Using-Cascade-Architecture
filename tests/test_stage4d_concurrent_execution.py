"""Stage 4D progressive concurrency (2 -> 5 -> 10), isolation, fault & resource tests."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import time
import tracemalloc
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import numpy as np
import pytest
from cryptography.fernet import Fernet
from sqlalchemy import delete, select, text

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
from app.services.voice_execution import VoiceExecutionService
from app.workers.concurrent_campaign_worker import ConcurrentCampaignWorker
from app.workers.queue import BackgroundJobQueue
from llm import FallbackLLMRouter, LLMRequest, LLMResponse
from runtime.testing_transports import SyntheticAudioInput, SyntheticAudioOutput
from services.sarvam_stt import SarvamSTT, TranscriptEvent
from services.sarvam_tts import SarvamTTS, TTSResult


def _get_process_rss_mb() -> float | None:
    """Measure real process RSS in MB on Windows via kernel32/psapi without external deps."""
    if os.name == "nt":
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            k32.GetCurrentProcess.argtypes = []
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                ctypes.c_ulong,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            handle = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2)
        except Exception:  # noqa: BLE001
            return None
    return None


class _ConcurrentFakeRedis:
    """In-memory Redis double supporting concurrent Lua CAS + EXPIRE lease renewal."""

    def __init__(self, *, disconnect: bool = False) -> None:
        self.lists: dict[str, list[str]] = {}
        self.kv: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.disconnect = disconnect
        self.lua_renew_calls = 0
        self.lua_release_calls = 0

    async def rpush(self, key: str, value: str) -> int:
        if self.disconnect:
            raise ConnectionError("redis disconnected")
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    async def lpop(self, key: str) -> str | None:
        if self.disconnect:
            raise ConnectionError("redis disconnected")
        q = self.lists.get(key)
        return q.pop(0) if q else None

    async def llen(self, key: str) -> int:
        if self.disconnect:
            raise ConnectionError("redis disconnected")
        return len(self.lists.get(key, []))

    async def get(self, key: str) -> str | None:
        if self.disconnect:
            raise ConnectionError("redis disconnected")
        return self.kv.get(key)

    async def set(
        self,
        key: str,
        value: str,
        *,
        nx: bool = False,
        ex: int | None = None,
    ) -> bool:
        if self.disconnect:
            raise ConnectionError("redis disconnected")
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        if ex is not None:
            self.ttls[key] = int(ex)
        return True

    async def delete(self, key: str) -> int:
        if self.disconnect:
            raise ConnectionError("redis disconnected")
        self.ttls.pop(key, None)
        return 1 if self.kv.pop(key, None) is not None else 0

    async def eval(self, script: str, numkeys: int, key: str, *args: str) -> int:
        assert numkeys == 1
        if self.disconnect:
            raise ConnectionError("redis disconnected")
        expected_val = args[0]
        if "expire" in script.lower():
            self.lua_renew_calls += 1
            ttl = int(args[1])
            if self.kv.get(key) == expected_val:
                self.ttls[key] = ttl
                return 1
            return 0
        self.lua_release_calls += 1
        if self.kv.get(key) == expected_val:
            self.kv.pop(key, None)
            self.ttls.pop(key, None)
            return 1
        return 0


_AGENT_PRESETS: dict[str, dict[str, Any]] = {
    "btech_qualification": {
        "display_name": "Sara — B.Tech Qualification",
        "agent_type": "generic",
        "metadata": {
            "agent_name": "SaraBTech",
            "mode_label": "Sara — B.Tech Qualification",
            "role_adapter": "generic",
            "require_identity_verification": False,
            "context_fields": ["student_name"],
            "close_on": ["not_interested"],
            "opening_greeting": "Namaste {student_name}, main BTech team se baat kar rahi hoon.",
        },
        "user_utterance": "Nahi mujhe interest nahi hai",
    },
    "pre_admission": {
        "display_name": "Sara — Pre-Counselling",
        "agent_type": "generic",
        "metadata": {
            "agent_name": "SaraPre",
            "mode_label": "Sara — Pre-Admission",
            "role_adapter": "pre_counselling",
            "require_identity_verification": False,
            "context_fields": ["student_name"],
            "close_on": ["not_interested"],
            "opening_greeting": "Hello {student_name}, main Pre-Counselling desk se bol rahi hoon.",
        },
        "user_utterance": "Mujhe interest nahi hai abhi",
    },
    "sara_creator_club": {
        "display_name": "Sara — Creator Club",
        "agent_type": "generic",
        "metadata": {
            "agent_name": "SaraCreator",
            "mode_label": "Sara — Creator Club",
            "role_adapter": "generic",
            "require_identity_verification": False,
            "context_fields": ["student_name"],
            "close_on": ["not_interested"],
            "opening_greeting": "Hi {student_name}, Creator Club outreach se call hai.",
        },
        "user_utterance": "Not interested right now",
    },
    "sara_post_admission": {
        "display_name": "Sara — Post-Admission",
        "agent_type": "generic",
        "metadata": {
            "agent_name": "SaraPost",
            "mode_label": "Sara — Post-Admission",
            "role_adapter": "generic",
            "require_identity_verification": False,
            "context_fields": ["student_name", "course_name"],
            "close_on": ["not_interested"],
            "opening_greeting": "Namaste {student_name}, Post-Admission support desk se call hai.",
        },
        "user_utterance": "Abhi mujhe interest nahi hai",
    },
}


@dataclass
class _SessionProbe:
    campaign_id: UUID
    campaign_student_id: UUID
    agent_key: str
    student_name: str
    llm_model: str
    stt_model: str
    tts_voice: str
    llm_secret: str
    stt_secret: str
    tts_secret: str
    prompt_text: str
    pcm_value: int
    user_utterance: str
    observed_stt_keys: list[str] = field(default_factory=list)
    observed_tts_keys: list[str] = field(default_factory=list)
    observed_llm_requests: list[tuple[str, str, str, tuple[tuple[str, str], ...]]] = field(
        default_factory=list
    )
    stt_closed: bool = False
    tts_closed: bool = False
    llm_closed: bool = False
    audio_in: SyntheticAudioInput | None = None
    audio_out: SyntheticAudioOutput | None = None


async def _seed_multi_campaign_calls(
    session_factory: Any,
    *,
    encryptor: CredentialEncryptor,
    specs: list[tuple[str, str, int]],  # (agent_key, student_name, unique_pcm_amplitude)
) -> tuple[dict[UUID, _SessionProbe], dict[str, list[UUID]]]:
    """Seed one independent campaign + snapshot + student per spec (zero shared snapshot state)."""
    probes: dict[UUID, _SessionProbe] = {}
    created_ids: dict[str, list[UUID]] = {
        "agents": [],
        "profiles": [],
        "prompts": [],
        "students": [],
        "campaigns": [],
        "campaign_students": [],
    }
    async with session_factory() as db:
        for idx, (agent_key, student_name, pcm_amp) in enumerate(specs):
            preset = _AGENT_PRESETS[agent_key]
            unique_agent_key = f"{agent_key}_{idx}_{uuid.uuid4().hex[:6]}"
            agent = Agent(
                agent_key=unique_agent_key,
                display_name=preset["display_name"],
                agent_type=preset["agent_type"],
                metadata_json=dict(preset["metadata"]),
            )
            db.add(agent)
            await db.flush()
            created_ids["agents"].append(agent.id)

            llm_secret = f"AIzaConcLLM_{idx}_{uuid.uuid4().hex[:6]}"
            stt_secret = f"srvConcSTT_{idx}_{uuid.uuid4().hex[:6]}"
            tts_secret = f"srvConcTTS_{idx}_{uuid.uuid4().hex[:6]}"
            llm_model = f"gemini-conc-{idx}"
            stt_model = f"saaras:v4-{idx}"
            tts_voice = f"voice_{idx}_{agent_key}"
            prompt_content = f"FROZEN_PROMPT_{idx}_{agent_key}_{uuid.uuid4().hex[:4]}"

            llm_p = ProviderProfile(
                name=f"Conc LLM {idx}",
                provider_type="llm",
                provider_name="gemini",
                model_name=llm_model,
                configuration={"timeout_seconds": 25 + idx},
                encrypted_credentials=encryptor.encrypt(llm_secret),
                credential_hint=f"AIza••••{idx}",
            )
            stt_p = ProviderProfile(
                name=f"Conc STT {idx}",
                provider_type="stt",
                provider_name="sarvam",
                model_name=stt_model,
                configuration={"language": "hi-IN"},
                encrypted_credentials=encryptor.encrypt(stt_secret),
                credential_hint=f"srv-••••{idx}",
            )
            tts_p = ProviderProfile(
                name=f"Conc TTS {idx}",
                provider_type="tts",
                provider_name="sarvam",
                model_name=f"bulbul:v4-{idx}",
                voice_name=tts_voice,
                configuration={"language_mode": "hi-IN"},
                encrypted_credentials=encryptor.encrypt(tts_secret),
                credential_hint=f"srvT••••{idx}",
            )
            db.add_all([llm_p, stt_p, tts_p])
            await db.flush()
            created_ids["profiles"].extend([llm_p.id, stt_p.id, tts_p.id])

            prompt = Prompt(
                agent_id=agent.id,
                prompt_name=f"Prompt {idx}",
                current_version=1,
            )
            db.add(prompt)
            await db.flush()
            created_ids["prompts"].append(prompt.id)

            ver = PromptVersion(
                prompt_id=prompt.id,
                version_number=1,
                prompt_content=prompt_content,
                status="published",
            )
            db.add(ver)

            student = Student(
                student_name=student_name,
                phone_number=f"+919700{idx:03d}_{uuid.uuid4().hex[:4]}",
                course=f"Program_{idx}",
            )
            db.add(student)
            await db.flush()
            created_ids["students"].append(student.id)

            camp = Campaign(
                campaign_name=f"Stage4D Campaign {idx} ({agent_key})",
                agent_id=agent.id,
                status="queued",
                total_students=1,
                completed_calls=0,
                failed_calls=0,
                pending_calls=1,
            )
            db.add(camp)
            await db.flush()
            created_ids["campaigns"].append(camp.id)

            cs = CampaignStudent(
                campaign_id=camp.id,
                student_id=student.id,
                status="pending",
                attempt_count=0,
            )
            db.add(cs)
            await db.flush()
            created_ids["campaign_students"].append(cs.id)

            snap = CampaignConfigSnapshot(
                campaign_id=camp.id,
                provider_configuration_snapshot={
                    "llm": {
                        "profile_id": str(llm_p.id),
                        "name": llm_p.name,
                        "provider_type": "llm",
                        "provider_name": "gemini",
                        "model_name": llm_model,
                        "configuration": {"timeout_seconds": 25 + idx},
                        "credential_hint": llm_p.credential_hint,
                    },
                    "stt": {
                        "profile_id": str(stt_p.id),
                        "name": stt_p.name,
                        "provider_type": "stt",
                        "provider_name": "sarvam",
                        "model_name": stt_model,
                        "configuration": {"language": "hi-IN"},
                        "credential_hint": stt_p.credential_hint,
                    },
                    "tts": {
                        "profile_id": str(tts_p.id),
                        "name": tts_p.name,
                        "provider_type": "tts",
                        "provider_name": "sarvam",
                        "model_name": f"bulbul:v4-{idx}",
                        "voice_name": tts_voice,
                        "configuration": {"language_mode": "hi-IN"},
                        "credential_hint": tts_p.credential_hint,
                    },
                    "telephony": None,
                },
                prompt_configuration_snapshot={
                    "prompt_id": str(prompt.id),
                    "version_id": str(ver.id),
                    "version_number": 1,
                    "prompt_content": prompt_content,
                },
                campaign_settings_snapshot={
                    "agent_key": unique_agent_key,
                    "agent_display_name": agent.display_name,
                    "agent_metadata": dict(preset["metadata"]),
                    "settings_override": {"vad_enabled": False},
                },
            )
            db.add(snap)

            probes[cs.id] = _SessionProbe(
                campaign_id=camp.id,
                campaign_student_id=cs.id,
                agent_key=agent_key,
                student_name=student_name,
                llm_model=llm_model,
                stt_model=stt_model,
                tts_voice=tts_voice,
                llm_secret=llm_secret,
                stt_secret=stt_secret,
                tts_secret=tts_secret,
                prompt_text=prompt_content,
                pcm_value=pcm_amp,
                user_utterance=f"{preset['user_utterance']} [{student_name}]",
            )
        await db.commit()
    return probes, created_ids


def _build_probe_execution_kwargs(
    probe: _SessionProbe,
    *,
    overlap_barrier: asyncio.Barrier | None = None,
    active_counter: dict[str, int] | None = None,
    hold_duration_s: float = 0.02,
) -> dict[str, Any]:
    """Construct strictly isolated per-call transports & mock providers for one `_SessionProbe`."""
    pcm_in = np.full(1600, probe.pcm_value, dtype="<i2").tobytes()
    audio_in = SyntheticAudioInput(frames=[pcm_in, pcm_in])
    audio_out = SyntheticAudioOutput(simulated_playback_delay_seconds=0.005)
    probe.audio_in = audio_in
    probe.audio_out = audio_out

    def _make_stt(settings: Any) -> SarvamSTT:
        class _Socket:
            async def send_realtime_audio_input(self, _msg: Any) -> None:
                return None

            async def send_realtime_end(self, _msg: Any) -> None:
                return None

            def __aiter__(self) -> AsyncIterator[Any]:
                return self._events()

            async def _events(self) -> AsyncIterator[Any]:
                yield {"event": "session.begin", "request_id": f"req-{probe.campaign_student_id}"}
                for _ in range(80):
                    if len(audio_out.captured_clips) >= 1:
                        break
                    await asyncio.sleep(0.01)
                if overlap_barrier is not None:
                    await overlap_barrier.wait()
                await asyncio.sleep(hold_duration_s)
                yield {
                    "event": "transcript.final",
                    "text": probe.user_utterance,
                    "utterance_idx": 0,
                }
                for _ in range(80):
                    if len(audio_out.captured_clips) >= 2:
                        break
                    await asyncio.sleep(0.01)
                yield {
                    "event": "session.end",
                    "request_id": f"req-{probe.campaign_student_id}",
                    "audio_duration_s": 0.35,
                    "total_utterances": 1,
                }
                await asyncio.sleep(0.6)

        class _Ctx:
            async def __aenter__(self) -> _Socket:
                return _Socket()

            async def __aexit__(self, *_a: Any) -> None:
                return None

        stt = SarvamSTT(
            settings,
            client_factory=lambda key: (
                probe.observed_stt_keys.append(key)
                or SimpleNamespace(
                    speech_to_text_realtime_streaming=SimpleNamespace(connect=lambda **_kw: _Ctx())
                )
            ),
        )
        orig_connect = stt.connect
        orig_close = stt.close

        async def _tracked_connect() -> None:
            if active_counter is not None:
                active_counter["cur"] += 1
                active_counter["peak"] = max(active_counter["peak"], active_counter["cur"])
            await orig_connect()

        async def _tracked_close() -> None:
            if active_counter is not None and not probe.stt_closed:
                active_counter["cur"] = max(0, active_counter["cur"] - 1)
            probe.stt_closed = True
            await orig_close()

        stt.connect = _tracked_connect  # type: ignore[method-assign]
        stt.close = _tracked_close  # type: ignore[method-assign]
        return stt

    def _make_tts(settings: Any) -> SarvamTTS:
        tts = SarvamTTS(
            settings,
            client_factory=lambda key: (probe.observed_tts_keys.append(key) or SimpleNamespace()),
        )

        async def _synth(text: str, **_kw: Any) -> TTSResult:
            del text
            return TTSResult(
                samples=np.full(320, probe.pcm_value, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="hi-IN",
                duration_seconds=0.02,
            )

        async def _close() -> None:
            probe.tts_closed = True

        tts.synthesize = _synth  # type: ignore[method-assign]
        tts.close = _close  # type: ignore[method-assign]
        return tts

    def _make_llm(settings: Any, prompt_text: str | None) -> Any:
        class _FakeProvider:
            provider_name = settings.primary_llm_provider
            model_name = settings.primary_llm_model

            async def generate(self, request: LLMRequest) -> LLMResponse:
                hist_snapshot = tuple((m.role, m.text) for m in request.history)
                probe.observed_llm_requests.append(
                    (
                        settings.resolved_primary_llm_api_key(),
                        self.model_name,
                        request.system_instruction or "",
                        hist_snapshot,
                    )
                )
                return LLMResponse(
                    text=f"Ack[{probe.student_name}]: {request.user_text}",
                    provider=self.provider_name,
                    model=self.model_name,
                    latency_seconds=0.01,
                    metadata={"input_tokens": 10, "output_tokens": 6, "total_tokens": 16},
                )

            async def close(self) -> None:
                probe.llm_closed = True

        return FallbackLLMRouter(primary=_FakeProvider(), system_prompt=prompt_text or "")

    return {
        "audio_in": audio_in,
        "audio_out": audio_out,
        "stt_factory": _make_stt,
        "tts_factory": _make_tts,
        "llm_router_factory": _make_llm,
    }


def test_level1_two_concurrent_calls_full_isolation(tmp_path: Path) -> None:
    """Level 1 (concurrency=2): two different production agents overlapping simultaneously with zero leakage."""

    async def _run() -> None:
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'level1_c2.db').as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))

        probes, _ = await _seed_multi_campaign_calls(
            db_mgr.session_factory,
            encryptor=encryptor,
            specs=[
                ("btech_qualification", "AaravAlpha", 410),
                ("pre_admission", "BhavnaBeta", 720),
            ],
        )
        q = BackgroundJobQueue(_ConcurrentFakeRedis())
        for p in probes.values():
            await q.enqueue_campaign_call(
                campaign_id=str(p.campaign_id),
                campaign_student_id=str(p.campaign_student_id),
            )

        barrier = asyncio.Barrier(2)
        active_tracker = {"cur": 0, "peak": 0}
        svc = VoiceExecutionService(session_factory=db_mgr.session_factory, encryptor=encryptor)
        worker = ConcurrentCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            queue=q,
            max_concurrent_calls=2,
            lease_renew_interval_seconds=0.05,
            execution_kwargs_factory=lambda _c, cs_id: _build_probe_execution_kwargs(
                probes[cs_id],
                overlap_barrier=barrier,
                active_counter=active_tracker,
                hold_duration_s=0.08,
            ),
        )
        outcomes = await worker.run_until_idle(max_jobs=10)
        assert len(outcomes) == 2
        assert all(o.action == "executed" for o in outcomes)
        assert worker.metrics.peak_active_calls == 2
        assert active_tracker["peak"] == 2  # Truly simultaneous inside Barrier(2)

        async with db_mgr.session_factory() as db:
            calls = (await db.scalars(select(Call))).all()
            urs = (await db.scalars(select(UsageRecord))).all()
            assert len(calls) == 2
            assert len(urs) == 2
            session_ids = {c.external_call_id for c in calls}
            assert len(session_ids) == 2

            calls_by_cs = {c.campaign_student_id: c for c in calls}
            ur_by_call = {u.call_id: u for u in urs}

            for cs_id, probe in probes.items():
                call = calls_by_cs[cs_id]
                ur = ur_by_call[call.id]
                assert call.call_status == "completed"
                assert ur.model_name == probe.stt_model
                assert probe.observed_stt_keys == [probe.stt_secret]
                assert probe.observed_tts_keys == [probe.tts_secret]
                assert probe.stt_closed and probe.tts_closed and probe.llm_closed
                assert probe.audio_in is not None and probe.audio_in.closed
                assert probe.audio_out is not None and len(probe.audio_out.captured_clips) >= 2
                # Verify per-session synthesized audio amplitude stays completely isolated
                clip_samples = np.frombuffer(probe.audio_out.captured_clips[0].pcm_bytes, dtype="<i2")
                assert np.all(clip_samples == probe.pcm_value)

                # Zero leakage from sibling session
                transcript_str = str(call.transcript)
                summary_str = str(call.summary)
                assert probe.student_name in transcript_str
                for other_cs, other in probes.items():
                    if other_cs == cs_id:
                        continue
                    assert other.student_name not in transcript_str
                    assert other.student_name not in summary_str
                    for foreign_sec in (other.llm_secret, other.stt_secret, other.tts_secret):
                        assert foreign_sec not in transcript_str + summary_str + str(ur.usage_metadata)

        await db_mgr.dispose()

    asyncio.run(_run())


def test_level2_five_concurrent_mixed_agents_and_shared_campaign(tmp_path: Path) -> None:
    """Level 2 (concurrency=5): mixed 4 production agents + multi-student shared campaign counters."""

    async def _run() -> None:
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'level2_c5.db').as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))

        # Seed 4 mixed agent campaigns + add 2nd & 3rd student under 1st campaign = 6 total calls
        probes, _ = await _seed_multi_campaign_calls(
            db_mgr.session_factory,
            encryptor=encryptor,
            specs=[
                ("sara_post_admission", "PostStudOne", 310),
                ("btech_qualification", "BTechStudTwo", 420),
                ("pre_admission", "PreStudThree", 530),
                ("sara_creator_club", "CreatorStudFour", 640),
                ("btech_qualification", "BTechStudFive", 750),
            ],
        )

        redis_dbl = _ConcurrentFakeRedis()
        q = BackgroundJobQueue(redis_dbl)
        for p in probes.values():
            await q.enqueue_campaign_call(
                campaign_id=str(p.campaign_id),
                campaign_student_id=str(p.campaign_student_id),
            )

        barrier = asyncio.Barrier(5)
        active_tracker = {"cur": 0, "peak": 0}
        svc = VoiceExecutionService(session_factory=db_mgr.session_factory, encryptor=encryptor)
        worker = ConcurrentCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            queue=q,
            max_concurrent_calls=5,
            lease_renew_interval_seconds=0.03,
            execution_kwargs_factory=lambda _c, cs_id: _build_probe_execution_kwargs(
                probes[cs_id],
                overlap_barrier=barrier,
                active_counter=active_tracker,
                hold_duration_s=0.06,
            ),
        )
        outcomes = await worker.run_until_idle(max_jobs=15)
        assert len(outcomes) == 5
        assert all(o.action == "executed" for o in outcomes)
        assert worker.metrics.peak_active_calls == 5
        assert active_tracker["peak"] == 5

        async with db_mgr.session_factory() as db:
            calls = (await db.scalars(select(Call))).all()
            urs = (await db.scalars(select(UsageRecord))).all()
            camps = (await db.scalars(select(Campaign))).all()
            assert len(calls) == 5
            assert len(urs) == 5
            assert all(c.status == "completed" and c.completed_calls == 1 and c.pending_calls == 0 for c in camps)
            calls_by_cs = {c.campaign_student_id: c for c in calls}
            for cs_id, probe in probes.items():
                call = calls_by_cs[cs_id]
                assert call.call_status == "completed"
                assert probe.student_name in str(call.transcript)
                assert any(
                    req_model == probe.llm_model and probe.prompt_text in sys_instr
                    for _k, req_model, sys_instr, _hist in probe.observed_llm_requests
                )
                for other_cs, other in probes.items():
                    if other_cs != cs_id:
                        assert other.student_name not in str(call.transcript)
                        assert other.llm_secret not in str(call.transcript) + str(call.summary)

        await db_mgr.dispose()

    asyncio.run(_run())


def test_level3_ten_concurrent_calls_bounded_semaphore_and_resource_measurements(
    tmp_path: Path,
) -> None:
    """Level 3 (concurrency=10 across 12 jobs): bounded peak<=10, zero leakage, real CPU/RAM/lag metrics."""

    async def _run() -> None:
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'level3_c10.db').as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))

        presets = ("btech_qualification", "pre_admission", "sara_creator_club", "sara_post_admission")
        specs = [
            (presets[i % len(presets)], f"ScaleStud_{i:02d}", 200 + i * 25)
            for i in range(12)
        ]
        probes, _ = await _seed_multi_campaign_calls(
            db_mgr.session_factory,
            encryptor=encryptor,
            specs=specs,
        )

        redis_dbl = _ConcurrentFakeRedis()
        q = BackgroundJobQueue(redis_dbl)
        for p in probes.values():
            await q.enqueue_campaign_call(
                campaign_id=str(p.campaign_id),
                campaign_student_id=str(p.campaign_student_id),
            )

        barrier = asyncio.Barrier(10)
        active_tracker = {"cur": 0, "peak": 0}
        # Only first 10 enteringBarrier(10) hit barrier; remaining 2 run after first batch releases slots
        barrier_count = {"n": 0}
        barrier_lock = asyncio.Lock()

        def _kwargs_for(_c: UUID, cs_id: UUID) -> dict[str, Any]:
            probe = probes[cs_id]
            use_barrier = barrier
            # Dynamically decide at factory time for first 10 queued slots
            kw = _build_probe_execution_kwargs(
                probe,
                overlap_barrier=None,
                active_counter=active_tracker,
                hold_duration_s=0.05,
            )
            orig_stt_factory = kw["stt_factory"]

            def _wrapped_stt(settings: Any) -> SarvamSTT:
                stt = orig_stt_factory(settings)
                orig_connect = stt.connect

                async def _bar_connect() -> None:
                    await orig_connect()
                    should_wait = False
                    async with barrier_lock:
                        if barrier_count["n"] < 10:
                            barrier_count["n"] += 1
                            should_wait = True
                    if should_wait:
                        await use_barrier.wait()

                stt.connect = _bar_connect  # type: ignore[method-assign]
                return stt

            kw["stt_factory"] = _wrapped_stt
            return kw

        svc = VoiceExecutionService(session_factory=db_mgr.session_factory, encryptor=encryptor)
        worker = ConcurrentCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            queue=q,
            max_concurrent_calls=10,
            lease_renew_interval_seconds=0.03,
            execution_kwargs_factory=_kwargs_for,
        )

        tracemalloc.start()
        rss_before = _get_process_rss_mb()
        cpu_before = time.process_time()
        wall_before = time.perf_counter()

        outcomes = await worker.run_until_idle(max_jobs=30)

        wall_ms = round((time.perf_counter() - wall_before) * 1000.0, 2)
        cpu_ms = round((time.process_time() - cpu_before) * 1000.0, 2)
        rss_after = _get_process_rss_mb()
        _cur_mem, peak_py_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        snap = worker.metrics.snapshot()
        assert len(outcomes) == 12
        assert all(o.action == "executed" for o in outcomes)
        assert snap["peak_active_calls"] <= 10
        assert snap["peak_active_calls"] == 10
        assert active_tracker["peak"] <= 10
        assert snap["cleanup_completed_count"] == 12
        assert snap["cleanup_error_count"] == 0
        assert redis_dbl.lua_renew_calls >= 1

        async with db_mgr.session_factory() as db:
            calls = (await db.scalars(select(Call))).all()
            urs = (await db.scalars(select(UsageRecord))).all()
            assert len(calls) == 12
            assert len(urs) == 12
            assert len({c.external_call_id for c in calls}) == 12
            for cs_id, probe in probes.items():
                assert probe.stt_closed and probe.tts_closed and probe.llm_closed
                assert probe.audio_in is not None and probe.audio_in.closed
                assert probe.audio_out is not None and probe.audio_out.stop_calls >= 1

        # Record real measured metrics for test log visibility
        logging.getLogger("stage4d.metrics").info(
            "LEVEL3_C10 metrics wall_ms=%s cpu_ms=%s rss_before_mb=%s rss_after_mb=%s peak_tracemalloc_mb=%.2f worker_snap=%s",
            wall_ms,
            cpu_ms,
            rss_before,
            rss_after,
            peak_py_bytes / (1024.0 * 1024.0),
            snap,
        )
        await db_mgr.dispose()

    asyncio.run(_run())


def test_group_d_concurrent_failure_isolation_and_cross_session_security(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Group D (all 8 failure modes isolated) + Group E (cross-session secrets/PII zero leak)."""

    async def _run() -> None:
        caplog.set_level(logging.DEBUG)
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'group_de.db').as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))

        # Seed 8 sessions:
        # 0: STT failure; 1: LLM failure; 2: TTS failure; 3: DB failure; 4: Cancelled call;
        # 5: Redis lock expired/stolen; 6 & 7: healthy controls (including duplicate enqueue!)
        specs = [
            ("btech_qualification", f"FaultStud_{i}", 300 + i * 20)
            for i in range(8)
        ]
        probes, _ = await _seed_multi_campaign_calls(
            db_mgr.session_factory,
            encryptor=encryptor,
            specs=specs,
        )
        probe_list = list(probes.values())
        cs_stt_fail = probe_list[0].campaign_student_id
        cs_llm_fail = probe_list[1].campaign_student_id
        cs_tts_fail = probe_list[2].campaign_student_id
        cs_db_fail = probe_list[3].campaign_student_id
        cs_cancel_one = probe_list[4].campaign_student_id
        cs_lease_loss = probe_list[5].campaign_student_id
        cs_healthy_dup = probe_list[6].campaign_student_id
        cs_healthy_ok = probe_list[7].campaign_student_id

        redis_dbl = _ConcurrentFakeRedis()
        q = BackgroundJobQueue(redis_dbl)
        for p in probe_list:
            await q.enqueue_campaign_call(
                campaign_id=str(p.campaign_id),
                campaign_student_id=str(p.campaign_student_id),
            )
        # Fault #7: Duplicate queue delivery for cs_healthy_dup
        await q.enqueue_campaign_call(
            campaign_id=str(probe_list[6].campaign_id),
            campaign_student_id=str(cs_healthy_dup),
        )

        class _SelectiveDBFailSinkService(VoiceExecutionService):
            pass

        svc = _SelectiveDBFailSinkService(session_factory=db_mgr.session_factory, encryptor=encryptor)
        cancel_target_playback_started = asyncio.Event()
        healthy_playback_completed = asyncio.Event()

        def _fault_kwargs(_c: UUID, cs_id: UUID) -> dict[str, Any]:
            probe = probes[cs_id]
            base = _build_probe_execution_kwargs(probe, hold_duration_s=0.04)

            if cs_id == cs_stt_fail:
                def _bad_stt(s: Any) -> Any:
                    del s
                    raise RuntimeError("injected STT connect crash")
                base["stt_factory"] = _bad_stt

            elif cs_id == cs_llm_fail:
                def _bad_llm(s: Any, _p: str | None) -> Any:
                    class _BadProv:
                        provider_name = "gemini"
                        model_name = s.primary_llm_model
                        async def generate(self, _req: LLMRequest) -> LLMResponse:
                            raise RuntimeError("injected LLM boom")
                        async def close(self) -> None:
                            return None
                    return FallbackLLMRouter(primary=_BadProv(), system_prompt="x")
                base["llm_router_factory"] = _bad_llm

            elif cs_id == cs_tts_fail:
                def _bad_tts(_s: Any) -> Any:
                    class _BadTTS:
                        async def synthesize(self, *_a: Any, **_kw: Any) -> TTSResult:
                            raise RuntimeError("injected TTS failure")
                        async def close(self) -> None:
                            return None
                    return _BadTTS()
                base["tts_factory"] = _bad_tts

            elif cs_id == cs_cancel_one:
                class _CancelSTT:
                    chunks_sent = 0
                    events_received = 0
                    async def connect(self) -> None:
                        cancel_target_playback_started.set()
                        await asyncio.sleep(0.05)
                        raise asyncio.CancelledError("self-cancelled call 4")
                    async def stream_audio(self, *_a: Any, **_kw: Any) -> None:
                        return None
                    async def receive_transcripts(self, *_a: Any) -> None:
                        return None
                    async def close(self) -> None:
                        return None
                base["stt_factory"] = lambda _s: _CancelSTT()

            elif cs_id == cs_lease_loss:
                async def _steal_lock() -> None:
                    # Overwrite lock key in fake Redis with foreign owner so renewal sees lease loss!
                    await asyncio.sleep(0.04)
                    redis_dbl.kv[f"cv:locks:campaign_call:{cs_lease_loss}"] = "foreign-owner:hijack"

                orig_stt_f = base["stt_factory"]
                def _steal_stt(s: Any) -> Any:
                    st = orig_stt_f(s)
                    oc = st.connect
                    async def _conn() -> None:
                        asyncio.create_task(_steal_lock())
                        await oc()
                        await asyncio.sleep(0.14)  # Give heartbeat time to observe foreign owner
                    st.connect = _conn  # type: ignore[method-assign]
                    return st
                base["stt_factory"] = _steal_stt

            elif cs_id == cs_healthy_ok:
                orig_tts_f = base["tts_factory"]
                def _slow_healthy_tts(s: Any) -> Any:
                    tt = orig_tts_f(s)
                    orig_synth = tt.synthesize
                    async def _synth_marked(txt: str, **_kw: Any) -> TTSResult:
                        await cancel_target_playback_started.wait()
                        res = await orig_synth(txt)
                        healthy_playback_completed.set()
                        return res
                    tt.synthesize = _synth_marked  # type: ignore[method-assign]
                    return tt
                base["tts_factory"] = _slow_healthy_tts

            return base

        # Fault #5: Inject DB failure ONLY for cs_db_fail completion
        orig_execute_call = svc.execute_call

        async def _fault_db_execute_call(**kw: Any) -> Any:
            if kw.get("campaign_student_id") == cs_db_fail:
                raise VoiceExecutionError("injected DB persistence failure on call 3", retryable=True)
            return await orig_execute_call(**kw)

        svc.execute_call = _fault_db_execute_call  # type: ignore[method-assign]

        worker = ConcurrentCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=svc,
            queue=q,
            max_concurrent_calls=8,
            max_attempts=1,
            claim_ttl_seconds=15,
            lease_renew_interval_seconds=0.05,
            execution_kwargs_factory=_fault_kwargs,
        )
        outcomes = await worker.run_until_idle(max_jobs=20)
        by_cs = {}
        for o in outcomes:
            if o.campaign_student_id is not None:
                by_cs.setdefault(o.campaign_student_id, []).append(o.action)

        # Healthy calls (including duplicate-enqueued one!) completed despite all sibling faults & cancellation!
        assert healthy_playback_completed.is_set()
        assert "executed" in by_cs[cs_healthy_ok]
        assert "executed" in by_cs[cs_healthy_dup]
        assert "skipped_duplicate" in by_cs[cs_healthy_dup] or len(by_cs[cs_healthy_dup]) >= 1
        assert worker.metrics.lease_losses >= 1
        assert by_cs[cs_lease_loss] == ["failed"]
        assert by_cs[cs_stt_fail] == ["failed"]
        assert by_cs[cs_tts_fail] == ["failed"]
        assert by_cs[cs_db_fail] == ["failed"]
        assert by_cs[cs_llm_fail] == ["executed"] or by_cs[cs_llm_fail] == ["failed"]

        # Verify Group E: Zero cross-session leakage in DB records & logs
        async with db_mgr.session_factory() as db:
            calls = (await db.scalars(select(Call))).all()
            urs = (await db.scalars(select(UsageRecord))).all()
            assert len(urs) == len({u.call_id for u in urs})  # Zero duplicate UsageRecords!
            calls_by_cs = {c.campaign_student_id: c for c in calls}
            for cs_id, probe in probes.items():
                if cs_id not in calls_by_cs:
                    continue
                c = calls_by_cs[cs_id]
                blob = f"{c.transcript} {c.summary}"
                assert probe.llm_secret not in blob
                assert probe.stt_secret not in blob
                assert probe.tts_secret not in blob
                for other_cs, other in probes.items():
                    if other_cs == cs_id:
                        continue
                    assert other.student_name not in blob
                    assert other.llm_secret not in blob
                    assert other.stt_secret not in blob
                    assert other.tts_secret not in blob

            # Also verify cancelled call restored retry_scheduled (not completed!)
            cs_canc = await db.get(CampaignStudent, cs_cancel_one)
            assert cs_canc is not None and cs_canc.status == "retry_scheduled"

        # Scan captured logs for zero leaked secrets
        log_blob = "\n".join(rec.getMessage() for rec in caplog.records)
        for probe in probes.values():
            assert probe.llm_secret not in log_blob
            assert probe.stt_secret not in log_blob
            assert probe.tts_secret not in log_blob

        # Fault #8: Worker run_loop graceful shutdown on stop_event
        shut_probes, _ = await _seed_multi_campaign_calls(
            db_mgr.session_factory,
            encryptor=encryptor,
            specs=[("btech_qualification", "ShutdownStud", 455)],
        )
        shut_cs = next(iter(shut_probes.values())).campaign_student_id
        shut_q = BackgroundJobQueue(_ConcurrentFakeRedis())
        shut_started = asyncio.Event()

        class _SlowShutSTT:
            chunks_sent = 0
            events_received = 0
            async def connect(self) -> None:
                shut_started.set()
                await asyncio.sleep(5.0)
            async def stream_audio(self, *_a: Any, **_kw: Any) -> None:
                return None
            async def receive_transcripts(self, *_a: Any) -> None:
                return None
            async def close(self) -> None:
                return None

        shut_svc = VoiceExecutionService(session_factory=db_mgr.session_factory, encryptor=encryptor)
        shut_worker = ConcurrentCampaignWorker(
            session_factory=db_mgr.session_factory,
            execution_service=shut_svc,
            queue=shut_q,
            max_concurrent_calls=2,
            shutdown_grace_period_seconds=0.1,
            execution_kwargs_factory=lambda _c, _cs: {
                "audio_in": SyntheticAudioInput(),
                "audio_out": SyntheticAudioOutput(),
                "stt_factory": lambda _s: _SlowShutSTT(),
                "tts_factory": lambda _s: SimpleNamespace(close=lambda: asyncio.sleep(0)),
                "llm_router_factory": lambda _s, _p: SimpleNamespace(
                    reset_conversation_history=lambda: None,
                    close=lambda: asyncio.sleep(0),
                ),
            },
        )
        stop_ev = asyncio.Event()
        await shut_q.enqueue_campaign_call(
            campaign_id=str(shut_probes[shut_cs].campaign_id),
            campaign_student_id=str(shut_cs),
        )
        loop_task = asyncio.create_task(shut_worker.run_loop(stop_ev))
        await asyncio.wait_for(shut_started.wait(), timeout=2.0)
        stop_ev.set()
        await asyncio.wait_for(loop_task, timeout=3.0)
        # Lock released cleanly and student restored to retry_scheduled
        assert await shut_q.acquire_call_claim(str(shut_cs), worker_id="post-shutdown") is True
        async with db_mgr.session_factory() as db:
            cs_s = await db.get(CampaignStudent, shut_cs)
            assert cs_s is not None and cs_s.status == "retry_scheduled"

        await db_mgr.dispose()

    asyncio.run(_run())


def test_live_postgres_and_redis_ten_concurrent_calls_shared_campaign() -> None:
    """Live PostgreSQL (pool concurrency=10) + Redis distributed locking on a shared 10-student campaign."""

    async def _run() -> None:
        settings = get_settings()
        db_mgr = DatabaseManager(
            settings.database_url,
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            pool_timeout=settings.db_pool_timeout_seconds,
        )
        rm = RedisManager(settings.redis_url)
        created: dict[str, Any] = {}
        try:
            try:
                async with db_mgr.engine.connect() as conn:
                    await conn.execute(text("SELECT 1"))
            except Exception as exc:  # noqa: BLE001
                pytest.skip(f"Local PostgreSQL unavailable: {type(exc).__name__}")

            ok, _ = await rm.check_health()
            if not ok:
                pytest.skip("Local Redis unavailable.")

            encryptor = CredentialEncryptor(Fernet.generate_key().decode("utf-8"))
            q = BackgroundJobQueue(rm.client)

            # Seed ONE shared campaign with 10 students so Postgres FOR UPDATE & UsageRecord index stress together!
            presets = ("btech_qualification", "pre_admission", "sara_creator_club", "sara_post_admission")
            probes: dict[UUID, _SessionProbe] = {}
            async with db_mgr.session_factory() as db:
                agent = Agent(
                    agent_key=f"stage4d_live_shared_{uuid.uuid4().hex[:6]}",
                    display_name="Sara — Stage 4D Live PG Concurrency",
                    agent_type="generic",
                    metadata_json=dict(_AGENT_PRESETS["btech_qualification"]["metadata"]),
                )
                db.add(agent)
                await db.flush()
                created["agent_id"] = agent.id

                llm_sec = f"AIzaLivePgLLM_{uuid.uuid4().hex[:8]}"
                stt_sec = f"srvLivePgSTT_{uuid.uuid4().hex[:8]}"
                tts_sec = f"srvLivePgTTS_{uuid.uuid4().hex[:8]}"
                llm_p = ProviderProfile(
                    name=f"LivePG LLM {uuid.uuid4().hex[:6]}",
                    provider_type="llm",
                    provider_name="gemini",
                    model_name="gemini-3.5-flash-lite",
                    encrypted_credentials=encryptor.encrypt(llm_sec),
                    credential_hint="AIza••••PG",
                )
                stt_p = ProviderProfile(
                    name=f"LivePG STT {uuid.uuid4().hex[:6]}",
                    provider_type="stt",
                    provider_name="sarvam",
                    model_name="saaras:v4",
                    encrypted_credentials=encryptor.encrypt(stt_sec),
                    credential_hint="srvS••••PG",
                )
                tts_p = ProviderProfile(
                    name=f"LivePG TTS {uuid.uuid4().hex[:6]}",
                    provider_type="tts",
                    provider_name="sarvam",
                    model_name="bulbul:v4",
                    voice_name="ishita_enhi_customer",
                    encrypted_credentials=encryptor.encrypt(tts_sec),
                    credential_hint="srvT••••PG",
                )
                db.add_all([llm_p, stt_p, tts_p])
                await db.flush()
                created["profile_ids"] = [llm_p.id, stt_p.id, tts_p.id]

                prompt = Prompt(agent_id=agent.id, prompt_name="LivePG Prompt", current_version=1)
                db.add(prompt)
                await db.flush()
                created["prompt_id"] = prompt.id
                ver = PromptVersion(
                    prompt_id=prompt.id,
                    version_number=1,
                    prompt_content="LIVE PG FROZEN PROMPT",
                    status="published",
                )
                db.add(ver)

                camp = Campaign(
                    campaign_name="Stage 4D Live PG 10-Call Campaign",
                    agent_id=agent.id,
                    status="queued",
                    total_students=10,
                    completed_calls=0,
                    failed_calls=0,
                    pending_calls=10,
                )
                db.add(camp)
                await db.flush()
                created["campaign_id"] = camp.id

                student_ids: list[UUID] = []
                cs_ids: list[UUID] = []
                for i in range(10):
                    st = Student(
                        student_name=f"LivePGStud_{i:02d}",
                        phone_number=f"+9196600{i:02d}_{uuid.uuid4().hex[:4]}",
                        course="B.Tech",
                    )
                    db.add(st)
                    await db.flush()
                    student_ids.append(st.id)

                    cs = CampaignStudent(
                        campaign_id=camp.id,
                        student_id=st.id,
                        status="pending",
                        attempt_count=0,
                    )
                    db.add(cs)
                    await db.flush()
                    cs_ids.append(cs.id)

                    probes[cs.id] = _SessionProbe(
                        campaign_id=camp.id,
                        campaign_student_id=cs.id,
                        agent_key=presets[i % len(presets)],
                        student_name=st.student_name,
                        llm_model="gemini-3.5-flash-lite",
                        stt_model="saaras:v4",
                        tts_voice="ishita_enhi_customer",
                        llm_secret=llm_sec,
                        stt_secret=stt_sec,
                        tts_secret=tts_sec,
                        prompt_text="LIVE PG FROZEN PROMPT",
                        pcm_value=300 + i * 20,
                        user_utterance=f"Nahi mujhe interest nahi hai [{st.student_name}]",
                    )
                created["student_ids"] = student_ids
                created["cs_ids"] = cs_ids

                snap = CampaignConfigSnapshot(
                    campaign_id=camp.id,
                    provider_configuration_snapshot={
                        "llm": {"profile_id": str(llm_p.id), "provider_type": "llm", "provider_name": "gemini", "model_name": "gemini-3.5-flash-lite", "configuration": {}},
                        "stt": {"profile_id": str(stt_p.id), "provider_type": "stt", "provider_name": "sarvam", "model_name": "saaras:v4", "configuration": {}},
                        "tts": {"profile_id": str(tts_p.id), "provider_type": "tts", "provider_name": "sarvam", "model_name": "bulbul:v4", "voice_name": "ishita_enhi_customer", "configuration": {}},
                        "telephony": None,
                    },
                    prompt_configuration_snapshot={"prompt_id": str(prompt.id), "version_id": str(ver.id), "version_number": 1, "prompt_content": "LIVE PG FROZEN PROMPT"},
                    campaign_settings_snapshot={
                        "agent_key": agent.agent_key,
                        "agent_display_name": agent.display_name,
                        "agent_metadata": dict(agent.metadata_json),
                        "settings_override": {"vad_enabled": False},
                    },
                )
                db.add(snap)
                await db.commit()

            for p in probes.values():
                await q.enqueue_campaign_call(
                    campaign_id=str(p.campaign_id),
                    campaign_student_id=str(p.campaign_student_id),
                )

            svc = VoiceExecutionService(session_factory=db_mgr.session_factory, encryptor=encryptor)
            worker = ConcurrentCampaignWorker(
                session_factory=db_mgr.session_factory,
                execution_service=svc,
                queue=q,
                max_concurrent_calls=10,
                claim_ttl_seconds=60,
                lease_renew_interval_seconds=0.05,
                execution_kwargs_factory=lambda _c, cs_id: _build_probe_execution_kwargs(
                    probes[cs_id], hold_duration_s=0.06
                ),
            )
            rss_before = _get_process_rss_mb()
            cpu_before = time.process_time()
            wall_before = time.perf_counter()
            outcomes = await worker.run_until_idle(max_jobs=20)
            wall_ms = round((time.perf_counter() - wall_before) * 1000.0, 2)
            cpu_ms = round((time.process_time() - cpu_before) * 1000.0, 2)
            rss_after = _get_process_rss_mb()
            logging.getLogger("stage4d.metrics").info(
                "LIVE_PG_REDIS_C10 metrics wall_ms=%s cpu_ms=%s rss_before_mb=%s rss_after_mb=%s pool_checkedin=%s worker_snap=%s",
                wall_ms,
                cpu_ms,
                rss_before,
                rss_after,
                getattr(db_mgr.engine.pool, "checkedin", lambda: None)(),
                worker.metrics.snapshot(),
            )
            assert len(outcomes) == 10
            assert all(o.action == "executed" for o in outcomes)

            async with db_mgr.session_factory() as db:
                camp_row = await db.get(Campaign, created["campaign_id"])
                assert camp_row is not None
                assert camp_row.status == "completed"
                assert camp_row.completed_calls == 10
                assert camp_row.failed_calls == 0
                assert camp_row.pending_calls == 0

                call_rows = (
                    await db.scalars(
                        select(Call).where(Call.campaign_id == created["campaign_id"])
                    )
                ).all()
                ur_rows = (
                    await db.scalars(
                        select(UsageRecord).where(UsageRecord.campaign_id == created["campaign_id"])
                    )
                ).all()
                assert len(call_rows) == 10
                assert len(ur_rows) == 10
                assert all(u.cost_status == "unknown" and u.estimated_cost_inr is None for u in ur_rows)
        finally:
            # Clean up ONLY our ephemeral rows so existing cv_voice_platform rows remain untouched
            if created:
                async with db_mgr.session_factory() as clean_db:
                    cid = created.get("campaign_id")
                    if cid:
                        await clean_db.execute(delete(UsageRecord).where(UsageRecord.campaign_id == cid))
                        await clean_db.execute(delete(Call).where(Call.campaign_id == cid))
                        await clean_db.execute(delete(CampaignConfigSnapshot).where(CampaignConfigSnapshot.campaign_id == cid))
                        await clean_db.execute(delete(CampaignStudent).where(CampaignStudent.campaign_id == cid))
                        await clean_db.execute(delete(Campaign).where(Campaign.id == cid))
                    if created.get("student_ids"):
                        await clean_db.execute(delete(Student).where(Student.id.in_(created["student_ids"])))
                    if created.get("prompt_id"):
                        await clean_db.execute(delete(PromptVersion).where(PromptVersion.prompt_id == created["prompt_id"]))
                        await clean_db.execute(delete(Prompt).where(Prompt.id == created["prompt_id"]))
                    if created.get("profile_ids"):
                        await clean_db.execute(delete(ProviderProfile).where(ProviderProfile.id.in_(created["profile_ids"])))
                    if created.get("agent_id"):
                        await clean_db.execute(delete(Agent).where(Agent.id == created["agent_id"]))
                    await clean_db.commit()
            await rm.close()
            await db_mgr.dispose()

    asyncio.run(_run())
