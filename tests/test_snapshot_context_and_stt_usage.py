"""Stage 4B offline tests: SnapshotContextBuilder, credential isolation, and STT usage tracking."""

from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from cryptography.fernet import Fernet

from audio.speaker import PlaybackResult
from config.settings import Settings
from llm import LLMRouterResult, build_primary_llm_provider
from runtime import (
    CallSessionContext,
    CascadeCallRunner,
    LocalDesktopCallEventSink,
    SnapshotConfigurationError,
    build_call_session_context_from_snapshot,
)
from services.gnani_prisma_stt import GnaniPrismaSTT
from services.sarvam_stt import SarvamAuthenticationError, SarvamSTT, TranscriptEvent
from services.sarvam_tts import SarvamTTS, TTSResult
from services.stt_factory import build_stt_provider
from services.tts_factory import build_tts_provider
from storage import SQLiteCallStorage


def _sample_snapshots(*, include_telephony: bool = True) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    providers = {
        "llm": {
            "profile_id": "11111111-1111-1111-1111-111111111111",
            "name": "Snapshot Gemini",
            "provider_type": "llm",
            "provider_name": "gemini",
            "model_name": "gemini-snapshot-v1",
            "voice_name": None,
            "configuration": {"timeout_seconds": 33, "first_token_timeout_seconds": 5.5},
            "credential_hint": "AIza••••99",
        },
        "stt": {
            "profile_id": "22222222-2222-2222-2222-222222222222",
            "name": "Snapshot Sarvam STT",
            "provider_type": "stt",
            "provider_name": "sarvam",
            "model_name": "saaras:v4-snap",
            "voice_name": None,
            "configuration": {"language": "hi-IN", "mode": "codemix", "endpointing": "vad"},
            "credential_hint": "srv-••••11",
        },
        "tts": {
            "profile_id": "33333333-3333-3333-3333-333333333333",
            "name": "Snapshot Sarvam TTS",
            "provider_type": "tts",
            "provider_name": "sarvam",
            "model_name": "bulbul:v4-snap",
            "voice_name": "ishita_enhi_customer",
            "configuration": {"language_mode": "hi-IN", "pace": 1.05},
            "credential_hint": "srv-••••22",
        },
        "telephony": (
            {
                "profile_id": "44444444-4444-4444-4444-444444444444",
                "name": "Exotel Snapshot",
                "provider_type": "telephony",
                "provider_name": "exotel",
                "model_name": "voice-bot-ws-v1",
                "voice_name": None,
                "configuration": {"caller_id": "+911100001111", "integrated": False},
                "credential_hint": "exo-••••88",
            }
            if include_telephony
            else None
        ),
    }
    prompt = {
        "prompt_id": "55555555-5555-5555-5555-555555555555",
        "prompt_name": "Frozen Campaign Prompt v2",
        "prompt_category": "System Prompt",
        "version_id": "66666666-6666-6666-6666-666666666666",
        "version_number": 2,
        "is_campaign_override": False,
        "prompt_content": "You are Snapshot Sara v2. Never use global prompts.",
    }
    campaign = {
        "agent_key": "btech_qualification",
        "agent_display_name": "Sara — B.Tech Qualification",
        "agent_metadata": {
            "agent_name": "Sara",
            "mode_label": "Sara — B.Tech Qualification",
            "role_adapter": "generic",
            "require_identity_verification": False,
            "context_fields": ["student_name"],
            "close_on": ["wrong_person"],
        },
        "settings_override": {
            "silence_timeout_seconds": 18.0,
            "vad_enabled": False,
            "sarvam_api_key": "INJECTED-SPOOF-ATTEMPT",
        },
    }
    return providers, prompt, campaign


def test_snapshot_builder_resolves_exact_config_without_env_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Snapshot context uses encrypted/decrypted snapshot keys & ignores mutated globals."""
    providers, prompt, campaign = _sample_snapshots(include_telephony=True)
    fernet_key = Fernet.generate_key().decode("utf-8")
    f = Fernet(fernet_key.encode("utf-8"))

    # Global process env + global base Settings hold completely different keys/models
    monkeypatch.setenv("GEMINI_API_KEY", "GLOBAL-GEMINI-KEY-SHOULD-NOT-BE-USED")
    monkeypatch.setenv("SARVAM_API_KEY", "GLOBAL-SARVAM-KEY-SHOULD-NOT-BE-USED")
    env_before = dict(os.environ)

    global_base = Settings(
        sarvam_api_key="GLOBAL-SARVAM-BASE-KEY",
        gemini_api_key="GLOBAL-GEMINI-BASE-KEY",
        openai_api_key="GLOBAL-OPENAI-BASE-KEY",
        primary_llm_provider="openai",
        primary_llm_model="gpt-global-model",
        stt_provider_id="gnani",
        tts_provider_id="gnani",
        fallback_llm_enabled=True,
        fallback_llm_api_key="GLOBAL-FALLBACK-KEY",
        log_dir=tmp_path,
    )

    llm_secret = "AIzaSnapshotGeminiSecretKey_001"
    stt_secret = "srv-snapshot-stt-secret-002"
    tts_secret = "srv-snapshot-tts-secret-003"
    tel_secret = "exo-snapshot-tel-secret-004"

    ctx = build_call_session_context_from_snapshot(
        session_id="sess-snap-1",
        provider_configuration_snapshot=providers,
        prompt_configuration_snapshot=prompt,
        campaign_settings_snapshot=campaign,
        encrypted_credentials={
            "llm": f.encrypt(llm_secret.encode("utf-8")).decode("utf-8"),
            "stt": f.encrypt(stt_secret.encode("utf-8")).decode("utf-8"),
            "tts": f.encrypt(tts_secret.encode("utf-8")).decode("utf-8"),
            "telephony": f.encrypt(tel_secret.encode("utf-8")).decode("utf-8"),
        },
        encryption_key=fernet_key,
        campaign_id="77777777-7777-7777-7777-777777777777",
        call_id="88888888-8888-8888-8888-888888888888",
        student_data={"student_name": "Vikram Patel"},
        base_settings=global_base,
    )

    # Process environment was NEVER mutated
    assert dict(os.environ) == env_before

    # Exact snapshot providers, models, voices, overrides resolved
    assert ctx.agent_id == "btech_qualification"
    assert ctx.prompt_text == "You are Snapshot Sara v2. Never use global prompts."
    assert ctx.campaign_id == "77777777-7777-7777-7777-777777777777"
    assert ctx.call_id == "88888888-8888-8888-8888-888888888888"
    assert ctx.settings.primary_llm_provider == "gemini"
    assert ctx.settings.primary_llm_model == "gemini-snapshot-v1"
    assert ctx.settings.gemini_model == "gemini-snapshot-v1"
    assert ctx.settings.resolved_primary_llm_api_key() == llm_secret
    assert ctx.settings.stt_provider_id == "sarvam"
    assert ctx.settings.sarvam_stt_model == "saaras:v4-snap"
    assert ctx.settings.resolved_stt_api_key() == stt_secret
    assert ctx.settings.tts_provider_id == "sarvam"
    assert ctx.settings.sarvam_tts_model == "bulbul:v4-snap"
    assert ctx.settings.sarvam_tts_speaker == "ishita_enhi_customer"
    assert ctx.settings.resolved_tts_api_key() == tts_secret
    assert ctx.settings.sarvam_api_key == ""  # global fallback cleared; settings_override spoof ignored
    assert ctx.settings.openai_api_key == ""
    assert ctx.settings.fallback_llm_enabled is False
    assert ctx.settings.silence_timeout_seconds == 18.0
    assert ctx.settings.vad_enabled is False
    assert ctx.runtime_metadata["telephony_config"]["provider_name"] == "exotel"
    assert ctx.runtime_metadata["student_name"] == "Vikram Patel"

    # Secrets must never appear in repr(ctx) or runtime_metadata
    ctx_repr = repr(ctx)
    meta_str = str(dict(ctx.runtime_metadata))
    for secret in (llm_secret, stt_secret, tts_secret, tel_secret):
        assert secret not in ctx_repr
        assert secret not in meta_str

    # SarvamSTT and SarvamTTS construct using the independent resolved keys!
    captured_stt_keys: list[str] = []
    captured_tts_keys: list[str] = []
    _tts = SarvamTTS(
        ctx.settings,
        client_factory=lambda k: (captured_tts_keys.append(k) or SimpleNamespace()),
    )
    _stt = SarvamSTT(
        ctx.settings,
        client_factory=lambda k: (captured_stt_keys.append(k) or SimpleNamespace()),
    )
    # Trigger SarvamSTT.connect key check via _client_factory up to connect enter
    assert _tts is not None
    assert captured_tts_keys == [tts_secret]


def test_snapshot_builder_fails_closed_on_missing_or_corrupt_data(tmp_path: Path) -> None:
    """Missing provider, prompt, agent, key, or invalid Fernet token raises SnapshotConfigurationError."""
    providers, prompt, campaign = _sample_snapshots(include_telephony=False)
    valid_key = Fernet.generate_key().decode("utf-8")
    wrong_key = Fernet.generate_key().decode("utf-8")
    secret = "SecretShouldNeverLeakInException999"
    enc_tok = Fernet(valid_key.encode("utf-8")).encrypt(secret.encode("utf-8")).decode("utf-8")

    # 1. Missing STT entry -> fails closed even if global env/base settings has Sarvam
    bad_providers = {**providers, "stt": None}
    with pytest.raises(SnapshotConfigurationError):
        build_call_session_context_from_snapshot(
            session_id="s-1",
            provider_configuration_snapshot=bad_providers,
            prompt_configuration_snapshot=prompt,
            campaign_settings_snapshot=campaign,
            decrypted_credentials={"llm": "k1", "stt": "k2", "tts": "k3"},
            base_settings=Settings(sarvam_api_key="SHOULD-NOT-FALLBACK", log_dir=tmp_path),
        )

    # 2. Missing prompt content -> fails closed
    with pytest.raises(SnapshotConfigurationError):
        build_call_session_context_from_snapshot(
            session_id="s-2",
            provider_configuration_snapshot=providers,
            prompt_configuration_snapshot={**prompt, "prompt_content": "   "},
            campaign_settings_snapshot=campaign,
            decrypted_credentials={"llm": "k1", "stt": "k2", "tts": "k3"},
        )

    # 3. Missing STT decrypted credential -> fails closed
    with pytest.raises(SnapshotConfigurationError):
        build_call_session_context_from_snapshot(
            session_id="s-3",
            provider_configuration_snapshot=providers,
            prompt_configuration_snapshot=prompt,
            campaign_settings_snapshot=campaign,
            decrypted_credentials={"llm": "k1", "stt": "", "tts": "k3"},
            base_settings=Settings(sarvam_api_key="SHOULD-NOT-FALLBACK", log_dir=tmp_path),
        )

    # 4. Wrong Fernet encryption key -> fails closed and never leaks key or token
    with pytest.raises(SnapshotConfigurationError) as exc_info:
        build_call_session_context_from_snapshot(
            session_id="s-4",
            provider_configuration_snapshot=providers,
            prompt_configuration_snapshot=prompt,
            campaign_settings_snapshot=campaign,
            encrypted_credentials={"llm": enc_tok, "stt": enc_tok, "tts": enc_tok},
            encryption_key=wrong_key,
        )
    assert wrong_key not in str(exc_info.value)
    assert secret not in str(exc_info.value)
    assert enc_tok not in str(exc_info.value)


def test_multiple_snapshot_contexts_build_independent_providers_simultaneously(
    tmp_path: Path,
) -> None:
    """Two simultaneous snapshot contexts resolve independent LLM/STT/TTS without cross-talk."""
    p_a, pr_a, c_a = _sample_snapshots()
    p_b, pr_b, c_b = _sample_snapshots()
    p_b["llm"] = {
        "profile_id": "aaaa",
        "name": "OpenAI Campaign B",
        "provider_type": "llm",
        "provider_name": "openai",
        "model_name": "gpt-4o-mini-snap-b",
        "voice_name": None,
        "configuration": {"timeout_seconds": 25},
        "credential_hint": "sk-••••b",
    }
    p_b["stt"] = {
        "profile_id": "bbbb",
        "name": "Gnani STT B",
        "provider_type": "stt",
        "provider_name": "gnani",
        "model_name": "prisma-v3.0-b",
        "voice_name": None,
        "configuration": {"language": "en-IN"},
        "credential_hint": "gn-••••b",
    }
    p_b["tts"] = {
        "profile_id": "cccc",
        "name": "Gnani TTS B",
        "provider_type": "tts",
        "provider_name": "gnani",
        "model_name": "timbre-v3.0-b",
        "voice_name": "Meera",
        "configuration": {"transport": "sse"},
        "credential_hint": "gn-••••b",
    }
    pr_b["prompt_content"] = "Campaign B distinct prompt"

    base = Settings(log_dir=tmp_path)
    ctx_a = build_call_session_context_from_snapshot(
        session_id="sess-a",
        provider_configuration_snapshot=p_a,
        prompt_configuration_snapshot=pr_a,
        campaign_settings_snapshot=c_a,
        decrypted_credentials={"llm": "AIzaKeyAlpha", "stt": "srv-stt-a", "tts": "srv-tts-a"},
        base_settings=base,
    )
    ctx_b = build_call_session_context_from_snapshot(
        session_id="sess-b",
        provider_configuration_snapshot=p_b,
        prompt_configuration_snapshot=pr_b,
        campaign_settings_snapshot=c_b,
        decrypted_credentials={"llm": "sk-KeyBeta", "stt": "gnani-stt-b", "tts": "gnani-tts-b"},
        base_settings=base,
    )

    llm_a = build_primary_llm_provider(ctx_a.settings, system_prompt=ctx_a.prompt_text)
    llm_b = build_primary_llm_provider(ctx_b.settings, system_prompt=ctx_b.prompt_text)
    stt_a = build_stt_provider(ctx_a.settings)
    stt_b = build_stt_provider(ctx_b.settings)
    tts_a = build_tts_provider(ctx_a.settings)
    tts_b = build_tts_provider(ctx_b.settings)

    assert llm_a.provider_name == "gemini" and llm_a.model_name == "gemini-snapshot-v1"
    assert llm_b.provider_name == "openai" and llm_b.model_name == "gpt-4o-mini-snap-b"
    assert isinstance(stt_a, SarvamSTT)
    assert isinstance(stt_b, GnaniPrismaSTT)
    assert isinstance(tts_a, SarvamTTS)
    assert tts_b.__class__.__name__ == "GnaniTimbreTTS"
    assert ctx_a.prompt_text != ctx_b.prompt_text


class _HeadlessAudioIn:
    def __init__(self) -> None:
        self._active = True
        self.queue: asyncio.Queue[bytes | None] | None = None

    def start(self, _loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
        self.queue = asyncio.Queue(maxsize=32)
        return self.queue

    def stop(self) -> None:
        self._active = False
        if self.queue is not None:
            try:
                self.queue.put_nowait(None)
            except asyncio.QueueFull:
                pass

    def close(self) -> None:
        self.stop()

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def stream_error(self) -> str | None:
        return None

    @property
    def device_name(self) -> str:
        return "HeadlessIn"


class _HeadlessAudioOut:
    def __init__(self) -> None:
        self._playing = False
        self.playback_started = asyncio.Event()

    async def play_audio(
        self,
        samples: Any,
        sample_rate: int,
        channels: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        del samples, sample_rate, channels, turn_id, should_continue
        self._playing = True
        self.playback_started.set()
        await asyncio.sleep(0.01)
        self._playing = False
        return PlaybackResult(duration_seconds=0.05, interrupted=False, underflow_count=0)

    async def play(
        self,
        samples: Any,
        sample_rate: int,
        channels: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        return await self.play_audio(
            samples, sample_rate, channels, turn_id=turn_id, should_continue=should_continue
        )

    async def play_stream(
        self,
        chunks: AsyncIterator[Any],
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        del turn_id, should_continue
        async for _ in chunks:
            pass
        self.playback_started.set()
        return PlaybackResult(duration_seconds=0.05, interrupted=False, underflow_count=0)

    def stop(self) -> None:
        self._playing = False

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def current_playback_rms(self) -> float:
        return 0.0


class _DummyLLMRouter:
    def __init__(self) -> None:
        self.last_turn_telemetry = {
            "provider": "gemini",
            "model": "gemini-snapshot-v1",
            "used_fallback": False,
            "usage": {"input_tokens": 5, "output_tokens": 4, "total_tokens": 9},
            "timing": None,
        }

    def reset_conversation_history(self) -> None:
        return None

    async def generate_reply_result(self, user_text: str, **_kw: Any) -> LLMRouterResult:
        return LLMRouterResult(
            text=f"Noted: {user_text}",
            provider="gemini",
            model="gemini-snapshot-v1",
            latency_seconds=0.01,
            used_fallback=False,
        )

    async def close(self) -> None:
        return None


class _DummyTTS:
    async def synthesize(self, _text: str, **_kw: Any) -> TTSResult:
        return TTSResult(
            samples=np.full(160, 200, dtype=np.int16),
            sample_rate=16000,
            channels=1,
            language_code="en-IN",
            duration_seconds=0.02,
        )

    async def close(self) -> None:
        return None


def test_stt_usage_tracked_and_persisted_idempotently_in_sqlite(tmp_path: Path) -> None:
    """Real SarvamSTT metrics flow through CascadeCallRunner into SQLite usage_records without duplicates or secret leaks."""

    async def _run() -> None:
        providers, prompt, campaign = _sample_snapshots(include_telephony=False)
        campaign["settings_override"] = {"vad_enabled": False}
        stt_secret = "srv-secret-stt-key-999"
        ctx = build_call_session_context_from_snapshot(
            session_id="sess-stt-ok",
            provider_configuration_snapshot=providers,
            prompt_configuration_snapshot=prompt,
            campaign_settings_snapshot=campaign,
            decrypted_credentials={"llm": "AIzaLlmOk999", "stt": stt_secret, "tts": "srv-tts-999"},
            campaign_id="camp-uuid-1",
            call_id="call-uuid-1",
            base_settings=Settings(log_dir=tmp_path, vad_enabled=False, audio_chunk_duration_ms=100),
        )

        audio_in = _HeadlessAudioIn()
        audio_out = _HeadlessAudioOut()

        class _FakeSocket:
            def __init__(self) -> None:
                self.sent_audio: list[Any] = []
                self.closed_end = False

            async def send_realtime_audio_input(self, msg: Any) -> None:
                self.sent_audio.append(msg)

            async def send_realtime_end(self, _msg: Any) -> None:
                self.closed_end = True

            def __aiter__(self) -> AsyncIterator[Any]:
                return self._gen()

            async def _gen(self) -> AsyncIterator[Any]:
                yield {"event": "session.begin", "request_id": "req-sarvam-001"}
                # Push 2 PCM chunks (1600 samples each = 0.20s @ 16kHz mono 16-bit)
                assert audio_in.queue is not None
                pcm = np.full(1600, 500, dtype="<i2").tobytes()
                await audio_in.queue.put(pcm)
                await audio_in.queue.put(pcm)
                yield {"event": "transcript.final", "text": "Hello Sara", "utterance_idx": 0}
                await asyncio.wait_for(audio_out.playback_started.wait(), timeout=2.0)
                yield {
                    "event": "session.end",
                    "request_id": "req-sarvam-001",
                    "audio_duration_s": 0.42,
                    "total_utterances": 1,
                }
                await asyncio.sleep(0.05)
                audio_in.stop()
                raise asyncio.CancelledError

        fake_socket = _FakeSocket()

        class _FakeCtxMgr:
            async def __aenter__(self) -> _FakeSocket:
                return fake_socket

            async def __aexit__(self, *_a: Any) -> None:
                return None

        used_api_keys: list[str] = []

        def _client_factory(api_key: str) -> Any:
            used_api_keys.append(api_key)
            return SimpleNamespace(
                speech_to_text_realtime_streaming=SimpleNamespace(
                    connect=lambda **_kw: _FakeCtxMgr()
                )
            )

        real_stt = SarvamSTT(ctx.settings, client_factory=_client_factory)
        db_path = tmp_path / "usage.db"
        storage = SQLiteCallStorage(db_path=db_path, secrets_to_redact=ctx.secrets_to_redact)
        sink = LocalDesktopCallEventSink(
            storage=storage,
            settings=ctx.settings,
            logger=logging.getLogger("test_stt_usage"),
            secrets_to_redact=ctx.secrets_to_redact,
        )

        runner = CascadeCallRunner(
            ctx,
            audio_in=audio_in,
            audio_out=audio_out,
            event_sink=sink,
            logger=logging.getLogger("test_stt_usage"),
            llm_router=_DummyLLMRouter(),  # type: ignore[arg-type]
            stt_client=real_stt,
            tts_client=_DummyTTS(),
            show_terminal_output=False,
        )
        rc = await runner.run()
        assert rc == 0
        assert used_api_keys == [stt_secret]

        # Re-open SQLite and verify persisted STT usage row
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute("SELECT * FROM usage_records").fetchall()]
        conn.close()

        assert len(rows) == 1
        row = rows[0]
        assert row["session_id"] == "sess-stt-ok"
        assert row["call_id"] == "call-uuid-1"
        assert row["campaign_id"] == "camp-uuid-1"
        assert row["provider_profile_id"] == "22222222-2222-2222-2222-222222222222"
        assert row["provider_name"] == "sarvam"
        assert row["model_name"] == "saaras:v4-snap"
        assert row["usage_unit"] == "seconds"
        assert row["audio_duration_available"] == 1
        assert row["audio_duration_source"] == "provider_reported"
        assert row["audio_duration_seconds"] == pytest.approx(0.42)
        assert row["transcription_requests"] == 1
        assert row["successful_requests"] == 1
        assert row["failed_requests"] == 0
        assert row["provider_reported_utterances"] == 1
        assert row["cost_status"] == "unknown"
        assert row["estimated_cost_inr"] is None
        assert stt_secret not in str(row)

        # Duplicate finalization check on fresh DB handle
        verify_db = SQLiteCallStorage(db_path=db_path)
        await verify_db.initialize()
        dup_res = await verify_db.record_stt_usage(
            session_id="sess-stt-ok",
            stt_usage={"provider_name": "sarvam", "model_name": "saaras:v4-snap"},
        )
        assert dup_res.ok is True
        assert dup_res.deduplicated is True
        recs = await verify_db.get_usage_records(session_id="sess-stt-ok")
        assert len(recs) == 1
        await verify_db.close()

    asyncio.run(_run())


def test_sqlite_cost_statuses_and_historical_migration(tmp_path: Path) -> None:
    """SQLite records unknown/known_zero/calculated cleanly and migrates legacy zero rows safely."""

    async def _run() -> None:
        # 1. Verify legacy pre-4B.1 database migration preserves rows without marking zero as free
        legacy_db = tmp_path / "legacy.db"
        conn = sqlite3.connect(str(legacy_db))
        conn.executescript(
            """
            CREATE TABLE call_sessions (
                session_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT NULL,
                duration_seconds REAL NULL,
                mode TEXT NOT NULL,
                student_id TEXT NULL,
                student_name TEXT NULL,
                identity_verified INTEGER NOT NULL DEFAULT 0,
                wrong_person_detected INTEGER NOT NULL DEFAULT 0,
                final_stage TEXT NULL,
                session_outcome TEXT NOT NULL DEFAULT 'in_progress',
                completed_normally INTEGER NOT NULL DEFAULT 0,
                workflow_progress_json TEXT NULL,
                conversation_summary TEXT NULL,
                error_message TEXT NULL
            );
            CREATE TABLE transcript_messages (
                message_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                turn_number INTEGER NOT NULL,
                speaker TEXT NOT NULL,
                message_text TEXT NOT NULL,
                workflow_stage TEXT NULL,
                response_source TEXT NULL,
                interrupted INTEGER NOT NULL DEFAULT 0,
                privacy_blocked INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE usage_records (
                record_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES call_sessions(session_id) ON DELETE CASCADE,
                call_id TEXT NULL,
                campaign_id TEXT NULL,
                provider_profile_id TEXT NULL,
                service_type TEXT NOT NULL,
                provider_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                usage_quantity REAL NULL,
                usage_unit TEXT NOT NULL,
                audio_duration_seconds REAL NULL,
                audio_duration_available INTEGER NOT NULL DEFAULT 0,
                audio_duration_source TEXT NOT NULL DEFAULT 'unavailable',
                transcription_requests INTEGER NOT NULL DEFAULT 0,
                successful_requests INTEGER NOT NULL DEFAULT 0,
                failed_requests INTEGER NOT NULL DEFAULT 0,
                audio_bytes_sent INTEGER NOT NULL DEFAULT 0,
                chunks_sent INTEGER NOT NULL DEFAULT 0,
                provider_reported_utterances INTEGER NULL,
                estimated_cost_inr REAL NOT NULL DEFAULT 0,
                metadata_json TEXT NULL,
                usage_timestamp TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(session_id, service_type)
            );
            INSERT INTO call_sessions (session_id, started_at, mode) VALUES ('leg-zero', '2026-01-01T00:00:00Z', 'general');
            INSERT INTO call_sessions (session_id, started_at, mode) VALUES ('leg-pos', '2026-01-01T00:00:00Z', 'general');
            INSERT INTO usage_records (
                record_id, session_id, service_type, provider_name, model_name,
                usage_quantity, usage_unit, estimated_cost_inr, usage_timestamp, created_at
            ) VALUES ('r-zero', 'leg-zero', 'stt', 'sarvam', 'saaras:v4', 10.0, 'seconds', 0.0, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            INSERT INTO usage_records (
                record_id, session_id, service_type, provider_name, model_name,
                usage_quantity, usage_unit, estimated_cost_inr, usage_timestamp, created_at
            ) VALUES ('r-pos', 'leg-pos', 'stt', 'sarvam', 'saaras:v4', 20.0, 'seconds', 12.5, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            """
        )
        conn.commit()
        conn.close()

        storage = SQLiteCallStorage(db_path=legacy_db)
        init_res = await storage.initialize()
        assert init_res.ok is True

        r_zero = await storage.get_usage_records(session_id="leg-zero")
        assert len(r_zero) == 1
        assert r_zero[0]["cost_status"] == "unknown"
        assert r_zero[0]["estimated_cost_inr"] is None

        r_pos = await storage.get_usage_records(session_id="leg-pos")
        assert len(r_pos) == 1
        assert r_pos[0]["cost_status"] == "calculated"
        assert r_pos[0]["estimated_cost_inr"] == pytest.approx(12.5)

        # 2. Verify known_zero, calculated, and unknown semantics on new rows
        await storage.start_session(session_id="s-free", mode="general")
        await storage.start_session(session_id="s-calc", mode="general")
        await storage.start_session(session_id="s-unk", mode="general")

        await storage.record_stt_usage(
            session_id="s-free",
            stt_usage={
                "provider_name": "sarvam",
                "model_name": "saaras:v4",
                "verified_zero_cost": True,
            },
        )
        await storage.record_stt_usage(
            session_id="s-calc",
            stt_usage={
                "provider_name": "sarvam",
                "model_name": "saaras:v4",
                "audio_duration_seconds": 30.0,
                "audio_duration_available": True,
                "rate_per_minute_inr": 1.2,
            },
        )
        await storage.record_stt_usage(
            session_id="s-unk",
            stt_usage={"provider_name": "sarvam", "model_name": "saaras:v4"},
        )

        rec_free = (await storage.get_usage_records(session_id="s-free"))[0]
        rec_calc = (await storage.get_usage_records(session_id="s-calc"))[0]
        rec_unk = (await storage.get_usage_records(session_id="s-unk"))[0]
        assert rec_free["cost_status"] == "known_zero" and rec_free["estimated_cost_inr"] == 0.0
        assert rec_calc["cost_status"] == "calculated" and rec_calc["estimated_cost_inr"] == pytest.approx(0.6)
        assert rec_unk["cost_status"] == "unknown" and rec_unk["estimated_cost_inr"] is None

        await storage.close()

    asyncio.run(_run())


def test_stt_failure_records_unavailable_duration_and_does_not_crash(tmp_path: Path) -> None:
    """Failed STT connection records failed_requests>=1, unavailable duration, and never invents time."""

    async def _run() -> None:
        providers, prompt, campaign = _sample_snapshots(include_telephony=False)
        ctx = build_call_session_context_from_snapshot(
            session_id="sess-stt-fail",
            provider_configuration_snapshot=providers,
            prompt_configuration_snapshot=prompt,
            campaign_settings_snapshot=campaign,
            decrypted_credentials={"llm": "AIzaKey", "stt": "bad-stt-key", "tts": "srv-tts"},
            campaign_id="camp-fail-1",
            call_id="call-fail-1",
            base_settings=Settings(log_dir=tmp_path),
        )

        class _FailingSocketCtx:
            async def __aenter__(self) -> Any:
                raise SarvamAuthenticationError("Invalid credentials bad-stt-key")

            async def __aexit__(self, *_a: Any) -> None:
                return None

        failing_stt = SarvamSTT(
            ctx.settings,
            client_factory=lambda _k: SimpleNamespace(
                speech_to_text_realtime_streaming=SimpleNamespace(
                    connect=lambda **_kw: _FailingSocketCtx()
                )
            ),
        )

        captured_telemetry: list[dict[str, Any]] = []

        class _TelemetrySink(LocalDesktopCallEventSink):
            async def on_call_completed(self, **kwargs: Any) -> Path | None:
                if kwargs.get("call_telemetry"):
                    captured_telemetry.append(kwargs["call_telemetry"])
                return await super().on_call_completed(**kwargs)

        db_path = tmp_path / "fail_usage.db"
        storage = SQLiteCallStorage(db_path=db_path, secrets_to_redact=ctx.secrets_to_redact)
        sink = _TelemetrySink(
            storage=storage,
            settings=ctx.settings,
            logger=logging.getLogger("test_stt_fail"),
            secrets_to_redact=ctx.secrets_to_redact,
        )

        runner = CascadeCallRunner(
            ctx,
            audio_in=_HeadlessAudioIn(),
            audio_out=_HeadlessAudioOut(),
            event_sink=sink,
            logger=logging.getLogger("test_stt_fail"),
            llm_router=_DummyLLMRouter(),  # type: ignore[arg-type]
            stt_client=failing_stt,
            tts_client=_DummyTTS(),
            show_terminal_output=False,
        )
        rc = await runner.run()
        assert rc == 1  # graceful auth failure return code without unhandled crash
        assert len(captured_telemetry) == 1
        stt_usage = captured_telemetry[0]["stt_usage"]
        assert stt_usage["transcription_requests"] == 1
        assert stt_usage["successful_requests"] == 0
        assert stt_usage["failed_requests"] == 1
        assert stt_usage["audio_duration_available"] is False
        assert stt_usage["audio_duration_seconds"] is None
        assert stt_usage["audio_duration_source"] == "unavailable"
        assert stt_usage["cost_status"] == "unknown"
        assert stt_usage["estimated_cost_inr"] is None

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute("SELECT * FROM usage_records").fetchall()]
        conn.close()
        assert len(rows) == 1
        assert rows[0]["usage_unit"] == "unavailable"
        assert rows[0]["usage_quantity"] is None
        assert rows[0]["cost_status"] == "unknown"
        assert rows[0]["estimated_cost_inr"] is None
        assert rows[0]["failed_requests"] == 1
        assert "bad-stt-key" not in str(rows[0])

    asyncio.run(_run())


def test_usage_record_storage_failure_never_crashes_call(tmp_path: Path) -> None:
    """If SQLite/DB usage persistence raises, CascadeCallRunner still completes cleanup cleanly."""

    async def _run() -> None:
        providers, prompt, campaign = _sample_snapshots(include_telephony=False)
        ctx = build_call_session_context_from_snapshot(
            session_id="sess-usage-err",
            provider_configuration_snapshot=providers,
            prompt_configuration_snapshot=prompt,
            campaign_settings_snapshot=campaign,
            decrypted_credentials={"llm": "AIzaOk", "stt": "srv-stt", "tts": "srv-tts"},
            base_settings=Settings(log_dir=tmp_path),
        )

        class _BrokenUsageStorage(SQLiteCallStorage):
            async def record_stt_usage(self, **_kw: Any) -> Any:
                raise RuntimeError("Simulated usage DB outage with secret srv-stt")

        audio_in = _HeadlessAudioIn()
        audio_out = _HeadlessAudioOut()

        class _QuickSTT:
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
                on_event(TranscriptEvent(kind="final", text="Hi", utterance_idx=0))
                await asyncio.wait_for(audio_out.playback_started.wait(), timeout=2.0)
                await asyncio.sleep(0.05)
                raise asyncio.CancelledError

            async def close(self) -> None:
                return None

        storage = _BrokenUsageStorage(
            db_path=tmp_path / "broken_usage.db", secrets_to_redact=ctx.secrets_to_redact
        )
        sink = LocalDesktopCallEventSink(
            storage=storage,
            settings=ctx.settings,
            logger=logging.getLogger("test_broken_usage"),
            secrets_to_redact=ctx.secrets_to_redact,
        )
        runner = CascadeCallRunner(
            ctx,
            audio_in=audio_in,
            audio_out=audio_out,
            event_sink=sink,
            logger=logging.getLogger("test_broken_usage"),
            llm_router=_DummyLLMRouter(),  # type: ignore[arg-type]
            stt_client=_QuickSTT(),
            tts_client=_DummyTTS(),
            show_terminal_output=False,
        )
        rc = await runner.run()
        assert rc == 0
        assert any(err.startswith("sqlite_usage:") for err in sink.cleanup_errors)
        assert all("srv-stt" not in err for err in sink.cleanup_errors)

    asyncio.run(_run())
