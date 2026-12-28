"""Root E2E offline tests for Agent Playground BrowserTransport + CascadeCallRunner + FastAPI WS."""

from __future__ import annotations

import asyncio
import json
import queue
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import BackendSettings
from app.core.database import Base, DatabaseManager
from app.core.security import CredentialEncryptor
from app.main import create_app
from app.models.entities import ProviderProfile
from app.services.agent_discovery import sync_discovered_agents_and_defaults
from app.services.playground import PlaygroundSessionManager
from runtime.browser_transport import BrowserAudioInputSource, BrowserAudioOutputSink
from services.sarvam_stt import TranscriptEvent
from services.sarvam_tts import TTSResult


def _loud_pcm16_frame(samples: int = 640, amplitude: int = 8000) -> bytes:
    arr = (np.sin(np.linspace(0, 6 * np.pi, samples)) * amplitude).astype(np.int16)
    return arr.tobytes()


class _BoundedWSInbox:
    """Thread-backed bounded reader so Starlette TestClient ws.receive() never hangs."""

    def __init__(self, ws: Any) -> None:
        self._ws = ws
        self._q: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        try:
            while True:
                msg = self._ws.receive()
                self._q.put(("msg", msg))
        except WebSocketDisconnect:
            self._q.put(("closed", None))
        except Exception as exc:  # noqa: BLE001
            self._q.put(("err", exc))

    def recv_next(
        self, *, timeout_s: float, description: str, raise_on_timeout: bool = True
    ) -> dict[str, Any] | None:
        try:
            kind, payload = self._q.get(timeout=timeout_s)
        except queue.Empty as exc:
            if not raise_on_timeout:
                return None
            raise AssertionError(
                f"Timed out after {timeout_s:.1f}s waiting for {description}"
            ) from exc
        if kind == "closed":
            raise AssertionError(f"WebSocket closed unexpectedly while waiting for {description}")
        if kind == "err":
            raise AssertionError(
                f"WebSocket error while waiting for {description}: {type(payload).__name__}: {payload}"
            )
        return payload

    def collect_until(
        self,
        *,
        predicate: Any,
        timeout_s: float,
        description: str,
        on_audio_bytes: Any = None,
        on_json: Any = None,
    ) -> tuple[list[dict[str, Any]], int]:
        deadline = time.monotonic() + timeout_s
        json_events: list[dict[str, Any]] = []
        audio_frames = 0
        while not predicate(json_events, audio_frames):
            remaining = deadline - time.monotonic()
            msg = (
                self.recv_next(
                    timeout_s=max(0.01, remaining),
                    description=description,
                    raise_on_timeout=False,
                )
                if remaining > 0
                else None
            )
            if msg is None:
                raise AssertionError(
                    f"Timed out after {timeout_s:.1f}s waiting for {description}; "
                    f"audio_frames={audio_frames}, json_types={[e.get('type') for e in json_events]}, "
                    f"events={json_events}"
                )
            if msg.get("bytes") is not None:
                audio_frames += 1
                if callable(on_audio_bytes):
                    on_audio_bytes(msg["bytes"], audio_frames)
            elif msg.get("text") is not None:
                parsed = json.loads(msg["text"])
                json_events.append(parsed)
                if callable(on_json):
                    on_json(parsed)
        return json_events, audio_frames


class _MockSTTClient:
    """Fake STT matching `SarvamRealtimeSTT` contract (`connect`, `stream_audio`, `receive_transcripts`, `close`)."""

    def __init__(self) -> None:
        self.connect_calls = 0
        self.chunks_sent = 0
        self._stop_rx = asyncio.Event()
        self._emit_final = asyncio.Event()

    async def connect(self) -> None:
        self.connect_calls += 1

    async def stream_audio(
        self,
        q: asyncio.Queue[bytes | None],
        *,
        stop_event: asyncio.Event,
        on_chunk_sent: Any = None,
    ) -> None:
        while not stop_event.is_set():
            item = await q.get()
            if item is None:
                return
            self.chunks_sent += 1
            if on_chunk_sent:
                on_chunk_sent(item, self.chunks_sent)
            if self.chunks_sent >= 1:
                self._emit_final.set()

    async def receive_transcripts(self, on_event: Any) -> None:
        try:
            await asyncio.wait_for(self._emit_final.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            await self._stop_rx.wait()
            return
        if not self._stop_rx.is_set():
            res = on_event(
                TranscriptEvent(
                    kind="final",
                    text="Haan ji main Ananya bol rahi hoon",
                    language="hi-IN",
                    language_confidence=0.95,
                    utterance_idx=1,
                )
            )
            if asyncio.iscoroutine(res):
                await res
        await self._stop_rx.wait()

    async def close(self) -> None:
        self._stop_rx.set()


class _MockTTSClient:
    """Fake TTS matching `SarvamTTS` contract (`synthesize`)."""

    async def synthesize(self, *args: Any, **kwargs: Any) -> TTSResult:
        _ = (args, kwargs)
        # Long enough (~0.6s @ 22.05kHz = ~15 frames @ 40ms) to allow deterministic interrupt verification
        samples = (np.sin(np.linspace(0, 12 * np.pi, 13230)) * 8000).astype(np.int16)
        return TTSResult(
            samples=samples,
            sample_rate=22050,
            channels=1,
            language_code="hi-IN",
            duration_seconds=round(len(samples) / 22050.0, 3),
            cache_hit=False,
        )

    async def close(self) -> None:
        return None


class _MockLLMRouter:
    """Fake router matching `FallbackLLMRouter` contract (`generate_stream`, `reset_conversation_history`, `close`)."""

    def __init__(self) -> None:
        self._history: list[Any] = []
        self.last_turn_telemetry = {
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "used_fallback": False,
            "usage": {"input_tokens": 10, "output_tokens": 7, "total_tokens": 17},
            "timing": {},
        }

    def snapshot_history(self) -> list[Any]:
        return list(self._history)

    def restore_history(self, data: list[Any]) -> None:
        self._history = list(data)

    def reset_conversation_history(self, *_: Any, **__: Any) -> None:
        self._history.clear()

    async def generate_stream(self, *args: Any, **kwargs: Any):
        _ = (args, kwargs)
        yield "Dhanyavaad Ananya, aapka onboarding verified hai."

    async def close(self) -> None:
        return None


async def _seed_sqlite(db_path: str, encryptor: CredentialEncryptor) -> None:
    db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_path}")
    async with db_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with db_mgr.session_factory() as session:
        await sync_discovered_agents_and_defaults(
            session,
            agents_dir=REPO_ROOT / "agents",
            prompts_dir=REPO_ROOT / "prompts",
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
    await db_mgr.dispose()


def test_browser_audio_source_and_sink_primitives() -> None:
    async def _run() -> None:
        loop = asyncio.get_running_loop()
        src = BrowserAudioInputSource(sample_rate_hz=16000)
        q = src.start(loop)
        pcm = (np.ones(640, dtype=np.int16) * 500).tobytes()
        src.push_pcm16_bytes(pcm)
        assert await q.get() == pcm

        src.set_muted(True)
        src.push_pcm16_bytes(pcm)
        assert await q.get() == b"\x00" * len(pcm)

        sent_bytes: list[bytes] = []
        sent_json: list[dict[str, Any]] = []
        sink = BrowserAudioOutputSink(realtime_pacing=False)
        sink.attach_transport(
            send_bytes=lambda b: (sent_bytes.append(b), True)[1],
            send_json=lambda j: (sent_json.append(j), True)[1],
        )
        res = await sink.play_audio(
            np.ones(882, dtype=np.int16) * 1000,
            sample_rate=22050,
            turn_id=1,
        )
        assert res.duration_seconds > 0
        assert len(sent_bytes) >= 1
        assert any(e.get("state") == "speaking" for e in sent_json)
        sink.stop()
        assert any(e.get("type") == "clear_audio" for e in sent_json)

    asyncio.run(_run())


def test_playground_full_cascade_ws_streaming_and_single_use_token(tmp_path: Any) -> None:
    fernet_key = Fernet.generate_key().decode("utf-8")
    encryptor = CredentialEncryptor(fernet_key)
    db_file = (tmp_path / "pg_e2e.db").as_posix()
    asyncio.run(_seed_sqlite(db_file, encryptor))

    settings = BackendSettings(
        app_env="development",
        database_url=f"sqlite+aiosqlite:///{db_file}",
        alembic_database_url=f"sqlite+pysqlite:///{db_file}",
        redis_url="redis://localhost:6379/0",
        credential_encryption_key=fernet_key,
        cors_origins="http://localhost:3000",
        embedded_worker_enabled=False,
        telephony_enabled=False,
        playground_enabled=True,
        playground_max_concurrent_sessions=2,
        playground_max_session_seconds=120,
    )

    app = create_app(custom_settings=settings)
    with TestClient(app) as client:
        mgr = PlaygroundSessionManager(
            settings=settings,
            encryptor=encryptor,
            stt_factory=lambda _ctx: _MockSTTClient(),
            tts_factory=lambda _ctx: _MockTTSClient(),
            llm_router_factory=lambda _ctx, _prompt: _MockLLMRouter(),
            realtime_pacing=False,
        )
        app.state.playground_manager = mgr

        resp = client.post(
            "/api/v1/playground/sessions",
            json={
                "agent_key": "sara_creator_club",
                "student_data": {
                    "student_name": "Ananya Iyer",
                    "phone_number": "9876501234",
                    "university_name": "Jain Online",
                    "course_name": "Online MBA",
                    "creator_club_eligible": True,
                },
            },
        )
        assert resp.status_code == 201, resp.text
        created = resp.json()
        sid = created["session_id"]
        tok = created["ws_token"]

        with client.websocket_connect(f"/ws/playground/sessions/{sid}?token={tok}") as ws:
            inbox = _BoundedWSInbox(ws)

            # 1. Expect initial ready frame
            first_msg = inbox.recv_next(timeout_s=5.0, description="initial ready event")
            assert first_msg is not None and first_msg.get("text") is not None
            ready_evt = json.loads(first_msg["text"])
            assert ready_evt["type"] == "ready"
            assert ready_evt["agent_key"] == "sara_creator_club"

            # 2. Synchronize with proactive opening greeting playback + transcript lifecycle
            greeting_events, greeting_audio_frames = inbox.collect_until(
                timeout_s=8.0,
                description="opening greeting session_started, audio bytes, listening state, and transcript",
                predicate=lambda evs, audio: (
                    audio >= 1
                    and any(e.get("type") == "session_started" for e in evs)
                    and any(e.get("type") == "transcript" for e in evs)
                    and any(
                        e.get("type") == "agent_state"
                        and e.get("state") == "listening"
                        and e.get("turn_id") is None
                        and any(s.get("state") == "speaking" for s in evs)
                        for e in evs
                    )
                ),
            )
            assert greeting_audio_frames >= 1
            assert any(e.get("type") == "session_started" for e in greeting_events)

            # Allow tts_post_playback_delay_seconds + settle chunks before speaking
            time.sleep(0.45)

            # 3. Verify ping/pong and mute control acknowledgements
            ws.send_json({"type": "ping", "ts": 42})
            ws.send_json({"type": "mute", "muted": True})
            ws.send_json({"type": "mute", "muted": False})
            ctrl_events, _ = inbox.collect_until(
                timeout_s=4.0,
                description="pong and mute_ack(True/False) control events",
                predicate=lambda evs, _: (
                    any(e.get("type") == "pong" and e.get("ts") == 42 for e in evs)
                    and any(e.get("type") == "mute_ack" and e.get("muted") is True for e in evs)
                    and any(e.get("type") == "mute_ack" and e.get("muted") is False for e in evs)
                ),
            )
            assert len(ctrl_events) >= 3

            # 4. Stream loud user speech PCM16 frames -> expect STT user transcript, LLM reply, and TTS audio
            loud_pcm = _loud_pcm16_frame(640, 8000)
            for _ in range(8):
                ws.send_bytes(loud_pcm)
                time.sleep(0.02)

            reply_events, reply_audio_frames = inbox.collect_until(
                timeout_s=8.0,
                description="caller user transcript, agent reply transcript, and reply PCM audio",
                predicate=lambda evs, audio: (
                    audio >= 1
                    and any(
                        e.get("type") == "transcript"
                        and "Ananya" in str(e.get("text") or "")
                        for e in evs
                    )
                    and any(
                        e.get("type") == "transcript"
                        and "onboarding" in str(e.get("text") or "").lower()
                        for e in evs
                    )
                ),
            )
            assert reply_audio_frames >= 1
            assert len(reply_events) >= 2

            # 5. Verify interrupt triggers clear_audio + interrupted agent_state
            ws.send_json({"type": "interrupt"})
            int_events, _ = inbox.collect_until(
                timeout_s=4.0,
                description="clear_audio and interrupted agent_state after interrupt command",
                predicate=lambda evs, _: (
                    any(e.get("type") == "clear_audio" for e in evs)
                    and any(
                        e.get("type") == "agent_state" and e.get("state") == "interrupted"
                        for e in evs
                    )
                ),
            )
            assert any(e.get("type") == "clear_audio" for e in int_events)

            # 6. Clean stop terminates session
            ws.send_json({"type": "stop"})

        # 7. Consumed single-use token must not work twice
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"/ws/playground/sessions/{sid}?token={tok}"):
                pass


def test_playground_uses_db_credentials_and_env_vad_without_legacy_env_keys(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import config.settings as config_settings

    for legacy_var in (
        "SARVAM_API_KEY",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "STT_API_KEY",
        "TTS_API_KEY",
        "PRIMARY_LLM_API_KEY",
        "PRIMARY_LLM_MODEL",
    ):
        monkeypatch.delenv(legacy_var, raising=False)
    monkeypatch.setattr(config_settings, "DEFAULT_ENV_PATH", tmp_path / "nonexistent.env")
    monkeypatch.setenv("VAD_RMS_THRESHOLD", "235")
    monkeypatch.setenv("AUDIO_NOISE_CANCELLATION_ENABLED", "false")
    monkeypatch.setenv("SILENCE_TIMEOUT_SECONDS", "15.0")

    fernet_key = Fernet.generate_key().decode("utf-8")
    encryptor = CredentialEncryptor(fernet_key)
    db_file = (tmp_path / "pg_no_env_keys.db").as_posix()
    asyncio.run(_seed_sqlite(db_file, encryptor))

    settings = BackendSettings(
        app_env="development",
        database_url=f"sqlite+aiosqlite:///{db_file}",
        alembic_database_url=f"sqlite+pysqlite:///{db_file}",
        redis_url="redis://localhost:6379/0",
        credential_encryption_key=fernet_key,
        cors_origins="http://localhost:3000",
        embedded_worker_enabled=False,
        telephony_enabled=False,
        playground_enabled=True,
        playground_max_concurrent_sessions=2,
        playground_max_session_seconds=120,
    )

    observed_contexts: list[Any] = []

    def _capture_stt(ctx: Any) -> _MockSTTClient:
        observed_contexts.append(ctx)
        return _MockSTTClient()

    app = create_app(custom_settings=settings)
    with TestClient(app) as client:
        mgr = PlaygroundSessionManager(
            settings=settings,
            encryptor=encryptor,
            base_settings=None,
            stt_factory=_capture_stt,
            tts_factory=lambda _ctx: _MockTTSClient(),
            llm_router_factory=lambda _ctx, _prompt: _MockLLMRouter(),
            realtime_pacing=False,
        )
        assert mgr._base_settings is None
        app.state.playground_manager = mgr

        resp = client.post(
            "/api/v1/playground/sessions",
            json={
                "agent_key": "sara_creator_club",
                "student_data": {
                    "student_name": "Ananya Iyer",
                    "phone_number": "9876501234",
                    "university_name": "Jain Online",
                    "course_name": "Online MBA",
                    "creator_club_eligible": True,
                },
            },
        )
        assert resp.status_code == 201, resp.text
        created = resp.json()
        sid = created["session_id"]
        tok = created["ws_token"]

        with client.websocket_connect(f"/ws/playground/sessions/{sid}?token={tok}") as ws:
            inbox = _BoundedWSInbox(ws)
            first_msg = inbox.recv_next(timeout_s=5.0, description="initial ready event")
            assert first_msg is not None and first_msg.get("text") is not None
            ready_evt = json.loads(first_msg["text"])
            assert ready_evt["type"] == "ready"

            events, _ = inbox.collect_until(
                timeout_s=6.0,
                description="session_started without ConfigurationError",
                predicate=lambda evs, _: any(e.get("type") == "session_started" for e in evs),
            )
            assert not any(e.get("type") == "error" for e in events)
            ws.send_json({"type": "stop"})

    assert len(observed_contexts) == 1
    ctx = observed_contexts[0]
    assert ctx.settings.resolved_primary_llm_api_key() == "AIzaTestFakeGeminiKey12345"
    assert ctx.settings.resolved_stt_api_key() == "sarvam_test_stt_key_123"
    assert ctx.settings.resolved_tts_api_key() == "sarvam_test_tts_key_123"
    assert ctx.settings.vad_rms_threshold == 235.0
    assert ctx.settings.audio_noise_cancellation_enabled is False
    assert ctx.settings.silence_timeout_seconds == 15.0
