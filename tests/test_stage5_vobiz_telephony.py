"""Offline tests for Stage 5 Vobiz REST client, audio codecs, WS transport, and telephony execution."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from cryptography.fernet import Fernet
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
)
from app.services.telephony_registry import TelephonySessionRegistry
from app.services.voice_execution import (
    PermanentVoiceExecutionError,
    VoiceExecutionResult,
    VoiceExecutionService,
)
from llm import LLMResponse
from runtime import CascadeCallRunner
from services.sarvam_tts import TTSResult
from telephony.audio_codecs import (
    convert_inbound_vobiz_audio,
    prepare_outbound_vobiz_frames,
    strip_wav_header_if_present,
    ulaw_decode,
    ulaw_encode,
)
from telephony.base import (
    TelephonyAuthError,
    TelephonyCallStatus,
    TelephonyConfigurationError,
    TelephonyPermanentError,
    TelephonyRetryableError,
    TelephonyTimeoutError,
)
from telephony.vobiz_client import (
    VobizClientConfig,
    VobizRestClient,
    build_vobiz_stream_xml,
    compute_vobiz_signature_v2,
    compute_vobiz_signature_v3,
    parse_vobiz_cdr_payload,
    verify_vobiz_webhook_request,
)
from telephony.vobiz_transport import (
    VobizAudioInputSource,
    VobizAudioOutputSink,
    VobizCallSessionBridge,
)


# ---------------------------------------------------------------------------
# Helpers & Mock Transports
# ---------------------------------------------------------------------------


class _FakeWebSocket:
    def __init__(self, inbound_messages: list[dict[str, Any]] | None = None) -> None:
        self._inbound: asyncio.Queue[str | None] = asyncio.Queue()
        for msg in inbound_messages or []:
            self._inbound.put_nowait(json.dumps(msg))
        self.sent_messages: list[dict[str, Any]] = []
        self.closed = False
        self.close_code: int | None = None

    def push_inbound(self, msg: dict[str, Any]) -> None:
        self._inbound.put_nowait(json.dumps(msg))

    def finish_inbound(self) -> None:
        self._inbound.put_nowait(None)

    async def send_text(self, data: str) -> None:
        self.sent_messages.append(json.loads(data))

    async def receive_text(self) -> str:
        item = await self._inbound.get()
        if item is None:
            raise RuntimeError("WebSocket closed")
        return item

    async def close(self, code: int = 1000) -> None:
        self.closed = True
        self.close_code = code
        self._inbound.put_nowait(None)


def _sine_int16(freq_hz: float, sample_rate: int, duration_sec: float, amp: int = 12000) -> np.ndarray:
    t = np.arange(int(sample_rate * duration_sec), dtype=np.float32) / float(sample_rate)
    return (np.sin(2.0 * np.pi * freq_hz * t) * amp).astype(np.int16)


# ---------------------------------------------------------------------------
# 1. Vobiz REST Client Tests
# ---------------------------------------------------------------------------


def test_vobiz_rest_client_initiate_call_and_secret_redaction() -> None:
    async def _run() -> None:
        captured_requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured_requests.append(request)
            if request.method == "POST" and request.url.path.endswith("/Call/"):
                return httpx.Response(
                    201,
                    json={"request_uuid": "vobiz-uuid-001", "message": "Call fired"},
                )
            return httpx.Response(404, json={"error": "not found"})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        cfg = VobizClientConfig(
            auth_id="MA_TEST_AUTH_ID",
            auth_token="super-secret-vobiz-token-987",
            api_base_url="https://api.vobiz.ai/api/v1",
            max_retries=1,
        )
        assert "super-secret-vobiz-token-987" not in repr(cfg)

        rest = VobizRestClient(cfg, http_client=client)
        res = await rest.initiate_call(
            from_number="911408001234",
            to_number="+919876543210",
            answer_url="https://voice.example.com/api/v1/telephony/vobiz/answer?call_id=123",
            ring_url="https://voice.example.com/api/v1/telephony/vobiz/ring?call_id=123",
            hangup_url="https://voice.example.com/api/v1/telephony/vobiz/hangup?call_id=123",
        )
        await client.aclose()

        assert res.external_call_id == "vobiz-uuid-001"
        assert res.status == TelephonyCallStatus.INITIATED
        assert len(captured_requests) == 1
        req = captured_requests[0]
        assert req.headers["x-auth-id"] == "MA_TEST_AUTH_ID"
        assert req.headers["x-auth-token"] == "super-secret-vobiz-token-987"
        body = json.loads(req.content.decode("utf-8"))
        assert body["from"] == "911408001234"
        assert body["to"] == "+919876543210"
        assert body["answer_url"].startswith("https://voice.example.com/api/v1/telephony/vobiz/answer")

    asyncio.run(_run())


def test_vobiz_rest_client_error_classification_and_bounded_retries() -> None:
    async def _run() -> None:
        calls_made = 0

        def handler_401(_: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": "invalid token super-secret-token"})

        client_401 = httpx.AsyncClient(transport=httpx.MockTransport(handler_401))
        rest_401 = VobizRestClient(
            VobizClientConfig(auth_id="AUTH1", auth_token="super-secret-token", max_retries=2),
            http_client=client_401,
        )
        with pytest.raises(TelephonyAuthError) as exc_info:
            await rest_401.initiate_call(
                from_number="911408001234",
                to_number="919876543210",
                answer_url="https://example.com/answer",
            )
        await client_401.aclose()
        assert "super-secret-token" not in str(exc_info.value)

        def handler_400(_: httpx.Request) -> httpx.Response:
            nonlocal calls_made
            calls_made += 1
            return httpx.Response(400, json={"error": "bad destination"})

        client_400 = httpx.AsyncClient(transport=httpx.MockTransport(handler_400))
        rest_400 = VobizRestClient(
            VobizClientConfig(auth_id="AUTH1", auth_token="tok-123", max_retries=3),
            http_client=client_400,
        )
        with pytest.raises(TelephonyPermanentError):
            await rest_400.hangup_call("uuid-1")
        await client_400.aclose()
        assert calls_made == 1  # Permanent 4xx is not retried

        attempts_503 = 0

        def handler_503(_: httpx.Request) -> httpx.Response:
            nonlocal attempts_503
            attempts_503 += 1
            if attempts_503 < 3:
                return httpx.Response(503, json={"error": "upstream busy"})
            return httpx.Response(200, json={"call_uuid": "uuid-retry-ok", "status": "completed"})

        client_503 = httpx.AsyncClient(transport=httpx.MockTransport(handler_503))
        rest_503 = VobizRestClient(
            VobizClientConfig(
                auth_id="AUTH1",
                auth_token="tok-123",
                max_retries=2,
                retry_backoff_seconds=0.001,
            ),
            http_client=client_503,
        )
        rec = await rest_503.get_call_status("uuid-retry-ok")
        await client_503.aclose()
        assert attempts_503 == 3
        assert rec.external_call_id == "uuid-retry-ok"
        assert rec.status == TelephonyCallStatus.COMPLETED

        def handler_timeout(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        client_to = httpx.AsyncClient(transport=httpx.MockTransport(handler_timeout))
        rest_to = VobizRestClient(
            VobizClientConfig(
                auth_id="AUTH1",
                auth_token="tok-123",
                max_retries=1,
                retry_backoff_seconds=0.001,
            ),
            http_client=client_to,
        )
        with pytest.raises(TelephonyTimeoutError):
            await rest_to.get_cdr("uuid-timeout")
        await client_to.aclose()

    asyncio.run(_run())


def test_vobiz_stream_xml_escaping_and_cdr_parsing() -> None:
    xml = build_vobiz_stream_xml(
        websocket_url="wss://voice.example.com/ws/telephony/vobiz/call-1?token=abc&foo=bar",
        content_type="audio/x-l16;rate=16000",
        bidirectional=True,
        keep_call_alive=True,
        extra_headers={"X-Custom": 'a&b"c'},
    )
    assert "<Response>" in xml
    assert "<Stream " in xml
    assert "wss://voice.example.com/ws/telephony/vobiz/call-1?token=abc&amp;foo=bar" in xml
    assert 'contentType="audio/x-l16;rate=16000"' in xml
    assert "extraHeaders=" in xml

    with pytest.raises(TelephonyConfigurationError):
        build_vobiz_stream_xml(websocket_url="https://invalid-scheme.example.com")

    cdr = parse_vobiz_cdr_payload(
        {
            "uuid": "cdr-99",
            "call_direction": "outbound",
            "hangup_cause": "NORMAL_CLEARING",
            "hangup_source": "callee",
            "duration": 94,
            "billsec": 90,
            "mos": 0,  # Vobiz emits 0 when no media path; must normalize to None
            "jitter": 4.2,
            "packet_loss": 0.1,
            "total_cost": 1.75,
            "currency": "INR",
        }
    )
    assert cdr.external_call_id == "cdr-99"
    assert cdr.status == TelephonyCallStatus.COMPLETED
    assert cdr.mos_score is None
    assert cdr.billable_seconds == 90
    assert cdr.provider_cost == 1.75


# ---------------------------------------------------------------------------
# 2. Audio Codecs, Resampling & Header Stripping Tests
# ---------------------------------------------------------------------------


def test_audio_codecs_ulaw_roundtrip_wav_stripping_and_22k_to_16k_framing() -> None:
    # 1. mu-law encode/decode preserves dominant pitch/amplitude range cleanly
    pcm_8k = _sine_int16(440.0, 8000, 0.04, amp=10000)
    encoded = ulaw_encode(pcm_8k)
    assert len(encoded) == len(pcm_8k)
    decoded = ulaw_decode(encoded)
    assert decoded.dtype == np.int16
    assert decoded.shape == pcm_8k.shape
    corr = float(np.corrcoef(pcm_8k.astype(np.float64), decoded.astype(np.float64))[0, 1])
    assert corr > 0.99

    # 2. convert_inbound_vobiz_audio upsamples 8k mu-law to 16k PCM16 LE cleanly
    pcm16_upsampled = convert_inbound_vobiz_audio(
        encoded,
        content_type="audio/x-mulaw",
        input_sample_rate=8000,
        target_sample_rate=16000,
    )
    # 40 ms @ 16 kHz * 2 bytes = 1280 bytes (within 1-sample tolerance from resample)
    assert abs(len(pcm16_upsampled) - 1280) <= 4

    # 3. Big-endian L16 conversion & WAV stripping
    raw_wave = _sine_int16(500.0, 16000, 0.02, amp=8000)
    be_bytes = raw_wave.astype(">i2").tobytes()
    le_converted = convert_inbound_vobiz_audio(
        be_bytes,
        content_type="audio/x-l16",
        input_sample_rate=16000,
        target_sample_rate=16000,
        input_endianness="big",
    )
    assert np.array_equal(np.frombuffer(le_converted, dtype="<i2"), raw_wave)

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(_sine_int16(440.0, 22050, 0.06).tobytes())
    stripped, detected_rate = strip_wav_header_if_present(wav_buf.getvalue())
    assert detected_rate == 22050
    assert not stripped.startswith(b"RIFF")

    # 4. Outbound Sarvam 22.05 kHz WAV bytes -> headerless 16 kHz 20 ms L16 frames (640 bytes/frame)
    frames = prepare_outbound_vobiz_frames(
        wav_buf.getvalue(),
        source_sample_rate=22050,
        target_content_type="audio/x-l16",
        target_sample_rate=16000,
        frame_duration_ms=20,
    )
    assert len(frames) >= 2
    assert all(len(f) == 640 for f in frames[:-1])
    assert all(not f.startswith(b"RIFF") for f in frames)


# ---------------------------------------------------------------------------
# 3. Bidirectional Vobiz WebSocket Transport, Pacing, Barge-In & Checkpoints
# ---------------------------------------------------------------------------


def test_vobiz_transport_inbound_backpressure_and_dtmf() -> None:
    async def _run() -> None:
        src = VobizAudioInputSource(target_sample_rate=16000, max_queue_size=10)
        loop = asyncio.get_running_loop()
        src.start(loop)
        src.configure_inbound_format(content_type="audio/x-l16", sample_rate_hz=16000)

        chunk = _sine_int16(300.0, 16000, 0.02).tobytes()
        b64 = base64.b64encode(chunk).decode("ascii")
        for _ in range(15):
            src.push_encoded_media(b64)

        # Overflow count should track dropped oldest frames (15 pushed into maxsize 10 -> >= 5 dropped)
        assert src.dropped_frames >= 5
        src.record_dtmf("5")
        assert [e.digit for e in src.dtmf_events] == ["5"]
        src.stop()

    asyncio.run(_run())


def test_vobiz_transport_pacing_rms_checkpoint_and_barge_in_clear_audio() -> None:
    async def _run() -> None:
        bridge = VobizCallSessionBridge(
            call_id="call-transport-1",
            target_sample_rate=16000,
            frame_duration_ms=20,
            prebuffer_frames=1,
            realtime_pacing=True,
        )
        ws = _FakeWebSocket()
        pump_task = asyncio.create_task(bridge.handle_websocket(ws))

        ws.push_inbound(
            {
                "event": "start",
                "streamId": "stream-abc",
                "callId": "vobiz-call-xyz",
                "mediaFormat": {"encoding": "audio/x-l16", "sampleRate": 16000},
            }
        )
        await asyncio.wait_for(bridge.started_event.wait(), timeout=1.0)
        assert bridge.stream_id == "stream-abc"

        # Ack checkpoints dynamically as play_audio emits them
        async def auto_ack_checkpoints() -> None:
            seen_names: set[str] = set()
            for _ in range(60):
                for msg in list(ws.sent_messages):
                    if msg.get("event") == "checkpoint":
                        name = msg.get("name", "")
                        if name and name not in seen_names:
                            seen_names.add(name)
                            ws.push_inbound({"event": "playedStream", "name": name})
                await asyncio.sleep(0.01)

        ack_task = asyncio.create_task(auto_ack_checkpoints())

        # 120 ms @ 22.05 kHz -> 6 x 20ms frames at 16kHz -> paced ~100ms+ wall time
        samples_22k = _sine_int16(440.0, 22050, 0.12, amp=10000)
        t0 = time.perf_counter()
        result = await bridge.audio_out.play_audio(samples_22k, 22050, 1, turn_id=1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert result.interrupted is False
        assert elapsed_ms >= 60.0  # Real-time 20ms pacing prevents instant burst flood
        assert bridge.audio_out.frames_sent >= 5
        assert bridge.audio_out.checkpoints_acked == 1
        assert bridge.audio_out.current_playback_rms == 0.0
        assert bridge.audio_out.is_playing is False

        # Verify playAudio wire schema has no WAV header
        play_msgs = [m for m in ws.sent_messages if m.get("event") == "playAudio"]
        assert play_msgs
        first_raw = base64.b64decode(play_msgs[0]["media"]["payload"])
        assert not first_raw.startswith(b"RIFF")
        assert play_msgs[0]["media"]["contentType"] == "audio/x-l16"
        assert play_msgs[0]["media"]["sampleRate"] == 16000

        # Test immediate barge-in clearAudio while playback is mid-stream
        ws.sent_messages.clear()
        long_samples = _sine_int16(440.0, 22050, 1.0, amp=12000)
        play_task = asyncio.create_task(bridge.audio_out.play_audio(long_samples, 22050, 1, turn_id=2))
        await asyncio.sleep(0.05)
        assert bridge.audio_out.is_playing is True
        assert bridge.audio_out.current_playback_rms > 0.0

        bridge.audio_out.stop()
        barge_res = await play_task
        assert barge_res.interrupted is True
        assert bridge.audio_out.clear_audio_count >= 1
        assert any(m.get("event") == "clearAudio" for m in ws.sent_messages)

        ack_task.cancel()
        ws.push_inbound({"event": "stop"})
        await asyncio.wait_for(pump_task, timeout=1.0)
        assert bridge.closed_event.is_set()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. VoiceExecutionService.execute_telephony_call Isolation & Outcome Tests
# ---------------------------------------------------------------------------


def test_voice_execution_service_telephony_blocked_busy_and_answered_with_cascade_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        await _run_telephony_exec_test(tmp_path, monkeypatch)

    asyncio.run(_run())


async def _run_telephony_exec_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "stage5_exec.db"
    fernet_key = Fernet.generate_key().decode("utf-8")
    encryptor = CredentialEncryptor(fernet_key)
    settings = BackendSettings(
        app_env="development",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        alembic_database_url=f"sqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6379/15",
        credential_encryption_key=fernet_key,
        telephony_enabled=True,
        vobiz_public_webhook_base_url="https://voice.example.com",
        vobiz_public_ws_base_url="wss://voice.example.com",
        vobiz_ring_timeout_seconds=5.0,
    )
    db_mgr = DatabaseManager(settings.database_url)
    async with db_mgr.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async def seed_data(session: AsyncSession) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID]:
        agent = Agent(
            agent_key="sara_post_admission",
            display_name="Sara Post Admission",
            agent_type="specialized",
        )
        prompt = Prompt(agent=agent, prompt_name="default")
        pv = PromptVersion(prompt=prompt, version_number=1, prompt_content="Namaste", status="published")
        stt_p = ProviderProfile(
            name="sarvam-stt",
            provider_type="stt",
            provider_name="sarvam",
            model_name="saaras:v4",
            encrypted_credentials=encryptor.encrypt("fake-sarvam-stt-key"),
            configuration={"model": "saaras:v4"},
        )
        llm_p = ProviderProfile(
            name="gemini-llm",
            provider_type="llm",
            provider_name="gemini",
            model_name="gemini-3.5-flash-lite",
            encrypted_credentials=encryptor.encrypt("fake-gemini-key"),
            configuration={"model": "gemini-3.5-flash-lite"},
        )
        tts_p = ProviderProfile(
            name="sarvam-tts",
            provider_type="tts",
            provider_name="sarvam",
            model_name="bulbul:v4-flash",
            voice_name="aparna_hi_customer",
            encrypted_credentials=encryptor.encrypt("fake-sarvam-tts-key"),
            configuration={"model": "bulbul:v4-flash", "speaker": "aparna_hi_customer"},
        )
        tel_p = ProviderProfile(
            name="vobiz-main",
            provider_type="telephony",
            provider_name="vobiz",
            model_name="vobiz-pstn",
            encrypted_credentials=encryptor.encrypt("vobiz-auth-token-secret"),
            configuration={
                "auth_id": "VOBIZ_AUTH_ID",
                "from_number": "911408001234",
                "number_category": "1601_service",
                "agent_calling_classification": "service_transactional",
                "consent_verified": True,
                "dnd_scrubbed": True,
                "dlt_entity_id": "DLT_ENT_1",
                "allow_outside_promotional_hours_if_service": True,
                "deployment_region": "ap-south-1",
            },
        )
        session.add_all([agent, prompt, pv, stt_p, llm_p, tts_p, tel_p])
        await session.flush()

        student = Student(
            student_name="Aarav Sharma",
            phone_number="+919876543210",
            university="Amity University",
            course="Online MBA",
            additional_data={"consent_granted": True, "mentor_name": "Riya"},
        )
        campaign_ok = Campaign(
            campaign_name="Stage5 Test Campaign",
            agent_id=agent.id,
            status="running",
            total_students=1,
        )
        campaign_blocked = Campaign(
            campaign_name="Stage5 Blocked Campaign",
            agent_id=agent.id,
            status="running",
            total_students=1,
        )
        session.add_all([student, campaign_ok, campaign_blocked])
        await session.flush()

        cs_ok = CampaignStudent(
            campaign_id=campaign_ok.id,
            student_id=student.id,
            status="pending",
        )
        cs_blocked = CampaignStudent(
            campaign_id=campaign_blocked.id,
            student_id=student.id,
            status="pending",
        )
        base_providers = {
            "stt": {"profile_id": str(stt_p.id), "provider_name": "sarvam", "model_name": "saaras:v4", "configuration": {}},
            "llm": {"profile_id": str(llm_p.id), "provider_name": "gemini", "model_name": "gemini-3.5-flash-lite", "configuration": {}},
            "tts": {"profile_id": str(tts_p.id), "provider_name": "sarvam", "model_name": "bulbul:v4-flash", "voice_name": "aparna_hi_customer", "configuration": {"speaker": "aparna_hi_customer"}},
            "telephony": {"profile_id": str(tel_p.id), "provider_name": "vobiz", "model_name": "vobiz-pstn", "configuration": tel_p.configuration},
        }
        prompt_snap = {
            "agent_key": "sara_post_admission",
            "agent_name": "Sara",
            "mode_label": "Post Admission",
            "default_language": "hi",
            "prompt_content": "Namaste, main Sara hoon.",
            "summary_prompt": "",
        }
        snap_ok = CampaignConfigSnapshot(
            campaign_id=campaign_ok.id,
            provider_configuration_snapshot=base_providers,
            prompt_configuration_snapshot=prompt_snap,
            campaign_settings_snapshot={},
        )
        snap_blocked = CampaignConfigSnapshot(
            campaign_id=campaign_blocked.id,
            provider_configuration_snapshot=base_providers,
            prompt_configuration_snapshot=prompt_snap,
            campaign_settings_snapshot={
                "compliance_policy": {
                    "number_category": "140_promotional",
                    "agent_calling_classification": "promotional",
                    "consent_verified": False,
                    "dnd_scrubbed": False,
                    "deployment_region": "us-east-1",
                }
            },
        )
        session.add_all([cs_ok, cs_blocked, snap_ok, snap_blocked])
        await session.commit()
        return campaign_ok.id, cs_ok.id, campaign_blocked.id, cs_blocked.id

    async with db_mgr.session_factory() as s:
        campaign_id, cs_id, blocked_camp_id, blocked_cs_id = await seed_data(s)

    svc = VoiceExecutionService(
        session_factory=db_mgr.session_factory,
        encryptor=encryptor,
        backend_settings=settings,
    )

    # A. Non-compliant snapshot -> compliance blocks BEFORE initiate_call
    registry = TelephonySessionRegistry(worker_id="w1", default_ws_base_url="wss://voice.example.com")

    class _NeverCallProvider:
        provider_name = "vobiz"
        called = False

        async def initiate_call(self, **kwargs):
            self.called = True
            raise AssertionError("initiate_call must not run when compliance blocks")

    never_provider = _NeverCallProvider()
    with pytest.raises(PermanentVoiceExecutionError, match="Compliance gate blocked"):
        await svc.execute_telephony_call(
            campaign_id=blocked_camp_id,
            campaign_student_id=blocked_cs_id,
            telephony_provider=never_provider,
            telephony_registry=registry,
        )
    assert never_provider.called is False

    # B. Busy/terminal before WS attachment -> Call fails, CampaignStudent NOT completed
    class _StubVobizProvider:
        provider_name = "vobiz"

        async def initiate_call(self, *, from_number, to_number, answer_url, ring_url=None, hangup_url=None, **kwargs):
            return SimpleNamespace(
                provider_name="vobiz",
                external_call_id="vobiz-ext-busy-1",
                status=TelephonyCallStatus.INITIATED,
                raw_response={"answer_url": answer_url},
            )

        async def hangup_call(self, external_call_id: str) -> bool:
            return True

    async def trigger_busy_webhook() -> None:
        await asyncio.sleep(0.08)
        await registry.notify_call_terminal(
            external_call_id="vobiz-ext-busy-1",
            outcome="busy",
            reason="USER_BUSY",
        )

    t_busy = asyncio.create_task(trigger_busy_webhook())
    busy_res = await svc.execute_telephony_call(
        campaign_id=campaign_id,
        campaign_student_id=cs_id,
        telephony_provider=_StubVobizProvider(),
        telephony_registry=registry,
        public_webhook_base_url="https://voice.example.com",
        public_ws_base_url="wss://voice.example.com",
        ring_timeout_seconds=1.5,
    )
    await t_busy
    assert busy_res.call_status in ("busy", "failed", "no_answer")
    async with db_mgr.session_factory() as s:
        cs_row = await s.get(CampaignStudent, cs_id)
        assert cs_row is not None
        assert cs_row.status == "pending"  # Never marked 'completed' prematurely

    # C. Answered call -> WS attaches -> execute_call() runs CascadeCallRunner cleanly
    cascade_ran_with_bridge: list[Any] = []

    async def fake_execute_call(self, **kwargs):
        cascade_ran_with_bridge.append((type(kwargs["audio_in"]).__name__, type(kwargs["audio_out"]).__name__))
        return VoiceExecutionResult(
            campaign_id=kwargs["campaign_id"],
            campaign_student_id=kwargs["campaign_student_id"],
            call_id=kwargs["call_id"],
            session_id=kwargs["session_id"],
            runner_rc=0,
            call_status="completed",
            usage_persisted=True,
        )

    monkeypatch.setattr(VoiceExecutionService, "execute_call", fake_execute_call)

    async def attach_ws_when_ready() -> None:
        for _ in range(40):
            cid = await registry.resolve_call_id_by_external("vobiz-ext-ok-2")
            if cid:
                token, _ = await registry.issue_stream_token(call_id=cid, ttl_seconds=60)
                bridge = await registry.consume_stream_token_and_attach(call_id=cid, token=token)
                ws = _FakeWebSocket(
                    [
                        {
                            "event": "start",
                            "streamId": "str-ok-2",
                            "callId": "vobiz-ext-ok-2",
                            "mediaFormat": {"encoding": "audio/x-l16", "sampleRate": 16000},
                        },
                        {"event": "stop"},
                    ]
                )
                asyncio.create_task(bridge.handle_websocket(ws))
                return
            await asyncio.sleep(0.02)

    class _StubVobizOkProvider:
        provider_name = "vobiz"
        async def initiate_call(self, **kwargs):
            return SimpleNamespace(
                provider_name="vobiz",
                external_call_id="vobiz-ext-ok-2",
                status=TelephonyCallStatus.INITIATED,
                raw_response={},
            )

        async def hangup_call(self, external_call_id: str) -> bool:
            return True

    attach_task = asyncio.create_task(attach_ws_when_ready())
    ok_res = await svc.execute_telephony_call(
        campaign_id=campaign_id,
        campaign_student_id=cs_id,
        telephony_provider=_StubVobizOkProvider(),
        telephony_registry=registry,
        public_webhook_base_url="https://voice.example.com",
        public_ws_base_url="wss://voice.example.com",
        ring_timeout_seconds=1.5,
    )
    await attach_task
    assert ok_res.call_status == "completed"
    assert cascade_ran_with_bridge == [("VobizAudioInputSource", "VobizAudioOutputSink")]

    await db_mgr.engine.dispose()


# ---------------------------------------------------------------------------
# 5. Stage 5 Step 2.2 Regression Tests (Findings 1, 6, 7)
# ---------------------------------------------------------------------------


def test_finding7_mulaw_inbound_defaults_to_8khz_and_preserves_override() -> None:
    pcm_8k = _sine_int16(440.0, 8000, 0.04, amp=9000)
    ulaw_bytes = ulaw_encode(pcm_8k)  # 320 bytes @ 8 kHz (40 ms)

    # Omitted input_sample_rate MUST default to 8000 Hz for G.711 mu-law and upsample to 16 kHz mono PCM16LE
    converted_default = convert_inbound_vobiz_audio(
        ulaw_bytes,
        content_type="audio/x-mulaw",
    )
    # 40 ms @ 16 kHz PCM16LE = 640 samples = 1280 bytes
    assert abs(len(converted_default) - 1280) <= 4

    # Explicit sample rate override stays honored
    converted_explicit_16k = convert_inbound_vobiz_audio(
        ulaw_bytes,
        content_type="audio/x-mulaw",
        input_sample_rate=16000,
        target_sample_rate=16000,
    )
    assert len(converted_explicit_16k) == 640


def test_finding6_ws_disconnect_during_pending_clear_audio_and_active_output_tasks() -> None:
    async def _run() -> None:
        send_started = asyncio.Event()
        release_send = asyncio.Event()

        class _SlowDisconnectWS(_FakeWebSocket):
            async def send_text(self, data: str) -> None:
                msg = json.loads(data)
                if msg.get("event") == "clearAudio":
                    send_started.set()
                    await release_send.wait()
                await super().send_text(data)

        bridge = VobizCallSessionBridge(
            call_id="call-clear-disconnect",
            target_sample_rate=16000,
            frame_duration_ms=20,
            prebuffer_frames=1,
            realtime_pacing=True,
        )
        ws = _SlowDisconnectWS()
        bridge.audio_out.bind_stream(websocket=ws, stream_id="stream-clear-1")

        # Start active playback task, then interrupt with clearAudio + disconnect mid-flight
        long_audio = _sine_int16(440.0, 22050, 0.8, amp=10000)
        play_task = asyncio.create_task(bridge.audio_out.play_audio(long_audio, 22050, 1, turn_id=1))
        await asyncio.sleep(0.04)
        bridge.audio_out.stop()  # Enqueues tracked clearAudio task
        await asyncio.wait_for(send_started.wait(), timeout=1.0)
        assert len(bridge.audio_out._pending_control_tasks) == 1

        # Close bridge while clearAudio send is still pending + playback active; must cancel/drain safely
        await bridge.close(websocket=ws, remote_disconnect=True)
        assert len(bridge.audio_out._pending_control_tasks) == 0
        play_res = await asyncio.wait_for(play_task, timeout=1.0)
        assert play_res.interrupted is True
        assert bridge.closed_event.is_set()
        assert bridge.audio_in.remote_hangup is True

    asyncio.run(_run())


def test_finding1_carrier_hangup_scenarios_and_local_mic_failure_and_cancellation(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        from config.settings import load_settings
        from runtime.transports import CallEventSink, CallSessionContext

        base_settings = load_settings()

        class _FakeSTT:
            def __init__(self, *, chunks_limit: int | None = None) -> None:
                self.connect_calls = 0
                self.chunks_sent = 0
                self.events_received = 0
                self._stop_rx = asyncio.Event()
                self._chunks_limit = chunks_limit

            async def connect(self) -> None:
                self.connect_calls += 1

            async def stream_audio(self, q: asyncio.Queue[bytes | None], *, stop_event: asyncio.Event, on_chunk_sent=None) -> None:
                while not stop_event.is_set():
                    item = await q.get()
                    if item is None:
                        return
                    self.chunks_sent += 1
                    if on_chunk_sent:
                        on_chunk_sent(item, self.chunks_sent)

            async def receive_transcripts(self, on_event) -> None:
                await self._stop_rx.wait()

            async def close(self) -> None:
                self._stop_rx.set()

        class _CapturingSink(CallEventSink):
            def __init__(self) -> None:
                self.outcomes: list[tuple[str, bool, str | None]] = []

            async def on_call_started(self, *, session_id: str, agent_id: str, mode: str) -> None:
                return None

            async def on_transcript_turn(self, **kwargs) -> None:
                return None

            async def on_latency_turn(self, **kwargs) -> None:
                return None

            async def on_call_completed(self, **kwargs) -> Path | None:
                self.outcomes.append(
                    (
                        str(kwargs["outcome"]),
                        bool(kwargs["completed_normally"]),
                        kwargs.get("error_message"),
                    )
                )
                return None

        class _FakeLLMRouter:
            def reset_conversation_history(self) -> None:
                return None

            async def generate_stream(self, **kwargs):
                yield "Namaste."

            async def close(self) -> None:
                return None

        class _FakeTTS:
            async def synthesize(self, *args, **kwargs):
                return TTSResult(
                    samples=_sine_int16(440.0, 22050, 0.05),
                    sample_rate=22050,
                    channels=1,
                )

            async def close(self) -> None:
                return None

        # A. Remote hangup during STT listening -> clean exit (rc=0), NO STT reconnect, NOT MicrophoneError
        bridge_stt = VobizCallSessionBridge(call_id="c-hangup-stt", realtime_pacing=False)
        ws_stt = _FakeWebSocket()
        pump_stt = asyncio.create_task(bridge_stt.handle_websocket(ws_stt))
        ws_stt.push_inbound({"event": "start", "streamId": "s1", "callId": "vc1", "mediaFormat": {"encoding": "audio/x-l16", "sampleRate": 16000}})
        await asyncio.wait_for(bridge_stt.started_event.wait(), timeout=1.0)

        stt_a = _FakeSTT()
        sink_a = _CapturingSink()
        ctx_a = CallSessionContext(
            session_id="sess-hangup-stt",
            agent_id="sara_post_admission",
            settings=base_settings,
            prompt_text="Namaste",
        )
        runner_a = CascadeCallRunner(
            ctx_a,
            audio_in=bridge_stt.audio_in,
            audio_out=bridge_stt.audio_out,
            event_sink=sink_a,
            stt_client=stt_a,
            tts_client=_FakeTTS(),
            llm_router=_FakeLLMRouter(),
            show_terminal_output=False,
        )

        async def _hangup_soon() -> None:
            await asyncio.sleep(0.08)
            ws_stt.push_inbound({"event": "stop"})

        h_task = asyncio.create_task(_hangup_soon())
        rc_a = await asyncio.wait_for(runner_a.run(), timeout=3.0)
        await h_task
        await asyncio.wait_for(pump_stt, timeout=1.0)
        assert rc_a == 0
        assert stt_a.connect_calls == 1  # Never triggered STT reconnection loop
        assert sink_a.outcomes and sink_a.outcomes[0][0] == "incomplete"  # Hangup before conversation finishes != error AND != completed
        assert sink_a.outcomes[0][2] is None  # No MicrophoneError message

        # B. Remote hangup during TTS playback -> playback stopped safely, rc=0, NO MicrophoneError
        bridge_tts = VobizCallSessionBridge(call_id="c-hangup-tts", realtime_pacing=True)
        ws_tts = _FakeWebSocket()
        pump_tts = asyncio.create_task(bridge_tts.handle_websocket(ws_tts))
        ws_tts.push_inbound({"event": "start", "streamId": "s2", "callId": "vc2", "mediaFormat": {"encoding": "audio/x-l16", "sampleRate": 16000}})
        await asyncio.wait_for(bridge_tts.started_event.wait(), timeout=1.0)

        play_task = asyncio.create_task(bridge_tts.audio_out.play_audio(_sine_int16(440.0, 22050, 1.0), 22050, 1, turn_id=1))
        await asyncio.sleep(0.05)
        ws_tts.finish_inbound()  # Abrupt WebSocket disconnect without explicit stop event
        await asyncio.wait_for(pump_tts, timeout=1.0)
        play_res = await asyncio.wait_for(play_task, timeout=1.0)
        assert play_res.interrupted is True
        assert bridge_tts.audio_in.remote_hangup is True

        # C. Verified completed conversation followed by normal carrier hangup -> completed_verified (rc=0)
        bridge_done = VobizCallSessionBridge(call_id="c-hangup-done", realtime_pacing=False)
        ws_done = _FakeWebSocket()
        pump_done = asyncio.create_task(bridge_done.handle_websocket(ws_done))
        ws_done.push_inbound({"event": "start", "streamId": "s3", "callId": "vc3", "mediaFormat": {"encoding": "audio/x-l16", "sampleRate": 16000}})
        await asyncio.wait_for(bridge_done.started_event.wait(), timeout=1.0)

        fake_adapter = SimpleNamespace(
            wrong_person_detected=False,
            security_state=SimpleNamespace(identity_verified=True),
            security_policy=SimpleNamespace(require_identity_verification=True),
            student=SimpleNamespace(student_id="stu-1", full_name="Aarav Sharma"),
            stage_label="COMPLETED",
            is_call_closed=True,
            get_summary=lambda: {"verified": True},
        )
        sink_done = _CapturingSink()
        ctx_done = CallSessionContext(
            session_id="sess-done",
            agent_id="sara_post_admission",
            settings=base_settings,
            prompt_text="Namaste",
            role_adapter=fake_adapter,
        )
        runner_done = CascadeCallRunner(
            ctx_done,
            audio_in=bridge_done.audio_in,
            audio_out=bridge_done.audio_out,
            event_sink=sink_done,
            stt_client=_FakeSTT(),
            tts_client=_FakeTTS(),
            llm_router=_FakeLLMRouter(),
            show_terminal_output=False,
        )
        asyncio.get_running_loop().call_later(0.08, lambda: ws_done.push_inbound({"event": "stop"}))
        rc_done = await asyncio.wait_for(runner_done.run(), timeout=3.0)
        await asyncio.wait_for(pump_done, timeout=1.0)
        assert rc_done == 0
        assert sink_done.outcomes[0][0] == "completed_verified"
        assert sink_done.outcomes[0][1] is True

        # D. Genuine local microphone failure -> MUST STILL raise MicrophoneError -> SessionOutcome.ERROR (rc=1)
        class _DeadLocalMic:
            def __init__(self) -> None:
                self.is_active = False
                self.stream_error = None
                self.device_name = "Local Broken USB Mic"
                self._q: asyncio.Queue[bytes | None] = asyncio.Queue()

            def start(self, loop):
                return self._q

            def stop(self) -> None:
                self._q.put_nowait(None)

            def close(self) -> None:
                self.stop()

        sink_mic_err = _CapturingSink()
        runner_mic_err = CascadeCallRunner(
            CallSessionContext(
                session_id="sess-mic-err",
                agent_id="sara_post_admission",
                settings=base_settings,
                prompt_text="Namaste",
            ),
            audio_in=_DeadLocalMic(),
            audio_out=VobizAudioOutputSink(realtime_pacing=False),
            event_sink=sink_mic_err,
            stt_client=_FakeSTT(),
            tts_client=_FakeTTS(),
            llm_router=_FakeLLMRouter(),
            show_terminal_output=False,
        )
        rc_mic_err = await asyncio.wait_for(runner_mic_err.run(), timeout=3.0)
        assert rc_mic_err == 1
        assert sink_mic_err.outcomes[0][0] == "error"
        assert "Local Broken USB Mic" in (sink_mic_err.outcomes[0][2] or "")

    asyncio.run(_run())


def test_finding1_explicit_worker_cancellation_cleans_telephony_session(tmp_path: Path) -> None:
    async def _run() -> None:
        db_file = tmp_path / "stage5_cancel.db"
        fernet_key = Fernet.generate_key().decode("utf-8")
        encryptor = CredentialEncryptor(fernet_key)
        db_mgr = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
        async with db_mgr.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async with db_mgr.session_factory() as s:
            agent = Agent(agent_key="sara_post_admission", display_name="Sara", agent_type="specialized")
            prompt = Prompt(agent=agent, prompt_name="p")
            pv = PromptVersion(prompt=prompt, version_number=1, prompt_content="Namaste", status="published")
            stt_p = ProviderProfile(name="s1", provider_type="stt", provider_name="sarvam", model_name="saaras:v4", encrypted_credentials=encryptor.encrypt("k1"))
            llm_p = ProviderProfile(name="l1", provider_type="llm", provider_name="gemini", model_name="gemini-3.5-flash-lite", encrypted_credentials=encryptor.encrypt("k2"))
            tts_p = ProviderProfile(name="t1", provider_type="tts", provider_name="sarvam", model_name="bulbul:v4-flash", encrypted_credentials=encryptor.encrypt("k3"))
            tel_cfg = {
                "auth_id": "AID",
                "from_number": "911408001234",
                "number_category": "1601_service",
                "agent_calling_classification": "service_transactional",
                "consent_verified": True,
                "allow_outside_promotional_hours_if_service": True,
                "deployment_region": "ap-south-1",
            }
            tel_p = ProviderProfile(name="v1", provider_type="telephony", provider_name="vobiz", model_name="vobiz-pstn", encrypted_credentials=encryptor.encrypt("vobiz-sec"), configuration=tel_cfg)
            stu = Student(student_name="Aarav", phone_number="+919876543210", additional_data={"consent_granted": True})
            camp = Campaign(campaign_name="CampCancel", agent=agent, status="running", total_students=1)
            s.add_all([agent, prompt, pv, stt_p, llm_p, tts_p, tel_p, stu, camp])
            await s.flush()
            cs = CampaignStudent(campaign_id=camp.id, student_id=stu.id, status="pending")
            snap = CampaignConfigSnapshot(
                campaign_id=camp.id,
                provider_configuration_snapshot={
                    "stt": {"profile_id": str(stt_p.id), "provider_name": "sarvam", "model_name": "saaras:v4", "configuration": {}},
                    "llm": {"profile_id": str(llm_p.id), "provider_name": "gemini", "model_name": "gemini-3.5-flash-lite", "configuration": {}},
                    "tts": {"profile_id": str(tts_p.id), "provider_name": "sarvam", "model_name": "bulbul:v4-flash", "configuration": {}},
                    "telephony": {"profile_id": str(tel_p.id), "provider_name": "vobiz", "model_name": "vobiz-pstn", "configuration": tel_cfg},
                },
                prompt_configuration_snapshot={"agent_key": "sara_post_admission", "prompt_content": "Namaste"},
                campaign_settings_snapshot={},
            )
            s.add_all([cs, snap])
            await s.commit()
            camp_id, cs_id = camp.id, cs.id

        hangup_called = False

        class _SlowProvider:
            provider_name = "vobiz"
            async def initiate_call(self, **kwargs):
                return SimpleNamespace(external_call_id="ext-cancel-1", status=TelephonyCallStatus.INITIATED, raw_response={})
            async def hangup_call(self, external_call_id: str) -> bool:
                nonlocal hangup_called
                hangup_called = True
                return True

        reg = TelephonySessionRegistry(worker_id="w-cancel", default_ws_base_url="wss://voice.example.com")
        svc = VoiceExecutionService(
            session_factory=db_mgr.session_factory,
            encryptor=encryptor,
            telephony_enabled=True,
        )
        exec_task = asyncio.create_task(
            svc.execute_telephony_call(
                campaign_id=camp_id,
                campaign_student_id=cs_id,
                telephony_provider=_SlowProvider(),
                telephony_registry=reg,
                public_webhook_base_url="https://voice.example.com",
                public_ws_base_url="wss://voice.example.com",
                ring_timeout_seconds=10.0,
            )
        )
        for _ in range(40):
            if await reg.resolve_call_id_by_external("ext-cancel-1"):
                break
            await asyncio.sleep(0.02)

        exec_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await exec_task

        assert hangup_called is True
        assert await reg.resolve_call_id_by_external("ext-cancel-1") is None
        await db_mgr.engine.dispose()

    asyncio.run(_run())
