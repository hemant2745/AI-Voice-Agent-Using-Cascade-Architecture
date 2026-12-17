"""Phase 1 privacy, log rotation, VAD log level, and .env redaction tests."""

from __future__ import annotations

import asyncio
import json
import logging
import logging.handlers
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import main as app_main
from audio.vad import BargeInDetector
from config.logger import (
    DEFAULT_LOG_BACKUP_COUNT,
    DEFAULT_LOG_MAX_BYTES,
    setup_logging,
)
from config.settings import Settings
from runtime.call_loop import _TerminalPipelineDisplay
from services.sarvam_stt import SarvamSTT, TranscriptEvent
from storage import CallMode, SessionOutcome, Speaker, SQLiteCallStorage, sanitize_transcript_for_log


def _pcm_chunk(amplitude: int, samples: int = 1600) -> bytes:
    return np.full(samples, amplitude, dtype=np.int16).tobytes()


def test_sanitize_transcript_for_log_masks_pii_and_preserves_uuids() -> None:
    sample_uuid = "119b42ff-3045-46a2-8089-727b93570c7e"
    raw = (
        f"Session {sample_uuid} | Aarav Sharma | phone 9876543210 | alt 09876543210 | "
        "email aarav.sharma@example.com | aadhaar 1234 5678 9012 | pan ABCDE1234F | "
        "my OTP is 458912 | secret fb-secret-key-999"
    )
    masked = sanitize_transcript_for_log(
        raw,
        secrets=("fb-secret-key-999",),
        sensitive_values=("Aarav Sharma",),
    )
    assert sample_uuid in masked
    assert "Aarav Sharma" not in masked
    assert "9876543210" not in masked
    assert "09876543210" not in masked
    assert "aarav.sharma@example.com" not in masked
    assert "1234 5678 9012" not in masked
    assert "ABCDE1234F" not in masked
    assert "458912" not in masked
    assert "fb-secret-key-999" not in masked
    assert "[REDACTED_PII]" in masked
    assert "[REDACTED_PHONE]" in masked
    assert "[REDACTED_EMAIL]" in masked
    assert "[REDACTED_AADHAAR]" in masked
    assert "[REDACTED_PAN]" in masked
    assert "[REDACTED_OTP]" in masked
    assert "[REDACTED]" in masked


def test_terminal_display_and_stt_debug_logs_mask_personal_data(
    caplog: pytest.LogCaptureFixture,
) -> None:
    test_logger = logging.getLogger("test.phase1.display")
    display = _TerminalPipelineDisplay(
        "Sara",
        test_logger,
        secrets_to_redact=("fb-key-xyz-123",),
        sensitive_values=("Vikram Patel",),
    )

    with caplog.at_level(logging.INFO, logger="test.phase1.display"):
        display.handle_event(
            TranscriptEvent(
                kind="final",
                text="Haan main Vikram Patel bol raha hoon mera number 9876543210 email vikram@test.com",
                language="hi-IN",
                utterance_idx=1,
            )
        )

    assert "Vikram Patel" not in caplog.text
    assert "9876543210" not in caplog.text
    assert "vikram@test.com" not in caplog.text
    assert "[REDACTED_PII]" in caplog.text
    assert "[REDACTED_PHONE]" in caplog.text
    assert "[REDACTED_EMAIL]" in caplog.text

    caplog.clear()
    settings = Settings(
        sarvam_api_key="sarvam-test-key",
        gemini_api_key="gemini-test-key",
        fallback_llm_api_key="fb-key-xyz-123",
    )
    stt = SarvamSTT(settings, client_factory=lambda _k: object())

    class _FakeSocket:
        def __init__(self, events: list[dict[str, Any]]) -> None:
            self._events = iter(events)

        def __aiter__(self) -> _FakeSocket:
            return self

        async def __anext__(self) -> dict[str, Any]:
            try:
                return next(self._events)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    stt._socket = _FakeSocket(
        [
            {
                "event": "transcript.partial",
                "text": "mera aadhaar 1234 5678 9012 aur 9876543210",
                "language": "hi-IN",
                "utterance_idx": 2,
            }
        ]
    )
    with caplog.at_level(logging.DEBUG, logger="college_vidya_agent.sarvam_stt"):
        asyncio.run(stt.receive_transcripts(lambda _ev: None))

    assert "1234 5678 9012" not in caplog.text
    assert "9876543210" not in caplog.text
    assert "[REDACTED_AADHAAR]" in caplog.text
    assert "[REDACTED_PHONE]" in caplog.text


def test_setup_logging_rotates_files_10mb_x_5_and_redacts_fallback_key(tmp_path: Path) -> None:
    assert DEFAULT_LOG_MAX_BYTES == 10 * 1024 * 1024
    assert DEFAULT_LOG_BACKUP_COUNT == 5

    logger = setup_logging(
        log_level="INFO",
        log_dir=tmp_path,
        log_filename="agent.log",
        secrets_to_redact=("sarvam-k1", "gemini-k2", "fallback-k3"),
        max_bytes=200,
        backup_count=5,
    )
    rotating_handlers = [
        h
        for h in logging.getLogger().handlers
        if isinstance(h, logging.handlers.RotatingFileHandler)
    ]
    assert len(rotating_handlers) == 1
    assert rotating_handlers[0].maxBytes == 200
    assert rotating_handlers[0].backupCount == 5

    for idx in range(12):
        logger.info("log line %02d fallback=fallback-k3 padding=%s", idx, "x" * 60)

    for handler in logging.getLogger().handlers:
        handler.flush()

    log_files = list(tmp_path.glob("agent.log*"))
    assert len(log_files) >= 2
    assert len(log_files) <= 6
    for path in log_files:
        assert "fallback-k3" not in path.read_text(encoding="utf-8")


def test_barge_in_per_chunk_logs_are_debug_only(caplog: pytest.LogCaptureFixture) -> None:
    detector = BargeInDetector(
        enabled=True,
        rms_threshold=800.0,
        echo_ratio=1.5,
        min_consecutive_chunks=2,
    )
    with caplog.at_level(logging.INFO, logger="college_vidya_agent.vad"):
        detector.process_chunk_during_playback(_pcm_chunk(100), playback_rms=100.0)
        detector.process_chunk_during_playback(_pcm_chunk(1500), playback_rms=100.0)

    assert "Playback monitor:" not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="college_vidya_agent.vad"):
        detector.process_chunk_during_playback(_pcm_chunk(1600), playback_rms=100.0)
    assert "Barge-in triggered:" in caplog.text


def test_storage_cli_loads_env_redaction_without_printing_or_mutating_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "calls.db"
    env_path = tmp_path / ".env"
    export_dir = tmp_path / "exports"
    env_path.write_text(
        "SARVAM_API_KEY=dotenv-sarvam-secret-111\n"
        "GEMINI_API_KEY=dotenv-gemini-secret-222\n"
        "FALLBACK_LLM_API_KEY=dotenv-fallback-secret-333\n",
        encoding="utf-8",
    )

    for key in ("SARVAM_API_KEY", "GEMINI_API_KEY", "FALLBACK_LLM_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    sid = "33333333-3333-3333-3333-333333333333"

    async def _seed() -> None:
        storage = SQLiteCallStorage(db_path)
        await storage.initialize()
        await storage.start_session(session_id=sid, mode=CallMode.GENERAL)
        await storage.add_message(
            session_id=sid,
            turn_number=1,
            speaker=Speaker.STUDENT,
            message_text="leaked dotenv-sarvam-secret-111 and dotenv-fallback-secret-333",
            workflow_stage="active",
            response_source="stt_final",
        )
        await storage.finalize_session(
            session_id=sid,
            duration_seconds=5.0,
            session_outcome=SessionOutcome.INCOMPLETE,
            error_message="err dotenv-gemini-secret-222",
        )
        await storage.close()

    asyncio.run(_seed())
    monkeypatch.setattr(app_main, "DEFAULT_ENV_PATH", env_path)
    monkeypatch.setattr(app_main, "DEFAULT_EXPORT_DIR", export_dir)

    assert app_main.main(["--show-call", sid, "--db-path", str(db_path)]) == 0
    out = capsys.readouterr().out
    assert "dotenv-sarvam-secret-111" not in out
    assert "dotenv-gemini-secret-222" not in out
    assert "dotenv-fallback-secret-333" not in out
    assert "[REDACTED]" in out

    # Ensure os.environ was not mutated by reading .env for redaction.
    assert "SARVAM_API_KEY" not in os.environ
    assert "GEMINI_API_KEY" not in os.environ
    assert "FALLBACK_LLM_API_KEY" not in os.environ

    assert (
        app_main.main(
            ["--export-call", sid, "--format", "json", "--db-path", str(db_path)]
        )
        == 0
    )
    capsys.readouterr()
    exported_json = json.loads((export_dir / f"call_{sid}.json").read_text(encoding="utf-8"))
    dumped = json.dumps(exported_json)
    assert "dotenv-sarvam-secret-111" not in dumped
    assert "dotenv-gemini-secret-222" not in dumped
    assert "dotenv-fallback-secret-333" not in dumped


def test_cli_run_passes_fallback_key_to_setup_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_secrets: list[tuple[str, ...]] = []
    fake_settings = Settings(
        sarvam_api_key="s-key",
        gemini_api_key="g-key",
        fallback_llm_api_key="fb-key",
    )
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: fake_settings)
    monkeypatch.setattr(
        app_main,
        "_resolve_cli_agent_profile",
        lambda _args, base_settings: SimpleNamespace(
            profile=SimpleNamespace(
                agent_id="sara_post_admission",
                accepts_student_file=True,
                context_fields=(),
            ),
            settings=base_settings,
        ),
    )

    def _fake_setup_logging(**kwargs: Any) -> logging.Logger:
        captured_secrets.append(tuple(kwargs.get("secrets_to_redact", ())))
        return logging.getLogger("test.phase1.cli")

    monkeypatch.setattr(app_main, "setup_logging", _fake_setup_logging)

    async def _fake_run(*_args: Any, **_kwargs: Any) -> int:
        return 0

    monkeypatch.setattr(app_main, "run_realtime_stt", _fake_run)
    assert app_main.run(["--agent", "sara"]) == 0
    assert captured_secrets == [("s-key", "g-key", "fb-key")]
