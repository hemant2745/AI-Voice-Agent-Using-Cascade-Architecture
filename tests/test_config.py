"""Unit tests for configuration loading and logging setup."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

import main as app_main
from config.logger import setup_logging
from config.settings import ConfigurationError, load_settings

ENV_KEYS = (
    "SARVAM_API_KEY",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "GEMINI_TIMEOUT_SECONDS",
    "GEMINI_FIRST_TOKEN_TIMEOUT_SECONDS",
    "GEMINI_MAX_HISTORY_TURNS",
    "PRIMARY_LLM_PROVIDER",
    "PRIMARY_LLM_MODEL",
    "PRIMARY_LLM_TIMEOUT_SECONDS",
    "PRIMARY_LLM_RETRY_LIMIT",
    "FALLBACK_LLM_ENABLED",
    "FALLBACK_LLM_PROVIDER",
    "FALLBACK_LLM_MODEL",
    "FALLBACK_LLM_TIMEOUT_SECONDS",
    "FALLBACK_LLM_RETRY_LIMIT",
    "FALLBACK_LLM_API_KEY",
    "SARVAM_TTS_MODEL",
    "SARVAM_TTS_SPEAKER",
    "SARVAM_TTS_TIMEOUT_SECONDS",
    "SARVAM_TTS_LANGUAGE_MODE",
    "SARVAM_TTS_OUTPUT_CODEC",
    "SARVAM_TTS_PACE",
    "SARVAM_TTS_PITCH",
    "SARVAM_TTS_LOUDNESS",
    "SARVAM_TTS_TEMPERATURE",
    "TTS_POST_PLAYBACK_DELAY_SECONDS",
    "AUDIO_QUEUE_SIZE",
    "AUDIO_NOISE_CANCELLATION_ENABLED",
    "AUDIO_NOISE_CANCELLATION_BACKEND",
    "AUDIO_NOISE_CANCELLATION_STRENGTH",
    "AUDIO_NOISE_CANCELLATION_FAIL_OPEN",
    "AUDIO_NOISE_CANCELLATION_DEBUG",
    "VAD_ENABLED",
    "VAD_RMS_THRESHOLD",
    "VAD_MIN_SPEECH_DURATION_MS",
    "VAD_SILENCE_DURATION_MS",
    "VAD_PREROLL_CHUNKS",
    "BARGE_IN_ENABLED",
    "BARGE_IN_RMS_THRESHOLD",
    "BARGE_IN_ECHO_RATIO",
    "BARGE_IN_MIN_CONSECUTIVE_CHUNKS",
    "PROJECT_NAME",
    "AGENT_NAME",
    "AGENT_PROMPT_PATH",
    "LOG_LEVEL",
    "SARVAM_STT_MODEL",
    "SARVAM_STT_LANGUAGE",
    "SARVAM_STT_MODE",
    "SARVAM_STT_STREAM_TYPE",
    "SARVAM_STT_ENDPOINTING",
    "AUDIO_SAMPLE_RATE",
    "AUDIO_CHANNELS",
    "AUDIO_CHUNK_DURATION_MS",
    "AUDIO_DEVICE_INDEX",
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ENV_KEYS:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def _cleanup_root_logger_handlers() -> Iterator[None]:
    yield
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()


def test_load_settings_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Valid .env configuration loads Phase 1 and Phase 2 fields and hides API keys."""
    _clear_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "SARVAM_API_KEY=test-sarvam-secret",
                "GEMINI_API_KEY=test-gemini-secret",
                "GEMINI_MODEL=gemini-4-hydrogen",
                "GEMINI_TIMEOUT_SECONDS=25",
                "GEMINI_MAX_HISTORY_TURNS=8",
                "PROJECT_NAME=College Vidya AI Voice Agent",
                "AGENT_NAME=Sara",
                "LOG_LEVEL=DEBUG",
                "SARVAM_STT_MODEL=saaras:v4",
                "SARVAM_STT_LANGUAGE=auto",
                "SARVAM_STT_MODE=codemix",
                "SARVAM_STT_STREAM_TYPE=fast",
                "SARVAM_STT_ENDPOINTING=vad",
                "AUDIO_SAMPLE_RATE=16000",
                "AUDIO_CHANNELS=1",
                "AUDIO_CHUNK_DURATION_MS=100",
                "AUDIO_DEVICE_INDEX=2",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(env_path=env_file, require_api_keys=True, override_env=True)

    assert settings.sarvam_api_key == "test-sarvam-secret"
    assert settings.gemini_api_key == "test-gemini-secret"
    assert settings.gemini_model == "gemini-4-hydrogen"
    assert settings.gemini_timeout_seconds == 25.0
    assert settings.gemini_max_history_turns == 8
    assert settings.project_name == "College Vidya AI Voice Agent"
    assert settings.agent_name == "Sara"
    assert settings.log_level == "DEBUG"
    assert settings.sarvam_stt_model == "saaras:v4"
    assert settings.sarvam_stt_language == "auto"
    assert settings.sarvam_stt_mode == "codemix"
    assert settings.sarvam_stt_stream_type == "fast"
    assert settings.sarvam_stt_endpointing == "vad"
    assert settings.audio_sample_rate == 16000
    assert settings.audio_channels == 1
    assert settings.audio_chunk_duration_ms == 100
    assert settings.audio_device_index == 2
    assert settings.missing_api_keys() == []
    assert "test-sarvam-secret" not in repr(settings)
    assert "test-gemini-secret" not in repr(settings)


def test_load_settings_missing_required_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing API keys or model name raise a clear ConfigurationError."""
    _clear_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text("LOG_LEVEL=INFO\n", encoding="utf-8")

    with pytest.raises(ConfigurationError) as exc_info:
        load_settings(env_path=env_file, require_api_keys=True, override_env=True)

    message = str(exc_info.value)
    assert "SARVAM_API_KEY" in message
    assert "GEMINI_API_KEY" in message
    assert "GEMINI_MODEL" in message


def test_load_settings_allows_missing_gemini_when_not_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 2 config loading succeeds with only SARVAM_API_KEY when Gemini is unused."""
    _clear_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text("SARVAM_API_KEY=test-sarvam-secret\n", encoding="utf-8")

    settings = load_settings(
        env_path=env_file,
        require_api_keys=True,
        require_gemini=False,
        override_env=True,
    )

    assert settings.sarvam_api_key == "test-sarvam-secret"
    assert settings.audio_sample_rate == 16000


def test_load_settings_invalid_log_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unsupported LOG_LEVEL values raise ConfigurationError."""
    _clear_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "SARVAM_API_KEY=test-sarvam-secret",
                "GEMINI_API_KEY=test-gemini-secret",
                "GEMINI_MODEL=gemini-2.5-flash",
                "LOG_LEVEL=VERBOSE",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="Invalid LOG_LEVEL"):
        load_settings(env_path=env_file, require_api_keys=True, override_env=True)


@pytest.mark.parametrize(
    ("env_line", "error_pattern"),
    [
        ("AUDIO_SAMPLE_RATE=44100", "Invalid AUDIO_SAMPLE_RATE"),
        ("AUDIO_CHANNELS=2", "Invalid AUDIO_CHANNELS"),
        ("AUDIO_CHUNK_DURATION_MS=abc", "Invalid integer value"),
        ("AUDIO_DEVICE_INDEX=-1", "Device index must be >= 0"),
    ],
)
def test_load_settings_invalid_audio_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env_line: str,
    error_pattern: str,
) -> None:
    """Invalid audio configuration values raise clear ConfigurationError."""
    _clear_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"SARVAM_API_KEY=test-sarvam-secret\n{env_line}\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match=error_pattern):
        load_settings(
            env_path=env_file,
            require_api_keys=True,
            require_gemini=False,
            override_env=True,
        )


@pytest.mark.parametrize(
    ("env_line", "error_pattern"),
    [
        ("AUDIO_QUEUE_SIZE=2", "Invalid AUDIO_QUEUE_SIZE"),
        ("VAD_ENABLED=maybe", "Invalid boolean value"),
        ("VAD_RMS_THRESHOLD=-5", "Invalid VAD_RMS_THRESHOLD"),
        ("VAD_SILENCE_DURATION_MS=50", "Invalid VAD_SILENCE_DURATION_MS"),
        ("BARGE_IN_ECHO_RATIO=0.5", "Invalid BARGE_IN_ECHO_RATIO"),
        ("BARGE_IN_MIN_CONSECUTIVE_CHUNKS=0", "Invalid BARGE_IN_MIN_CONSECUTIVE_CHUNKS"),
    ],
)
def test_load_settings_rejects_invalid_phase5_vad_and_barge_in_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env_line: str,
    error_pattern: str,
) -> None:
    """Rejects invalid VAD, barge-in, and queue size settings clearly."""
    _clear_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"SARVAM_API_KEY=test-sarvam-secret\n{env_line}\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match=error_pattern):
        load_settings(
            env_path=env_file,
            require_api_keys=True,
            require_gemini=False,
            override_env=True,
        )


def test_setup_logging_writes_formatted_file_and_redacts_secrets(
    tmp_path: Path,
) -> None:
    """Logging writes timestamped records to logs/ and redacts credentials."""
    secret_value = "super-secret-api-key-123"
    logger = setup_logging(
        log_level="INFO",
        log_dir=tmp_path,
        log_filename="test_agent.log",
        secrets_to_redact=(secret_value,),
    )

    logger.info("Phase 2 test message with secret=%s", secret_value)

    for handler in logging.getLogger().handlers:
        handler.flush()

    log_file = tmp_path / "test_agent.log"
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "INFO" in content
    assert "Phase 2 test message" in content
    assert secret_value not in content
    assert "[REDACTED]" in content
    assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", content)


def test_main_reports_missing_sarvam_key_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing SARVAM_API_KEY fails fast with a clear configuration message."""
    _clear_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text("LOG_LEVEL=INFO\n", encoding="utf-8")

    monkeypatch.setattr(
        app_main,
        "load_settings",
        lambda **kwargs: load_settings(
            env_path=env_file,
            require_api_keys=kwargs.get("require_api_keys", True),
            require_gemini=kwargs.get("require_gemini", False),
            override_env=True,
        ),
    )
    monkeypatch.setattr(
        app_main,
        "setup_logging",
        lambda **kwargs: setup_logging(
            log_level=kwargs.get("log_level", "INFO"),
            log_dir=tmp_path,
            secrets_to_redact=kwargs.get("secrets_to_redact", ()),
        ),
    )

    exit_code = app_main.run([])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "SARVAM_API_KEY" in captured.out


@pytest.mark.parametrize(
    ("env_line", "error_pattern"),
    [
        ("SARVAM_TTS_SPEAKER=shubh", "Bulbul v4 persona speaker ID"),
        ("SARVAM_TTS_SPEAKER=priya", "Bulbul v4 persona speaker ID"),
        ("SARVAM_TTS_PACE=3.0", "Invalid SARVAM_TTS_PACE"),
        ("SARVAM_TTS_PITCH=1.0", "Invalid SARVAM_TTS_PITCH"),
        ("SARVAM_TTS_TEMPERATURE=2.0", "Invalid SARVAM_TTS_TEMPERATURE"),
    ],
)
def test_load_settings_rejects_invalid_tts_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env_line: str,
    error_pattern: str,
) -> None:
    """Rejects invalid TTS settings and legacy v3 speaker names with bulbul:v4-flash."""
    _clear_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"SARVAM_API_KEY=test-sarvam-secret\n{env_line}\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match=error_pattern):
        load_settings(
            env_path=env_file,
            require_api_keys=True,
            require_gemini=False,
            override_env=True,
        )


@pytest.mark.parametrize(
    ("env_line", "error_pattern"),
    [
        ("AUDIO_QUEUE_SIZE=2", "Invalid AUDIO_QUEUE_SIZE"),
        ("VAD_ENABLED=maybe", "Invalid boolean value"),
        ("VAD_RMS_THRESHOLD=-5", "Invalid VAD_RMS_THRESHOLD"),
        ("VAD_SILENCE_DURATION_MS=50", "Invalid VAD_SILENCE_DURATION_MS"),
        ("BARGE_IN_ECHO_RATIO=0.5", "Invalid BARGE_IN_ECHO_RATIO"),
        ("BARGE_IN_MIN_CONSECUTIVE_CHUNKS=0", "Invalid BARGE_IN_MIN_CONSECUTIVE_CHUNKS"),
    ],
)
def test_load_settings_rejects_invalid_phase5_vad_and_barge_in_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env_line: str,
    error_pattern: str,
) -> None:
    """Rejects invalid VAD, barge-in, and queue size settings clearly."""
    _clear_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"SARVAM_API_KEY=test-sarvam-secret\n{env_line}\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match=error_pattern):
        load_settings(
            env_path=env_file,
            require_api_keys=True,
            require_gemini=False,
            override_env=True,
        )
