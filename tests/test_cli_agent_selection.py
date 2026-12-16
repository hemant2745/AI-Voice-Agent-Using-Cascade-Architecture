"""Phase 9.5b tests for CLI `--agent` / `--agent-profile` selection and runtime wiring."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import main as app_main
from config.settings import BASE_DIR, Settings
from engine import (
    ConversationEngine,
    load_agent_profile,
    load_agent_profile_from_file,
)
from llm import FallbackLLMRouter, LLMRequest, LLMResponse, LLMTimeoutError
from services.sarvam_tts import TTSResult
from storage import SQLiteCallStorage
from workflows import StudentContext


class _RecordingProvider:
    def __init__(self, provider_name: str, model_name: str, outcomes: list[Any]) -> None:
        self._provider_name = provider_name
        self._model_name = model_name
        self._outcomes = list(outcomes)
        self.requests: list[LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def close(self) -> None:
        return None


def _base_settings(tmp_path: Path) -> Settings:
    return Settings(
        sarvam_api_key="dummy-sarvam-key",
        gemini_api_key="dummy-gemini-key",
        gemini_model="gemini-sara-default",
        primary_llm_model="gemini-sara-default",
        agent_name="Sara",
        agent_prompt_path=Path("prompts/sara_system_prompt.txt"),
        sara_system_prompt_path=Path("prompts/sara_system_prompt.txt"),
        sarvam_stt_language="auto",
        sarvam_tts_speaker="aparna_hi_customer",
        tts_post_playback_delay_seconds=0.0,
        log_dir=tmp_path / "logs",
    )


def test_cli_parse_args_agent_defaults_and_mutual_exclusivity() -> None:
    default_args = app_main._parse_args([])
    assert default_args.agent is None
    assert default_args.agent_profile is None

    sara_args = app_main._parse_args(["--agent", "sara"])
    assert sara_args.agent == "sara"
    assert sara_args.agent_profile is None

    profile_args = app_main._parse_args(["--agent-profile", "custom_profile.json"])
    assert profile_args.agent is None
    assert profile_args.agent_profile == "custom_profile.json"

    with pytest.raises(SystemExit) as exc_info:
        app_main._parse_args(["--agent", "sara", "--agent-profile", "custom_profile.json"])
    assert exc_info.value.code == 2


def test_run_no_args_and_agent_sara_both_select_default_sara_general(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[Settings, Any]] = []

    async def _fake_run_realtime_stt(
        settings: Settings,
        _logger: logging.Logger,
        *,
        device_index: int | None = None,
        student: StudentContext | None = None,
        **_kw: Any,
    ) -> int:
        seen.append((settings, student))
        return 0

    base = _base_settings(tmp_path)
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: base)
    monkeypatch.setattr(app_main, "setup_logging", lambda **_kw: logging.getLogger("test_sara_cli"))
    monkeypatch.setattr(app_main, "run_realtime_stt", _fake_run_realtime_stt)

    assert app_main.run([]) == 0
    assert app_main.run(["--agent", "sara"]) == 0
    assert len(seen) == 2
    for resolved_settings, student in seen:
        assert student is None
        assert resolved_settings.agent_name == "Sara"
        assert resolved_settings.agent_prompt_path == Path("prompts/sara_system_prompt.txt").resolve()
        assert resolved_settings.gemini_model == "gemini-sara-default"


def test_run_with_agent_profile_applies_isolated_settings_and_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt_file = tmp_path / "support_prompt.txt"
    prompt_file.write_text("SUPPORT_ONLY_PROMPT: Assist with support tickets.", encoding="utf-8")
    profile_file = tmp_path / "support_profile.json"
    profile_file.write_text(
        json.dumps(
            {
                "agent_id": "support",
                "agent_name": "SupportBot",
                "prompt_path": str(prompt_file),
                "llm_model": "gemini-support-v1",
                "stt_language": "en-IN",
                "tts_speaker": "anushka_en_support",
                "tts_language_mode": "en-IN",
            }
        ),
        encoding="utf-8",
    )

    seen_settings: list[Settings] = []

    async def _fake_run_realtime_stt(
        settings: Settings,
        _logger: logging.Logger,
        **_kw: Any,
    ) -> int:
        seen_settings.append(settings)
        return 0

    base = _base_settings(tmp_path)
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: base)
    monkeypatch.setattr(app_main, "setup_logging", lambda **_kw: logging.getLogger("test_profile_cli"))
    monkeypatch.setattr(app_main, "run_realtime_stt", _fake_run_realtime_stt)

    rc = app_main.run(["--agent-profile", str(profile_file)])
    assert rc == 0
    assert len(seen_settings) == 1
    selected = seen_settings[0]
    assert selected.agent_name == "SupportBot"
    assert selected.agent_prompt_path == prompt_file.resolve()
    assert selected.gemini_model == "gemini-support-v1"
    assert selected.primary_llm_model == "gemini-support-v1"
    assert selected.sarvam_stt_language == "en-IN"
    assert selected.sarvam_tts_speaker == "anushka_en_support"
    # Base Settings remains unmutated
    assert base.agent_name == "Sara"
    assert base.gemini_model == "gemini-sara-default"
    assert base.sarvam_tts_speaker == "aparna_hi_customer"


def test_invalid_agent_profile_and_unknown_agent_fail_without_sara_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = False

    async def _fail_if_called(*_a: Any, **_kw: Any) -> int:
        nonlocal called
        called = True
        return 0

    base = _base_settings(tmp_path)
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: base)
    monkeypatch.setattr(app_main, "setup_logging", lambda **_kw: logging.getLogger("test_invalid_cli"))
    monkeypatch.setattr(app_main, "run_realtime_stt", _fail_if_called)

    # Missing profile file
    assert app_main.run(["--agent-profile", str(tmp_path / "missing.json")]) == 1
    # Unknown named agent
    assert app_main.run(["--agent", "support"]) == 1
    # Profile pointing to missing prompt
    bad_profile = tmp_path / "bad_profile.json"
    bad_profile.write_text(
        json.dumps(
            {
                "agent_id": "booking",
                "agent_name": "BookingBot",
                "prompt_path": str(tmp_path / "missing_prompt.txt"),
            }
        ),
        encoding="utf-8",
    )
    assert app_main.run(["--agent-profile", str(bad_profile)]) == 1
    assert called is False


def test_selected_profile_reaches_provider_construction_and_primary_fallback_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt_file = tmp_path / "booking_prompt.txt"
    prompt_file.write_text("BOOKING_SYSTEM_PROMPT: Manage appointment slots.", encoding="utf-8")
    profile_file = tmp_path / "booking_profile.json"
    profile_file.write_text(
        json.dumps(
            {
                "agent_id": "booking",
                "agent_name": "BookingBot",
                "prompt_path": str(prompt_file),
                "llm_model": "gemini-booking-v2",
                "stt_language": "en-IN",
                "tts_speaker": "vikram_hi_sales",
            }
        ),
        encoding="utf-8",
    )
    loaded_profile = load_agent_profile_from_file(profile_file, base_settings=_base_settings(tmp_path))

    seen_gemini_settings: list[Settings] = []
    seen_tts_settings: list[Settings] = []

    class _FakeMic:
        capture_sample_rate = 16000
        capture_channels = 1
        needs_resampling = False

        def __init__(self, **_kw: Any) -> None:
            pass

        def resolve_device(self) -> Any:
            return SimpleNamespace(index=0, name="DummyMic", is_default=False)

        def close(self) -> None:
            return None

    class _FakeGeminiClient:
        def __init__(self, s: Settings) -> None:
            seen_gemini_settings.append(s)
            self.model = s.gemini_model
            self.system_prompt = ""

        async def close(self) -> None:
            return None

    class _FakeTTS:
        def __init__(self, s: Settings) -> None:
            seen_tts_settings.append(s)

        async def synthesize(self, _text: str, **_kw: Any) -> TTSResult:
            return TTSResult(
                samples=np.full(200, 100, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="en-IN",
                duration_seconds=0.01,
            )

        async def close(self) -> None:
            return None

    class _FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    captured_engines: list[ConversationEngine] = []
    orig_worker = app_main._llm_tts_worker

    async def _spy_worker(*args: Any, **kwargs: Any) -> None:
        captured_engines.append(kwargs["engine"])
        kwargs["stop_event"].set()
        await args[0].put(None)

    async def _fake_stream(*_a: Any, **_kw: Any) -> None:
        await asyncio.sleep(0)

    monkeypatch.setattr(app_main, "MicrophoneInput", _FakeMic)
    monkeypatch.setattr(app_main, "GeminiLLM", _FakeGeminiClient)
    monkeypatch.setattr(app_main, "SarvamTTS", _FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)
    monkeypatch.setattr(app_main, "_run_streaming_session", _fake_stream)
    monkeypatch.setattr(app_main, "_llm_tts_worker", _spy_worker)

    rc = asyncio.run(
        app_main.run_realtime_stt(
            loaded_profile.settings,
            logging.getLogger("test_provider_wiring"),
            storage=SQLiteCallStorage(tmp_path / "booking.db"),
        )
    )
    assert rc == 0
    assert seen_gemini_settings[0].gemini_model == "gemini-booking-v2"
    assert seen_tts_settings[0].sarvam_tts_speaker == "vikram_hi_sales"
    assert captured_engines[0].loaded_prompt is not None
    assert captured_engines[0].loaded_prompt.text == "BOOKING_SYSTEM_PROMPT: Manage appointment slots."
    assert "College Vidya" not in captured_engines[0].loaded_prompt.text

    # Verify primary & fallback receive the exact same selected prompt + GENERAL isolation
    primary = _RecordingProvider("gemini", "gemini-booking-v2", [LLMTimeoutError("timeout", provider="gemini")])
    fallback = _RecordingProvider(
        "openai",
        "fallback-model",
        [LLMResponse(text="Booking confirmed", provider="openai", model="fallback-model", latency_seconds=0.01)],
    )
    router = FallbackLLMRouter(
        primary=primary,
        fallback=fallback,
        fallback_enabled=True,
        system_prompt=loaded_profile.loaded_prompt.text,
    )
    engine = ConversationEngine(router, loaded_prompt=loaded_profile.loaded_prompt)
    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    q.put_nowait((1, 0, "Book tomorrow"))
    q.put_nowait(None)

    asyncio.run(
        orig_worker(
            q,
            router,
            _FakeTTS(loaded_profile.settings),  # type: ignore[arg-type]
            _FakeSpeaker(),  # type: ignore[arg-type]
            SimpleNamespace(print_line=lambda _l: None),  # type: ignore[arg-type]
            asyncio.Event(),
            0.0,
            loaded_profile.settings.agent_name,
            logging.getLogger("test_fb"),
            asyncio.Event(),
            silence_timeout_seconds=0.0,
            engine=engine,
        )
    )
    assert len(primary.requests) == 1
    assert len(fallback.requests) == 1
    assert primary.requests[0].system_instruction == fallback.requests[0].system_instruction
    assert primary.requests[0].system_instruction.startswith("BOOKING_SYSTEM_PROMPT: Manage appointment slots.")
    assert "Mode: GENERAL" in primary.requests[0].system_instruction
    assert "Student Record: NONE" in primary.requests[0].system_instruction


def test_student_file_compatible_with_sara_and_rejected_for_non_sara_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    student_file = tmp_path / "student.json"
    student_file.write_text(
        json.dumps({"student_id": "CV-100", "full_name": "Aarav Sharma"}),
        encoding="utf-8",
    )
    seen: list[StudentContext | None] = []

    async def _fake_run_realtime_stt(
        _settings: Settings,
        _logger: logging.Logger,
        *,
        student: StudentContext | None = None,
        **_kw: Any,
    ) -> int:
        seen.append(student)
        return 0

    base = _base_settings(tmp_path)
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: base)
    monkeypatch.setattr(app_main, "setup_logging", lambda **_kw: logging.getLogger("test_student_cli"))
    monkeypatch.setattr(app_main, "run_realtime_stt", _fake_run_realtime_stt)

    assert app_main.run(["--student-file", str(student_file)]) == 0
    assert app_main.run(["--agent", "sara", "--student-file", str(student_file)]) == 0
    assert len(seen) == 2
    assert all(isinstance(s, StudentContext) and s.student_id == "CV-100" for s in seen)

    # Non-Sara profile must reject --student-file
    other_prompt = tmp_path / "other.txt"
    other_prompt.write_text("Other prompt", encoding="utf-8")
    other_profile = tmp_path / "other.json"
    other_profile.write_text(
        json.dumps({"agent_id": "support", "agent_name": "Support", "prompt_path": str(other_prompt)}),
        encoding="utf-8",
    )
    assert app_main.run(["--agent-profile", str(other_profile), "--student-file", str(student_file)]) == 1


def test_existing_reporting_and_device_cli_flags_remain_compatible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_main, "format_input_devices", lambda: "0: DummyMic")
    assert app_main.run(["--list-devices"]) == 0

    db_path = tmp_path / "calls.db"
    assert app_main.run(["--list-calls", "--db-path", str(db_path)]) == 0
    assert app_main.run(["--call-report", "--db-path", str(db_path)]) == 0


def test_cli_banner_and_shutdown_display_selected_agent_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _base_settings(tmp_path)

    # 1 & 2. Default and explicit Sara Post-Admission preserve Sara identity + Post-Admission mode
    app_main._print_header(base, "DummyMic")
    sara_out = capsys.readouterr().out
    assert "COLLEGE VIDYA - SARA (POST-ADMISSION)" in sara_out
    assert "Agent: Sara" in sara_out
    assert "Agent Mode: Sara — Post-Admission" in sara_out

    sara_loaded = load_agent_profile(None, base_settings=base)
    app_main._print_header(sara_loaded.settings, "DummyMic")
    explicit_sara_out = capsys.readouterr().out
    assert "COLLEGE VIDYA - SARA (POST-ADMISSION)" in explicit_sara_out
    assert "Agent: Sara" in explicit_sara_out
    assert "Agent Mode: Sara — Post-Admission" in explicit_sara_out

    # 3. Pre-Counselling profile displays Sara with Pre-Counselling mode
    pre_loaded = load_agent_profile_from_file(
        "agents/pre_counselling_profile.json",
        base_settings=base,
        base_dir=BASE_DIR,
    )
    app_main._print_header(pre_loaded.settings, "DummyMic")
    pre_out = capsys.readouterr().out
    assert "COLLEGE VIDYA - SARA (PRE-COUNSELLING)" in pre_out
    assert "Agent: Sara" in pre_out
    assert "Agent Mode: Sara — Pre-Counselling" in pre_out
    assert "POST-ADMISSION" not in pre_out

    # 4. Temporary third agent profile displays its own identity generically
    temp_prompt = tmp_path / "booking_prompt.txt"
    temp_prompt.write_text("Booking prompt", encoding="utf-8")
    temp_profile = tmp_path / "booking_profile.json"
    temp_profile.write_text(
        json.dumps(
            {
                "agent_id": "booking",
                "agent_name": "College Vidya Booking Agent",
                "prompt_path": str(temp_prompt),
            }
        ),
        encoding="utf-8",
    )
    booking_loaded = load_agent_profile_from_file(temp_profile, base_settings=base, base_dir=tmp_path)
    app_main._print_header(booking_loaded.settings, "DummyMic")
    booking_out = capsys.readouterr().out
    assert "COLLEGE VIDYA - BOOKING AGENT" in booking_out
    assert "Agent: College Vidya Booking Agent" in booking_out
    assert "SARA" not in booking_out

    # 5 & 6. Ctrl+C shutdown inside run() uses selected agent display name
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: base)
    monkeypatch.setattr(app_main, "setup_logging", lambda **_kw: logging.getLogger("test_ctrl_c"))

    async def _raise_ctrl_c(*_a: Any, **_kw: Any) -> int:
        raise KeyboardInterrupt()

    monkeypatch.setattr(app_main, "run_realtime_stt", _raise_ctrl_c)

    assert app_main.run(["--agent", "sara"]) == 0
    assert "Sara stopped cleanly." in capsys.readouterr().out

    assert app_main.run(["--agent", "sara_post_admission"]) == 0
    assert "Sara stopped cleanly." in capsys.readouterr().out

    assert app_main.run(["--agent", "sara_pre_counselling"]) == 0
    assert "Sara stopped cleanly." in capsys.readouterr().out


def test_run_realtime_stt_ctrl_c_prints_selected_agent_graceful_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _base_settings(tmp_path)
    pre_loaded = load_agent_profile_from_file(
        "agents/pre_counselling_profile.json",
        base_settings=base,
        base_dir=BASE_DIR,
    )

    class _FakeMic:
        capture_sample_rate = 16000
        capture_channels = 1
        needs_resampling = False

        def __init__(self, **_kw: Any) -> None:
            pass

        def resolve_device(self) -> Any:
            return SimpleNamespace(index=0, name="DummyMic", is_default=False)

        def close(self) -> None:
            return None

    class _FakeTTS:
        def __init__(self, _s: Settings) -> None:
            pass

        async def close(self) -> None:
            return None

    class _FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

    async def _raise_in_stream(*_a: Any, **_kw: Any) -> None:
        raise KeyboardInterrupt()

    async def _noop_worker(*args: Any, **kwargs: Any) -> None:
        kwargs["stop_event"].set()
        await args[0].put(None)

    monkeypatch.setattr(app_main, "MicrophoneInput", _FakeMic)
    monkeypatch.setattr(app_main, "SarvamTTS", _FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)
    monkeypatch.setattr(app_main, "_run_streaming_session", _raise_in_stream)
    monkeypatch.setattr(app_main, "_llm_tts_worker", _noop_worker)

    rc = asyncio.run(
        app_main.run_realtime_stt(
            pre_loaded.settings,
            logging.getLogger("test_pre_graceful_stop"),
            storage=SQLiteCallStorage(tmp_path / "pre_stop.db"),
        )
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "COLLEGE VIDYA - SARA (PRE-COUNSELLING)" in out
    assert "Agent Mode: Sara — Pre-Counselling" in out
    assert "Stopping Sara gracefully..." in out


def test_two_mode_sara_cli_selection_aliases_and_student_file_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _base_settings(tmp_path)
    student_file = tmp_path / "student.json"
    student_file.write_text(
        json.dumps({"student_id": "CV-200", "full_name": "Riya Verma"}),
        encoding="utf-8",
    )
    seen: list[tuple[Settings, StudentContext | None]] = []

    async def _fake_run_realtime_stt(
        settings: Settings,
        _logger: logging.Logger,
        *,
        student: StudentContext | None = None,
        **_kw: Any,
    ) -> int:
        seen.append((settings, student))
        return 0

    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: base)
    monkeypatch.setattr(app_main, "setup_logging", lambda **_kw: logging.getLogger("test_two_mode_cli"))
    monkeypatch.setattr(app_main, "run_realtime_stt", _fake_run_realtime_stt)

    # 1. Default (no args), --agent sara_post_admission, and --agent sara alias all work with --student-file
    assert app_main.run(["--student-file", str(student_file)]) == 0
    assert app_main.run(["--agent", "sara_post_admission", "--student-file", str(student_file)]) == 0
    assert app_main.run(["--agent", "sara", "--student-file", str(student_file)]) == 0
    assert len(seen) == 3
    for s, stu in seen:
        assert s.agent_name == "Sara"
        assert s.agent_runtime_metadata.get("role") == "post_admission"
        assert isinstance(stu, StudentContext) and stu.student_id == "CV-200"

    # 2. --agent sara_pre_counselling selects Pre-Counselling Sara and rejects --student-file
    assert app_main.run(["--agent", "sara_pre_counselling"]) == 0
    assert len(seen) == 4
    pre_settings, pre_stu = seen[3]
    assert pre_settings.agent_name == "Sara"
    assert pre_settings.agent_runtime_metadata.get("role") == "pre_counselling"
    assert pre_stu is None

    assert app_main.run(["--agent", "sara_pre_counselling", "--student-file", str(student_file)]) == 1
    assert len(seen) == 4
