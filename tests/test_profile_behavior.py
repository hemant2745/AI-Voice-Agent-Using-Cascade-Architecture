"""Tests for profile-driven behaviour schema, validation, and entry-point wiring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import main as app_main
from config.settings import BASE_DIR, ConfigurationError, Settings
from engine import (
    discover_agent_profiles,
    format_opening_greeting,
    load_agent_profile_from_file,
)
from workflows.models import StudentContext


def _base_settings(tmp_path: Path) -> Settings:
    return Settings(
        sarvam_api_key="dummy-sarvam-key",
        gemini_api_key="dummy-gemini-key",
        agent_name="Sara",
        log_dir=tmp_path / "logs",
    )


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_repo_profiles_declare_profile_driven_settings(tmp_path: Path) -> None:
    base = _base_settings(tmp_path)
    registry = discover_agent_profiles()

    post_adm = registry.resolve("sara_post_admission").profile
    assert post_adm.mode_label == "Post-Admission"
    assert post_adm.summary_prompt == "prompts/post_admission_summary_prompt.txt"
    assert post_adm.close_on == ("wrong_person",)
    assert post_adm.accepts_student_file is True
    assert post_adm.role_adapter == "post_admission"
    assert "full_name" in post_adm.context_fields

    pre = registry.resolve("sara_pre_counselling").profile
    assert pre.mode_label == "Pre-Counselling"
    assert pre.summary_prompt == "prompts/pre_counselling_summary_prompt.txt"
    assert pre.close_on == ("not_interested",)
    assert pre.accepts_student_file is False
    assert pre.role_adapter == "pre_counselling"
    assert pre.proactive_opening is True
    assert pre.context_fields == ("student_name", "course_name", "assigned_counselor_name")

    creator = registry.resolve("sara_creator_club").profile
    assert creator.mode_label == "Creator Club"
    assert creator.summary_prompt is None
    assert "{student_name}" in (creator.opening_greeting or "")
    assert creator.close_on == ()
    assert creator.accepts_student_file is True
    assert creator.role_adapter == "generic"
    assert creator.proactive_opening is True
    assert creator.context_fields == ("student_name",)

    loaded_pre = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "sara_pre_counselling"]),
        base_settings=base,
    )
    assert loaded_pre.settings.agent_close_on == ("not_interested",)
    assert loaded_pre.settings.agent_summary_prompt_path == (
        BASE_DIR / "prompts" / "pre_counselling_summary_prompt.txt"
    ).resolve()
    assert loaded_pre.settings.agent_accepts_student_file is False
    assert loaded_pre.settings.agent_role_adapter == "pre_counselling"


def test_misspelled_profile_key_fails_with_clear_configuration_error(tmp_path: Path) -> None:
    prompt_file = tmp_path / "p.txt"
    prompt_file.write_text("Prompt.", encoding="utf-8")
    profile_path = tmp_path / "typo.json"
    _write_json(
        profile_path,
        {
            "agent_id": "fee_bot",
            "agent_name": "Sara",
            "prompt_path": "p.txt",
            "openning_greeting": "Hello",
        },
    )

    with pytest.raises(ConfigurationError, match="opening_greeting"):
        load_agent_profile_from_file(
            profile_path,
            base_settings=_base_settings(tmp_path),
            base_dir=tmp_path,
        )


def test_unknown_close_on_value_fails_with_clear_configuration_error(tmp_path: Path) -> None:
    agents_dir = tmp_path / "agents"
    agents_dir.mkdir()
    (tmp_path / "p.txt").write_text("Prompt.", encoding="utf-8")
    _write_json(
        agents_dir / "bad_close.json",
        {
            "agent_id": "bad_close",
            "agent_name": "Sara",
            "prompt_path": "p.txt",
            "close_on": ["hangup"],
        },
    )

    with pytest.raises(ConfigurationError, match="close_on"):
        discover_agent_profiles(agents_dir, base_dir=tmp_path)


def test_missing_summary_prompt_file_fails_with_clear_configuration_error(
    tmp_path: Path,
) -> None:
    agents_dir = tmp_path / "agents"
    agents_dir.mkdir()
    (tmp_path / "p.txt").write_text("Prompt.", encoding="utf-8")
    profile_path = agents_dir / "missing_summary.json"
    _write_json(
        profile_path,
        {
            "agent_id": "missing_summary",
            "agent_name": "Sara",
            "prompt_path": "p.txt",
            "summary_prompt": "prompts/nonexistent_summary.txt",
        },
    )

    with pytest.raises(ConfigurationError, match="Summary prompt file not found"):
        discover_agent_profiles(agents_dir, base_dir=tmp_path)

    with pytest.raises(ConfigurationError, match="Summary prompt file not found"):
        load_agent_profile_from_file(
            profile_path,
            base_settings=_base_settings(tmp_path),
            base_dir=tmp_path,
        )


def test_format_opening_greeting_uses_safe_fallback_when_placeholder_missing() -> None:
    template = "Hello {student_name}, welcome to {program_name}!"
    assert format_opening_greeting(
        template, {"student_name": "Riya", "program_name": "MCA"}
    ) == "Hello Riya, welcome to MCA!"

    custom_fallback = format_opening_greeting(
        template,
        {"student_name": "Riya"},
        fallback_greeting="Hello! Welcome to College Vidya.",
        agent_name="Sara",
    )
    assert custom_fallback == "Hello! Welcome to College Vidya."

    default_fallback = format_opening_greeting(
        template,
        {"student_name": "Riya"},
        agent_name="Sara",
    )
    assert default_fallback is not None
    assert "{" not in default_fallback
    assert "welcome to" not in default_fallback
    assert "Sara" in default_fallback


def test_creator_club_speaks_natural_fallback_greeting_when_no_student_name(
    tmp_path: Path,
) -> None:
    import asyncio
    import logging
    from types import SimpleNamespace

    import numpy as np

    from engine import ConversationEngine
    from llm import FallbackLLMRouter

    raw = json.loads(
        (BASE_DIR / "agents" / "creator_club_profile.json").read_text(encoding="utf-8")
    )
    raw["prompt_path"] = str(BASE_DIR / raw["prompt_path"])
    raw["runtime_metadata"].pop("student_name", None)
    profile_no_name = tmp_path / "creator_club_no_name.json"
    _write_json(profile_no_name, raw)

    loaded = load_agent_profile_from_file(
        profile_no_name,
        base_settings=_base_settings(tmp_path),
        base_dir=tmp_path,
    )

    class _FailProvider:
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

        async def generate(self, req):  # pragma: no cover
            raise AssertionError(f"Static fallback opening must not call Gemini: {req}")

    class _RecordingTTS:
        def __init__(self) -> None:
            self.chunks: list[str] = []

        async def synthesize(self, text: str, **_kw):
            self.chunks.append(text)
            return SimpleNamespace(
                samples=np.full(50, 10, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="hi-IN",
                duration_seconds=0.01,
            )

    class _FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a, **_kw):
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    router = FallbackLLMRouter(
        primary=_FailProvider(),  # type: ignore[arg-type]
        system_prompt=loaded.loaded_prompt.text,
    )
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt)
    tts = _RecordingTTS()
    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    q.put_nowait(None)

    asyncio.run(
        app_main._llm_tts_worker(
            q,
            router,  # type: ignore[arg-type]
            tts,  # type: ignore[arg-type]
            _FakeSpeaker(),  # type: ignore[arg-type]
            SimpleNamespace(print_line=lambda _l: None),  # type: ignore[arg-type]
            asyncio.Event(),
            0.0,
            loaded.settings.agent_name,
            logging.getLogger("test_creator_club_fallback"),
            asyncio.Event(),
            silence_timeout_seconds=0.0,
            engine=engine,
            runtime_metadata=loaded.settings.agent_runtime_metadata,
            opening_greeting=loaded.settings.agent_opening_greeting,
            fallback_opening_greeting=loaded.settings.agent_fallback_opening_greeting,
            proactive_opening=loaded.settings.agent_proactive_opening,
        )
    )

    spoken = " ".join(tts.chunks)
    assert loaded.profile.fallback_opening_greeting is not None
    assert "{" not in spoken
    assert "मेरी बात जी" not in spoken
    assert router.history[1].text == loaded.profile.fallback_opening_greeting


@pytest.mark.parametrize(
    ("extra_top", "extra_meta"),
    [
        ({"mode_label": "Post-Admission"}, {"mode_label": "Other"}),
        ({"max_output_tokens": 220}, {"max_output_tokens": 100}),
        ({"proactive_opening": False}, {"proactive_opening": True}),
        ({"proactive_opening": True}, {"proactive_opening": False}),
        ({"opening_greeting": "Hi {student_name}"}, {"opening_greeting": "Hello!"}),
    ],
)
def test_conflicting_top_level_and_runtime_metadata_raises_configuration_error(
    tmp_path: Path,
    extra_top: dict[str, object],
    extra_meta: dict[str, object],
) -> None:
    (tmp_path / "p.txt").write_text("Prompt.", encoding="utf-8")
    profile_path = tmp_path / "conflict.json"
    payload: dict[str, object] = {
        "agent_id": "conflict_bot",
        "agent_name": "Sara",
        "prompt_path": "p.txt",
        **extra_top,
        "runtime_metadata": extra_meta,
    }
    _write_json(profile_path, payload)

    with pytest.raises(ConfigurationError, match="Conflicting"):
        load_agent_profile_from_file(
            profile_path,
            base_settings=_base_settings(tmp_path),
            base_dir=tmp_path,
        )


def test_custom_profile_uses_accepts_student_file_and_mode_label_without_role_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agents_dir = tmp_path / "agents"
    prompts_dir = tmp_path / "prompts"
    agents_dir.mkdir()
    prompts_dir.mkdir()
    (prompts_dir / "custom.txt").write_text("Custom prompt.", encoding="utf-8")

    _write_json(
        agents_dir / "collections_profile.json",
        {
            "agent_id": "collections_bot",
            "agent_name": "Sara",
            "mode_label": "Collections",
            "prompt_path": "prompts/custom.txt",
            "opening_greeting": "Namaste {student_name} ji, calling about your fee.",
            "context_fields": ["student_name"],
            "accepts_student_file": True,
            "role_adapter": "generic",
        },
    )
    _write_json(
        agents_dir / "no_student_profile.json",
        {
            "agent_id": "no_student_bot",
            "agent_name": "Sara",
            "mode_label": "Survey",
            "prompt_path": "prompts/custom.txt",
            "accepts_student_file": False,
            "role_adapter": "generic",
        },
    )

    monkeypatch.setattr(app_main, "DEFAULT_AGENTS_DIR", agents_dir)
    monkeypatch.setattr(app_main, "BASE_DIR", tmp_path)
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: _base_settings(tmp_path))

    student = StudentContext(student_id="CV-99", full_name="Neha Kapoor")
    monkeypatch.setattr(
        StudentContext,
        "from_json_file",
        classmethod(lambda cls, _p: student),
    )

    captured: dict[str, object] = {}

    async def _fake_run_realtime_stt(settings, logger, *, device_index=None, student=None, **_kw):
        captured["settings"] = settings
        captured["student"] = student
        return 0

    monkeypatch.setattr(app_main, "run_realtime_stt", _fake_run_realtime_stt)

    assert (
        app_main.run(["--agent", "collections_bot", "--student-file", "dummy.json"]) == 0
    )
    loaded_settings = captured["settings"]
    assert isinstance(loaded_settings, Settings)
    assert (
        app_main._format_banner_title(
            loaded_settings.agent_name,
            loaded_settings.agent_runtime_metadata,
            mode_label=loaded_settings.agent_mode_label,
        )
        == "COLLEGE VIDYA - SARA (COLLECTIONS)"
    )

    assert (
        app_main.run(["--agent", "no_student_bot", "--student-file", "dummy.json"]) == 1
    )
