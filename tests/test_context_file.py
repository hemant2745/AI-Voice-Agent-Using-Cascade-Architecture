"""Tests for Change 4: --context-file, field filtering, student-file conflict checks, and clean defaults."""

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
from config.settings import BASE_DIR, ConfigurationError, Settings
from engine import (
    ConversationEngine,
    GenericRoleAdapter,
    apply_context_to_settings,
    discover_agent_profiles,
    load_agent_profile,
    load_context_file,
)
from llm import FallbackLLMRouter, LLMRequest, LLMResponse
from workflows.models import StudentContext


class _RecordingProvider:
    def __init__(self, responses: list[str]) -> None:
        self.provider_name = "gemini"
        self.model_name = "gemini-3.5-flash-lite"
        self._responses = list(responses)
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        text = self._responses.pop(0) if self._responses else "नमस्ते।"
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=self.model_name,
            latency_seconds=0.01,
        )

    async def close(self) -> None:
        return None


def _base_settings(tmp_path: Path) -> Settings:
    return Settings(
        sarvam_api_key="dummy-sarvam-key",
        gemini_api_key="dummy-gemini-key",
        agent_name="Sara",
        log_dir=tmp_path / "logs",
    )


def test_context_file_filters_fields_warns_only_key_and_runs_identity_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    agents_dir = tmp_path / "agents"
    prompts_dir = tmp_path / "prompts"
    agents_dir.mkdir()
    prompts_dir.mkdir()
    (prompts_dir / "fee.txt").write_text("Fee reminder system prompt.", encoding="utf-8")
    (agents_dir / "fee_reminder_profile.json").write_text(
        json.dumps(
            {
                "agent_id": "fee_reminder",
                "agent_name": "Sara",
                "mode_label": "Fee Reminder",
                "prompt_path": "prompts/fee.txt",
                "context_fields": ["student_name", "due_amount"],
                "close_on": ["not_interested", "wrong_person"],
                "role_adapter": "generic",
            }
        ),
        encoding="utf-8",
    )

    context_file = tmp_path / "fee_ctx.json"
    context_file.write_text(
        json.dumps(
            {
                "student_name": "Kiran Rao",
                "due_amount": "Rs 9,500",
                "secret_ssn": "SENSITIVE_VALUE_999",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(app_main, "DEFAULT_AGENTS_DIR", agents_dir)
    monkeypatch.setattr(app_main, "BASE_DIR", tmp_path)
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: _base_settings(tmp_path))

    captured: dict[str, Settings] = {}

    async def _fake_run_realtime_stt(settings, logger, *, device_index=None, student=None, **_kw):
        captured["settings"] = settings
        return 0

    monkeypatch.setattr(app_main, "run_realtime_stt", _fake_run_realtime_stt)

    rc = app_main.run(["--agent", "fee_reminder", "--context-file", str(context_file)])

    assert rc == 0
    stdout = capsys.readouterr().out
    assert "secret_ssn" in stdout
    assert "SENSITIVE_VALUE_999" not in stdout

    loaded_ctx = load_context_file(
        context_file,
        context_fields=("student_name", "due_amount"),
        base_dir=tmp_path,
        log=logging.getLogger("test_ctx_warning"),
    )
    assert loaded_ctx.ignored_keys == ("secret_ssn",)
    ctx_stdout = capsys.readouterr().out
    assert "secret_ssn" in ctx_stdout
    assert "SENSITIVE_VALUE_999" not in ctx_stdout

    loaded_settings = captured["settings"]
    assert loaded_settings.agent_runtime_metadata.get("student_name") == "Kiran Rao"
    assert loaded_settings.agent_runtime_metadata.get("due_amount") == "Rs 9,500"
    assert "secret_ssn" not in loaded_settings.agent_runtime_metadata

    adapter = GenericRoleAdapter(
        context_data=loaded_settings.agent_runtime_metadata,
        context_fields=loaded_settings.agent_context_fields,
        close_on=loaded_settings.agent_close_on,
    )
    provider = _RecordingProvider(["Could you confirm your name?", "Your due amount is Rs 9,500."])
    prompt = discover_agent_profiles(agents_dir, base_dir=tmp_path).resolve("fee_reminder").profile.prompt_path
    loaded_prompt_obj = app_main.load_agent_prompt(prompt, base_dir=tmp_path)
    router = FallbackLLMRouter(primary=provider, system_prompt=loaded_prompt_obj.text)
    engine = ConversationEngine(router, loaded_prompt=loaded_prompt_obj, role_adapter=adapter)

    prep_unverified = engine.prepare_turn("Hello?")
    asyncio.run(engine.generate_and_evaluate(prep_unverified, turn_id=1, generation_id=0))
    assert "Rs 9,500" not in (provider.requests[0].system_instruction or "")

    prep_verified = engine.prepare_turn("Yes, I am Kiran Rao")
    asyncio.run(engine.generate_and_evaluate(prep_verified, turn_id=2, generation_id=0))
    assert "Due Amount: Rs 9,500" in (provider.requests[1].system_instruction or "")


def test_missing_or_invalid_context_file_fails_cleanly_before_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: _base_settings(tmp_path))

    called = False

    async def _fail_if_called(*_a, **_kw):
        nonlocal called
        called = True
        return 0

    monkeypatch.setattr(app_main, "run_realtime_stt", _fail_if_called)

    assert app_main.run(["--agent", "creator_club", "--context-file", str(tmp_path / "missing.json")]) == 1

    bad_json = tmp_path / "bad_ctx.json"
    bad_json.write_text("{broken", encoding="utf-8")
    assert app_main.run(["--agent", "creator_club", "--context-file", str(bad_json)]) == 1

    non_dict = tmp_path / "list_ctx.json"
    non_dict.write_text('["a"]', encoding="utf-8")
    assert app_main.run(["--agent", "creator_club", "--context-file", str(non_dict)]) == 1
    assert called is False


def test_context_file_and_student_file_reject_mismatched_student_and_allow_match(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: _base_settings(tmp_path))
    student = StudentContext(student_id="CV-CC-1", full_name="Priya Nair")
    monkeypatch.setattr(
        StudentContext,
        "from_json_file",
        classmethod(lambda cls, _p: student),
    )

    called_count = 0

    async def _fake_run_realtime_stt(*_a, **_kw):
        nonlocal called_count
        called_count += 1
        return 0

    monkeypatch.setattr(app_main, "run_realtime_stt", _fake_run_realtime_stt)

    mismatch_name = tmp_path / "other_student.json"
    mismatch_name.write_text(json.dumps({"student_name": "Aarav Sharma"}), encoding="utf-8")
    assert (
        app_main.run(
            [
                "--agent",
                "creator_club",
                "--student-file",
                "dummy.json",
                "--context-file",
                str(mismatch_name),
            ]
        )
        == 1
    )
    assert called_count == 0

    mismatch_id = tmp_path / "other_id.json"
    mismatch_id.write_text(
        json.dumps({"student_name": "Priya Nair", "student_id": "CV-OTHER-9"}),
        encoding="utf-8",
    )
    assert (
        app_main.run(
            [
                "--agent",
                "sara_post_admission",
                "--student-file",
                "dummy.json",
                "--context-file",
                str(mismatch_id),
            ]
        )
        == 1
    )
    assert called_count == 0

    matching = tmp_path / "matching.json"
    matching.write_text(json.dumps({"student_name": "Priya Nair"}), encoding="utf-8")
    assert (
        app_main.run(
            [
                "--agent",
                "creator_club",
                "--student-file",
                "dummy.json",
                "--context-file",
                str(matching),
            ]
        )
        == 0
    )
    assert called_count == 1


@pytest.mark.parametrize(
    "agent_id",
    ["sara_post_admission", "pre_admission", "sara_creator_club"],
)
def test_without_context_file_no_sample_names_reach_llm_or_speech(
    tmp_path: Path,
    agent_id: str,
) -> None:
    forbidden_samples = ("Aarav Sharma", "Ananya Verma", "Shubham", "शुभम", "Priya Verma", "MBA")
    base = _base_settings(tmp_path)
    discovered = discover_agent_profiles().resolve(agent_id)
    loaded = load_agent_profile(discovered.profile, base_settings=base, base_dir=BASE_DIR)

    meta_text = json.dumps(dict(loaded.settings.agent_runtime_metadata), ensure_ascii=False)
    for sample in forbidden_samples:
        assert sample not in meta_text
        assert sample not in loaded.loaded_prompt.text

    provider = _RecordingProvider(["नमस्ते, बताइए।", "ठीक है।"])
    router = FallbackLLMRouter(primary=provider, system_prompt=loaded.loaded_prompt.text)
    adapter = (
        GenericRoleAdapter(
            context_data=loaded.settings.agent_runtime_metadata,
            context_fields=loaded.settings.agent_context_fields,
            close_on=loaded.settings.agent_close_on,
            opening_greeting=loaded.settings.agent_opening_greeting,
            fallback_opening_greeting=loaded.settings.agent_fallback_opening_greeting,
            agent_name=loaded.settings.agent_name,
            mode_label=loaded.settings.agent_mode_label,
        )
        if loaded.profile.role_adapter == "generic"
        else None
    )
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)
    spoken: list[str] = []

    class _RecordingTTS:
        async def synthesize(self, text: str, **_kw: Any):
            spoken.append(text)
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

        async def play(self, *_a: Any, **_kw: Any):
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    q.put_nowait((1, 0, "नमस्ते"))
    q.put_nowait(None)

    asyncio.run(
        app_main._llm_tts_worker(
            q,
            router,  # type: ignore[arg-type]
            _RecordingTTS(),  # type: ignore[arg-type]
            _FakeSpeaker(),  # type: ignore[arg-type]
            SimpleNamespace(print_line=lambda _l: None),  # type: ignore[arg-type]
            asyncio.Event(),
            0.0,
            loaded.settings.agent_name,
            logging.getLogger(f"test_no_sample_{agent_id}"),
            asyncio.Event(),
            silence_timeout_seconds=0.0,
            engine=engine,
            runtime_metadata=loaded.settings.agent_runtime_metadata,
            opening_greeting=loaded.settings.agent_opening_greeting,
            fallback_opening_greeting=loaded.settings.agent_fallback_opening_greeting,
            proactive_opening=loaded.settings.agent_proactive_opening,
        )
    )

    all_spoken = " ".join(spoken)
    for sample in forbidden_samples:
        assert sample not in all_spoken
        for req in provider.requests:
            assert sample not in (req.system_instruction or "")
            assert all(sample not in m.text for m in req.history)


@pytest.mark.parametrize(
    "bad_llm_reply",
    [
        "नमस्ते, क्या मेरी बात <Student Name> जी से हो रही है?",
        "<Student Name> जी, आपने <Course Name> में inquiry की थी।",
        "हमारे <Assigned Counsellor> जी आपसे बात करेंगे।",
        "आपकी pending fee {due_amount} है।",
    ],
)
def test_raw_template_placeholders_blocked_before_tts(
    tmp_path: Path,
    bad_llm_reply: str,
) -> None:
    base = _base_settings(tmp_path)
    discovered = discover_agent_profiles().resolve("pre_admission")
    loaded = load_agent_profile(discovered.profile, base_settings=base, base_dir=BASE_DIR)

    provider = _RecordingProvider([bad_llm_reply])
    router = FallbackLLMRouter(primary=provider, system_prompt=loaded.loaded_prompt.text)
    adapter = app_main.PreCounsellingAdapter(base_runtime_context="Mode: GENERAL")
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)
    spoken: list[str] = []

    class _RecordingTTS:
        async def synthesize(self, text: str, **_kw: Any):
            spoken.append(text)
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

        async def play(self, *_a: Any, **_kw: Any):
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    q.put_nowait((1, 0, "Hello"))
    q.put_nowait(None)

    asyncio.run(
        app_main._llm_tts_worker(
            q,
            router,  # type: ignore[arg-type]
            _RecordingTTS(),  # type: ignore[arg-type]
            _FakeSpeaker(),  # type: ignore[arg-type]
            SimpleNamespace(print_line=lambda _l: None),  # type: ignore[arg-type]
            asyncio.Event(),
            0.0,
            loaded.settings.agent_name,
            logging.getLogger("test_placeholder_block"),
            asyncio.Event(),
            silence_timeout_seconds=0.0,
            engine=engine,
        )
    )

    assert len(spoken) == 1
    assert "<Student Name>" not in spoken[0]
    assert "<Course Name>" not in spoken[0]
    assert "<Assigned Counsellor>" not in spoken[0]
    assert "{due_amount}" not in spoken[0]
    assert bad_llm_reply not in [m.text for m in router.history]
