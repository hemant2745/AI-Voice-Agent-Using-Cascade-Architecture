"""Acceptance tests for the profile-driven `pre_admission` Lead Qualification agent."""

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
    discover_agent_profiles,
    load_agent_profile_from_file,
    resolve_summary_schema,
)
from llm import FallbackLLMRouter, LLMRequest, LLMResponse
from services.sarvam_tts import TTSResult
from storage import SQLiteCallStorage


class _FakeMic:
    capture_sample_rate = 16000
    capture_channels = 1
    needs_resampling = False

    def resolve_device(self) -> Any:
        return SimpleNamespace(index=0, name="DummyMic", is_default=False)

    def close(self) -> None:
        return None


class _FakeTTS:
    def __init__(self, _settings: Settings) -> None:
        return None

    async def synthesize(self, _text: str, **_kw: Any) -> TTSResult:
        return TTSResult(
            samples=np.full(200, 100, dtype=np.int16),
            sample_rate=16000,
            channels=1,
            language_code="hi-IN",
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


def _base_settings(tmp_path: Path) -> Settings:
    return Settings(
        sarvam_api_key="dummy-sarvam-key",
        gemini_api_key="dummy-gemini-key",
        gemini_model="gemini-3.5-flash-lite",
        primary_llm_model="gemini-3.5-flash-lite",
        agent_name="Sara",
        tts_post_playback_delay_seconds=0.0,
        log_dir=tmp_path / "logs",
    )


def test_pre_admission_discovery_aliases_prompt_and_summary_schema(tmp_path: Path) -> None:
    """`pre_admission` is discovered cleanly with aliases and required prompt/summary files."""
    registry = discover_agent_profiles(agents_dir=BASE_DIR / "agents", base_dir=BASE_DIR)
    for choice in ("pre_admission", "sara_pre_admission", "lead_qualification"):
        assert choice in registry.choices

    args = app_main._parse_args(["--agent", "pre_admission"])
    loaded = app_main._resolve_cli_agent_profile(args, base_settings=_base_settings(tmp_path))
    assert loaded.profile.agent_id == "pre_admission"
    assert loaded.profile.mode_label == "Pre-Admission"
    assert loaded.profile.accepts_student_file is False
    assert loaded.profile.context_fields == ("student_name", "course_name")
    assert loaded.profile.close_on == ("not_interested", "wrong_person")
    assert loaded.profile.tts_pace == pytest.approx(1.15)
    assert loaded.settings.sarvam_tts_pace == pytest.approx(1.15)
    assert (
        resolve_summary_schema(
            loaded.profile.agent_id,
            summary_schema=loaded.settings.agent_summary_schema,
        )
        == "generic"
    )

    prompt_text = loaded.loaded_prompt.text
    for required_topic in (
        "Name Confirmation",
        "only one question",
        "Program Interest",
        "Your enquiry came for the [Course Name] program — are you interested in pursuing it?",
        "Highest Educational Qualification",
        "Purpose of Pursuing the Program",
        "Admission Timeline",
        "Total Budget",
        "University Preference",
        "one question at a time",
        "Collect all seven pieces of information before concluding",
    ):
        assert required_topic in prompt_text

    # Invalid tts_pace fails loudly
    bad_profile = tmp_path / "bad_pace.json"
    bad_prompt = tmp_path / "p.txt"
    bad_prompt.write_text("You are Sara.", encoding="utf-8")
    bad_profile.write_text(
        json.dumps(
            {
                "agent_id": "bad_pace",
                "agent_name": "Sara",
                "prompt_path": str(bad_prompt),
                "tts_pace": 2.5,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="tts_pace"):
        load_agent_profile_from_file(bad_profile, base_settings=_base_settings(tmp_path), base_dir=tmp_path)

    # No hardcoded sample student/course inside prompt or profile
    assert "Ananya Verma" not in prompt_text
    assert "Online MBA" not in prompt_text


def test_pre_admission_identity_gate_and_no_answer_on_university_shortlist(
    tmp_path: Path,
) -> None:
    """`course_name` stays gated before identity confirmation, and bare 'No' on university shortlist stays open."""
    loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "pre_admission"]),
        base_settings=_base_settings(tmp_path),
    )
    ctx_file = app_main.load_context_file(
        BASE_DIR / "context_pre_admission_sample.json",
        context_fields=loaded.profile.context_fields,
        base_dir=BASE_DIR,
    )
    settings = app_main.apply_context_to_settings(loaded.settings, ctx_file)

    requests: list[LLMRequest] = []

    class _Provider:
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

        def reset_conversation_history(self) -> None:
            return None

        async def generate(self, request: LLMRequest) -> LLMResponse:
            requests.append(request)
            return LLMResponse(
                text="ठीक है, कॉलेज विद्या आपकी requirement के हिसाब से approved universities compare करने में मदद करेगा।",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                latency_seconds=0.01,
            )

        async def stream(self, request: LLMRequest):
            yield (await self.generate(request)).text

    adapter = GenericRoleAdapter(
        context_data=settings.agent_runtime_metadata,
        context_fields=loaded.profile.context_fields,
        close_on=loaded.profile.close_on,
        opening_greeting=settings.agent_opening_greeting,
        fallback_opening_greeting=settings.agent_fallback_opening_greeting,
        agent_name=settings.agent_name,
        mode_label=loaded.profile.mode_label,
    )
    greeting = adapter.get_opening_greeting() or ""
    assert "Ananya Verma" in greeting
    assert "Online MBA" not in greeting

    router = FallbackLLMRouter(primary=_Provider(), system_prompt=loaded.loaded_prompt.text)
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)

    # Turn 1: Unverified reply must not expose Online MBA in system instruction
    p1 = engine.prepare_turn("Hello, who is calling?")
    asyncio.run(engine.generate_and_evaluate(p1, turn_id=1, generation_id=0))
    engine.finalize_turn(interrupted=False)
    assert adapter.identity_verified is False
    assert "Online MBA" not in (requests[0].system_instruction or "")

    # Turn 2: Confirmed name -> Enquired Course: Online MBA now enters system instruction
    p2 = engine.prepare_turn("Haan main Ananya Verma bol rahi hoon")
    asyncio.run(engine.generate_and_evaluate(p2, turn_id=2, generation_id=0))
    engine.finalize_turn(interrupted=False)
    assert adapter.identity_verified is True
    assert "Enquired Course: Online MBA" in (requests[1].system_instruction or "")

    # Turn 3: Answering Question 7 ("Shortlisted any university?") with bare "Nahi" keeps call open
    p3 = engine.prepare_turn("Nahi")
    asyncio.run(engine.generate_and_evaluate(p3, turn_id=3, generation_id=0))
    engine.finalize_turn(interrupted=False)
    assert adapter.is_call_closed is False


def test_pre_admission_wrong_person_closes_without_leaking_course(tmp_path: Path) -> None:
    """Wrong-person caller immediately locks down and never hears or leaks `course_name`."""
    loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "pre_admission"]),
        base_settings=_base_settings(tmp_path),
    )
    ctx_file = app_main.load_context_file(
        BASE_DIR / "context_pre_admission_sample.json",
        context_fields=loaded.profile.context_fields,
        base_dir=BASE_DIR,
    )
    settings = app_main.apply_context_to_settings(loaded.settings, ctx_file)

    class _NeverCalledProvider:
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

        def reset_conversation_history(self) -> None:
            return None

        async def generate(self, _request: LLMRequest) -> LLMResponse:
            raise AssertionError("LLM must not be called for wrong_person.")

    adapter = GenericRoleAdapter(
        context_data=settings.agent_runtime_metadata,
        context_fields=loaded.profile.context_fields,
        close_on=loaded.profile.close_on,
        agent_name=settings.agent_name,
        mode_label=loaded.profile.mode_label,
    )
    router = FallbackLLMRouter(primary=_NeverCalledProvider(), system_prompt=loaded.loaded_prompt.text)
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)

    prep = engine.prepare_turn("Wrong number, main unka bhai bol raha hoon")
    gen = asyncio.run(engine.generate_and_evaluate(prep, turn_id=1, generation_id=0))
    assert gen is not None
    assert gen.used_forced_reply is True
    engine.finalize_turn(interrupted=False)
    assert "Online MBA" not in gen.final_reply
    assert adapter.wrong_person_detected is True
    assert adapter.is_call_closed is True


def test_pre_admission_end_to_end_collects_all_seven_fields_and_exports_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full CLI flow verifies 7 qualification turns and exports structured lead categorization JSON."""
    export_dir = tmp_path / "exports"
    base = _base_settings(tmp_path)

    live_requests: list[LLMRequest] = []
    summary_requests: list[LLMRequest] = []

    class _FakeLLM:
        def __init__(self, _settings: Settings, **_kw: Any) -> None:
            self._history: list[Any] = []
            self._replies = [
                "नमस्ते Ananya जी! आपने College Vidya में Online MBA के लिए enquiry की थी, क्या आप इस program में interested हैं?",
                "बहुत अच्छा। आपकी highest completed educational qualification क्या है?",
                "समझ गया, Graduation के साथ आप Online MBA के लिए eligible हैं। इस program को करने के पीछे आपका main purpose क्या है?",
                "बहुत बढ़िया। आप अपना admission कब तक plan कर रही हैं?",
                "ठीक है। पूरे degree program के लिए आपका overall budget कितना है?",
                "जी समझ गया। क्या आपने अभी तक कोई university shortlist या select की है?",
                "धन्यवाद Ananya जी, मैंने आपकी सभी details नोट कर ली हैं। हमारी team आपको आगे guide करेगी। आपका दिन शुभ हो!",
            ]

        async def generate_reply(
            self,
            user_text: str,
            *,
            system_instruction: str | None = None,
            **_kw: Any,
        ) -> str:
            req = LLMRequest(
                user_text=user_text,
                system_instruction=system_instruction,
                history=tuple(self._history),
            )
            if "Pre-Admission Lead Qualification" in (system_instruction or ""):
                summary_requests.append(req)
                return json.dumps(
                    {
                        "conversation_summary": "Verified Ananya Verma and collected all seven Online MBA lead qualification details.",
                        "key_points": [
                            "Confirmed interest in Online MBA",
                            "Completed B.Com (eligible)",
                            "Motivation: career growth and promotion",
                            "Timeline: within 1 month",
                            "Total budget: Rs 1.5 lakh",
                            "Shortlisted: Amity University Online",
                        ],
                        "follow_up_required": True,
                        "follow_up_details": "Share Online MBA university comparison matching Rs 1.5 lakh budget.",
                        "details": {
                            "identity_status": "verified",
                            "call_outcome": "qualification_completed",
                            "program_enquired": "Online MBA",
                            "program_interest": "interested",
                            "highest_qualification": "B.Com",
                            "eligibility_assessment": "eligible",
                            "purpose_of_pursuing": "Career growth and promotion",
                            "admission_timeline": "immediate",
                            "admission_timeline_raw": "This month",
                            "total_program_budget": "Rs 1,50,000",
                            "university_shortlisted": True,
                            "preferred_universities": ["Amity University Online"],
                            "lead_category": "hot_qualified",
                            "all_seven_collected": True,
                        },
                    }
                )
            live_requests.append(req)
            return self._replies.pop(0) if self._replies else "धन्यवाद।"

        def reset_conversation_history(self) -> None:
            self._history.clear()

        async def close(self) -> None:
            return None

    async def _fake_stream(
        settings: Settings,
        mic: Any,
        logger: logging.Logger,
        stop_event: asyncio.Event,
        *,
        display: Any,
        stream_ready_event: asyncio.Event,
        **_kw: Any,
    ) -> None:
        del settings, mic, logger
        stream_ready_event.set()
        turns = [
            "Haan main Ananya Verma bol rahi hoon",
            "Haan main Online MBA mein interested hoon",
            "Maine B.Com complete kiya hai",
            "Career growth aur promotion ke liye",
            "Isi mahine admission lena hai",
            "Poore degree ka total budget 1.5 lakh hai",
            "Haan maine Amity University Online shortlist ki hai",
        ]
        for idx, utterance in enumerate(turns, start=1):
            display._on_final_transcript(idx, utterance)
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.1)
        stop_event.set()

    db_path = tmp_path / "pre_admission_calls.db"

    class _TestSQLiteStorage(SQLiteCallStorage):
        def __init__(self, **_kw: Any) -> None:
            super().__init__(db_path=db_path)

    monkeypatch.setattr(app_main, "DEFAULT_EXPORT_DIR", export_dir)
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: base)
    monkeypatch.setattr(app_main, "MicrophoneInput", lambda **_kw: _FakeMic())
    monkeypatch.setattr(app_main, "SarvamTTS", _FakeTTS)
    monkeypatch.setattr(app_main, "SpeakerPlayer", _FakeSpeaker)
    monkeypatch.setattr(app_main, "GeminiLLM", _FakeLLM)
    monkeypatch.setattr(app_main, "_run_streaming_session", _fake_stream)
    monkeypatch.setattr(app_main, "SQLiteCallStorage", _TestSQLiteStorage)

    rc = app_main.run(
        [
            "--agent",
            "pre_admission",
            "--context-file",
            str(BASE_DIR / "context_pre_admission_sample.json"),
        ]
    )
    assert rc == 0
    assert len(live_requests) == 7
    assert len(summary_requests) == 1

    exported = list(export_dir.glob("summary_*.json"))
    assert len(exported) == 1
    payload = json.loads(exported[0].read_text(encoding="utf-8"))
    assert payload["agent_id"] == "pre_admission"
    assert payload["agent_mode"] == "Pre-Admission"
    assert payload["summary_source"] == "llm"
    assert payload["details"]["lead_category"] == "hot_qualified"
    assert payload["details"]["all_seven_collected"] is True
    assert payload["details"]["highest_qualification"] == "B.Com"
    assert payload["details"]["total_program_budget"] == "Rs 1,50,000"
    assert payload["details"]["preferred_universities"] == ["Amity University Online"]
