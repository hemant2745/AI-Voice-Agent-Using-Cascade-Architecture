"""Phase 3 tests for configurable barge-in, GenericRoleAdapter language tracking,
configurable silence timeout, question-safe fast replies, and URL speech prevention.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import main as app_main
from config.settings import BASE_DIR, ConfigurationError, Settings, load_settings
from conversation.barge_in import (
    SentenceAwareBargeInController,
    evaluate_barge_in_transcript,
)
from engine import (
    ConversationEngine,
    GenericRoleAdapter,
    load_agent_profile_from_file,
)
from llm import FallbackLLMRouter, LLMRequest, LLMResponse
from security import OutputGateAction, OutputSecurityGate, SecurityPolicy, SecurityState
from services.sarvam_tts import TTSResult, prepare_tts_text_and_language


def test_configurable_barge_in_short_stop_and_questions_without_interrupting_acks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        (
            "SARVAM_API_KEY=k1\n"
            "GEMINI_API_KEY=k2\n"
            "GEMINI_MODEL=gemini-3.5-flash-lite\n"
            "BARGE_IN_MIN_MEANINGFUL_WORDS=5\n"
            "BARGE_IN_ALLOW_SHORT_STOP_PHRASES=true\n"
            "BARGE_IN_ALLOW_SHORT_QUESTIONS=true\n"
            "BARGE_IN_STOP_PHRASES=thodi der,just a moment\n"
            "SILENCE_TIMEOUT_SECONDS=15.5\n"
        ),
        encoding="utf-8",
    )
    for k in (
        "SARVAM_API_KEY",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "BARGE_IN_MIN_MEANINGFUL_WORDS",
        "BARGE_IN_ALLOW_SHORT_STOP_PHRASES",
        "BARGE_IN_ALLOW_SHORT_QUESTIONS",
        "BARGE_IN_STOP_PHRASES",
        "SILENCE_TIMEOUT_SECONDS",
    ):
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k, raising=False)

    settings = load_settings(env_path=env_file, override_env=True)
    assert settings.barge_in_min_meaningful_words == 5
    assert settings.barge_in_allow_short_stop_phrases is True
    assert settings.barge_in_allow_short_questions is True
    assert settings.barge_in_stop_phrases == ("thodi der", "just a moment")
    assert settings.silence_timeout_seconds == pytest.approx(15.5)

    # Short acks never interrupt even when short stop/questions are enabled
    for ack in ("haan", "ok", "okay", "ji", "Haan ji", "theek hai", "हाँ", "जी"):
        dec = evaluate_barge_in_transcript(
            ack,
            is_final=False,
            min_meaningful_words=settings.barge_in_min_meaningful_words,
            allow_short_stop_phrases=settings.barge_in_allow_short_stop_phrases,
            allow_short_questions=settings.barge_in_allow_short_questions,
            stop_phrases=settings.barge_in_stop_phrases,
        )
        assert dec.should_interrupt is False, f"{ack!r} unexpectedly interrupted"

    # Short stop phrases and custom stop phrases interrupt immediately
    for stop_phrase in ("wait", "ruko", "rukiye", "ek minute", "just a moment", "रुको"):
        dec = evaluate_barge_in_transcript(
            stop_phrase,
            is_final=False,
            min_meaningful_words=settings.barge_in_min_meaningful_words,
            allow_short_stop_phrases=settings.barge_in_allow_short_stop_phrases,
            allow_short_questions=settings.barge_in_allow_short_questions,
            stop_phrases=settings.barge_in_stop_phrases,
        )
        assert dec.should_interrupt is True, f"{stop_phrase!r} failed to interrupt"
        assert dec.reason == "short_stop_phrase"

    # Short questions (with or without '?') interrupt immediately
    for q_phrase in ("Fees kitni hai?", "Which group", "Kaun sa program hai"):
        dec = evaluate_barge_in_transcript(
            q_phrase,
            is_final=False,
            min_meaningful_words=settings.barge_in_min_meaningful_words,
            allow_short_stop_phrases=settings.barge_in_allow_short_stop_phrases,
            allow_short_questions=settings.barge_in_allow_short_questions,
            stop_phrases=settings.barge_in_stop_phrases,
        )
        assert dec.should_interrupt is True
        assert dec.reason == "short_question_phrase"

    # Controller defaults support short stop/question phrases while acks stay quiet
    triggered: list[str] = []
    ctrl = SentenceAwareBargeInController(on_interrupt=lambda d: triggered.append(d.reason))
    assert (
        ctrl.on_transcript_event(kind="partial", text="haan ji", utterance_idx=1, playback_active=True).should_interrupt
        is False
    )
    assert (
        ctrl.on_transcript_event(kind="partial", text="ruko ek minute", utterance_idx=2, playback_active=True).should_interrupt
        is True
    )
    assert triggered == ["short_stop_phrase"]

    # Toggling short stop/questions off respects strict threshold
    assert (
        evaluate_barge_in_transcript(
            "ruko",
            is_final=True,
            min_meaningful_words=7,
            allow_short_stop_phrases=False,
            allow_short_questions=False,
        ).should_interrupt
        is False
    )


def test_generic_role_adapter_tracks_caller_language_and_switches_silence_prompt() -> None:
    adapter = GenericRoleAdapter(
        context_data={"student_name": "Vikram Patel", "course_name": "MBA"},
        context_fields=("student_name", "course_name"),
        opening_greeting="नमस्ते {student_name} जी!",
    )
    assert adapter.active_language is None

    p_hi = adapter.prepare_turn("Haan main Vikram bol raha hoon", detected_language="hi-IN", language_confidence=0.9)
    assert adapter.active_language == "hi-IN"
    assert p_hi.active_language == "hi-IN"
    assert "Active Language: hi-IN" in (p_hi.runtime_context or "")

    p_en = adapter.prepare_turn(
        "Could you please explain the fee structure and timeline for this degree?",
        detected_language="en-IN",
        language_confidence=0.92,
    )
    assert adapter.active_language == "en-IN"
    assert p_en.active_language == "en-IN"
    assert "Active Language: en-IN" in (p_en.runtime_context or "")

    p_back_hi = adapter.prepare_turn("अच्छा ठीक है, फीस बता दीजिए।", detected_language="hi-IN", language_confidence=0.95)
    assert adapter.active_language == "hi-IN"
    assert p_back_hi.active_language == "hi-IN"


def test_fast_replies_do_not_ignore_questions_without_question_mark() -> None:
    adapter = GenericRoleAdapter(
        context_data={"student_name": "Vikram Patel"},
        context_fields=("student_name",),
        stage_1b_fast_reply="मैं सारा बात कर रही हूँ College Vidya से।",
        stage_2_fast_reply="हमारे senior mentors आपको mentorship session देते हैं।",
    )

    # Question without '?' on Turn 1 must bypass stage_1b_fast_reply
    p_unpunctuated = adapter.prepare_turn("Haan main Vikram hoon par kaun sa Telegram group")
    assert adapter.identity_verified is True
    assert p_unpunctuated.forced_reply is None

    # Second Turn with unpunctuated question also bypasses stage_2_fast_reply
    p_unpunctuated_2 = adapter.prepare_turn("Haan batao which group is this")
    assert p_unpunctuated_2.forced_reply is None

    # Fresh adapter: clean confirmation without question fires stage_1b_fast_reply
    adapter_clean = GenericRoleAdapter(
        context_data={"student_name": "Vikram Patel"},
        context_fields=("student_name",),
        stage_1b_fast_reply="मैं सारा बात कर रही हूँ College Vidya से।",
        stage_2_fast_reply="हमारे senior mentors आपको mentorship session देते हैं।",
    )
    p1 = adapter_clean.prepare_turn("Yes, I am Vikram Patel")
    assert p1.forced_reply == "मैं सारा बात कर रही हूँ College Vidya से।"
    p2 = adapter_clean.prepare_turn("Haan bataiye")
    assert p2.forced_reply == "हमारे senior mentors आपको mentorship session देते हैं।"


def test_profile_and_env_silence_timeout_configuration(tmp_path: Path) -> None:
    prompt = tmp_path / "p.txt"
    prompt.write_text("Prompt.", encoding="utf-8")
    profile_path = tmp_path / "agent.json"
    profile_path.write_text(
        json.dumps(
            {
                "agent_id": "test_silence",
                "agent_name": "Sara",
                "prompt_path": "p.txt",
                "silence_timeout_seconds": 9.5,
            }
        ),
        encoding="utf-8",
    )
    base = Settings(sarvam_api_key="k1", gemini_api_key="k2", log_dir=tmp_path / "logs")
    loaded = load_agent_profile_from_file(profile_path, base_settings=base, base_dir=tmp_path)
    assert loaded.profile.silence_timeout_seconds == pytest.approx(9.5)
    assert loaded.settings.agent_silence_timeout_seconds == pytest.approx(9.5)
    assert loaded.settings.silence_timeout_seconds == pytest.approx(9.5)

    bad_path = tmp_path / "bad.json"
    bad_path.write_text(
        json.dumps(
            {
                "agent_id": "bad_silence",
                "agent_name": "Sara",
                "prompt_path": "p.txt",
                "silence_timeout_seconds": -2,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="silence_timeout_seconds"):
        load_agent_profile_from_file(bad_path, base_settings=base, base_dir=tmp_path)


def test_never_speak_urls_in_output_gate_tts_and_btech_prompt() -> None:
    gate = OutputSecurityGate(SecurityPolicy(require_identity_verification=False))
    state = SecurityState()

    res = gate.evaluate(
        "आप इस link https://t.me/+test_invite_token से join कर सकते हैं।",
        state,
    )
    assert res.action == OutputGateAction.SANITIZED
    assert "https://" not in res.text
    assert "t.me/" not in res.text

    res_only_url = gate.evaluate("https://t.me/+test_invite_token", state)
    assert res_only_url.blocked is True
    assert res_only_url.reason == "spoken_url_blocked"
    assert "https://" not in res_only_url.text

    norm_tts, _lang = prepare_tts_text_and_language(
        "आप www.collegevidya.com या https://t.me/+abc पर देख सकते हैं।",
        language_mode="auto",
    )
    assert "www.collegevidya.com" not in norm_tts
    assert "https://" not in norm_tts

    btech_prompt = (BASE_DIR / "prompts" / "btech_qualification_system_prompt.txt").read_text(
        encoding="utf-8"
    )
    assert "NEVER speak any `Telegram Invite Link` or raw URL aloud" in btech_prompt


def test_not_interested_guard_and_per_agent_close_on_policies(tmp_path: Path) -> None:
    base = Settings(sarvam_api_key="k1", gemini_api_key="k2", log_dir=tmp_path / "logs")

    # 1) "abhi nahi" and partial decline + question stay open even with close_on=["not_interested", "wrong_person"]
    for profile_file in ("agents/creator_club_profile.json", "agents/pre_admission_profile.json"):
        loaded = load_agent_profile_from_file(profile_file, base_settings=base, base_dir=BASE_DIR)
        assert loaded.profile.close_on == ("not_interested", "wrong_person")

        for phrase in (
            "abhi nahi",
            "not interested in that group, but what about fees",
            "Not interested in Telegram group, par MBA fees kya hai?",
        ):
            adapter = GenericRoleAdapter(
                context_data={"student_name": "Rohan Verma", "course_name": "MBA"},
                context_fields=loaded.profile.context_fields,
                close_on=loaded.profile.close_on,
            )
            prep_ok = adapter.prepare_turn("Yes I am Rohan Verma")
            assert prep_ok.call_closed is False
            adapter.finalize_turn(interrupted=False)

            prep_msg = adapter.prepare_turn(phrase)
            adapter.finalize_turn(interrupted=False)
            assert adapter.is_call_closed is False, f"{phrase!r} closed {profile_file}"
            assert prep_msg.call_closed is False

        # Genuine explicit decline closes creator_club and pre_admission deterministically
        adapter_decline = GenericRoleAdapter(
            context_data={"student_name": "Rohan Verma", "course_name": "MBA"},
            context_fields=loaded.profile.context_fields,
            close_on=loaded.profile.close_on,
        )
        adapter_decline.prepare_turn("Yes I am Rohan Verma")
        adapter_decline.finalize_turn(interrupted=False)
        adapter_decline.prepare_turn("I am not interested")
        adapter_decline.finalize_turn(interrupted=False)
        assert adapter_decline.is_call_closed is True

    # 2) btech_qualification keeps close_on=["wrong_person"] only (retains one rebuttal on decline)
    btech = load_agent_profile_from_file(
        "agents/btech_qualification_profile.json", base_settings=base, base_dir=BASE_DIR
    )
    assert btech.profile.close_on == ("wrong_person",)
    adapter_btech = GenericRoleAdapter(
        context_data={"student_name": "Vikram Patel"},
        context_fields=btech.profile.context_fields,
        close_on=btech.profile.close_on,
    )
    adapter_btech.prepare_turn("Yes I am Vikram Patel")
    adapter_btech.finalize_turn(interrupted=False)
    adapter_btech.prepare_turn("I am not interested")
    adapter_btech.finalize_turn(interrupted=False)
    assert adapter_btech.is_call_closed is False

    # 3) Flow A canonical alignment in B.Tech summary prompt & profile
    summary_prompt = (BASE_DIR / "prompts" / "btech_qualification_summary_prompt.txt").read_text(
        encoding="utf-8"
    )
    for forbidden in ("btech_interest", "appointment_slot", "appointment_status", "stage_1_opening", "stage_8_closing"):
        assert forbidden not in summary_prompt
    for required in (
        "preferred_callback_time",
        "mentorship_interest",
        "work_experience_years",
        "planning_for_btech",
        "stage_3_qualification_questions",
        "Stage 3 qualification questions",
    ):
        assert required in summary_prompt
    for flow_b_field in ("available_slots", "slot_1", "slot_2", "appointment_booked"):
        assert flow_b_field not in btech.profile.context_fields
    assert "preferred_callback_time" in btech.profile.context_fields

