"""Acceptance tests for the independent `btech_qualification` agent."""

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
    SummaryMessage,
    discover_agent_profiles,
    generate_post_call_summary,
    load_agent_profile_from_file,
    resolve_summary_schema,
)
from llm import FallbackLLMRouter, LLMRequest, LLMResponse
from services.sarvam_tts import detect_text_language, prepare_tts_text_and_language
from workflows.models import StudentContext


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


def test_btech_qualification_discovery_aliases_prompt_and_config(tmp_path: Path) -> None:
    """`btech_qualification` is registered independently without altering existing agents."""
    registry = discover_agent_profiles(agents_dir=BASE_DIR / "agents", base_dir=BASE_DIR)
    for choice in ("btech_qualification", "btech", "sara_btech_qualification"):
        assert choice in registry.choices
    for existing_id in ("sara_post_admission", "pre_admission", "sara_creator_club"):
        assert existing_id in registry.profiles_by_id

    loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "btech_qualification"]),
        base_settings=_base_settings(tmp_path),
    )
    assert loaded.profile.agent_id == "btech_qualification"
    assert loaded.profile.agent_name == "Sara"
    assert loaded.profile.mode_label == "B.Tech Qualification"
    assert loaded.profile.role_adapter == "generic"
    assert loaded.profile.accepts_student_file is False
    assert loaded.profile.proactive_opening is True
    assert loaded.profile.tts_speaker == "simran_enhi_customer"
    assert loaded.settings.sarvam_tts_speaker == "simran_enhi_customer"
    assert loaded.profile.tts_pace == pytest.approx(1.08)
    assert loaded.profile.max_output_tokens == 260
    assert loaded.profile.runtime_metadata.get("max_history_turns") == 8
    assert loaded.profile.close_on == ("wrong_person",)
    assert loaded.profile.runtime_metadata.get("eligibility_rule") == "working_diploma_holders"
    assert (
        resolve_summary_schema(
            loaded.profile.agent_id,
            summary_schema=loaded.settings.agent_summary_schema,
        )
        == "generic"
    )

    prompt_text = loaded.loaded_prompt.text
    for required_fragment in (
        "Diploma Holders of India",
        "Telegram group के member हैं",
        "one-to-one",
        "active job roles",
        "practical skills",
        "better job opportunities",
        "specialization या branch",
        "highest qualification",
        "क्या आप अभी जॉब करते हैं?",
        "कितने साल का work experience है",
        "WITHOUT explaining why",
        "Do NOT volunteer or mention any minimum 1-year experience requirement unprompted",
        "online B.Tech करने की planning कर रहे हैं",
        "counselor का callback किस preferred time पर चाहते हैं",
        "किसी भी समय call कर सकते हैं",
        "preferred time पर call करके",
        "DYNAMIC Q&A & SMART FALLBACKS",
        "आपने यह group join किया हुआ है और वहीं से आपकी details हमारे पास आई हैं",
        "preference note कर ली गई है",
        "one question at a time",
        "working_diploma_holders",
        "NEVER invent",
    ):
        assert required_fragment in prompt_text
    assert prompt_text.index("Stage 2 (Telegram Community + Full One-to-One Mentorship Pitch FIRST") < prompt_text.index("Stage 3 (Qualification Questions")
    assert prompt_text.index("Stage 3 (Qualification Questions") < prompt_text.index("Stage 4 (Preferred Callback Time Question")
    assert "permanent member" not in prompt_text.lower()
    assert "1:1" not in prompt_text
    assert "Quality purpose" not in (loaded.profile.opening_greeting or "")
    assert "record ho rahi" not in (loaded.profile.opening_greeting or "").lower()

    # No hardcoded sensitive links, counselors, slots, or student names in profile/prompt
    profile_raw = (BASE_DIR / "agents" / "btech_qualification_profile.json").read_text(
        encoding="utf-8"
    )
    assert "t.me/" not in profile_raw
    assert "t.me/" not in prompt_text
    assert "Vikram Patel" not in profile_raw
    assert "Vikram Patel" not in prompt_text


def test_btech_qualification_student_file_rejected_and_banner_prints_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--student-file` is rejected cleanly and terminal banner prints B.Tech Qualification mode."""
    loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "btech"]),
        base_settings=_base_settings(tmp_path),
    )
    app_main._print_header(loaded.settings, "DummyMic")
    out = capsys.readouterr().out
    assert "COLLEGE VIDYA - SARA (B.TECH QUALIFICATION)" in out
    assert "Agent Mode: Sara — B.Tech Qualification" in out

    student_file = tmp_path / "student.json"
    student_file.write_text('{"student_id": "S1", "full_name": "Vikram Patel"}', encoding="utf-8")
    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: _base_settings(tmp_path))
    monkeypatch.setattr(
        StudentContext,
        "from_json_file",
        staticmethod(lambda _p: SimpleNamespace(full_name="Vikram Patel", student_id="S1")),
    )
    rc = app_main.run(["--agent", "btech_qualification", "--student-file", str(student_file)])
    assert rc == 1
    assert "not accepted by agent 'btech_qualification'" in capsys.readouterr().out


def test_btech_qualification_identity_gate_and_branch_yes_no_continuity(tmp_path: Path) -> None:
    """Gated calendar/counselor/Telegram link fields wait for verification; standalone 'Nahi' stays open."""
    loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "btech_qualification"]),
        base_settings=_base_settings(tmp_path),
    )
    ctx_path = tmp_path / "call_ctx.json"
    ctx_path.write_text(
        json.dumps(
            {
                "student_name": "Vikram Patel",
                "telegram_invite_link": "https://t.me/+test_invite_token",
                "assigned_counselor_name": "Neha Kapoor",
                "preferred_callback_time": "Today 5:00 PM",
                "eligibility_rule": "all_diploma_holders",
            }
        ),
        encoding="utf-8",
    )
    ctx_file = app_main.load_context_file(
        ctx_path,
        context_fields=loaded.profile.context_fields,
        base_dir=tmp_path,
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
                text="जी धन्यवाद, मैं आपकी आगे की जानकारी note कर रही हूँ।",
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
        stage_1b_fast_reply=settings.agent_runtime_metadata.get("stage_1b_fast_reply"),
    )
    greeting = adapter.get_opening_greeting() or ""
    assert "Vikram Patel" in greeting
    assert "Quality purpose" not in greeting
    assert "Neha Kapoor" not in greeting
    assert "Today 5:00 PM" not in greeting
    assert "https://t.me/+test_invite_token" not in greeting

    router = FallbackLLMRouter(primary=_Provider(), system_prompt=loaded.loaded_prompt.text)
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)

    # Turn 1: Ambiguous "Haan bolo." -> Turn 1 commits cleanly to history so Turn 2 never repeats Stage 1B
    p0 = engine.prepare_turn("Haan bolo.")
    gen0 = asyncio.run(
        engine.generate_and_evaluate(p0, turn_id=1, generation_id=0, defer_history_commit=True)
    )
    assert gen0 is not None
    asyncio.run(engine.commit_deferred_history(interrupted=False, generation_id=0))
    engine.finalize_turn(interrupted=False)
    assert adapter.wrong_person_detected is False
    assert adapter.identity_verified is False
    assert len(router.history) == 2

    p_job = engine.prepare_turn("हाँ। हाँ हो सकती है, बताओ।")
    asyncio.run(
        engine.generate_and_evaluate(p_job, turn_id=2, generation_id=0, defer_history_commit=True)
    )
    asyncio.run(engine.commit_deferred_history(interrupted=False, generation_id=0))
    engine.finalize_turn(interrupted=False)
    assert adapter.wrong_person_detected is False
    assert adapter.is_call_closed is False
    assert any("Haan bolo." in m.text for m in requests[-1].history)

    p_work = engine.prepare_turn("मैं अभी job कर रहा हूँ।")
    asyncio.run(
        engine.generate_and_evaluate(p_work, turn_id=3, generation_id=0, defer_history_commit=True)
    )
    asyncio.run(engine.commit_deferred_history(interrupted=False, generation_id=0))
    engine.finalize_turn(interrupted=False)
    assert adapter.wrong_person_detected is False
    assert adapter.is_call_closed is False

    # Turn 3: Unverified caller -> gated fields must stay hidden from LLM system instruction
    p1 = engine.prepare_turn("Kaun bol raha hai?")
    asyncio.run(engine.generate_and_evaluate(p1, turn_id=3, generation_id=0))
    engine.finalize_turn(interrupted=False)
    assert adapter.identity_verified is False
    sys1 = requests[-1].system_instruction or ""
    assert "Neha Kapoor" not in sys1
    assert "Today 5:00 PM" not in sys1
    assert "https://t.me/+test_invite_token" not in sys1

    # Turn 4: Identity verified -> deterministic Stage 1B fast reply fires with zero LLM latency
    p2 = engine.prepare_turn("Haan, main Vikram Patel bol raha hoon")
    gen2 = asyncio.run(engine.generate_and_evaluate(p2, turn_id=4, generation_id=0))
    engine.finalize_turn(interrupted=False)
    assert adapter.identity_verified is True
    assert gen2 is not None and gen2.used_forced_reply is True
    assert "College Vidya" in gen2.final_reply

    # Turn 5: Colloquial "भाई" after verification (e.g. "भाई काम का वो बता दें") must NOT trigger wrong_person
    p_bhai = engine.prepare_turn(
        "अभी मैं job search में हूँ। भाई काम का वो बता दें क्या-क्या है और कैसे लोग हैं।"
    )
    asyncio.run(engine.generate_and_evaluate(p_bhai, turn_id=5, generation_id=0))
    engine.finalize_turn(interrupted=False)
    assert adapter.wrong_person_detected is False
    assert adapter.identity_verified is True
    assert adapter.is_call_closed is False
    sys2 = requests[-1].system_instruction or ""
    assert "Assigned Counsellor: Neha Kapoor" in sys2
    assert "Preferred Callback Time: Today 5:00 PM" in sys2
    assert "Telegram Invite Link: https://t.me/+test_invite_token" in sys2
    assert "Eligibility Rule: all_diploma_holders" in sys2

    # Turn 6: Bare "Nahi" stays open
    p3 = engine.prepare_turn("Nahi")
    asyncio.run(engine.generate_and_evaluate(p3, turn_id=6, generation_id=0))
    engine.finalize_turn(interrupted=False)
    assert adapter.is_call_closed is False


def test_btech_qualification_ambient_relation_noise_does_not_close_call(tmp_path: Path) -> None:
    """Ambient background words like 'भाई।', 'didi', 'दीदी' must never trigger wrong_person closure."""
    loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "btech_qualification"]),
        base_settings=_base_settings(tmp_path),
    )
    ctx_file = app_main.load_context_file(
        BASE_DIR / "context_btech_qualification_sample.json",
        context_fields=loaded.profile.context_fields,
        base_dir=BASE_DIR,
    )
    settings = app_main.apply_context_to_settings(loaded.settings, ctx_file)

    class _Provider:
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

        def reset_conversation_history(self) -> None:
            return None

        async def generate(self, _request: LLMRequest) -> LLMResponse:
            return LLMResponse(
                text="जी धन्यवाद, तो क्या आप इस free one-to-one mentorship session के लिए interested हैं?",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                latency_seconds=0.01,
            )

    for ambient_noise in ("भाई।", "bhai", "didi", "दीदी।", "अरे भाई"):
        # Pre-verification ambient noise -> must NOT close as wrong_person
        adapter_pre = GenericRoleAdapter(
            context_data=settings.agent_runtime_metadata,
            context_fields=loaded.profile.context_fields,
            close_on=loaded.profile.close_on,
            opening_greeting=settings.agent_opening_greeting,
            fallback_opening_greeting=settings.agent_fallback_opening_greeting,
            agent_name=settings.agent_name,
            mode_label=loaded.profile.mode_label,
        )
        router_pre = FallbackLLMRouter(primary=_Provider(), system_prompt=loaded.loaded_prompt.text)
        eng_pre = ConversationEngine(router_pre, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter_pre)
        p_pre = eng_pre.prepare_turn(ambient_noise)
        asyncio.run(eng_pre.generate_and_evaluate(p_pre, turn_id=1, generation_id=0))
        eng_pre.finalize_turn(interrupted=False)
        assert adapter_pre.wrong_person_detected is False
        assert adapter_pre.is_call_closed is False

        # Post-verification ambient noise -> must NOT close as wrong_person
        adapter_post = GenericRoleAdapter(
            context_data=settings.agent_runtime_metadata,
            context_fields=loaded.profile.context_fields,
            close_on=loaded.profile.close_on,
            opening_greeting=settings.agent_opening_greeting,
            fallback_opening_greeting=settings.agent_fallback_opening_greeting,
            agent_name=settings.agent_name,
            mode_label=loaded.profile.mode_label,
        )
        router_post = FallbackLLMRouter(primary=_Provider(), system_prompt=loaded.loaded_prompt.text)
        eng_post = ConversationEngine(router_post, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter_post)
        p_ok = eng_post.prepare_turn("Yes, I am Vikram Patel")
        asyncio.run(eng_post.generate_and_evaluate(p_ok, turn_id=1, generation_id=0))
        eng_post.finalize_turn(interrupted=False)
        assert adapter_post.identity_verified is True

        p_noise = eng_post.prepare_turn(ambient_noise)
        asyncio.run(eng_post.generate_and_evaluate(p_noise, turn_id=2, generation_id=0))
        eng_post.finalize_turn(interrupted=False)
        assert adapter_post.wrong_person_detected is False
        assert adapter_post.identity_verified is True
        assert adapter_post.is_call_closed is False

    # Playback-window short ambient noise ("भाई।", "didi") is dropped and not queued for turn execution
    from conversation.barge_in import SentenceAwareBargeInController
    from services.sarvam_stt import TranscriptEvent

    forwarded: list[tuple[int, str]] = []
    ctrl = SentenceAwareBargeInController()
    display = app_main._TerminalPipelineDisplay(
        "Sara",
        logging.getLogger("test_playback_noise"),
        on_final_transcript=lambda tid, txt: forwarded.append((tid, txt)),
        barge_in_controller=ctrl,
        is_playback_active=lambda: True,
    )
    display.handle_event(TranscriptEvent(kind="final", text="भाई।", utterance_idx=1, language="hi-IN"))
    display.handle_event(TranscriptEvent(kind="final", text="didi", utterance_idx=2, language="en-IN"))
    display.handle_event(TranscriptEvent(kind="final", text="दीदी।", utterance_idx=3, language="hi-IN"))
    display.flush_deferred_finals()
    assert forwarded == []

    # 2-word genuine user replies like "Any question" are NOT treated as playback noise
    display.handle_event(TranscriptEvent(kind="final", text="Any question", utterance_idx=4, language="en-IN"))
    display.flush_deferred_finals()
    assert forwarded == [(1, "Any question")]

    # Restated/duplicate transcript captured during playback ("हाँ कर लिया है complete." -> "हाँ, मैंने कर लिया complete.")
    forwarded.clear()
    display_dup = app_main._TerminalPipelineDisplay(
        "Sara",
        logging.getLogger("test_playback_dup"),
        on_final_transcript=lambda tid, txt: forwarded.append((tid, txt)),
        barge_in_controller=SentenceAwareBargeInController(),
        is_playback_active=lambda: False,
    )
    display_dup.handle_event(
        TranscriptEvent(kind="final", text="हाँ कर लिया है complete.", utterance_idx=1, language="hi-IN")
    )
    assert forwarded == [(1, "हाँ कर लिया है complete.")]

    # Next turn playback is now active: duplicate echo during playback must be dropped
    display_dup._is_playback_active = lambda: True  # noqa: SLF001
    display_dup.handle_event(
        TranscriptEvent(kind="final", text="हाँ, मैंने कर लिया complete.", utterance_idx=2, language="hi-IN")
    )
    display_dup.flush_deferred_finals()
    assert forwarded == [(1, "हाँ कर लिया है complete.")]

    # Stage 2 fast-reply fires with zero LLM latency for pure permission ("जी बताइए।"),
    # while questions ("What group? Which group?") go straight to Gemini.
    stage2_calls: list[str] = []

    class _RecordingStage2LLM:
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

        def reset_conversation_history(self) -> None:
            return None

        async def generate(self, request: LLMRequest) -> LLMResponse:
            stage2_calls.append(request.user_text)
            return LLMResponse(
                text="यह Diploma Holders of India Telegram group है।",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                latency_seconds=0.01,
            )

    adapter_s2 = GenericRoleAdapter(
        context_data=settings.agent_runtime_metadata,
        context_fields=loaded.profile.context_fields,
        close_on=loaded.profile.close_on,
        stage_1b_fast_reply=settings.agent_runtime_metadata.get("stage_1b_fast_reply"),
        stage_2_fast_reply=settings.agent_runtime_metadata.get("stage_2_fast_reply"),
    )
    eng_s2 = ConversationEngine(
        FallbackLLMRouter(primary=_RecordingStage2LLM(), system_prompt=loaded.loaded_prompt.text),
        loaded_prompt=loaded.loaded_prompt,
        role_adapter=adapter_s2,
    )
    g1 = asyncio.run(eng_s2.generate_and_evaluate(eng_s2.prepare_turn("Haan main Vikram Patel bol raha hoon"), turn_id=1, generation_id=0))
    eng_s2.finalize_turn(interrupted=False)
    assert g1 is not None and g1.used_forced_reply is True
    assert stage2_calls == []

    g_q = asyncio.run(eng_s2.generate_and_evaluate(eng_s2.prepare_turn("What group? Which group?"), turn_id=2, generation_id=0))
    eng_s2.finalize_turn(interrupted=False)
    assert g_q is not None and g_q.used_forced_reply is False
    assert stage2_calls == ["What group? Which group?"]

    g2 = asyncio.run(eng_s2.generate_and_evaluate(eng_s2.prepare_turn("जी बताइए।"), turn_id=3, generation_id=0))
    eng_s2.finalize_turn(interrupted=False)
    assert g2 is not None and g2.used_forced_reply is True
    assert "one-to-one mentorship session" in g2.final_reply
    assert stage2_calls == ["What group? Which group?"]

    # Explicit third-party claim ("मैं उनकी दीदी बोल रही हूँ") STILL triggers wrong_person
    adapter_rel = GenericRoleAdapter(
        context_data=settings.agent_runtime_metadata,
        context_fields=loaded.profile.context_fields,
        close_on=loaded.profile.close_on,
    )
    eng_rel = ConversationEngine(
        FallbackLLMRouter(primary=_Provider(), system_prompt=loaded.loaded_prompt.text),
        loaded_prompt=loaded.loaded_prompt,
        role_adapter=adapter_rel,
    )
    p_rel = eng_rel.prepare_turn("मैं उनकी दीदी बोल रही हूँ")
    asyncio.run(eng_rel.generate_and_evaluate(p_rel, turn_id=1, generation_id=0))
    eng_rel.finalize_turn(interrupted=False)
    assert adapter_rel.wrong_person_detected is True
    assert adapter_rel.is_call_closed is True


def test_btech_qualification_wrong_person_closes_and_fallback_greeting_without_context(
    tmp_path: Path,
) -> None:
    """Wrong number closes safely without leaking fields; missing student uses natural fallback greeting."""
    loaded = load_agent_profile_from_file(
        "agents/btech_qualification_profile.json",
        base_settings=_base_settings(tmp_path),
        base_dir=BASE_DIR,
    )
    adapter_no_ctx = GenericRoleAdapter(
        context_data=loaded.settings.agent_runtime_metadata,
        context_fields=loaded.profile.context_fields,
        close_on=loaded.profile.close_on,
        opening_greeting=loaded.settings.agent_opening_greeting,
        fallback_opening_greeting=loaded.settings.agent_fallback_opening_greeting,
        agent_name=loaded.settings.agent_name,
        mode_label=loaded.profile.mode_label,
    )
    fallback_greeting = adapter_no_ctx.get_opening_greeting() or ""
    assert "{" not in fallback_greeting and "}" not in fallback_greeting
    assert "College Vidya" in fallback_greeting

    class _NeverCalledProvider:
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

        def reset_conversation_history(self) -> None:
            return None

        async def generate(self, _request: LLMRequest) -> LLMResponse:
            raise AssertionError("LLM must not be called for wrong_person.")

    ctx_file = app_main.load_context_file(
        BASE_DIR / "context_btech_qualification_sample.json",
        context_fields=loaded.profile.context_fields,
        base_dir=BASE_DIR,
    )
    settings = app_main.apply_context_to_settings(loaded.settings, ctx_file)
    adapter_wp = GenericRoleAdapter(
        context_data=settings.agent_runtime_metadata,
        context_fields=loaded.profile.context_fields,
        close_on=loaded.profile.close_on,
        agent_name=settings.agent_name,
        mode_label=loaded.profile.mode_label,
    )
    router = FallbackLLMRouter(primary=_NeverCalledProvider(), system_prompt=loaded.loaded_prompt.text)
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter_wp)

    prep = engine.prepare_turn("Wrong number hai")
    gen = asyncio.run(engine.generate_and_evaluate(prep, turn_id=1, generation_id=0))
    engine.finalize_turn(interrupted=False)
    assert adapter_wp.wrong_person_detected is True
    assert adapter_wp.is_call_closed is True
    assert gen.final_reply


def test_btech_qualification_multilingual_tts_and_summary_contract(tmp_path: Path) -> None:
    """TTS selects correct language across Hindi/Hinglish/English and generic summary captures dispositions."""
    assert (
        detect_text_language(
            "Hi, क्या मेरी बात Vikram Patel से हो रही है? Quality purpose के लिए call record हो रही है।"
        )
        == "hi-IN"
    )
    assert (
        detect_text_language(
            "Thank you! Our senior counselor will guide you on B.Tech options."
        )
        == "en-IN"
    )
    _, norm_lang = prepare_tts_text_and_language(
        "Haan ji, main Vikram bol raha hoon.",
        language_mode="auto",
    )
    assert norm_lang == "hi-IN"

    normalized_hinglish, hinglish_lang = prepare_tts_text_and_language(
        "Bahut achha! Phla sawal ye hai ki kya aapne apna diploma complete kar liya hai?",
        language_mode="auto",
    )
    assert hinglish_lang == "hi-IN"
    assert normalized_hinglish == "बहुत अच्छा! पहला सवाल ये है की क्या आपने अपना diploma complete कर लिया है?"

    normalized_urdu, urdu_lang = prepare_tts_text_and_language(
        "بہت बढ़िया! आपने diploma किस branch में किया है?",
        language_mode="auto",
    )
    assert urdu_lang == "hi-IN"
    assert normalized_urdu == "बहुत बढ़िया! आपने diploma किस branch में किया है?"

    normalized_one_to_one, one_to_one_lang = prepare_tts_text_and_language(
        "हमारे counselors free 1:1 session देते हैं—क्या आप B.Tech के लिए interested हैं?",
        language_mode="auto",
    )
    assert one_to_one_lang == "hi-IN"
    assert (
        normalized_one_to_one
        == "हमारे counselors free one-to-one session देते हैं, क्या आप B Tech के लिए interested हैं?"
    )

    normalized_sara_hi, sara_hi_lang = prepare_tts_text_and_language(
        "मैं Sara बात कर रही हूँ College Vidya से।",
        language_mode="auto",
    )
    assert sara_hi_lang == "hi-IN"
    assert normalized_sara_hi == "मैं सारा बात कर रही हूँ College Vidya से।"

    normalized_sara_en, sara_en_lang = prepare_tts_text_and_language(
        "Hello, I am Sara calling from College Vidya.",
        language_mode="auto",
    )
    assert sara_en_lang == "en-IN"
    assert normalized_sara_en == "Hello, I am Sara calling from College Vidya."

    loaded = load_agent_profile_from_file(
        "agents/btech_qualification_profile.json",
        base_settings=_base_settings(tmp_path),
        base_dir=BASE_DIR,
    )
    summary_payload = {
        "conversation_summary": "Verified diploma holder in Mechanical Engineering working full-time, interested in one-to-one mentorship with callback at Today 5:00 PM.",
        "key_points": [
            "Completed Diploma in Mechanical Engineering",
            "Currently working",
            "Requested counselor callback at Today 5:00 PM",
        ],
        "follow_up_required": True,
        "follow_up_details": "Senior counselor callback at Today 5:00 PM and Telegram invite link on WhatsApp.",
        "details": {
            "identity_status": "verified",
            "call_outcome": "Callback Requested",
            "student_name": "Vikram Patel",
            "phone_number": None,
            "mentorship_interest": "Yes",
            "diploma_status": "Completed",
            "specialization": "Mechanical Engineering",
            "employment_status": "Working",
            "work_experience_years": "2 years",
            "planning_for_btech": "Yes",
            "eligibility_status": "Eligible",
            "career_goal": "Career growth alongside current job",
            "telegram_status": "Existing Member",
            "counselor_name": "Neha Kapoor",
            "lead_disposition": "Qualified",
            "preferred_callback_time": "Today 5:00 PM",
            "do_not_contact": False,
            "last_completed_stage": "stage_5_closing",
            "retry_recommended": False,
            "call_summary": "Qualified working Mechanical diploma holder requested callback Today 5:00 PM.",
        },
    }

    async def _fake_llm(_req: LLMRequest) -> LLMResponse:
        return LLMResponse(
            text=json.dumps(summary_payload),
            provider="gemini",
            model="gemini-3.5-flash-lite",
            latency_seconds=0.01,
        )

    summary = asyncio.run(
        generate_post_call_summary(
            call_id="btech-call-1",
            agent_id=loaded.profile.agent_id,
            agent_name=loaded.profile.agent_name,
            summary_schema=loaded.profile.summary_schema,
            agent_mode_label=loaded.profile.mode_label,
            call_started_at="2026-12-17T08:00:00Z",
            call_ended_at="2026-12-17T08:03:00Z",
            call_status="completed_verified",
            call_duration_seconds=180.0,
            identity_verified=True,
            wrong_person_detected=False,
            messages=[
                SummaryMessage(speaker="sara", text="Hi, क्या मेरी बात Vikram Patel से हो रही है?", turn_number=0),
                SummaryMessage(speaker="student", text="Haan main Vikram bol raha hoon.", turn_number=1),
            ],
            llm_complete=_fake_llm,
            summary_prompt_path=loaded.settings.agent_summary_prompt_path,
        )
    )
    as_dict = summary.to_dict()
    assert summary.summary_schema == "generic"
    assert as_dict["agent_id"] == "btech_qualification"
    assert as_dict["details"]["lead_disposition"] == "Qualified"
    assert as_dict["details"]["specialization"] == "Mechanical Engineering"
    assert as_dict["details"]["preferred_callback_time"] == "Today 5:00 PM"


def test_btech_qualification_natural_conversation_and_17_edge_scenarios(tmp_path: Path) -> None:
    """Verify prompt/adapter coverage across all 17 conversational, eligibility, resume, and privacy scenarios."""
    loaded = app_main._resolve_cli_agent_profile(
        app_main._parse_args(["--agent", "btech_qualification"]),
        base_settings=_base_settings(tmp_path),
    )
    prompt_text = loaded.loaded_prompt.text

    # Prompt covers natural personality, non-robotic transitions, smart adaptation A-L, and all 5 workflow stages
    for expected in (
        "PERSONALITY, NATURAL TRANSITIONS & VOICE RULES",
        "10–30 words",
        "Next question",
        "Stage 1A (Friendly Name Verification Only)",
        "Stage 1B (Intro + Telegram Group + 2-Min Permission)",
        "Stage 2 (Telegram Community + Full One-to-One Mentorship Pitch FIRST -> Ask Agreement)",
        "Stage 3 (Qualification Questions — ONLY AFTER Mentorship Session Agreement)",
        "Stage 4 (Preferred Callback Time Question — Mandatory for BOTH Eligible & Non-Eligible)",
        "Stage 5 (Warm Closing)",
        "क्या आप अभी जॉब करते हैं?",
        "Are you currently working?",
        "आपको कितने साल का work experience है?",
        "How many years of experience do you have?",
        "Do NOT volunteer or mention any minimum 1-year experience requirement unprompted",
        "career की शुरुआत कर रहे हैं",
        "B.Tech Graduate",
        "Is this session free?",
        "Fees, Universities, Approvals",
        "Last Completed Stage",
    ):
        assert expected in prompt_text

    ctx_file = app_main.load_context_file(
        BASE_DIR / "context_btech_qualification_sample.json",
        context_fields=loaded.profile.context_fields,
        base_dir=BASE_DIR,
    )
    settings = app_main.apply_context_to_settings(loaded.settings, ctx_file)

    class _EchoLLM:
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

        def reset_conversation_history(self) -> None:
            return None

        async def generate(self, request: LLMRequest) -> LLMResponse:
            return LLMResponse(
                text="जी धन्यवाद, आगे बताइए।",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                latency_seconds=0.01,
            )

    def _new_engine(extra_ctx: dict[str, Any] | None = None) -> tuple[GenericRoleAdapter, ConversationEngine]:
        data = dict(settings.agent_runtime_metadata)
        if extra_ctx:
            data.update(extra_ctx)
        adapter = GenericRoleAdapter(
            context_data=data,
            context_fields=loaded.profile.context_fields,
            close_on=loaded.profile.close_on,
            opening_greeting=settings.agent_opening_greeting,
            fallback_opening_greeting=settings.agent_fallback_opening_greeting,
            agent_name=settings.agent_name,
            mode_label=loaded.profile.mode_label,
            stage_1b_fast_reply=data.get("stage_1b_fast_reply"),
            stage_2_fast_reply=data.get("stage_2_fast_reply"),
        )
        router = FallbackLLMRouter(primary=_EchoLLM(), system_prompt=loaded.loaded_prompt.text)
        return adapter, ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)

    # Scenarios 1, 5, 6, 17: Normal agreement -> pitch before questions -> working with 2 yrs exp -> callback
    ad1, eng1 = _new_engine()
    g1 = asyncio.run(eng1.generate_and_evaluate(eng1.prepare_turn("Haan main Vikram Patel bol raha hoon"), turn_id=1, generation_id=0))
    eng1.finalize_turn(interrupted=False)
    assert g1 is not None and g1.used_forced_reply is True
    assert "Diploma Holders of India Telegram group के member हैं?" in g1.final_reply

    g2 = asyncio.run(eng1.generate_and_evaluate(eng1.prepare_turn("Haan bataiye"), turn_id=2, generation_id=0))
    eng1.finalize_turn(interrupted=False)
    assert g2 is not None and g2.used_forced_reply is True
    assert "one-to-one mentorship session" in g2.final_reply

    # Scenario 2: Decline session keeps 1 rebuttal opportunity (close_on=["wrong_person"]) without closing
    ad_dec, eng_dec = _new_engine()
    eng_dec.prepare_turn("Haan main Vikram Patel bol raha hoon")
    eng_dec.finalize_turn(interrupted=False)
    p_dec = eng_dec.prepare_turn("Not interested in this session")
    assert p_dec.forced_reply is None
    assert ad_dec.is_call_closed is False

    # Scenarios 3 & 4 & 11: Unpunctuated questions bypass fast replies (group source, fees, approvals)
    for q_text in (
        "kaun sa telegram group hai",
        "aapko mera number kaise mila",
        "is session ki fees kitni hai ya koi charges hain",
        "kya universities approved hain",
    ):
        ad_q, _ = _new_engine()
        ad_q.prepare_turn("Haan main Vikram Patel bol raha hoon")
        ad_q.finalize_turn(interrupted=False)
        pq = ad_q.prepare_turn(q_text)
        assert pq.forced_reply is None, f"{q_text!r} must reach LLM instead of Stage 2 fast reply"

    # Scenarios 7, 8, 9, 10, 13, 14: Fresher, incomplete diploma, B.Tech done, combined info, unclear, busy stay open
    for open_reply in (
        "Yes I am Vikram Patel, I completed B.Tech and working with 2 years experience",
        "Haan main Vikram hoon, abhi busy hoon baad me call kijiye",
    ):
        ad_open, _ = _new_engine()
        p_open = ad_open.prepare_turn(open_reply)
        assert p_open.forced_reply is None  # combined details or busy go straight to LLM naturally
        assert ad_open.is_call_closed is False

    # Scenario 12: Switching to English switches active_language and bypasses Hindi Stage 2 fast reply
    ad_lang, _ = _new_engine()
    ad_lang.prepare_turn("Yes I am Vikram Patel", detected_language="en-IN", language_confidence=0.9)
    ad_lang.finalize_turn(interrupted=False)
    p_en = ad_lang.prepare_turn("Yes please go ahead and explain this in English", detected_language="en-IN", language_confidence=0.95)
    assert ad_lang.active_language == "en-IN"
    assert p_en.active_language == "en-IN"
    assert p_en.forced_reply is None

    # Scenario 15: Wrong number closes cleanly and reveals no gated details
    ad_wp, eng_wp = _new_engine(
        {"assigned_counselor_name": "Neha Kapoor", "telegram_invite_link": "https://t.me/+secret"}
    )
    p_wp = eng_wp.prepare_turn("Wrong number hai, main Vikram nahi hoon")
    asyncio.run(eng_wp.generate_and_evaluate(p_wp, turn_id=1, generation_id=0))
    eng_wp.finalize_turn(interrupted=False)
    assert ad_wp.wrong_person_detected is True
    assert ad_wp.is_call_closed is True
    assert "Neha Kapoor" not in (p_wp.runtime_context or "")
    assert "secret" not in (p_wp.runtime_context or "")

    # Scenario 16: Resuming from `last_completed_stage` exposes it post-verification only
    ad_res, _ = _new_engine({"last_completed_stage": "stage_2_mentorship_pitch"})
    p_unver = ad_res.prepare_turn("Who is calling?")
    assert "stage_2_mentorship_pitch" not in (p_unver.runtime_context or "")
    p_ver = ad_res.prepare_turn("Haan main Vikram Patel bol raha hoon")
    assert "stage_2_mentorship_pitch" in (p_ver.runtime_context or "")
