"""Tests for Change 3: GenericRoleAdapter, identity gate, and deterministic close_on."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

import main as app_main
from config.settings import Settings
from engine import (
    ConversationEngine,
    GenericRoleAdapter,
    PreCounsellingAdapter,
    discover_agent_profiles,
    load_agent_profile,
)
from llm import FallbackLLMRouter, LLMRequest, LLMResponse


class _RecordingProvider:
    def __init__(self, responses: list[str]) -> None:
        self.provider_name = "gemini"
        self.model_name = "gemini-3.5-flash-lite"
        self._responses = list(responses)
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        text = self._responses.pop(0) if self._responses else "ठीक है।"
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


def _load_fee_reminder_profile(tmp_path: Path, *, prompt_text: str = "Fee reminder prompt."):
    agents_dir = tmp_path / "agents"
    prompts_dir = tmp_path / "prompts"
    agents_dir.mkdir(exist_ok=True)
    prompts_dir.mkdir(exist_ok=True)
    (prompts_dir / "fee_reminder.txt").write_text(prompt_text, encoding="utf-8")
    (agents_dir / "fee_reminder_profile.json").write_text(
        json.dumps(
            {
                "agent_id": "fee_reminder",
                "agent_name": "Sara",
                "mode_label": "Fee Reminder",
                "prompt_path": "prompts/fee_reminder.txt",
                "opening_greeting": "Namaste {student_name}, your due amount is {due_amount}.",
                "fallback_opening_greeting": "Namaste, main College Vidya se Sara bol rahi hoon. Kya aap apna naam confirm kar sakte hain?",
                "context_fields": ["student_name", "due_amount"],
                "close_on": ["not_interested", "wrong_person"],
                "role_adapter": "generic",
            }
        ),
        encoding="utf-8",
    )
    registry = discover_agent_profiles(agents_dir, base_dir=tmp_path)
    discovered = registry.resolve("fee_reminder")
    return load_agent_profile(
        discovered.profile,
        base_settings=_base_settings(tmp_path),
        base_dir=tmp_path,
    )


def test_pre_counselling_adapter_is_subclass_of_generic_role_adapter() -> None:
    assert issubclass(PreCounsellingAdapter, GenericRoleAdapter)
    adapter = PreCounsellingAdapter(base_runtime_context="Mode: GENERAL")
    assert isinstance(adapter, GenericRoleAdapter)
    assert isinstance(adapter, PreCounsellingAdapter)


def test_fee_reminder_identity_gate_withholds_due_amount_until_verified(
    tmp_path: Path,
) -> None:
    loaded = _load_fee_reminder_profile(tmp_path)
    adapter = GenericRoleAdapter(
        context_data={
            "student_name": "Rohan Verma",
            "due_amount": "Rs 18,500",
            "unlisted_secret": "INTERNAL_NOTE",
        },
        context_fields=loaded.profile.context_fields,
        close_on=loaded.profile.close_on,
        opening_greeting=loaded.profile.opening_greeting,
        fallback_opening_greeting=loaded.profile.fallback_opening_greeting,
        agent_name=loaded.profile.agent_name,
        mode_label=loaded.profile.mode_label,
    )
    provider = _RecordingProvider(
        [
            "Kya aap confirm karenge ki main Rohan Verma ji se baat kar rahi hoon?",
            "Your due amount is Rs 18,500.",  # hallucinated pre-verification leak -> must be blocked
            "Dhanyavaad Rohan ji, aapki pending fee Rs 18,500 hai.",
        ]
    )
    router = FallbackLLMRouter(primary=provider, system_prompt=loaded.loaded_prompt.text)
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)

    # Even if opening_greeting referenced {due_amount}, pre-verification opening must withhold it.
    opening = engine.get_opening_greeting()
    assert opening is not None
    assert "Rs 18,500" not in opening
    assert "{" not in opening
    engine.seed_opening_greeting(opening)

    # Turn 1: ambiguous ("Hello kaun bol raha hai?") -> unverified, no due_amount anywhere in request
    prep_1 = engine.prepare_turn("Hello, kaun bol raha hai?")
    gen_1 = asyncio.run(
        engine.generate_and_evaluate(prep_1, turn_id=1, generation_id=0, defer_history_commit=True)
    )
    assert gen_1 is not None
    assert adapter.identity_verified is False
    req_1 = provider.requests[0]
    assert "Rohan Verma" in (req_1.system_instruction or "")
    assert "Rs 18,500" not in (req_1.system_instruction or "")
    assert "due_amount" not in (req_1.system_instruction or "").lower()
    assert "due amount" not in (req_1.system_instruction or "").lower()
    assert "INTERNAL_NOTE" not in (req_1.system_instruction or "")
    assert all("Rs 18,500" not in msg.text for msg in req_1.history)

    # Turn 2: bare "Yes speaking" without name -> still unverified; hallucinated leak blocked pre-TTS
    prep_2 = engine.prepare_turn("Yes speaking")
    gen_2 = asyncio.run(
        engine.generate_and_evaluate(prep_2, turn_id=2, generation_id=0, defer_history_commit=True)
    )
    assert gen_2 is not None
    assert gen_2.privacy_blocked is True
    assert "Rs 18,500" not in gen_2.final_reply
    req_2 = provider.requests[1]
    assert "Rs 18,500" not in (req_2.system_instruction or "")
    assert all("Rs 18,500" not in msg.text for msg in router.history)

    # Turn 3: confirms student name -> identity verified -> due_amount now reaches LLM
    prep_3 = engine.prepare_turn("Haan main Rohan Verma bol raha hoon")
    gen_3 = asyncio.run(
        engine.generate_and_evaluate(prep_3, turn_id=3, generation_id=0, defer_history_commit=True)
    )
    assert gen_3 is not None
    assert gen_3.privacy_blocked is False
    assert adapter.identity_verified is True
    req_3 = provider.requests[2]
    assert "Due Amount: Rs 18,500" in (req_3.system_instruction or "")
    assert "INTERNAL_NOTE" not in (req_3.system_instruction or "")


def test_wrong_person_never_receives_protected_fields_even_after_later_claim(
    tmp_path: Path,
) -> None:
    loaded = _load_fee_reminder_profile(tmp_path)
    adapter = GenericRoleAdapter(
        context_data={"student_name": "Rohan Verma", "due_amount": "Rs 18,500"},
        context_fields=loaded.profile.context_fields,
        close_on=["not_interested"],  # even if call remains open, wrong person must stay locked down
        agent_name=loaded.profile.agent_name,
        mode_label=loaded.profile.mode_label,
    )
    provider = _RecordingProvider(["Should never be called"])
    router = FallbackLLMRouter(primary=provider, system_prompt=loaded.loaded_prompt.text)
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)

    prep_1 = engine.prepare_turn("Main Rohan nahi, uska bhai bol raha hoon")
    gen_1 = asyncio.run(engine.generate_and_evaluate(prep_1, turn_id=1, generation_id=0))
    assert gen_1 is not None
    assert prep_1.wrong_person_detected is True
    assert adapter.identity_verified is False

    # Same call: caller now tries to claim they are the student -> still locked down!
    prep_2 = engine.prepare_turn("Actually wait, I am Rohan Verma")
    gen_2 = asyncio.run(engine.generate_and_evaluate(prep_2, turn_id=2, generation_id=0))
    assert gen_2 is not None
    assert adapter.wrong_person_detected is True
    assert adapter.identity_verified is False
    assert provider.requests == []
    assert "Rs 18,500" not in (prep_2.runtime_context or "")
    assert "Rs 18,500" not in (prep_2.system_instruction or "")
    assert all("Rs 18,500" not in msg.text for msg in router.history)


def test_missing_student_name_cannot_confirm_identity_and_withholds_fields(
    tmp_path: Path,
) -> None:
    loaded = _load_fee_reminder_profile(tmp_path)
    adapter = GenericRoleAdapter(
        context_data={"due_amount": "Rs 18,500"},  # no student_name at all
        context_fields=loaded.profile.context_fields,
        close_on=loaded.profile.close_on,
        agent_name=loaded.profile.agent_name,
        mode_label=loaded.profile.mode_label,
    )
    provider = _RecordingProvider(
        ["Could you share your full name first?", "Still need your registered name."]
    )
    router = FallbackLLMRouter(primary=provider, system_prompt=loaded.loaded_prompt.text)
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)

    for idx, utterance in enumerate(
        ("Yes I am the student speaking", "Haan main hi bol raha hoon, bataiye kitni fee hai"),
        start=1,
    ):
        prep = engine.prepare_turn(utterance)
        gen = asyncio.run(engine.generate_and_evaluate(prep, turn_id=idx, generation_id=0))
        assert gen is not None
        assert adapter.identity_verified is False

    assert len(provider.requests) == 2
    for req in provider.requests:
        assert "Rs 18,500" not in (req.system_instruction or "")
        assert "Due Amount" not in (req.system_instruction or "")
        assert all("Rs 18,500" not in msg.text for msg in req.history)


@pytest.mark.parametrize(
    "decline_text",
    [
        "I am not interested",
        "No thanks, please cancel",
        "Mujhe nahi chahiye",
        "Main interested nahi hoon",
        "मुझे इसमें कोई रुचि नहीं है",
        "नहीं चाहिए",
    ],
)
def test_close_on_not_interested_deterministic_hindi_hinglish_english(
    tmp_path: Path,
    decline_text: str,
) -> None:
    loaded = _load_fee_reminder_profile(tmp_path)
    adapter = GenericRoleAdapter(
        context_data={"student_name": "Rohan Verma", "due_amount": "Rs 18,500"},
        context_fields=loaded.profile.context_fields,
        close_on=["not_interested"],
    )
    provider = _RecordingProvider(["धन्यवाद।"])
    router = FallbackLLMRouter(primary=provider, system_prompt=loaded.loaded_prompt.text)
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)

    prep = engine.prepare_turn(decline_text)
    gen = asyncio.run(engine.generate_and_evaluate(prep, turn_id=1, generation_id=0))
    assert gen is not None
    engine.finalize_turn(interrupted=False)
    assert adapter.is_call_closed is True


@pytest.mark.parametrize(
    "wrong_person_text",
    [
        "Wrong number",
        "I am his brother speaking",
        "Galat number hai",
        "Woh ghar pe nahi hain",
        "गलत नंबर है",
        "मैं उसका भाई बोल रहा हूँ",
    ],
)
def test_close_on_wrong_person_deterministic_hindi_hinglish_english(
    tmp_path: Path,
    wrong_person_text: str,
) -> None:
    loaded = _load_fee_reminder_profile(tmp_path)
    adapter = GenericRoleAdapter(
        context_data={"student_name": "Rohan Verma", "due_amount": "Rs 18,500"},
        context_fields=loaded.profile.context_fields,
        close_on=["wrong_person"],
    )
    provider = _RecordingProvider(["Should not call LLM"])
    router = FallbackLLMRouter(primary=provider, system_prompt=loaded.loaded_prompt.text)
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)

    prep = engine.prepare_turn(wrong_person_text)
    gen = asyncio.run(engine.generate_and_evaluate(prep, turn_id=1, generation_id=0))
    assert gen is not None
    assert gen.used_forced_reply is True
    engine.finalize_turn(interrupted=False)
    assert adapter.wrong_person_detected is True
    assert adapter.is_call_closed is True


@pytest.mark.parametrize(
    "unclear_text",
    [
        "Maybe later, I am not sure",
        "पता नहीं, सोचकर बताऊँगा",
        "समझ नहीं आया, फिर से बताइए",
        "Hello? Kaun bol raha hai?",
        "Ok",
        "नहीं",
        "मैं interested नहीं हूँ, लेकिन मुझे counsellor से बात करनी है।",
    ],
)
def test_close_on_unclear_replies_do_not_end_call(
    tmp_path: Path,
    unclear_text: str,
) -> None:
    loaded = _load_fee_reminder_profile(tmp_path)
    adapter = GenericRoleAdapter(
        context_data={"student_name": "Rohan Verma", "due_amount": "Rs 18,500"},
        context_fields=loaded.profile.context_fields,
        close_on=["not_interested", "wrong_person"],
    )
    provider = _RecordingProvider(["ठीक है, कृपया बताइए।"])
    router = FallbackLLMRouter(primary=provider, system_prompt=loaded.loaded_prompt.text)
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)

    prep = engine.prepare_turn(unclear_text)
    gen = asyncio.run(engine.generate_and_evaluate(prep, turn_id=1, generation_id=0))
    assert gen is not None
    engine.finalize_turn(interrupted=False)
    assert adapter.is_call_closed is False


def test_empty_close_on_does_not_close_on_decline(tmp_path: Path) -> None:
    loaded = _load_fee_reminder_profile(tmp_path)
    adapter = GenericRoleAdapter(
        context_data={"student_name": "Rohan Verma"},
        context_fields=("student_name",),
        close_on=(),
    )
    provider = _RecordingProvider(["Okay."])
    router = FallbackLLMRouter(primary=provider, system_prompt=loaded.loaded_prompt.text)
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)

    prep = engine.prepare_turn("I am not interested")
    gen = asyncio.run(engine.generate_and_evaluate(prep, turn_id=1, generation_id=0))
    assert gen is not None
    engine.finalize_turn(interrupted=False)
    assert adapter.is_call_closed is False


def test_post_verification_not_interested_does_not_count_as_wrong_person(
    tmp_path: Path,
) -> None:
    loaded = _load_fee_reminder_profile(tmp_path)
    adapter = GenericRoleAdapter(
        context_data={"student_name": "Rohan Verma", "due_amount": "Rs 18,500"},
        context_fields=loaded.profile.context_fields,
        close_on=["not_interested", "wrong_person"],
    )
    provider = _RecordingProvider(
        [
            "Rohan ji, aapki Rs 18,500 fee due hai.",
            "Theek hai, dhanyavaad.",
        ]
    )
    router = FallbackLLMRouter(primary=provider, system_prompt=loaded.loaded_prompt.text)
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)

    prep1 = engine.prepare_turn("Haan main Rohan Verma bol raha hoon")
    gen1 = asyncio.run(engine.generate_and_evaluate(prep1, turn_id=1, generation_id=0))
    assert gen1 is not None
    engine.finalize_turn(interrupted=False)
    assert adapter.identity_verified is True
    assert "Due Amount: Rs 18,500" in (provider.requests[0].system_instruction or "")

    prep2 = engine.prepare_turn("I am not interested")
    gen2 = asyncio.run(engine.generate_and_evaluate(prep2, turn_id=2, generation_id=0))
    assert gen2 is not None
    assert gen2.used_forced_reply is False
    engine.finalize_turn(interrupted=False)

    assert adapter.wrong_person_detected is False
    assert adapter.identity_verified is True
    assert adapter.is_call_closed is True


@pytest.mark.parametrize(
    "later_wrong_person_text",
    [
        "wrong number",
        "Galat number hai",
        "गलत नंबर है",
        "main woh nahi hoon",
        "मैं वह नहीं हूँ",
        "I am his brother speaking",
        "Main uska bhai bol raha hoon",
        "मैं उसका भाई बोल रहा हूँ",
    ],
)
def test_post_verification_wrong_person_and_relative_lock_down_protected_fields(
    tmp_path: Path,
    later_wrong_person_text: str,
) -> None:
    loaded = _load_fee_reminder_profile(tmp_path)
    adapter = GenericRoleAdapter(
        context_data={"student_name": "Rohan Verma", "due_amount": "Rs 18,500"},
        context_fields=loaded.profile.context_fields,
        close_on=["not_interested", "wrong_person"],
    )
    provider = _RecordingProvider(
        [
            "Rohan ji, aapki Rs 18,500 fee due hai.",
            "Should not leak due amount after lockdown.",
        ]
    )
    router = FallbackLLMRouter(primary=provider, system_prompt=loaded.loaded_prompt.text)
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt, role_adapter=adapter)

    # Confirm identity on turn 1
    prep1 = engine.prepare_turn("Haan main Rohan Verma bol raha hoon")
    gen1 = asyncio.run(engine.generate_and_evaluate(prep1, turn_id=1, generation_id=0))
    assert gen1 is not None
    engine.finalize_turn(interrupted=False)
    assert adapter.identity_verified is True
    assert len(provider.requests) == 1

    # Post-verification wrong number / wrong person / relative claim locks down immediately
    prep2 = engine.prepare_turn(later_wrong_person_text)
    gen2 = asyncio.run(engine.generate_and_evaluate(prep2, turn_id=2, generation_id=0))
    assert gen2 is not None
    assert gen2.used_forced_reply is True
    engine.finalize_turn(interrupted=False)

    assert adapter.wrong_person_detected is True
    assert adapter.identity_verified is False
    assert adapter.is_call_closed is True
    assert len(provider.requests) == 1  # No LLM call was made on turn 2

    # Even if speaker later claims to be Rohan Verma, withheld field stays excluded
    prep3 = engine.prepare_turn("Actually I am Rohan Verma")
    gen3 = asyncio.run(engine.generate_and_evaluate(prep3, turn_id=3, generation_id=0))
    assert gen3 is not None
    assert gen3.used_forced_reply is True
    assert len(provider.requests) == 1
    assert router.history == ()

