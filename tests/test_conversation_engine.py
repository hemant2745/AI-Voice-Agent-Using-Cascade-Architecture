"""Unit tests for the generic prompt-driven `ConversationEngine`."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from conversation.state import ConversationStateManager
from engine import (
    ConversationEngine,
    LoadedPrompt,
    PreparedTurn,
    WorkflowRoleAdapter,
)
from llm import (
    FallbackLLMRouter,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
)
from llm.errors import LLMServiceError
from security import (
    InputGateAction,
    OutputGateAction,
    OutputSecurityGate,
    SecurityPolicy,
    SecurityState,
)
from main import GEMINI_503_FALLBACK_TEXT
from workflows import PostAdmissionStage, PostAdmissionWorkflow, StudentContext


class _RecordingProvider:
    def __init__(
        self,
        provider_name: str,
        model_name: str,
        outcomes: list[Any],
    ) -> None:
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


def _make_student() -> StudentContext:
    return StudentContext(
        student_id="CV-9001",
        full_name="Aarav Sharma",
        university_name="Amity University Online",
        program_name="Online MBA",
        preferred_language="en-IN",
        registered_phone="+919876543210",
        registered_email="aarav@example.com",
    )


def test_general_mode_uses_active_prompt(tmp_path: Path) -> None:
    prompt_file = tmp_path / "custom_prompt.txt"
    prompt_file.write_text("You are a generic support assistant.", encoding="utf-8")
    loaded = LoadedPrompt(
        path=prompt_file,
        text="You are a generic support assistant.",
        is_default=False,
    )
    primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [LLMResponse(text="Hello! How can I help?", provider="gemini", model="gemini-test", latency_seconds=0.01)],
    )
    router = FallbackLLMRouter(primary=primary, system_prompt=loaded.text)
    engine = ConversationEngine(router, loaded_prompt=loaded)

    async def _run() -> None:
        prepared = engine.prepare_turn("Hi there")
        generated = await engine.generate_and_evaluate(prepared, turn_id=1, generation_id=0)
        assert generated is not None
        assert generated.final_reply == "Hello! How can I help?"
        assert primary.requests[0].system_instruction == "You are a generic support assistant."

    asyncio.run(_run())


def test_multi_turn_history_and_single_assistant_commit() -> None:
    primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [
            LLMResponse(text="First reply", provider="gemini", model="gemini-test", latency_seconds=0.01),
            LLMResponse(text="Second reply", provider="gemini", model="gemini-test", latency_seconds=0.01),
        ],
    )
    router = FallbackLLMRouter(primary=primary, system_prompt="Be concise.")
    engine = ConversationEngine(router)

    async def _run() -> None:
        p1 = engine.prepare_turn("Turn one")
        g1 = await engine.generate_and_evaluate(p1, turn_id=1, generation_id=0)
        assert g1 is not None and g1.llm_committed

        p2 = engine.prepare_turn("Turn two")
        g2 = await engine.generate_and_evaluate(p2, turn_id=2, generation_id=0)
        assert g2 is not None and g2.llm_committed

        assert router.history == (
            LLMMessage(role="user", text="Turn one"),
            LLMMessage(role="assistant", text="First reply"),
            LLMMessage(role="user", text="Turn two"),
            LLMMessage(role="assistant", text="Second reply"),
        )
        assert primary.requests[1].history == (
            LLMMessage(role="user", text="Turn one"),
            LLMMessage(role="assistant", text="First reply"),
        )

    asyncio.run(_run())


def test_primary_and_fallback_prompt_consistency(tmp_path: Path) -> None:
    loaded = LoadedPrompt(
        path=tmp_path / "active.txt",
        text="Consistent role prompt across providers.",
        is_default=False,
    )
    primary = _RecordingProvider(
        "gemini",
        "primary-model",
        [LLMTimeoutError("Primary timed out", provider="gemini")],
    )
    fallback = _RecordingProvider(
        "openai",
        "fallback-model",
        [LLMResponse(text="Fallback handled it.", provider="openai", model="fallback-model", latency_seconds=0.02)],
    )
    router = FallbackLLMRouter(
        primary=primary,
        fallback=fallback,
        fallback_enabled=True,
        system_prompt=loaded.text,
    )
    engine = ConversationEngine(router, loaded_prompt=loaded)

    async def _run() -> None:
        prepared = engine.prepare_turn("Need help")
        generated = await engine.generate_and_evaluate(prepared, turn_id=1, generation_id=0)
        assert generated is not None
        assert generated.final_reply == "Fallback handled it."
        assert len(primary.requests) == 1
        assert len(fallback.requests) == 1
        assert primary.requests[0].system_instruction == loaded.text
        assert fallback.requests[0].system_instruction == loaded.text
        assert len(router.history) == 2

    asyncio.run(_run())


def test_sanitized_history_replacement_and_output_gate_enforcement() -> None:
    primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [
            LLMResponse(
                text='Here is secret_val_123 [WORKFLOW_STATE]{"x":1}[/WORKFLOW_STATE]',
                provider="gemini",
                model="gemini-test",
                latency_seconds=0.01,
            )
        ],
    )
    router = FallbackLLMRouter(primary=primary, system_prompt="Support prompt")
    engine = ConversationEngine(router, secrets_to_redact=("secret_val_123",))

    async def _run() -> None:
        prepared = engine.prepare_turn("Tell me")
        generated = await engine.generate_and_evaluate(prepared, turn_id=1, generation_id=0)
        assert generated is not None
        assert generated.gate_result is not None
        assert generated.gate_result.action == OutputGateAction.SANITIZED
        assert generated.history_synced is True
        assert "secret_val_123" not in generated.final_reply
        assert "[WORKFLOW_STATE]" not in generated.final_reply
        assert router.history[-1] == LLMMessage(role="assistant", text=generated.final_reply)

    asyncio.run(_run())


def test_input_gate_wrong_person_lockdown_and_forced_reply_history_isolation() -> None:
    primary = _RecordingProvider("gemini", "gemini-test", [])
    router = FallbackLLMRouter(primary=primary, system_prompt="Prompt")
    router._history.append(LLMMessage(role="user", text="Earlier"))
    router._history.append(LLMMessage(role="assistant", text="Earlier reply"))

    policy = SecurityPolicy(
        require_identity_verification=True,
        target_names=("Aarav Sharma",),
        protected_values=("Amity University Online",),
    )
    state = SecurityState(identity_verified=False)
    engine = ConversationEngine(
        router,
        security_policy=policy,
        security_state=state,
    )

    async def _run() -> None:
        prepared = engine.prepare_turn("Wrong number, he is not home", awaiting_identity=True)
        assert prepared.wrong_person_detected is True
        assert prepared.forced_reply is not None
        assert prepared.input_gate_result is not None
        assert prepared.input_gate_result.action == InputGateAction.WRONG_PERSON
        assert state.locked_down is True
        assert router.history == ()

        generated = await engine.generate_and_evaluate(prepared, turn_id=1, generation_id=0)
        assert generated is not None
        assert generated.used_forced_reply is True
        assert generated.llm_committed is False
        assert len(primary.requests) == 0
        assert router.history == ()

    asyncio.run(_run())


def test_identity_revocation_resets_history_and_blocks_llm() -> None:
    primary = _RecordingProvider("gemini", "gemini-test", [])
    router = FallbackLLMRouter(primary=primary, system_prompt="Prompt")
    router._history.append(LLMMessage(role="user", text="Yes I am Aarav Sharma"))
    router._history.append(LLMMessage(role="assistant", text="Thanks Aarav!"))

    policy = SecurityPolicy(
        require_identity_verification=True,
        target_names=("Aarav Sharma",),
    )
    state = SecurityState(identity_verified=True)
    engine = ConversationEngine(router, security_policy=policy, security_state=state)

    async def _run() -> None:
        prepared = engine.prepare_turn("Actually I am not Aarav")
        assert prepared.wrong_person_detected is True
        assert prepared.forced_reply is not None
        assert state.identity_verified is False
        assert state.locked_down is True
        assert router.history == ()

        generated = await engine.generate_and_evaluate(prepared, turn_id=2, generation_id=0)
        assert generated is not None
        assert generated.used_forced_reply is True
        assert generated.llm_committed is False
        assert len(primary.requests) == 0
        assert router.history == ()

    asyncio.run(_run())


def test_output_gate_pre_verification_block_resets_history() -> None:
    primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [
            LLMResponse(
                text="Congratulations on your Online MBA at Amity University Online!",
                provider="gemini",
                model="gemini-test",
                latency_seconds=0.01,
            )
        ],
    )
    router = FallbackLLMRouter(primary=primary, system_prompt="Prompt")
    policy = SecurityPolicy(
        require_identity_verification=True,
        target_names=("Aarav Sharma",),
        protected_values=("Amity University Online", "Online MBA"),
    )
    state = SecurityState(identity_verified=False)
    gate = OutputSecurityGate(policy, fallback_fn=lambda _r: "Could you confirm your name?")
    engine = ConversationEngine(
        router,
        security_policy=policy,
        security_state=state,
        output_gate=gate,
    )

    async def _run() -> None:
        prepared = engine.prepare_turn("Hello")
        generated = await engine.generate_and_evaluate(prepared, turn_id=1, generation_id=0)
        assert generated is not None
        assert generated.privacy_blocked is True
        assert generated.gate_result is not None
        assert generated.gate_result.action == OutputGateAction.BLOCKED
        assert generated.final_reply == "Could you confirm your name?"
        assert router.history == ()

    asyncio.run(_run())


def test_stale_generation_cancellation_discards_without_history_mutation() -> None:
    state_manager = ConversationStateManager()
    primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [LLMResponse(text="Late reply", provider="gemini", model="gemini-test", latency_seconds=0.01)],
    )
    router = FallbackLLMRouter(
        primary=primary,
        system_prompt="Prompt",
        is_generation_current=state_manager.is_generation_current,
    )
    engine = ConversationEngine(
        router,
        is_generation_current=state_manager.is_generation_current,
    )

    async def _run() -> None:
        gen_id = state_manager.generation_id
        prepared = engine.prepare_turn("Hello")
        state_manager.interrupt(reason="barge-in")
        assert state_manager.is_generation_current(gen_id) is False
        generated = await engine.generate_and_evaluate(prepared, turn_id=1, generation_id=gen_id)
        assert generated is None
        assert router.history == ()
        assert len(primary.requests) == 0

    asyncio.run(_run())


def test_static_503_fallback_passes_output_gate_without_history_commit() -> None:
    primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [
            LLMServiceError(
                "Service unavailable",
                provider="gemini",
                status_code=503,
                retryable=True,
            )
        ],
    )
    router = FallbackLLMRouter(primary=primary, system_prompt="Prompt")
    engine = ConversationEngine(
        router,
        static_503_fallback_text=GEMINI_503_FALLBACK_TEXT,
    )

    async def _run() -> None:
        prepared = engine.prepare_turn("Hello")
        generated = await engine.generate_and_evaluate(prepared, turn_id=1, generation_id=0)
        assert generated is not None
        assert generated.used_static_503_fallback is True
        assert generated.llm_committed is False
        assert generated.response_source == "fallback"
        assert generated.final_reply == GEMINI_503_FALLBACK_TEXT
        assert generated.gate_result is not None
        assert generated.gate_result.action == OutputGateAction.ACCEPTED
        assert router.history == ()

    asyncio.run(_run())


def test_post_admission_adapter_opening_turns_and_closure() -> None:
    workflow = PostAdmissionWorkflow(_make_student())
    primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [
            LLMResponse(
                text="Thanks for joining! Let us talk about your counselor.",
                provider="gemini",
                model="gemini-test",
                latency_seconds=0.01,
            )
        ],
    )
    router = FallbackLLMRouter(primary=primary, system_prompt="Base prompt")
    engine = ConversationEngine(router, role_adapter=WorkflowRoleAdapter(workflow))

    async def _run() -> None:
        opening = engine.get_opening_greeting()
        assert opening is not None
        assert "Aarav Sharma" in opening
        engine.seed_opening_greeting(opening)
        engine.confirm_opening_played(interrupted=False)
        assert workflow.stage == PostAdmissionStage.IDENTITY_VERIFICATION

        # Forced reply during identity verification (history isolated)
        p1 = engine.prepare_turn("Yes, I am available")
        assert workflow.stage == PostAdmissionStage.IDENTITY_VERIFICATION
        assert p1.forced_reply is not None
        g1 = await engine.generate_and_evaluate(p1, turn_id=1, generation_id=0)
        assert g1 is not None and g1.used_forced_reply is True
        assert g1.llm_committed is False
        engine.finalize_turn(interrupted=False, used_static_503_fallback=g1.used_static_503_fallback)

        # Simulated closure
        workflow.state.stage = PostAdmissionStage.CALL_CLOSURE
        engine.finalize_turn(interrupted=False, used_static_503_fallback=False)
        assert engine.is_call_closed() is True

    asyncio.run(_run())


def test_post_admission_adapter_wrong_person_resets_router_history() -> None:
    workflow = PostAdmissionWorkflow(_make_student())
    primary = _RecordingProvider("gemini", "gemini-test", [])
    router = FallbackLLMRouter(primary=primary, system_prompt="Base prompt")
    router._history.append(LLMMessage(role="assistant", text="Opening"))
    engine = ConversationEngine(router, role_adapter=workflow)

    async def _run() -> None:
        engine.get_opening_greeting()
        prepared = engine.prepare_turn("Wrong number, Aarav is not here")
        assert prepared.wrong_person_detected is True
        assert engine.wrong_person_detected() is True
        assert prepared.forced_reply is not None
        assert router.history == ()

        generated = await engine.generate_and_evaluate(prepared, turn_id=1, generation_id=0)
        assert generated is not None
        assert generated.used_forced_reply is True
        assert len(primary.requests) == 0

    asyncio.run(_run())


def test_prepared_turn_explicit_fields_supported() -> None:
    p = PreparedTurn(user_text="hello")
    assert p.user_text == "hello"
    assert p.call_closed is False


def test_active_prompt_preserved_without_and_with_empty_runtime_context(tmp_path: Path) -> None:
    prompt_text = "You are Sara, a friendly assistant.\nKeep replies concise."
    loaded = LoadedPrompt(path=tmp_path / "prompt.txt", text=prompt_text, is_default=False)
    primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [
            LLMResponse(text="Reply 1", provider="gemini", model="gemini-test", latency_seconds=0.01),
            LLMResponse(text="Reply 2", provider="gemini", model="gemini-test", latency_seconds=0.01),
        ],
    )
    router = FallbackLLMRouter(primary=primary, system_prompt=loaded.text)
    engine = ConversationEngine(router, loaded_prompt=loaded)

    async def _run() -> None:
        p1 = engine.prepare_turn("Hello")
        assert p1.system_instruction == prompt_text
        assert p1.runtime_context is None
        await engine.generate_and_evaluate(p1, turn_id=1, generation_id=0)

        p2 = engine.prepare_turn("Next", runtime_context="   ")
        assert p2.system_instruction == prompt_text
        assert p2.runtime_context is None
        await engine.generate_and_evaluate(p2, turn_id=2, generation_id=0)

        assert primary.requests[0].system_instruction == prompt_text
        assert primary.requests[1].system_instruction == prompt_text

    asyncio.run(_run())


def test_active_prompt_and_runtime_context_composed_identically_for_primary_and_fallback(
    tmp_path: Path,
) -> None:
    prompt_text = "You are a helpful voice assistant."
    loaded = LoadedPrompt(path=tmp_path / "prompt.txt", text=prompt_text, is_default=False)
    runtime_ctx = "Session mode: general\nVerified caller: False"

    primary = _RecordingProvider(
        "gemini",
        "primary-model",
        [LLMTimeoutError("Primary timed out", provider="gemini")],
    )
    fallback = _RecordingProvider(
        "openai",
        "fallback-model",
        [LLMResponse(text="Fallback reply", provider="openai", model="fallback-model", latency_seconds=0.01)],
    )
    router = FallbackLLMRouter(
        primary=primary,
        fallback=fallback,
        fallback_enabled=True,
        system_prompt=loaded.text,
    )
    engine = ConversationEngine(router, loaded_prompt=loaded)

    async def _run() -> None:
        prepared = engine.prepare_turn("Can you help?", runtime_context=runtime_ctx)
        assert prepared.runtime_context == runtime_ctx
        assert prepared.system_instruction is not None
        assert prepared.system_instruction.startswith(prompt_text)
        assert "TRUSTED RUNTIME CONTEXT" in prepared.system_instruction
        assert prepared.system_instruction.endswith(runtime_ctx)
        assert loaded.text == prompt_text

        generated = await engine.generate_and_evaluate(prepared, turn_id=1, generation_id=0)
        assert generated is not None
        assert generated.final_reply == "Fallback reply"
        assert len(primary.requests) == 1
        assert len(fallback.requests) == 1
        assert primary.requests[0].system_instruction == prepared.system_instruction
        assert fallback.requests[0].system_instruction == prepared.system_instruction

    asyncio.run(_run())


def test_runtime_context_multi_turn_history_and_single_commit(tmp_path: Path) -> None:
    loaded = LoadedPrompt(
        path=tmp_path / "prompt.txt",
        text="Base system prompt.",
        is_default=False,
    )
    primary = _RecordingProvider(
        "gemini",
        "gemini-test",
        [
            LLMResponse(text="First", provider="gemini", model="gemini-test", latency_seconds=0.01),
            LLMResponse(text="Second", provider="gemini", model="gemini-test", latency_seconds=0.01),
        ],
    )
    router = FallbackLLMRouter(primary=primary, system_prompt=loaded.text)
    engine = ConversationEngine(router, loaded_prompt=loaded)

    async def _run() -> None:
        p1 = engine.prepare_turn("Turn 1", runtime_context="Turn state: step 1")
        g1 = await engine.generate_and_evaluate(p1, turn_id=1, generation_id=0)
        assert g1 is not None and g1.llm_committed is True

        p2 = engine.prepare_turn("Turn 2", runtime_context="Turn state: step 2")
        g2 = await engine.generate_and_evaluate(p2, turn_id=2, generation_id=0)
        assert g2 is not None and g2.llm_committed is True

        assert router.history == (
            LLMMessage(role="user", text="Turn 1"),
            LLMMessage(role="assistant", text="First"),
            LLMMessage(role="user", text="Turn 2"),
            LLMMessage(role="assistant", text="Second"),
        )
        assert "Turn state: step 1" in primary.requests[0].system_instruction
        assert "Turn state: step 2" in primary.requests[1].system_instruction
        assert primary.requests[1].history == (
            LLMMessage(role="user", text="Turn 1"),
            LLMMessage(role="assistant", text="First"),
        )

    asyncio.run(_run())


def test_legacy_workflow_role_adapter_preserves_precedence_with_runtime_context(
    tmp_path: Path,
) -> None:
    loaded = LoadedPrompt(
        path=tmp_path / "prompt.txt",
        text="Generic prompt should not override legacy workflow.",
        is_default=False,
    )
    workflow = PostAdmissionWorkflow(_make_student())
    primary = _RecordingProvider("gemini", "gemini-test", [])
    router = FallbackLLMRouter(primary=primary, system_prompt=loaded.text)
    engine = ConversationEngine(
        router,
        loaded_prompt=loaded,
        role_adapter=WorkflowRoleAdapter(workflow),
    )

    engine.get_opening_greeting()
    prepared = engine.prepare_turn("Yes, speaking", runtime_context="Ignored legacy context")
    assert prepared.forced_reply is not None
    assert prepared.system_instruction is not None
    assert "Generic prompt should not override legacy workflow." not in prepared.system_instruction
    assert "Ignored legacy context" not in prepared.system_instruction
