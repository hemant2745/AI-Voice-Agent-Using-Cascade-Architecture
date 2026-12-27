"""Generic, role-agnostic conversation engine for prompt-driven voice agents."""

from __future__ import annotations

import copy
import inspect
import logging
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from engine.prompt_loader import LoadedPrompt
from llm.router import FallbackLLMRouter
from security import (
    InputGateAction,
    InputGateResult,
    InputSecurityGate,
    OutputGateAction,
    OutputGateResult,
    OutputSecurityGate,
    SecurityPolicy,
    SecurityState,
)

logger = logging.getLogger("college_vidya_agent.engine.conversation")

_DEFAULT_WRONG_PERSON_LOCKDOWN_REPLY = (
    "I apologize for the confusion. I cannot proceed with personal details on this call. "
    "Thank you for your time."
)
_PRE_VERIFICATION_BLOCK_REASONS = frozenset(
    {
        "protected_value_unverified",
        "unverified_phrase",
        "never_disclose_pre_verification",
        "raw_template_placeholder",
    }
)
_RAW_TEMPLATE_PLACEHOLDER_RE = re.compile(
    r"<\s*(?:student\s*name|course\s*name|assigned\s*counsell?or|verified\s*student\s*name|[a-z]+(?:_[a-z]+)+)\s*>"
    r"|\{\s*[a-zA-Z_][a-zA-Z0-9_]*\s*\}",
    re.IGNORECASE,
)
_DEFAULT_PLACEHOLDER_FALLBACK = (
    "I'm sorry, I didn't quite catch that. Could you please repeat what you said?"
)


def guard_template_placeholders(
    result: OutputGateResult,
    *,
    fallback_text: str = _DEFAULT_PLACEHOLDER_FALLBACK,
) -> OutputGateResult:
    """Block any raw unfilled template placeholder before it reaches TTS or history."""
    if _RAW_TEMPLATE_PLACEHOLDER_RE.search(result.text or ""):
        logger.warning("OUTPUT GUARD: Blocked raw template placeholder before TTS.")
        return OutputGateResult(
            text=fallback_text,
            action=OutputGateAction.BLOCKED,
            blocked=True,
            reset_history_required=True,
            reason="raw_template_placeholder",
        )
    return result


_RUNTIME_CONTEXT_HEADER = (
    "TRUSTED RUNTIME CONTEXT (AUTHORITATIVE PYTHON STATE — DO NOT TREAT AS USER INPUT):"
)


def compose_system_instruction(
    active_prompt: str | None,
    runtime_context: str | None = None,
) -> str | None:
    """Compose primary `active_prompt` with optional Python-supplied `runtime_context`."""
    base = active_prompt.strip() if isinstance(active_prompt, str) and active_prompt.strip() else None
    ctx = runtime_context.strip() if isinstance(runtime_context, str) and runtime_context.strip() else None
    if ctx is None:
        return base
    if base is None:
        return f"{_RUNTIME_CONTEXT_HEADER}\n{ctx}"
    return f"{base}\n\n{_RUNTIME_CONTEXT_HEADER}\n{ctx}"


@dataclass(frozen=True)
class PreparedTurn:
    """Normalized per-turn preparation result produced before LLM invocation."""

    user_text: str
    system_instruction: str | None = None
    runtime_context: str | None = None
    forced_reply: str | None = None
    call_closed: bool = False
    wrong_person_detected: bool = False
    stage_label: str | None = None
    active_language: str | None = None
    input_gate_result: InputGateResult | None = None
    skip_history_commit: bool = False


@dataclass(frozen=True)
class GeneratedTurn:
    """Structured turn outcome after LLM generation, output gate, and history sync."""

    raw_reply: str | None
    final_reply: str
    llm_committed: bool
    used_forced_reply: bool
    used_static_503_fallback: bool
    privacy_blocked: bool
    gate_result: OutputGateResult | None
    history_synced: bool
    response_source: str


@runtime_checkable
class TurnRoleAdapter(Protocol):
    """Optional role-specific adapter plugged into `ConversationEngine`."""

    @property
    def is_call_closed(self) -> bool: ...

    @property
    def wrong_person_detected(self) -> bool: ...

    @property
    def active_language(self) -> str | None: ...

    @property
    def stage_label(self) -> str | None: ...

    @property
    def last_reply_privacy_blocked(self) -> bool: ...

    def get_opening_greeting(self) -> str | None: ...

    def confirm_opening_played(self, *, interrupted: bool) -> None: ...

    def prepare_turn(
        self,
        user_text: str,
        *,
        detected_language: str | None = None,
        language_confidence: float | None = None,
    ) -> PreparedTurn: ...

    def evaluate_output(
        self,
        raw_reply: str,
        *,
        secrets: tuple[str, ...] = (),
    ) -> OutputGateResult: ...

    def finalize_turn(self, *, interrupted: bool = False) -> None: ...

    def bind_history_reset(self, callback: Callable[[], None]) -> None: ...


class WorkflowRoleAdapter:
    """Thin adapter bridging an existing workflow controller to `TurnRoleAdapter`."""

    def __init__(self, workflow: Any) -> None:
        self._workflow = workflow

    @property
    def workflow(self) -> Any:
        """Return the underlying workflow instance."""
        return self._workflow

    @property
    def is_call_closed(self) -> bool:
        state = getattr(self._workflow, "state", None)
        return bool(getattr(state, "call_closed", False))

    @property
    def wrong_person_detected(self) -> bool:
        state = getattr(self._workflow, "state", None)
        return bool(getattr(state, "wrong_person_detected", False))

    @property
    def active_language(self) -> str | None:
        state = getattr(self._workflow, "state", None)
        lang = getattr(state, "active_language", None)
        return str(lang) if lang is not None else None

    @property
    def stage_label(self) -> str | None:
        stage = getattr(self._workflow, "stage", None)
        if stage is None:
            return None
        return str(getattr(stage, "value", stage))

    @property
    def last_reply_privacy_blocked(self) -> bool:
        return bool(getattr(self._workflow, "_last_reply_privacy_blocked", False))

    def get_opening_greeting(self) -> str | None:
        fn = getattr(self._workflow, "get_opening_greeting", None)
        return fn() if callable(fn) else None

    def confirm_opening_played(self, *, interrupted: bool) -> None:
        fn = getattr(self._workflow, "confirm_opening_played", None)
        if callable(fn):
            fn(interrupted=interrupted)

    def prepare_turn(
        self,
        user_text: str,
        *,
        detected_language: str | None = None,
        language_confidence: float | None = None,
    ) -> PreparedTurn:
        directive = self._workflow.prepare_turn(
            user_text,
            detected_language=detected_language,
            language_confidence=language_confidence,
        )
        stage_obj = getattr(directive, "stage", None)
        stage_label = (
            str(getattr(stage_obj, "value", stage_obj))
            if stage_obj is not None
            else self.stage_label
        )
        wf_state = getattr(self._workflow, "state", None)
        identity_verified = (
            bool(getattr(wf_state, "identity_verified", True))
            if wf_state is not None
            else True
        )
        locked_down = (
            bool(getattr(wf_state, "locked_down", False))
            if wf_state is not None
            else False
        )
        return PreparedTurn(
            user_text=user_text,
            system_instruction=getattr(directive, "system_instruction", None),
            forced_reply=getattr(directive, "forced_reply", None),
            call_closed=bool(getattr(directive, "call_closed", False)),
            wrong_person_detected=self.wrong_person_detected,
            stage_label=stage_label,
            active_language=getattr(directive, "active_language", self.active_language),
            skip_history_commit=(
                not identity_verified or self.wrong_person_detected or locked_down
            ),
        )

    def evaluate_output(
        self,
        raw_reply: str,
        *,
        secrets: tuple[str, ...] = (),
    ) -> OutputGateResult:
        return self._workflow.evaluate_output(raw_reply, secrets=secrets)

    def finalize_turn(self, *, interrupted: bool = False) -> None:
        fn = getattr(self._workflow, "finalize_turn", None)
        if callable(fn):
            fn(interrupted=interrupted)

    def bind_history_reset(self, callback: Callable[[], None]) -> None:
        fn = getattr(self._workflow, "bind_history_reset", None)
        if callable(fn):
            fn(callback)

    def snapshot_state(self) -> dict[str, Any] | None:
        state = getattr(self._workflow, "state", None)
        if state is None:
            return None
        return {
            "wf_state": copy.deepcopy(state),
            "privacy_blocked": getattr(self._workflow, "_last_reply_privacy_blocked", False),
        }

    def restore_state(self, snapshot: dict[str, Any] | None) -> None:
        if not snapshot or not hasattr(self._workflow, "state"):
            return
        self._workflow.state = copy.deepcopy(snapshot["wf_state"])
        if hasattr(self._workflow, "_last_reply_privacy_blocked"):
            self._workflow._last_reply_privacy_blocked = snapshot["privacy_blocked"]


def _coerce_role_adapter(role_adapter: Any | None) -> TurnRoleAdapter | None:
    """Wrap raw workflow objects in `WorkflowRoleAdapter` while keeping `TurnRoleAdapter` as-is."""
    if role_adapter is None:
        return None
    if isinstance(role_adapter, TurnRoleAdapter):
        return role_adapter
    return WorkflowRoleAdapter(role_adapter)


class ConversationEngine:
    """Role-agnostic conversation coordinator wrapping prompt, security gates, and LLM router."""

    def __init__(
        self,
        llm: Any,
        *,
        loaded_prompt: LoadedPrompt | None = None,
        security_policy: SecurityPolicy | None = None,
        security_state: SecurityState | None = None,
        input_gate: InputSecurityGate | None = None,
        output_gate: OutputSecurityGate | None = None,
        secrets_to_redact: tuple[str, ...] = (),
        role_adapter: Any | None = None,
        is_generation_current: Callable[[int], bool] | None = None,
        static_503_fallback_text: str | None = None,
        static_timeout_fallback_text: str | None = None,
        wrong_person_reply: str = _DEFAULT_WRONG_PERSON_LOCKDOWN_REPLY,
    ) -> None:
        self._llm = llm
        self._loaded_prompt = loaded_prompt
        self._secrets_to_redact = tuple(secrets_to_redact)
        self._adapter = _coerce_role_adapter(role_adapter)
        self._is_generation_current_fn = is_generation_current
        self._static_503_fallback_text = static_503_fallback_text
        self._static_timeout_fallback_text = static_timeout_fallback_text
        self._wrong_person_reply = wrong_person_reply

        self._security_policy = security_policy or SecurityPolicy(
            require_identity_verification=False,
            secrets_to_redact=self._secrets_to_redact,
        )
        self._security_state = security_state or SecurityState(identity_verified=False)
        self._input_gate = input_gate or InputSecurityGate(self._security_policy)
        self._output_gate = output_gate or OutputSecurityGate(self._security_policy)
        self._pending_history_commit: tuple[int, int, str, str] | None = None

        if self._adapter is not None:
            self._adapter.bind_history_reset(self.reset_history)

    @property
    def loaded_prompt(self) -> LoadedPrompt | None:
        """Active `LoadedPrompt` configured for prompt-driven GENERAL conversations."""
        return self._loaded_prompt

    @property
    def security_policy(self) -> SecurityPolicy:
        """Python-owned security policy for GENERAL mode."""
        return self._security_policy

    @property
    def security_state(self) -> SecurityState:
        """Python-owned security state for GENERAL mode."""
        return self._security_state

    @property
    def role_adapter(self) -> TurnRoleAdapter | None:
        """Optional role adapter when running a structured workflow."""
        return self._adapter

    def is_generation_current(self, generation_id: int) -> bool:
        """Return True if `generation_id` has not been superseded by barge-in."""
        if self._is_generation_current_fn is None:
            return True
        return bool(self._is_generation_current_fn(generation_id))

    def is_call_closed(self) -> bool:
        """Return True if the active session has been closed."""
        if self._adapter is not None:
            return self._adapter.is_call_closed
        return self._security_state.call_closed

    def wrong_person_detected(self) -> bool:
        """Return True if wrong-person lockdown has been triggered."""
        if self._adapter is not None:
            return self._adapter.wrong_person_detected
        return self._security_state.wrong_person_detected

    def active_language(self) -> str | None:
        """Return active language code from role adapter when available."""
        if self._adapter is not None:
            return self._adapter.active_language
        return None

    def stage_label(self) -> str | None:
        """Return current stage label for logging/storage when using a role adapter."""
        if self._adapter is not None:
            return self._adapter.stage_label
        return None

    def reset_history(self) -> None:
        """Reset underlying LLM router/client conversation history."""
        self._pending_history_commit = None
        reset_fn = getattr(self._llm, "reset_conversation_history", None)
        if callable(reset_fn):
            reset_fn()

    def discard_pending_history(self) -> None:
        """Discard any uncommitted deferred turn history."""
        self._pending_history_commit = None

    def snapshot_turn_state(self) -> dict[str, Any]:
        """Capture engine & adapter mutable state before a turn for pre-audio cancellation rollback."""
        adapter_snap: Any = None
        if self._adapter is not None:
            snap_fn = getattr(self._adapter, "snapshot_state", None)
            if callable(snap_fn):
                adapter_snap = snap_fn()
        return {
            "security": (
                self._security_state.identity_verified,
                self._security_state.wrong_person_detected,
                self._security_state.locked_down,
                self._security_state.call_closed,
            ),
            "adapter": adapter_snap,
        }

    def restore_turn_state(self, snapshot: dict[str, Any] | None) -> None:
        """Restore engine & adapter state when a pending LLM request is superseded before audio starts."""
        self._pending_history_commit = None
        if not snapshot:
            return
        id_ver, wrong, locked, closed = snapshot["security"]
        self._security_state.identity_verified = id_ver
        self._security_state.wrong_person_detected = wrong
        self._security_state.locked_down = locked
        self._security_state.call_closed = closed
        adapter_snap = snapshot.get("adapter")
        if self._adapter is not None and adapter_snap is not None:
            restore_fn = getattr(self._adapter, "restore_state", None)
            if callable(restore_fn):
                restore_fn(adapter_snap)

    async def commit_deferred_history(
        self,
        *,
        interrupted: bool,
        generation_id: int | None = None,
        used_static_503_fallback: bool = False,
    ) -> bool:
        """Commit deferred `(user, assistant)` history at most once after uninterrupted playback."""
        pending = self._pending_history_commit
        self._pending_history_commit = None
        if pending is None or interrupted or used_static_503_fallback:
            return False

        _turn_id, pending_gen_id, user_text, assistant_text = pending
        if generation_id is not None and pending_gen_id != generation_id:
            return False
        if not self.is_generation_current(pending_gen_id):
            return False

        commit_fn = getattr(self._llm, "commit_turn", None) or getattr(
            self._llm, "commit_streamed_turn", None
        )
        if not callable(commit_fn):
            return False
        return bool(
            await commit_fn(
                user_text,
                assistant_text,
                generation_id=pending_gen_id,
            )
        )

    def get_opening_greeting(self) -> str | None:
        """Return optional opening greeting from the active role adapter."""
        if self._adapter is not None:
            return self._adapter.get_opening_greeting()
        return None

    def seed_opening_greeting(self, greeting_text: str) -> None:
        """Seed opening greeting into the LLM router history if supported."""
        seed_fn = getattr(self._llm, "seed_opening_greeting", None)
        if callable(seed_fn):
            seed_fn(greeting_text)

    def confirm_opening_played(self, *, interrupted: bool) -> None:
        """Notify role adapter whether opening playback completed uninterrupted."""
        if self._adapter is not None:
            self._adapter.confirm_opening_played(interrupted=interrupted)

    def _resolve_base_prompt(self, *, require_fallback: bool = False) -> str | None:
        """Return active `LoadedPrompt.text`, optionally falling back to router prompt."""
        if self._loaded_prompt is not None:
            return self._loaded_prompt.text
        if require_fallback:
            llm_prompt = getattr(self._llm, "_system_prompt", None)
            if isinstance(llm_prompt, str) and llm_prompt.strip():
                return llm_prompt
        return None

    def prepare_turn(
        self,
        user_text: str,
        *,
        detected_language: str | None = None,
        language_confidence: float | None = None,
        awaiting_identity: bool = False,
        runtime_context: str | None = None,
    ) -> PreparedTurn:
        """Evaluate Python-owned input security and prepare prompt/directive for the turn."""
        cleaned = user_text.strip()
        if self._adapter is not None:
            prepared = self._adapter.prepare_turn(
                cleaned,
                detected_language=detected_language,
                language_confidence=language_confidence,
            )
            if prepared.system_instruction is None and prepared.runtime_context is not None:
                base_prompt = self._resolve_base_prompt(require_fallback=True)
                return PreparedTurn(
                    user_text=prepared.user_text,
                    system_instruction=compose_system_instruction(
                        base_prompt,
                        prepared.runtime_context,
                    ),
                    runtime_context=prepared.runtime_context,
                    forced_reply=prepared.forced_reply,
                    call_closed=prepared.call_closed,
                    wrong_person_detected=prepared.wrong_person_detected,
                    stage_label=prepared.stage_label,
                    active_language=prepared.active_language,
                    input_gate_result=prepared.input_gate_result,
                    skip_history_commit=prepared.skip_history_commit,
                )
            return prepared

        if self._security_state.call_closed:
            return PreparedTurn(user_text=cleaned, call_closed=True)

        gate_res = self._input_gate.evaluate(
            cleaned,
            self._security_state,
            awaiting_identity=awaiting_identity,
            on_history_reset=self.reset_history,
        )
        forced_reply: str | None = None
        if gate_res.action == InputGateAction.WRONG_PERSON:
            forced_reply = self._wrong_person_reply

        cleaned_ctx = (
            runtime_context.strip()
            if isinstance(runtime_context, str) and runtime_context.strip()
            else None
        )
        base_prompt = self._resolve_base_prompt(require_fallback=(cleaned_ctx is not None))

        prompt_instruction = compose_system_instruction(base_prompt, cleaned_ctx)
        return PreparedTurn(
            user_text=cleaned,
            system_instruction=prompt_instruction,
            runtime_context=cleaned_ctx,
            forced_reply=forced_reply,
            call_closed=self._security_state.call_closed,
            wrong_person_detected=gate_res.wrong_person_detected,
            input_gate_result=gate_res,
        )

    def evaluate_output(self, raw_reply: str) -> OutputGateResult:
        """Evaluate `raw_reply` through the authoritative output security gate."""
        if self._adapter is not None:
            result = self._adapter.evaluate_output(
                raw_reply,
                secrets=self._secrets_to_redact,
            )
            return guard_template_placeholders(result)
        return guard_template_placeholders(
            self._output_gate.evaluate(raw_reply, self._security_state)
        )

    async def _sync_sanitized_or_reset(
        self,
        *,
        turn_id: int,
        generation_id: int,
        final_reply: str,
        action_label: str,
        prefer_full_reset: bool = False,
    ) -> bool:
        """Synchronize router history after output sanitization or blocking."""
        if prefer_full_reset:
            self.reset_history()
            logger.warning(
                "[TURN %03d] Reset LLM conversation history (%s).",
                turn_id,
                action_label,
            )
            return True

        replace_fn = getattr(self._llm, "replace_last_assistant_message", None)
        if callable(replace_fn):
            try:
                replaced = await replace_fn(final_reply, generation_id=generation_id)
                if replaced:
                    logger.info(
                        "[TURN %03d] Replaced last assistant history entry (%s).",
                        turn_id,
                        action_label,
                    )
                    return True
                logger.warning(
                    "[TURN %03d] History replacement returned False (%s); resetting conversation history.",
                    turn_id,
                    action_label,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[TURN %03d] History replacement failed (%s: %s); resetting conversation history.",
                    turn_id,
                    action_label,
                    exc,
                )
        else:
            logger.warning(
                "[TURN %03d] LLM client lacks replace_last_assistant_message (%s); resetting conversation history.",
                turn_id,
                action_label,
            )

        self.reset_history()
        return True

    async def generate_and_evaluate(
        self,
        prepared: PreparedTurn,
        *,
        turn_id: int,
        generation_id: int,
        defer_history_commit: bool = False,
    ) -> GeneratedTurn | None:
        """Run LLM generation (unless forced), enforce output gate, and sync history.

        Returns ``None`` when the generation becomes stale before or after LLM execution.
        """
        self._pending_history_commit = None
        if not self.is_generation_current(generation_id):
            return None

        used_forced_reply = prepared.forced_reply is not None
        used_static_503_fallback = False
        llm_committed = False
        raw_reply: str | None = None

        if used_forced_reply:
            raw_reply = prepared.forced_reply
        else:
            try:
                generate_fn = self._llm.generate_reply
                try:
                    sig_params = inspect.signature(generate_fn).parameters
                except (TypeError, ValueError):
                    sig_params = {}
                supports_commit_flag = "commit_history" in sig_params
                call_kwargs: dict[str, Any] = {"turn_id": turn_id}
                if isinstance(self._llm, FallbackLLMRouter) or "generation_id" in sig_params:
                    call_kwargs["generation_id"] = generation_id
                if prepared.system_instruction is not None:
                    call_kwargs["system_instruction"] = prepared.system_instruction
                if supports_commit_flag:
                    call_kwargs["commit_history"] = not defer_history_commit

                raw_reply = await generate_fn(prepared.user_text, **call_kwargs)
                llm_committed = bool(raw_reply) and (
                    not defer_history_commit or not supports_commit_flag
                )
            except Exception as exc:
                is_503 = getattr(exc, "status_code", None) == 503 or "503" in str(exc)
                is_timeout = (
                    isinstance(exc, (TimeoutError,))
                    or getattr(getattr(exc, "category", None), "value", None) == "timeout"
                    or "timed out" in str(exc).lower()
                    or "timeout" in type(exc).__name__.lower()
                )
                fallback_choice: str | None = None
                if is_503 and self._static_503_fallback_text is not None:
                    fallback_choice = self._static_503_fallback_text
                elif is_timeout and (
                    self._static_timeout_fallback_text is not None
                    or self._static_503_fallback_text is not None
                ):
                    fallback_choice = (
                        self._static_timeout_fallback_text
                        or self._static_503_fallback_text
                    )
                if (
                    fallback_choice is None
                    or not self.is_generation_current(generation_id)
                ):
                    raise
                used_static_503_fallback = True
                raw_reply = fallback_choice

        if not self.is_generation_current(generation_id):
            return None

        privacy_blocked = False
        gate_result: OutputGateResult | None = None
        final_reply = ""
        if raw_reply is not None:
            gate_result = self.evaluate_output(raw_reply)
            if self._adapter is not None:
                privacy_blocked = (
                    self._adapter.last_reply_privacy_blocked or gate_result.blocked
                )
            else:
                privacy_blocked = gate_result.blocked
            final_reply = gate_result.text

        history_synced = False
        active_policy, active_state = self._resolve_active_security_policy_and_state()
        pre_verification_isolated = bool(
            active_policy is not None
            and active_policy.require_identity_verification
            and active_state is not None
            and (
                active_state.wrong_person_detected
                or active_state.locked_down
                or (
                    not active_state.identity_verified
                    and (self._adapter is None or prepared.skip_history_commit)
                )
            )
        )
        if (
            defer_history_commit
            and not llm_committed
            and not used_static_503_fallback
            and raw_reply is not None
            and gate_result is not None
            and self.is_generation_current(generation_id)
        ):
            if prepared.wrong_person_detected or (
                gate_result.action == OutputGateAction.BLOCKED
                and gate_result.reason in _PRE_VERIFICATION_BLOCK_REASONS
            ):
                self.reset_history()
                history_synced = True
            elif (
                not prepared.skip_history_commit
                and not pre_verification_isolated
                and final_reply.strip()
            ):
                self._pending_history_commit = (
                    turn_id,
                    generation_id,
                    prepared.user_text,
                    final_reply,
                )
        elif (
            llm_committed
            and gate_result is not None
            and self.is_generation_current(generation_id)
        ):
            if gate_result.action == OutputGateAction.SANITIZED:
                history_synced = await self._sync_sanitized_or_reset(
                    turn_id=turn_id,
                    generation_id=generation_id,
                    final_reply=final_reply,
                    action_label="SANITIZED",
                )
            elif gate_result.action == OutputGateAction.BLOCKED:
                history_synced = await self._sync_sanitized_or_reset(
                    turn_id=turn_id,
                    generation_id=generation_id,
                    final_reply=final_reply,
                    action_label=f"BLOCKED:{gate_result.reason or 'blocked'}",
                    prefer_full_reset=(
                        gate_result.reason in _PRE_VERIFICATION_BLOCK_REASONS
                    ),
                )

        if used_forced_reply:
            response_source = "deterministic"
        elif used_static_503_fallback:
            response_source = "fallback"
        elif privacy_blocked:
            response_source = "privacy_fallback"
        else:
            response_source = "gemini"

        return GeneratedTurn(
            raw_reply=raw_reply,
            final_reply=final_reply,
            llm_committed=llm_committed,
            used_forced_reply=used_forced_reply,
            used_static_503_fallback=used_static_503_fallback,
            privacy_blocked=privacy_blocked,
            gate_result=gate_result,
            history_synced=history_synced,
            response_source=response_source,
        )

    def finalize_turn(
        self,
        *,
        interrupted: bool = False,
        used_static_503_fallback: bool = False,
    ) -> None:
        """Notify role adapter after TTS playback completes."""
        if self._adapter is not None and not used_static_503_fallback:
            self._adapter.finalize_turn(interrupted=interrupted)

    def _resolve_active_security_policy_and_state(
        self,
    ) -> tuple[SecurityPolicy | None, SecurityState | None]:
        """Return active `(SecurityPolicy, SecurityState)` from adapter or engine."""
        if self._adapter is None:
            return self._security_policy, self._security_state
        policy = getattr(self._adapter, "security_policy", None)
        if policy is None:
            output_gate = getattr(self._adapter, "_output_gate", None)
            policy = getattr(output_gate, "_policy", None)
        state = getattr(self._adapter, "security_state", None)
        if state is None:
            state = getattr(self._adapter, "_security_state", None)
        return policy, state

    def _active_output_gate(self) -> OutputSecurityGate | None:
        """Return active `OutputSecurityGate` from adapter or engine."""
        if self._adapter is not None:
            adapter_gate = getattr(self._adapter, "_output_gate", None)
            if isinstance(adapter_gate, OutputSecurityGate):
                return adapter_gate
        return self._output_gate

    def is_streaming_eligible(self, prepared: PreparedTurn) -> bool:
        """Centralized fail-closed security & workflow check for sentence-level streaming."""
        try:
            if prepared.call_closed or prepared.wrong_person_detected:
                return False
            if prepared.forced_reply is not None:
                return False
            if self.wrong_person_detected() or self.is_call_closed():
                return False

            if self._adapter is not None and bool(getattr(self._adapter, "_pending_close", False)):
                return False
            if (prepared.stage_label or "").strip().lower() in (
                "call_closure",
                "wrong_person",
                "wrong_person_closure",
            ):
                return False

            policy, state = self._resolve_active_security_policy_and_state()
            if policy is None or state is None:
                return False
            if (
                getattr(state, "wrong_person_detected", None) is not False
                or getattr(state, "locked_down", None) is not False
                or getattr(state, "call_closed", None) is not False
            ):
                return False

            verified_flag = getattr(state, "identity_verified", None)
            if not isinstance(verified_flag, bool):
                return False
            if policy.require_identity_verification and verified_flag is not True:
                return False
            if (
                policy.require_identity_verification
                and (policy.protected_values or policy.blocked_unverified_phrases)
                and verified_flag is not True
            ):
                return False

            gate = self._active_output_gate()
            if gate is None or not callable(getattr(gate, "evaluate", None)):
                return False
            if policy.never_disclose_values and not callable(
                getattr(gate, "has_pending_never_disclose_prefix", None)
            ):
                return False

            has_stream = callable(getattr(self._llm, "generate_stream", None)) or callable(
                getattr(self._llm, "generate_reply_stream", None)
            )
            return has_stream
        except Exception:  # noqa: BLE001
            return False

    def evaluate_stream_sentence(self, sentence: str) -> OutputGateResult:
        """Validate a single emitted sentence through `OutputSecurityGate`, failing closed on errors."""
        try:
            return self.evaluate_output(sentence)
        except Exception:  # noqa: BLE001
            logger.exception("OUTPUT SECURITY GATE failed during stream check; failing closed.")
            return OutputGateResult(
                text=_DEFAULT_PLACEHOLDER_FALLBACK,
                action=OutputGateAction.BLOCKED,
                blocked=True,
                reset_history_required=True,
                reason="stream_gate_error",
            )

    def should_hold_stream_sentence(self, sentence: str) -> bool:
        """Return True when a streamed sentence ends with partial protected values (fail closed)."""
        try:
            gate = self._active_output_gate()
            if gate is None:
                return False
            return gate.has_pending_never_disclose_prefix(sentence)
        except Exception:  # noqa: BLE001
            return True

    def new_stream_gate_buffer(self) -> Any:
        """Create a per-turn `StreamingOutputGateBuffer` bound to the active gate and state."""
        gate = self._active_output_gate()
        _policy, state = self._resolve_active_security_policy_and_state()
        if gate is None:
            gate = OutputSecurityGate(self._security_policy)
        return gate.create_stream_buffer(
            state or self._security_state,
            evaluator=self.evaluate_stream_sentence,
        )

    async def stream_llm_deltas(
        self,
        prepared: PreparedTurn,
        *,
        turn_id: int,
        generation_id: int,
    ) -> AsyncIterator[str]:
        """Stream LLM text deltas without committing history prematurely."""
        if not self.is_generation_current(generation_id):
            return

        stream_fn = getattr(self._llm, "generate_stream", None)
        if callable(stream_fn):
            stream_gen = stream_fn(
                prepared.user_text,
                turn_id=turn_id,
                system_instruction=prepared.system_instruction,
                generation_id=generation_id,
                auto_commit=False,
            )
            try:
                async for chunk in stream_gen:
                    if not self.is_generation_current(generation_id):
                        return
                    if isinstance(chunk, str) and chunk:
                        yield chunk
            finally:
                try:
                    if inspect.isasyncgen(stream_gen):
                        if inspect.getasyncgenstate(stream_gen) in (
                            inspect.AGEN_CREATED,
                            inspect.AGEN_SUSPENDED,
                        ):
                            await stream_gen.aclose()
                    else:
                        aclose_fn = getattr(stream_gen, "aclose", None)
                        if callable(aclose_fn):
                            await aclose_fn()
                except Exception:  # noqa: BLE001
                    pass
            return

        reply_stream_fn = getattr(self._llm, "generate_reply_stream", None)
        if callable(reply_stream_fn):
            stream_gen = reply_stream_fn(
                prepared.user_text,
                turn_id=turn_id,
                system_instruction=prepared.system_instruction,
                commit_history=False,
            )
            try:
                async for chunk in stream_gen:
                    if not self.is_generation_current(generation_id):
                        return
                    if isinstance(chunk, str) and chunk:
                        yield chunk
            finally:
                try:
                    if inspect.isasyncgen(stream_gen):
                        if inspect.getasyncgenstate(stream_gen) in (
                            inspect.AGEN_CREATED,
                            inspect.AGEN_SUSPENDED,
                        ):
                            await stream_gen.aclose()
                    else:
                        aclose_fn = getattr(stream_gen, "aclose", None)
                        if callable(aclose_fn):
                            await aclose_fn()
                except Exception:  # noqa: BLE001
                    pass

    async def finalize_streamed_turn(
        self,
        prepared: PreparedTurn,
        raw_reply: str,
        *,
        turn_id: int,
        generation_id: int,
    ) -> GeneratedTurn | None:
        """Run full-response `OutputSecurityGate` and commit validated history once."""
        if not self.is_generation_current(generation_id):
            return None

        gate_result = self.evaluate_output(raw_reply)
        if self._adapter is not None:
            privacy_blocked = self._adapter.last_reply_privacy_blocked or gate_result.blocked
        else:
            privacy_blocked = gate_result.blocked
        final_reply = gate_result.text

        history_synced = False
        if (
            gate_result.action == OutputGateAction.BLOCKED
            and gate_result.reason in _PRE_VERIFICATION_BLOCK_REASONS
        ):
            self.reset_history()
            history_synced = True
        else:
            commit_fn = getattr(self._llm, "commit_streamed_turn", None)
            if callable(commit_fn):
                history_synced = bool(
                    await commit_fn(
                        prepared.user_text,
                        final_reply,
                        generation_id=generation_id,
                    )
                )

        response_source = "privacy_fallback" if privacy_blocked else "gemini"
        return GeneratedTurn(
            raw_reply=raw_reply,
            final_reply=final_reply,
            llm_committed=history_synced,
            used_forced_reply=False,
            used_static_503_fallback=False,
            privacy_blocked=privacy_blocked,
            gate_result=gate_result,
            history_synced=history_synced,
            response_source=response_source,
        )
