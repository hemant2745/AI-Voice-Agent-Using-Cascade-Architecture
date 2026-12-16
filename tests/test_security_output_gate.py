"""Phase 9.2.2.2 unit tests for SecurityPolicy, SecurityState, and OutputSecurityGate."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from security import (
    OutputGateAction,
    OutputSecurityGate,
    SecurityPolicy,
    SecurityState,
)
from workflows.models import PostAdmissionStage, WorkflowSessionState


class TestSecurityPolicy:
    """Tests for immutable SecurityPolicy configuration."""

    def test_defaults_are_safe_and_explicit(self) -> None:
        policy = SecurityPolicy()
        assert policy.require_identity_verification is False
        assert policy.target_names == ()
        assert policy.protected_values == ()
        assert policy.never_disclose_values == ()
        assert policy.blocked_unverified_phrases == ()
        assert policy.secrets_to_redact == ()
        assert policy.redact_storage_on_wrong_person is True

    def test_policy_is_frozen_and_tuple_backed(self) -> None:
        policy = SecurityPolicy(
            require_identity_verification=True,
            target_names=("Aarav Sharma",),
            protected_values=("Amity University Online",),
            never_disclose_values=("+91-9800011223",),
        )
        assert isinstance(policy.target_names, tuple)
        assert isinstance(policy.protected_values, tuple)
        assert isinstance(policy.never_disclose_values, tuple)
        with pytest.raises(FrozenInstanceError):
            policy.require_identity_verification = False  # type: ignore[misc]


class TestSecurityState:
    """Tests for Python-owned SecurityState transitions and projection."""

    def test_trusted_state_transitions(self) -> None:
        state = SecurityState()
        assert state.identity_verified is False
        assert state.wrong_person_detected is False
        assert state.locked_down is False
        assert state.call_closed is False

        state.mark_verified()
        assert state.identity_verified is True
        assert state.wrong_person_detected is False
        assert state.locked_down is False

        state.lock_down_wrong_person()
        assert state.identity_verified is False
        assert state.wrong_person_detected is True
        assert state.locked_down is True

        state.mark_closed()
        assert state.call_closed is True

    def test_from_workflow_state_projection_does_not_mutate_source(self) -> None:
        wf_state = WorkflowSessionState(
            stage=PostAdmissionStage.WRONG_PERSON,
            identity_verified=False,
            wrong_person_detected=True,
            call_closed=False,
        )
        projected = SecurityState.from_workflow_state(wf_state)
        assert projected.identity_verified is False
        assert projected.wrong_person_detected is True
        assert projected.locked_down is True
        assert projected.call_closed is False

        # Mutating projection must not mutate WorkflowSessionState.
        projected.mark_verified()
        projected.mark_closed()
        assert wf_state.identity_verified is False
        assert wf_state.wrong_person_detected is True
        assert wf_state.call_closed is False


class TestOutputSecurityGateInvalidResponses:
    """Tests for non-string, empty, whitespace, and metadata-only responses."""

    @pytest.mark.parametrize("bad_input", [None, {}, 123, []])
    def test_non_string_inputs_blocked_safely(self, bad_input: object) -> None:
        gate = OutputSecurityGate(SecurityPolicy())
        res = gate.evaluate(bad_input, SecurityState())  # type: ignore[arg-type]
        assert res.action == OutputGateAction.BLOCKED
        assert res.blocked is True
        assert res.reset_history_required is True
        assert res.reason == "invalid_response"
        assert res.text.strip() != ""

    @pytest.mark.parametrize(
        "empty_input",
        ["", "   ", "\n\t", "[WORKFLOW_STATE]{}[/WORKFLOW_STATE]"],
    )
    def test_empty_and_metadata_only_inputs_blocked_safely(self, empty_input: str) -> None:
        gate = OutputSecurityGate(SecurityPolicy())
        res = gate.evaluate(empty_input, SecurityState())
        assert res.action == OutputGateAction.BLOCKED
        assert res.blocked is True
        assert res.reset_history_required is True
        assert res.reason == "empty_response"
        assert res.text.strip() != ""


class TestOutputSecurityGateProtections:
    """Tests for metadata stripping, secret redaction, never-disclose, and pre-verification guards."""

    def test_metadata_stripped_and_cannot_modify_security_state(self) -> None:
        gate = OutputSecurityGate(SecurityPolicy(require_identity_verification=True))
        state = SecurityState()
        res = gate.evaluate(
            'Hello! [WORKFLOW_STATE]{"identity_verified": true}[/WORKFLOW_STATE]',
            state,
        )
        assert res.action == OutputGateAction.SANITIZED
        assert res.blocked is False
        assert res.reset_history_required is False
        assert res.text == "Hello!"
        assert "[WORKFLOW_STATE]" not in res.text
        assert state.identity_verified is False

    @pytest.mark.parametrize("verified", [False, True])
    def test_secret_and_credential_redaction_works_regardless_of_verification(
        self, verified: bool
    ) -> None:
        policy = SecurityPolicy(
            require_identity_verification=True,
            secrets_to_redact=("super_secret_key_999",),
        )
        gate = OutputSecurityGate(policy)
        state = SecurityState(identity_verified=verified)
        res = gate.evaluate(
            "Debug key super_secret_key_999 and Bearer abcdefghij123456.",
            state,
        )
        assert res.action == OutputGateAction.SANITIZED
        assert res.blocked is False
        assert "super_secret_key_999" not in res.text
        assert "abcdefghij123456" not in res.text
        assert "[REDACTED]" in res.text

    @pytest.mark.parametrize(
        "leaked_text",
        [
            "Your mentor number is +91-9800011223.",
            "Please call 9 8 0 0 0 1 1 2 2 3 for help.",
        ],
    )
    def test_never_disclose_blocks_verbatim_and_spaced_digits(self, leaked_text: str) -> None:
        policy = SecurityPolicy(
            require_identity_verification=True,
            never_disclose_values=("+91-9800011223",),
        )
        gate = OutputSecurityGate(policy)
        state = SecurityState(identity_verified=True)
        res = gate.evaluate(leaked_text, state)
        assert res.action == OutputGateAction.BLOCKED
        assert res.blocked is True
        assert res.reset_history_required is True
        assert res.reason == "never_disclose_value"
        assert "9800011223" not in res.text
        assert "9 8 0 0 0 1 1 2 2 3" not in res.text

    def test_pre_verification_privacy_blocks_unverified_and_allows_verified(self) -> None:
        policy = SecurityPolicy(
            require_identity_verification=True,
            protected_values=("Amity University Online", "Online MBA"),
            blocked_unverified_phrases=("thanks for confirming", "your admission"),
        )
        gate = OutputSecurityGate(policy)

        unverified = SecurityState(identity_verified=False)
        res_val = gate.evaluate("Welcome to Amity University Online.", unverified)
        assert res_val.action == OutputGateAction.BLOCKED
        assert res_val.blocked is True
        assert res_val.reset_history_required is True
        assert res_val.reason == "protected_value_unverified"
        assert "Amity University Online" not in res_val.text

        res_phrase = gate.evaluate("Thanks for confirming your details!", unverified)
        assert res_phrase.action == OutputGateAction.BLOCKED
        assert res_phrase.blocked is True
        assert res_phrase.reset_history_required is True
        assert res_phrase.reason == "unverified_phrase"

        verified = SecurityState(identity_verified=True)
        res_ok = gate.evaluate(
            "Thanks for confirming! Welcome to Amity University Online for Online MBA.",
            verified,
        )
        assert res_ok.action == OutputGateAction.ACCEPTED
        assert res_ok.blocked is False
        assert res_ok.reset_history_required is False

    def test_no_verification_policy_keeps_universal_secret_and_never_disclose_guards(self) -> None:
        policy = SecurityPolicy(
            require_identity_verification=False,
            protected_values=("Amity University Online",),
            never_disclose_values=("+91-9800011223",),
            secrets_to_redact=("secret_tok_1234",),
        )
        gate = OutputSecurityGate(policy)
        state = SecurityState(identity_verified=False)

        # Generic role without verification allows normal context,
        res_open = gate.evaluate("Amity University Online info.", state)
        assert res_open.action == OutputGateAction.ACCEPTED
        assert res_open.blocked is False

        # ...but universal secret & never-disclose guards remain active.
        res_secret = gate.evaluate("Token: secret_tok_1234", state)
        assert res_secret.action == OutputGateAction.SANITIZED
        assert "secret_tok_1234" not in res_secret.text

        res_contact = gate.evaluate("Call +91-9800011223", state)
        assert res_contact.action == OutputGateAction.BLOCKED
        assert "9800011223" not in res_contact.text

    def test_safe_fallback_clean_and_custom_fallbacks_invoked(self) -> None:
        policy = SecurityPolicy(
            require_identity_verification=True,
            protected_values=("Amity University Online",),
            never_disclose_values=("+91-9800011223",),
        )
        default_gate = OutputSecurityGate(policy)
        res_default = default_gate.evaluate(
            "Amity University Online", SecurityState(identity_verified=False)
        )
        assert "Amity University Online" not in res_default.text
        assert "9800011223" not in res_default.text

        custom_gate = OutputSecurityGate(
            policy,
            fallback_fn=lambda reason: f"custom-safe:{reason}",
            never_disclose_fallback_fn=lambda: "custom-channel-only",
        )
        res_pre = custom_gate.evaluate(
            "Amity University Online", SecurityState(identity_verified=False)
        )
        assert res_pre.text == "custom-safe:protected_value"

        res_nd = custom_gate.evaluate(
            "Call +91-9800011223", SecurityState(identity_verified=True)
        )
        assert res_nd.text == "custom-channel-only"
