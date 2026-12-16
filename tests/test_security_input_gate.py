"""Phase 9.3.2 unit tests for InputSecurityGate and workflow delegation."""

from __future__ import annotations

import pytest

from security import (
    InputGateAction,
    InputSecurityGate,
    OutputSecurityGate,
    SecurityPolicy,
    SecurityState,
)
from workflows import PostAdmissionStage, PostAdmissionWorkflow, StudentContext


def _policy(*, require_verif: bool = True) -> SecurityPolicy:
    return SecurityPolicy(
        require_identity_verification=require_verif,
        target_names=("Aarav Sharma", "आरव शर्मा"),
        protected_values=("Amity University Online", "Online MBA"),
        never_disclose_values=("+91-9800011223",),
    )


class TestInputSecurityGate:
    """Tests for role-independent InputSecurityGate behavior."""

    def test_exact_full_name_verification_is_strict(self) -> None:
        gate = InputSecurityGate(_policy())
        state = SecurityState()

        res_ok = gate.evaluate(
            "Yes, I am Aarav Sharma.",
            state,
            awaiting_identity=True,
        )
        assert res_ok.action == InputGateAction.VERIFIED
        assert res_ok.identity_verified is True
        assert state.identity_verified is True

        # First-name confirmation also verifies when unambiguous.
        s_half = SecurityState()
        r_half = gate.evaluate("Aarav", s_half, awaiting_identity=True)
        assert r_half.action == InputGateAction.VERIFIED
        assert r_half.identity_verified is True
        assert s_half.identity_verified is True

        # Surname-only / fuzzy mismatch must remain ambiguous, never verified.
        for partial in ("Sharma", "Yes, I am Arab Sharma."):
            s2 = SecurityState()
            r2 = gate.evaluate(partial, s2, awaiting_identity=True)
            assert r2.action == InputGateAction.AMBIGUOUS
            assert r2.identity_verified is False
            assert s2.identity_verified is False

    @pytest.mark.parametrize(
        "negated",
        [
            "Yes, I am not Aarav Sharma.",
            "No, I am not Aarav Sharma.",
            "Main Aarav Sharma nahi hoon.",
            "नहीं, मैं आरव शर्मा नहीं हूँ।",
        ],
    )
    def test_negated_identity_cannot_verify_and_locks_down(self, negated: str) -> None:
        resets: list[int] = []
        gate = InputSecurityGate(_policy())
        state = SecurityState()
        res = gate.evaluate(
            negated,
            state,
            awaiting_identity=True,
            on_history_reset=lambda: resets.append(1),
        )
        assert res.action == InputGateAction.WRONG_PERSON
        assert res.identity_verified is False
        assert res.wrong_person_detected is True
        assert res.locked_down is True
        assert res.reset_history_required is True
        assert state.locked_down is True
        assert len(resets) == 1

    @pytest.mark.parametrize("ambig", ["Yes.", "Haan.", "Ji.", "Hello?"])
    def test_ambiguous_responses_remain_unverified(self, ambig: str) -> None:
        gate = InputSecurityGate(_policy())
        state = SecurityState()
        res = gate.evaluate(ambig, state, awaiting_identity=True)
        assert res.action == InputGateAction.AMBIGUOUS
        assert res.identity_verified is False
        assert res.wrong_person_detected is False
        assert state.identity_verified is False

    def test_post_verification_contradiction_revokes_and_resets_history(self) -> None:
        resets: list[int] = []
        gate = InputSecurityGate(_policy())
        state = SecurityState(identity_verified=True)

        res = gate.evaluate(
            "Wait, I am not Aarav Sharma.",
            state,
            on_history_reset=lambda: resets.append(1),
        )
        assert res.action == InputGateAction.WRONG_PERSON
        assert res.identity_verified is False
        assert res.wrong_person_detected is True
        assert res.locked_down is True
        assert res.reset_history_required is True
        assert state.identity_verified is False
        assert state.locked_down is True
        assert len(resets) == 1

        # Subsequent turns stay locked down.
        res_follow = gate.evaluate("Actually yes", state)
        assert res_follow.action == InputGateAction.WRONG_PERSON
        assert res_follow.locked_down is True

    def test_non_verification_role_allows_without_identity_check(self) -> None:
        gate = InputSecurityGate(_policy(require_verif=False))
        state = SecurityState()
        res = gate.evaluate("Hello, I need help.", state, awaiting_identity=True)
        assert res.action == InputGateAction.ALLOW
        assert res.identity_verified is False
        assert res.wrong_person_detected is False


def test_security_module_has_no_workflows_import_cycle() -> None:
    """Importing security.input_gate never imports workflows."""
    import security.input_gate as input_gate_mod

    assert not hasattr(input_gate_mod, "PostAdmissionWorkflow")
    assert not hasattr(input_gate_mod, "StudentContext")


def test_post_admission_workflow_delegates_to_input_gate_preserving_behavior() -> None:
    """PostAdmissionWorkflow preserves verification, contradiction revocation, and output blocking."""
    resets: list[int] = []
    student = StudentContext.from_dict(
        {
            "student_id": "CV-932-1",
            "full_name": "Aarav Sharma",
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
        }
    )
    wf = PostAdmissionWorkflow(student, on_history_reset=lambda: resets.append(1))
    wf.get_opening_greeting()
    wf.prepare_turn("Yes")
    wf.finalize_turn(interrupted=False)
    assert wf.stage == PostAdmissionStage.IDENTITY_VERIFICATION

    # Pre-verification protected context still blocked by OutputSecurityGate.
    out_gate = OutputSecurityGate(wf.build_security_policy())
    blocked = out_gate.evaluate(
        "Welcome to Amity University Online!",
        SecurityState.from_workflow_state(wf.state),
    )
    assert blocked.blocked is True
    assert "Amity University Online" not in blocked.text

    # Ambiguous stays unverified.
    d_amb = wf.prepare_turn("Yes.")
    assert d_amb.stage == PostAdmissionStage.IDENTITY_VERIFICATION
    assert wf.state.identity_verified is False

    # Full name verifies -> CONGRATULATIONS.
    d_ok = wf.prepare_turn("Yes, I am Aarav Sharma.")
    assert d_ok.stage == PostAdmissionStage.CONGRATULATIONS
    assert wf.state.identity_verified is True

    # Post-verification contradiction revokes, resets history, and locks down.
    d_contra = wf.prepare_turn("Wait, I am not Aarav Sharma.")
    assert d_contra.stage == PostAdmissionStage.WRONG_PERSON
    assert wf.state.identity_verified is False
    assert wf.state.wrong_person_detected is True
    assert len(resets) == 1


def test_clause_level_negation_allows_positive_claim_with_trailing_ambient_negation() -> None:
    """Explicit full-name confirmation verifies even if trailing unrelated speech has a negation token."""
    policy = SecurityPolicy(
        require_identity_verification=True,
        target_names=("Aarav Sharma", "आरव शर्मा"),
    )
    gate = InputSecurityGate(policy)

    # Session A scenario: explicit Hindi confirmation followed by unrelated ambient speech ending in "नहीं है।".
    state1 = SecurityState(identity_verified=False)
    res1 = gate.evaluate(
        "जी मैं आरव शर्मा बात कर रहा हूँ, बताइए।\nलेकिन हमारे पास वो नहीं है।",
        state1,
        awaiting_identity=True,
    )
    assert res1.action == InputGateAction.VERIFIED
    assert state1.identity_verified is True

    # Genuine Hindi and English negative identity claims still lock down as WRONG_PERSON.
    for negative in (
        "No, I am not Aarav Sharma.",
        "मैं आरव शर्मा नहीं हूँ।",
        "नहीं, मैं आरव बोल रहा हूँ।",
    ):
        state_neg = SecurityState(identity_verified=False)
        res_neg = gate.evaluate(negative, state_neg, awaiting_identity=True)
        assert res_neg.action == InputGateAction.WRONG_PERSON
        assert state_neg.identity_verified is False
        assert state_neg.wrong_person_detected is True

    # Contradictory multi-clause response remains fail-closed (WRONG_PERSON).
    state_contra = SecurityState(identity_verified=False)
    res_contra = gate.evaluate(
        "Yes, I am Aarav Sharma. Actually no, I am not Aarav.",
        state_contra,
        awaiting_identity=True,
    )
    assert res_contra.action == InputGateAction.WRONG_PERSON
    assert state_contra.identity_verified is False

    # Ambiguous response with negation but no name remains AMBIGUOUS (fail-closed).
    state_amb = SecurityState(identity_verified=False)
    res_amb = gate.evaluate("No, who is this?", state_amb, awaiting_identity=True)
    assert res_amb.action == InputGateAction.AMBIGUOUS
    assert state_amb.identity_verified is False
