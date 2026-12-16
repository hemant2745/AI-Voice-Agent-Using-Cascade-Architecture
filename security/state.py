"""Trusted security state separate from conversation wording and LLM metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SecurityState:
    """Mutable security state controlled exclusively by trusted Python gates.

    During incremental Phase 9.2 migration, `WorkflowSessionState` remains the
    authoritative session record for `PostAdmissionWorkflow`, and `SecurityState`
    can be projected from it via `from_workflow_state()` to avoid conflicting
    duplicate state.
    """

    identity_verified: bool = False
    wrong_person_detected: bool = False
    locked_down: bool = False
    call_closed: bool = False

    def mark_verified(self) -> None:
        """Mark recipient identity verified (trusted Python gate only)."""
        self.identity_verified = True
        self.wrong_person_detected = False
        self.locked_down = False

    def lock_down_wrong_person(self) -> None:
        """Revoke verification and lock down private context on wrong-person detection."""
        self.identity_verified = False
        self.wrong_person_detected = True
        self.locked_down = True

    def mark_closed(self) -> None:
        """Mark session closed so trailing turns are discarded."""
        self.call_closed = True

    @classmethod
    def from_workflow_state(cls, wf_state: Any) -> SecurityState:
        """Create a synchronized `SecurityState` projection from `WorkflowSessionState`."""
        wrong_person = bool(getattr(wf_state, "wrong_person_detected", False))
        return cls(
            identity_verified=bool(getattr(wf_state, "identity_verified", False)),
            wrong_person_detected=wrong_person,
            locked_down=wrong_person,
            call_closed=bool(getattr(wf_state, "call_closed", False)),
        )
