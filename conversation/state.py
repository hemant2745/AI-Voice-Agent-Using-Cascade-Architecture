"""Explicit conversation state machine and turn/generation manager."""

from __future__ import annotations

import logging
from enum import Enum

logger = logging.getLogger("college_vidya_agent.state")


class ConversationState(str, Enum):
    """Lifecycle states for Sara's two-way real-time voice conversation loop."""

    IDLE = "IDLE"
    LISTENING = "LISTENING"
    USER_SPEAKING = "USER_SPEAKING"
    PROCESSING = "PROCESSING"
    GENERATING_SPEECH = "GENERATING_SPEECH"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"
    ERROR = "ERROR"
    SHUTTING_DOWN = "SHUTTING_DOWN"


class InvalidStateTransitionError(ValueError):
    """Raised when an unsupported conversation state transition is attempted."""


ALLOWED_TRANSITIONS: dict[ConversationState, frozenset[ConversationState]] = {
    ConversationState.IDLE: frozenset(
        {
            ConversationState.LISTENING,
            ConversationState.ERROR,
            ConversationState.SHUTTING_DOWN,
        }
    ),
    ConversationState.LISTENING: frozenset(
        {
            ConversationState.USER_SPEAKING,
            ConversationState.PROCESSING,
            ConversationState.ERROR,
            ConversationState.SHUTTING_DOWN,
        }
    ),
    ConversationState.USER_SPEAKING: frozenset(
        {
            ConversationState.LISTENING,
            ConversationState.PROCESSING,
            ConversationState.ERROR,
            ConversationState.SHUTTING_DOWN,
        }
    ),
    ConversationState.PROCESSING: frozenset(
        {
            ConversationState.GENERATING_SPEECH,
            ConversationState.LISTENING,
            ConversationState.INTERRUPTED,
            ConversationState.ERROR,
            ConversationState.SHUTTING_DOWN,
        }
    ),
    ConversationState.GENERATING_SPEECH: frozenset(
        {
            ConversationState.SPEAKING,
            ConversationState.LISTENING,
            ConversationState.INTERRUPTED,
            ConversationState.ERROR,
            ConversationState.SHUTTING_DOWN,
        }
    ),
    ConversationState.SPEAKING: frozenset(
        {
            ConversationState.LISTENING,
            ConversationState.INTERRUPTED,
            ConversationState.ERROR,
            ConversationState.SHUTTING_DOWN,
        }
    ),
    ConversationState.INTERRUPTED: frozenset(
        {
            ConversationState.USER_SPEAKING,
            ConversationState.LISTENING,
            ConversationState.PROCESSING,
            ConversationState.ERROR,
            ConversationState.SHUTTING_DOWN,
        }
    ),
    ConversationState.ERROR: frozenset(
        {
            ConversationState.LISTENING,
            ConversationState.SHUTTING_DOWN,
        }
    ),
    ConversationState.SHUTTING_DOWN: frozenset({ConversationState.SHUTTING_DOWN}),
}


class ConversationStateManager:
    """Manages valid conversation state transitions and generation invalidation IDs."""

    def __init__(self) -> None:
        self._state: ConversationState = ConversationState.IDLE
        self._generation_id: int = 0
        self._active_turn_id: int | None = None

    @property
    def state(self) -> ConversationState:
        """Current conversation state."""
        return self._state

    @property
    def generation_id(self) -> int:
        """Monotonic generation counter used to discard stale async responses."""
        return self._generation_id

    @property
    def active_turn_id(self) -> int | None:
        """Current turn identifier, if any."""
        return self._active_turn_id

    def can_transition(self, target: ConversationState) -> bool:
        """Return True if transitioning from current state to `target` is valid."""
        return target in ALLOWED_TRANSITIONS[self._state]

    def transition(
        self,
        target: ConversationState,
        *,
        turn_id: int | None = None,
        reason: str = "",
    ) -> ConversationState:
        """Transition to `target` state, validating the transition and logging it."""
        if target == self._state and target in (
            ConversationState.LISTENING,
            ConversationState.USER_SPEAKING,
            ConversationState.ERROR,
            ConversationState.SHUTTING_DOWN,
        ):
            if turn_id is not None:
                self._active_turn_id = turn_id
            return self._state

        if not self.can_transition(target):
            raise InvalidStateTransitionError(
                f"Invalid conversation state transition: {self._state.value} -> {target.value}"
            )

        previous = self._state
        self._state = target
        if turn_id is not None:
            self._active_turn_id = turn_id

        turn_label = (
            f"{self._active_turn_id:03d}" if self._active_turn_id is not None else "---"
        )
        logger.info(
            "State transition: %s -> %s (turn=%s, gen=%d%s)",
            previous.value,
            target.value,
            turn_label,
            self._generation_id,
            f", reason={reason}" if reason else "",
        )
        return self._state

    def start_new_generation(self, *, turn_id: int | None = None) -> int:
        """Increment and return a fresh generation ID for a newly accepted turn."""
        self._generation_id += 1
        if turn_id is not None:
            self._active_turn_id = turn_id
        return self._generation_id

    def interrupt(self, *, reason: str = "user barge-in") -> int:
        """Transition into INTERRUPTED (if active) and invalidate in-flight responses."""
        self._generation_id += 1
        if self._state in (
            ConversationState.PROCESSING,
            ConversationState.GENERATING_SPEECH,
            ConversationState.SPEAKING,
        ):
            self.transition(ConversationState.INTERRUPTED, reason=reason)
        return self._generation_id

    def is_generation_current(self, gen_id: int) -> bool:
        """Return True only when `gen_id` is still active and system is not shutting down."""
        return (
            gen_id == self._generation_id
            and self._state != ConversationState.SHUTTING_DOWN
        )
