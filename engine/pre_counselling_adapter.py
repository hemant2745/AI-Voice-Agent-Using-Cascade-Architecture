"""Pre-Counselling TurnRoleAdapter subclassing `GenericRoleAdapter`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from engine.generic_role_adapter import (
    GenericRoleAdapter,
    classify_user_close_intent,
)


def _classify_pre_counselling_intent(
    user_text: str,
    *,
    stage: str,
) -> str:
    """Classify verified/active user utterance into structured Pre-Counselling intent."""
    return classify_user_close_intent(
        user_text,
        stage=stage,
        allow_standalone_no=(stage == "interest_check"),
    )


class PreCounsellingAdapter(GenericRoleAdapter):
    """Prompt-driven TurnRoleAdapter preserving Pre-Counselling stage semantics."""

    def __init__(
        self,
        *,
        base_runtime_context: str = "",
        secrets_to_redact: tuple[str, ...] = (),
        close_on: Sequence[str] = ("not_interested",),
        context_data: Mapping[str, Any] | None = None,
        context_fields: Sequence[str] = (),
    ) -> None:
        super().__init__(
            context_data=context_data,
            context_fields=context_fields,
            close_on=close_on,
            base_runtime_context=base_runtime_context,
            require_identity_verification=False,
            secrets_to_redact=secrets_to_redact,
            initial_stage="identity_check",
        )

    def _allow_standalone_no(self) -> bool:
        return self._stage == "interest_check"

    def _update_stage_for_intent(self, intent: str) -> None:
        if intent == "identity_confirmed":
            self._stage = "interest_check"
        elif intent == "counsellor_requested":
            self._stage = "counsellor_callback"
        elif intent == "interested":
            self._stage = "interested_callback"
        elif intent == "unsure":
            self._stage = "unsure"

