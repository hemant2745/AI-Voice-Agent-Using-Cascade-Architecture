"""Trusted Python-only security policy definitions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SecurityPolicy:
    """Immutable security configuration enforced independently of prompts and LLMs.

    All fields are constructed by trusted Python code; prompt text and LLM
    responses cannot create or mutate a policy.
    """

    require_identity_verification: bool = False
    target_names: tuple[str, ...] = ()
    protected_values: tuple[str, ...] = ()
    never_disclose_values: tuple[str, ...] = ()
    blocked_unverified_phrases: tuple[str, ...] = ()
    secrets_to_redact: tuple[str, ...] = ()
    redact_storage_on_wrong_person: bool = True
