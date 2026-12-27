"""Fail-closed Indian telecom pre-dial compliance gate (Stage 5 foundation).

Enforces explicit configuration for TRAI number classification (`140_promotional`
vs `1601_service` vs `92_mobile_consent`), explicit consent & DND checks, calling
hours in Asia/Kolkata, campaign active status, and India media-anchoring checks.
Never auto-classifies an agent silently.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, time, timezone
from typing import Any
from zoneinfo import ZoneInfo

from app.services.student_import import normalize_indian_phone

ALLOWED_NUMBER_CATEGORIES = frozenset(
    {
        "140_promotional",
        "1601_service",
        "92_mobile_consent",
    }
)
ALLOWED_AGENT_CLASSIFICATIONS = frozenset({"promotional", "service_transactional"})
EXPLICIT_OPT_OUT_DND_STATUSES = frozenset({"opt_out", "opted_out", "do_not_call", "unsubscribe"})
BLOCKED_DND_STATUSES = frozenset({"registered", "blocked", "dnd"})
CLEAR_DND_STATUSES = frozenset({"", "clear", "not_registered", "none", "non_dnd", "allowed"})
IST_TZ = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class TelecomCompliancePolicy:
    """Explicit compliance configuration captured per campaign/telephony profile."""

    number_category: str = ""
    agent_calling_classification: str = ""
    consent_verified: bool = False
    consent_source: str = ""
    dnd_scrubbed: bool = False
    dlt_entity_id: str = ""
    calling_window_start: str = "10:00"
    calling_window_end: str = "20:00"
    allow_outside_promotional_hours_if_service: bool = False
    deployment_region: str = "ap-south-1"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "TelecomCompliancePolicy":
        if not isinstance(raw, Mapping):
            return cls()
        return cls(
            number_category=str(raw.get("number_category") or "").strip(),
            agent_calling_classification=str(
                raw.get("agent_calling_classification") or ""
            ).strip(),
            consent_verified=bool(raw.get("consent_verified", False)),
            consent_source=str(raw.get("consent_source") or "").strip(),
            dnd_scrubbed=bool(raw.get("dnd_scrubbed", False)),
            dlt_entity_id=str(raw.get("dlt_entity_id") or "").strip(),
            calling_window_start=str(raw.get("calling_window_start") or "10:00").strip(),
            calling_window_end=str(raw.get("calling_window_end") or "20:00").strip(),
            allow_outside_promotional_hours_if_service=bool(
                raw.get("allow_outside_promotional_hours_if_service", False)
            ),
            deployment_region=str(raw.get("deployment_region") or "ap-south-1").strip(),
        )


@dataclass(frozen=True)
class ComplianceCheckResult:
    """Result of evaluating pre-dial compliance before calling `initiate_call()`."""

    allowed: bool
    blocking_reasons: tuple[str, ...] = ()
    policy_summary: Mapping[str, Any] = field(default_factory=dict)


def _parse_hhmm(value: str) -> time | None:
    parts = value.strip().split(":")
    if len(parts) != 2:
        return None
    try:
        hh = int(parts[0])
        mm = int(parts[1])
        return time(hour=hh, minute=mm)
    except ValueError:
        return None


def _is_indian_region(region: str) -> bool:
    lowered = (region or "").strip().lower()
    return lowered in {"ap-south-1", "ap-south-2", "in-west", "in-south", "india"}


class PreDialComplianceGate:
    """Authoritative fail-closed validator before any outbound PSTN/SIP call."""

    def evaluate(
        self,
        *,
        campaign_status: str,
        agent_key: str,
        destination_phone: str,
        policy: TelecomCompliancePolicy,
        student_consent_granted: bool | None = None,
        student_dnd_status: str | None = None,
        now_utc: datetime | None = None,
    ) -> ComplianceCheckResult:
        reasons: list[str] = []

        # 1. Campaign must be active
        if (campaign_status or "").strip().lower() not in {"queued", "running"}:
            reasons.append(
                f"Campaign status '{campaign_status}' is not eligible for dialing (paused/stopped/completed)."
            )

        # 2. Valid Indian phone format
        norm_phone = normalize_indian_phone(destination_phone)
        if not norm_phone:
            reasons.append("Destination phone number is not a valid Indian mobile number.")

        # 3. Require explicit, approved number category (never infer/auto-classify agent)
        cat = policy.number_category.strip()
        cls_type = policy.agent_calling_classification.strip()
        if cat not in ALLOWED_NUMBER_CATEGORIES:
            reasons.append(
                "Missing or unapproved number_category (must be explicitly configured: 140_promotional, 1601_service, or 92_mobile_consent)."
            )
        if cls_type not in ALLOWED_AGENT_CLASSIFICATIONS:
            reasons.append(
                "Missing or unapproved agent_calling_classification (explicit 'promotional' or 'service_transactional' approval required)."
            )

        # Enforce strict promotional vs service separation
        if cat == "1601_service" and cls_type == "promotional":
            reasons.append(
                "Promotional calling is strictly prohibited on 1601_service numbers."
            )
        if cat == "140_promotional" and not policy.dlt_entity_id:
            reasons.append(
                "140_promotional calling requires an explicit TATA DLT entity_id."
            )

        # 4. Explicit consent & DND checks (explicit opt-out ALWAYS blocks unconditionally)
        dnd_val = (student_dnd_status or "").strip().lower()
        if dnd_val in EXPLICIT_OPT_OUT_DND_STATUSES:
            reasons.append(
                "Destination explicitly opted out (consent_verified cannot override opt-out)."
            )

        effective_consent = (
            bool(student_consent_granted)
            if student_consent_granted is not None
            else bool(policy.consent_verified)
        )
        if not effective_consent:
            reasons.append(
                "Missing verified calling consent evidence (unsolicited cold calling prohibited)."
            )

        if dnd_val in BLOCKED_DND_STATUSES:
            if cat == "140_promotional":
                reasons.append("Destination is DND/NDNC-registered for promotional calling.")
            elif not policy.consent_verified:
                reasons.append("Destination has DND flag without explicit verified transactional consent.")
        elif dnd_val not in (CLEAR_DND_STATUSES | EXPLICIT_OPT_OUT_DND_STATUSES):
            reasons.append(
                f"Unrecognized or invalid DND status '{student_dnd_status}' (failing closed)."
            )
        elif cat == "140_promotional" and not policy.dnd_scrubbed:
            reasons.append(
                "140_promotional campaigns require dnd_scrubbed=True."
            )

        # 5. IST calling window enforcement
        ref_utc = now_utc or datetime.now(timezone.utc)
        if ref_utc.tzinfo is None:
            ref_utc = ref_utc.replace(tzinfo=timezone.utc)
        now_ist = ref_utc.astimezone(IST_TZ).time()

        bypass_hours = (
            cat == "1601_service"
            and cls_type == "service_transactional"
            and policy.allow_outside_promotional_hours_if_service
        )
        if not bypass_hours:
            start_t = _parse_hhmm(policy.calling_window_start)
            end_t = _parse_hhmm(policy.calling_window_end)
            if start_t is None or end_t is None:
                reasons.append("Invalid calling_window_start/end format (expected HH:MM).")
            elif not (start_t <= now_ist <= end_t):
                reasons.append(
                    f"Current IST time ({now_ist.strftime('%H:%M')}) is outside approved calling window {policy.calling_window_start}-{policy.calling_window_end} IST."
                )

        # 6. India media anchoring regional guard
        if not _is_indian_region(policy.deployment_region):
            reasons.append(
                f"Deployment region '{policy.deployment_region}' violates Vobiz India media-anchoring requirement (must run in India region such as ap-south-1)."
            )

        return ComplianceCheckResult(
            allowed=len(reasons) == 0,
            blocking_reasons=tuple(reasons),
            policy_summary={
                "agent_key": agent_key,
                "number_category": cat or "unconfigured",
                "agent_calling_classification": cls_type or "unconfigured",
                "consent_verified": effective_consent,
                "dnd_scrubbed": policy.dnd_scrubbed,
                "deployment_region": policy.deployment_region,
            },
        )
