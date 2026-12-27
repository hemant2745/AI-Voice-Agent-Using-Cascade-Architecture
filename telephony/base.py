"""Provider-agnostic telephony protocols, status models, and safe exceptions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol, runtime_checkable


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TelephonyCallStatus(str, Enum):
    """Normalized carrier call lifecycle statuses across telephony providers."""

    INITIATED = "initiated"
    RINGING = "ringing"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    BUSY = "busy"
    NO_ANSWER = "no_answer"
    CANCELLED = "cancelled"
    FAILED = "failed"
    TIMEOUT = "timeout"


class TelephonyCallDirection(str, Enum):
    """Normalized call direction."""

    OUTBOUND = "outbound"
    INBOUND = "inbound"


class TelephonyError(RuntimeError):
    """Base error raised by telephony providers cleanly without credentials."""


class TelephonyConfigurationError(TelephonyError):
    """Raised when provider configuration or snapshot metadata is invalid."""


class TelephonyAuthError(TelephonyError):
    """Raised when provider authentication fails (HTTP 401/403)."""


class TelephonyPermanentError(TelephonyError):
    """Raised on permanent 4xx rejections (invalid number, DND/compliance block)."""


class TelephonyRetryableError(TelephonyError):
    """Raised on transient 5xx or transport errors safe for bounded retry."""


class TelephonyRateLimitError(TelephonyRetryableError):
    """Raised on provider HTTP 429 rate-limit responses."""


class TelephonyTimeoutError(TelephonyRetryableError):
    """Raised on provider HTTP request timeout."""


def sanitize_telephony_text(text: str, *, secrets: tuple[str, ...] = ()) -> str:
    """Redact credentials and tokens from error/log messages."""
    cleaned = str(text or "")
    for sec in secrets:
        if isinstance(sec, str) and sec.strip() and sec in cleaned:
            cleaned = cleaned.replace(sec, "[REDACTED]")
    return cleaned


@dataclass(frozen=True)
class CallInitiationResult:
    """Result of initiating an outbound telephony call via REST."""

    provider_name: str
    external_call_id: str
    status: TelephonyCallStatus
    from_number: str
    to_number: str
    direction: TelephonyCallDirection = TelephonyCallDirection.OUTBOUND
    message: str = ""
    raw_metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TelephonyCallRecord:
    """Normalized Call Detail Record (CDR) or live call status record."""

    provider_name: str
    external_call_id: str
    status: TelephonyCallStatus
    direction: TelephonyCallDirection = TelephonyCallDirection.OUTBOUND
    sip_call_id: str | None = None
    from_number: str | None = None
    to_number: str | None = None
    duration_seconds: int = 0
    billable_seconds: int = 0
    ring_seconds: int = 0
    hangup_cause: str | None = None
    hangup_source: str | None = None
    codec: str | None = None
    mos_score: float | None = None
    jitter_ms: float | None = None
    packet_loss_pct: float | None = None
    recording_url: str | None = None
    provider_cost: float | None = None
    currency: str | None = None
    region: str | None = None
    started_at: datetime | None = None
    answered_at: datetime | None = None
    ended_at: datetime | None = None
    raw_metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TelephonyEvent:
    """Normalized telephony webhook or stream lifecycle event."""

    provider_name: str
    event_type: str  # answer | ring | hangup | recording | stream_start | stream_stop | dtmf
    external_call_id: str
    idempotency_key: str
    call_id: str | None = None
    status: TelephonyCallStatus | None = None
    direction: TelephonyCallDirection = TelephonyCallDirection.OUTBOUND
    hangup_cause: str | None = None
    hangup_source: str | None = None
    duration_seconds: int | None = None
    recording_url: str | None = None
    occurred_at: datetime = field(default_factory=_utcnow)
    payload: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class TelephonyProvider(Protocol):
    """Provider-agnostic async interface for telephony control-plane operations."""

    @property
    def provider_name(self) -> str:
        """Identifier of this telephony provider (e.g., 'vobiz')."""
        ...

    async def initiate_call(
        self,
        *,
        from_number: str,
        to_number: str,
        answer_url: str,
        answer_method: str = "POST",
        ring_url: str | None = None,
        hangup_url: str | None = None,
        caller_name: str | None = None,
        extra_params: Mapping[str, Any] | None = None,
    ) -> CallInitiationResult:
        """Place an outbound PSTN/SIP call."""
        ...

    async def get_call_status(self, external_call_id: str) -> TelephonyCallRecord:
        """Fetch live or recently completed call status."""
        ...

    async def hangup_call(self, external_call_id: str) -> bool:
        """Terminate an active call programmatically."""
        ...

    async def get_recording(self, recording_id_or_call_uuid: str) -> Mapping[str, Any] | None:
        """Fetch call recording metadata if available."""
        ...

    async def get_cdr(self, external_call_id: str) -> TelephonyCallRecord | None:
        """Fetch single Call Detail Record by provider call UUID."""
        ...

    async def list_cdrs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[TelephonyCallRecord]:
        """List recent Call Detail Records."""
        ...

    async def list_numbers(self) -> list[dict[str, Any]]:
        """List provisioned account phone numbers."""
        ...

    async def list_trunks(self) -> list[dict[str, Any]]:
        """List configured SIP trunks."""
        ...

    async def close(self) -> None:
        """Release HTTP connection pool resources."""
        ...
