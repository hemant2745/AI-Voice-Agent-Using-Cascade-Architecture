"""PostgreSQL/SQLAlchemy `CallEventSink` adapter for headless Cascade campaign calls."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.security import redact_sensitive_text
from app.models.entities import Call
from app.services.usage_persistence import persist_stt_usage_record

logger = logging.getLogger("cv_platform_backend.event_sink")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _redact_text(value: str | None, *, secrets: tuple[str, ...]) -> str:
    if not value:
        return ""
    masked = redact_sensitive_text(value)
    for sec in secrets:
        if isinstance(sec, str) and sec and sec in masked:
            masked = masked.replace(sec, "[REDACTED]")
    return masked


def _redact_nested(value: Any, *, secrets: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return _redact_text(value, secrets=secrets)
    if isinstance(value, Mapping):
        return {
            str(k): _redact_nested(v, secrets=secrets)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_nested(item, secrets=secrets) for item in value]
    return value


class MandatoryPersistenceError(RuntimeError):
    """Raised when mandatory Call finalization or UsageRecord persistence fails."""


def _map_outcome_to_call_status(outcome: str) -> str:
    lowered = (outcome or "").strip().lower()
    if lowered in ("completed_verified", "closed_wrong_person"):
        return "completed"
    if lowered == "error":
        return "failed"
    if lowered == "interrupted":
        return "incomplete"
    return "incomplete"


class PostgresCallEventSink:
    """Async PostgreSQL `CallEventSink` creating isolated short-lived sessions per event."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        call_id: UUID,
        campaign_id: UUID | None,
        campaign_student_id: UUID | None,
        agent_id: UUID,
        student_id: UUID | None,
        provider_profile_ids: Mapping[str, str | None] | None = None,
        secrets_to_redact: tuple[str, ...] = (),
    ) -> None:
        self._session_factory = session_factory
        self._call_id = call_id
        self._campaign_id = campaign_id
        self._campaign_student_id = campaign_student_id
        self._agent_id = agent_id
        self._student_id = student_id
        self._provider_profile_ids = dict(provider_profile_ids or {})
        self._secrets = tuple(
            dict.fromkeys(s for s in secrets_to_redact if isinstance(s, str) and s.strip())
        )
        self._lock = asyncio.Lock()
        self._completed = False
        self._seen_turn_keys: set[tuple[int, str, str]] = set()
        self.persistence_errors: list[str] = []
        self.usage_persisted: bool = False
        self.usage_expected: bool = False
        self.completion_persisted: bool = False
        self.completion_error: str | None = None
        self.final_call_status: str | None = None
        self.raw_outcome: str | None = None

    def _record_error(self, stage: str, exc: Exception) -> None:
        safe = _redact_text(f"{stage}: {type(exc).__name__}: {exc}", secrets=self._secrets)
        self.persistence_errors.append(safe)
        logger.warning("PostgresCallEventSink persistence error (%s): %s", stage, safe)

    async def _load_or_create_call(
        self,
        db: AsyncSession,
        *,
        session_id: str,
    ) -> Call:
        call = await db.get(Call, self._call_id)
        if call is None:
            call = Call(
                id=self._call_id,
                campaign_id=self._campaign_id,
                campaign_student_id=self._campaign_student_id,
                agent_id=self._agent_id,
                student_id=self._student_id,
                external_call_id=session_id,
                call_status="pending",
                transcript=[],
                summary={},
            )
            db.add(call)
            await db.flush()
        elif not call.external_call_id or str(call.external_call_id).startswith("pending-"):
            call.external_call_id = session_id
        return call

    async def on_call_started(
        self,
        *,
        session_id: str,
        agent_id: str,
        mode: str,
    ) -> None:
        async with self._lock:
            try:
                async with self._session_factory() as db:
                    call = await self._load_or_create_call(db, session_id=session_id)
                    if call.started_at is None:
                        call.started_at = _utcnow()
                    call.call_status = "in_progress"
                    if not call.external_call_id or str(call.external_call_id).startswith("pending-"):
                        call.external_call_id = session_id
                    existing_summary = dict(call.summary or {})
                    existing_summary.setdefault("latency_turns", [])
                    existing_summary["finalized"] = False
                    existing_summary["session_id"] = session_id
                    existing_summary["agent_key"] = agent_id
                    existing_summary["call_mode"] = mode
                    call.summary = existing_summary
                    await db.commit()
            except Exception as exc:  # noqa: BLE001
                self._record_error("on_call_started", exc)

    async def on_transcript_turn(
        self,
        *,
        session_id: str,
        turn_number: int,
        speaker: str,
        message_text: str,
        workflow_stage: str | None,
        response_source: str,
        interrupted: bool = False,
        privacy_blocked: bool = False,
    ) -> None:
        if not message_text:
            return
        safe_text = _redact_text(message_text, secrets=self._secrets)
        dedup_key = (int(turn_number), str(speaker), safe_text)
        async with self._lock:
            if dedup_key in self._seen_turn_keys:
                return
            try:
                async with self._session_factory() as db:
                    call = await self._load_or_create_call(db, session_id=session_id)
                    turns = list(call.transcript or [])
                    turns.append(
                        {
                            "session_id": session_id,
                            "turn_number": int(turn_number),
                            "speaker": str(speaker),
                            "role": "assistant" if str(speaker).lower() != "student" else "user",
                            "message_text": safe_text,
                            "workflow_stage": workflow_stage,
                            "response_source": response_source,
                            "interrupted": bool(interrupted),
                            "privacy_blocked": bool(privacy_blocked),
                            "timestamp": _utcnow().isoformat(),
                        }
                    )
                    call.transcript = turns
                    await db.commit()
                # Only mark turn deduplicated after PostgreSQL commit succeeds
                self._seen_turn_keys.add(dedup_key)
            except Exception as exc:  # noqa: BLE001
                self._record_error("on_transcript_turn", exc)

    async def on_latency_turn(
        self,
        *,
        session_id: str,
        metrics: dict[str, Any],
    ) -> None:
        safe_metrics = _redact_nested(dict(metrics), secrets=self._secrets)
        async with self._lock:
            try:
                async with self._session_factory() as db:
                    call = await self._load_or_create_call(db, session_id=session_id)
                    summary_map = dict(call.summary or {})
                    latency_list = list(summary_map.get("latency_turns") or [])
                    latency_list.append(safe_metrics)
                    summary_map["latency_turns"] = latency_list
                    call.summary = summary_map
                    await db.commit()
            except Exception as exc:  # noqa: BLE001
                self._record_error("on_latency_turn", exc)

    async def on_call_completed(
        self,
        *,
        session_id: str,
        outcome: str,
        duration_seconds: float,
        completed_normally: bool,
        student_id: str | None = None,
        student_name: str | None = None,
        identity_verified: bool = False,
        wrong_person_detected: bool = False,
        final_stage: str | None = None,
        workflow_progress: dict[str, Any] | None = None,
        error_message: str | None = None,
        call_telemetry: dict[str, Any] | None = None,
    ) -> Path | None:
        async with self._lock:
            if self._completed:
                return None

            mapped_status = _map_outcome_to_call_status(outcome)
            self.raw_outcome = outcome
            self.completion_persisted = False
            self.completion_error = None
            safe_err = _redact_text(error_message, secrets=self._secrets) if error_message else None
            safe_progress = _redact_nested(workflow_progress, secrets=self._secrets)
            safe_telemetry = _redact_nested(call_telemetry, secrets=self._secrets)
            stt_usage = (
                safe_telemetry.get("stt_usage")
                if isinstance(safe_telemetry, Mapping)
                else None
            )
            usage_expected = isinstance(stt_usage, Mapping)
            self.usage_expected = usage_expected
            self.usage_persisted = False

            try:
                async with self._session_factory() as db:
                    call = await self._load_or_create_call(db, session_id=session_id)
                    already_finalized = (
                        isinstance(call.summary, Mapping)
                        and call.summary.get("finalized") is True
                        and call.call_status in ("completed", "failed", "incomplete")
                    )
                    if already_finalized:
                        if usage_expected:
                            await persist_stt_usage_record(
                                db,
                                stt_usage=stt_usage,
                                call_id=self._call_id,
                                campaign_id=self._campaign_id,
                                provider_profile_id=self._provider_profile_ids.get("stt"),
                                commit=False,
                            )
                            await db.commit()
                            self.usage_persisted = True
                        self.final_call_status = call.call_status
                        self.completion_persisted = True
                        self._completed = True
                        return None

                    if call.started_at is None:
                        call.started_at = _utcnow()
                    call.ended_at = _utcnow()
                    call.duration_seconds = max(0, int(round(float(duration_seconds or 0.0))))
                    call.call_status = mapped_status

                    summary_map = dict(call.summary or {})
                    allow_identity = bool(identity_verified) and not bool(wrong_person_detected)
                    summary_map.update(
                        {
                            "finalized": True,
                            "session_id": session_id,
                            "session_outcome": outcome,
                            "outcome": outcome,
                            "completed_normally": bool(completed_normally),
                            "identity_verified": bool(identity_verified),
                            "wrong_person_detected": bool(wrong_person_detected),
                            "verified_student_id": student_id if allow_identity else None,
                            "verified_student_name": student_name if allow_identity else None,
                            "final_stage": final_stage,
                            "workflow_progress": safe_progress,
                            "error_message": safe_err,
                            "execution_errors": list(self.persistence_errors),
                            "call_telemetry": safe_telemetry,
                            "stt_usage": stt_usage,
                            "overview": (
                                f"Call finished with outcome '{outcome}' "
                                f"(duration={max(0, int(round(float(duration_seconds or 0.0))))}s)."
                            ),
                        }
                    )
                    # Verify serialized summary is secret-free before committing
                    serialized_check = json.dumps(summary_map, ensure_ascii=False, default=str)
                    for sec in self._secrets:
                        if sec in serialized_check:
                            raise ValueError("Refused to persist summary containing raw secret.")

                    call.summary = summary_map
                    await db.flush()

                    if usage_expected:
                        await persist_stt_usage_record(
                            db,
                            stt_usage=stt_usage,
                            call_id=self._call_id,
                            campaign_id=self._campaign_id,
                            provider_profile_id=self._provider_profile_ids.get("stt"),
                            commit=False,
                        )

                    # Atomic commit for both Call finalization and UsageRecord
                    await db.commit()

                self.final_call_status = mapped_status
                self.completion_persisted = True
                if usage_expected:
                    self.usage_persisted = True
                self._completed = True
            except Exception as exc:  # noqa: BLE001
                self.final_call_status = None
                self.completion_persisted = False
                self.usage_persisted = False
                self._completed = False
                safe = _redact_text(f"{type(exc).__name__}: {exc}", secrets=self._secrets)
                self.completion_error = safe
                self._record_error("on_call_completed", exc)
                raise MandatoryPersistenceError(
                    f"Mandatory call completion persistence failed: {safe}"
                ) from exc
            return None
