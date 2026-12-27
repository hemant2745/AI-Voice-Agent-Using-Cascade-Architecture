"""Post-call summary resolution, isolated LLM setup, and JSON export runner."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from config.settings import Settings
from engine import (
    DEFAULT_AGENT_ID,
    PostAdmissionContextAdapter,
    SummaryMessage,
    WorkflowRoleAdapter,
    export_post_call_summary_json,
    generate_post_call_summary,
    resolve_summary_schema,
)
from llm import GeminiProvider, LLMProvider, LLMRequest, build_summary_llm_provider
from runtime._compat import resolve_main_attr
from services.gemini_llm import GeminiLLM
from storage import DEFAULT_EXPORT_DIR, SessionOutcome, SQLiteCallStorage
from storage.models import sanitize_error_message
from workflows.models import StudentContext
from workflows.post_admission import PostAdmissionWorkflow

SUMMARY_LLM_TIMEOUT_SECONDS = 15.0


def _resolve_runtime_agent_id(
    settings: Settings,
    *,
    active_role_adapter: Any = None,
    student: StudentContext | None = None,
    workflow: PostAdmissionWorkflow | None = None,
) -> str | None:
    """Resolve agent_id for post-call summary generation when `summary_prompt` is configured."""
    if getattr(settings, "agent_summary_prompt_path", None) is not None:
        raw_id = (getattr(settings, "agent_id", "") or "").strip()
        return raw_id or DEFAULT_AGENT_ID

    # Preserve post-admission summary for tests/callers passing bare Settings + workflow/student
    if getattr(settings, "agent_role_adapter", None) is None and (
        isinstance(
            active_role_adapter,
            (PostAdmissionContextAdapter, WorkflowRoleAdapter, PostAdmissionWorkflow),
        )
        or (student is not None and active_role_adapter is None)
        or workflow is not None
    ):
        return "sara_post_admission"

    return None


def _create_isolated_summary_provider(settings: Settings) -> LLMProvider | None:
    """Create a dedicated stateless LLM provider for post-call summary generation."""
    provider_id = (getattr(settings, "summary_llm_provider", "") or getattr(settings, "primary_llm_provider", "gemini") or "gemini").strip().lower()
    if provider_id == "gemini" and hasattr(settings, "resolved_summary_llm_config"):
        _p, _m, key, _u = settings.resolved_summary_llm_config()
        if not key:
            return None
        gemini_cls = resolve_main_attr("GeminiLLM", GeminiLLM)
        summary_client = gemini_cls(settings)
        return GeminiProvider(
            summary_client,
            provider_name=settings.primary_llm_provider,
            model_name=settings.primary_llm_model,
        )
    return build_summary_llm_provider(settings)


async def _finalize_and_export_post_call_summary(
    *,
    session_id: str,
    settings: Settings,
    call_started_at: str,
    call_ended_at: str,
    call_status: str,
    duration_seconds: float,
    storage: SQLiteCallStorage,
    storage_ready: bool,
    identity_verified: bool,
    wrong_person_detected: bool,
    student_obj: StudentContext | None,
    secrets_to_redact: tuple[str, ...],
    logger: logging.Logger,
    active_role_adapter: Any = None,
    workflow: PostAdmissionWorkflow | None = None,
    export_dir: Path | str | None = None,
    gemini: Any = None,
    exported_session_ids: set[str] | None = None,
    final_stage: str | None = None,
    workflow_progress: Mapping[str, Any] | None = None,
) -> Path | None:
    """Generate and export a privacy-safe post-call summary without affecting cleanup."""
    del gemini  # Live conversation router/provider must never be used for summary calls.
    if exported_session_ids is not None and session_id in exported_session_ids:
        logger.info(
            "Skipping duplicate post-call summary export for already-finalized session (session_id=%s).",
            session_id,
        )
        return None
    active_export_dir = (
        export_dir
        if export_dir is not None
        else resolve_main_attr("DEFAULT_EXPORT_DIR", DEFAULT_EXPORT_DIR)
    )
    summary_provider: Any = None
    try:
        resolve_agent_id_fn = resolve_main_attr(
            "_resolve_runtime_agent_id", _resolve_runtime_agent_id
        )
        agent_id = resolve_agent_id_fn(
            settings,
            active_role_adapter=active_role_adapter,
            student=student_obj,
            workflow=workflow,
        )
        if agent_id is None:
            return None

        configured_schema = getattr(settings, "agent_summary_schema", None)
        if configured_schema is None and getattr(settings, "agent_summary_prompt_path", None) is None:
            configured_schema = "post_admission"
        summary_schema = resolve_summary_schema(agent_id, summary_schema=configured_schema)
        summary_prompt_path = getattr(settings, "agent_summary_prompt_path", None)
        context_fields = getattr(settings, "agent_context_fields", ()) or ()
        meta_map = (
            settings.agent_runtime_metadata
            if isinstance(settings.agent_runtime_metadata, Mapping)
            else {}
        )

        withheld_values: list[str] = []
        if summary_schema == "pre_counselling":
            summary_verified = False
            authorized_context = None
            for field_name in context_fields:
                if field_name in ("student_name", "full_name"):
                    continue
                val = meta_map.get(field_name)
                if isinstance(val, (str, int, float)) and not isinstance(val, bool):
                    cleaned = str(val).strip()
                    if cleaned:
                        withheld_values.append(cleaned)
        elif summary_schema == "post_admission":
            summary_verified = bool(identity_verified and not wrong_person_detected)
            authorized_context = (
                {
                    "university_name": student_obj.university_name,
                    "program_name": student_obj.program_name,
                    "counselor_name": student_obj.counselor_name,
                    "mentor": (
                        {
                            "name": student_obj.mentor.name,
                            "role": student_obj.mentor.role,
                            "availability": student_obj.mentor.availability,
                            "is_verified": student_obj.mentor.is_verified,
                        }
                        if student_obj.mentor is not None
                        else None
                    ),
                    "documents_known": student_obj.documents_known,
                    "documents": [
                        {"name": doc.name, "status": doc.status.value}
                        for doc in student_obj.documents
                    ],
                }
                if summary_verified and student_obj is not None
                else None
            )
        else:
            summary_verified = bool(identity_verified and not wrong_person_detected)
            if summary_verified:
                allowed_ctx: dict[str, Any] = {}
                for field_name in context_fields:
                    val = meta_map.get(field_name)
                    if val is not None and not isinstance(val, bool) and str(val).strip():
                        allowed_ctx[field_name] = val
                authorized_context = allowed_ctx or None
            else:
                authorized_context = None
                for field_name in context_fields:
                    if field_name in ("student_name", "full_name"):
                        continue
                    val = meta_map.get(field_name)
                    if isinstance(val, (str, int, float)) and not isinstance(val, bool):
                        cleaned = str(val).strip()
                        if cleaned:
                            withheld_values.append(cleaned)

        effective_call_status = call_status
        if wrong_person_detected:
            effective_call_status = SessionOutcome.CLOSED_WRONG_PERSON.value
        elif call_status == SessionOutcome.COMPLETED_VERIFIED.value and not summary_verified:
            effective_call_status = "completed_unverified"

        summary_messages: list[SummaryMessage] = []
        llm_complete = None
        if storage_ready:
            records = await storage.get_messages(session_id)
            summary_messages = [
                SummaryMessage(
                    speaker=(
                        rec.speaker.value
                        if hasattr(rec.speaker, "value")
                        else str(rec.speaker)
                    ),
                    text=rec.message_text,
                    turn_number=rec.turn_number,
                    workflow_stage=rec.workflow_stage,
                    interrupted=rec.interrupted,
                    privacy_blocked=rec.privacy_blocked,
                )
                for rec in records
            ]

            explicit_llm_flag = settings.agent_runtime_metadata.get(
                "enable_post_call_summary_llm"
            )
            llm_enabled = (
                explicit_llm_flag
                if isinstance(explicit_llm_flag, bool)
                else (summary_prompt_path is not None)
            )
            eligible_for_llm = (
                llm_enabled
                and not wrong_person_detected
                and bool(summary_messages)
                and (summary_schema != "post_admission" or summary_verified)
            )
            if eligible_for_llm:
                create_provider_fn = resolve_main_attr(
                    "_create_isolated_summary_provider",
                    _create_isolated_summary_provider,
                )
                try:
                    summary_provider = create_provider_fn(settings)
                except Exception as exc:  # noqa: BLE001
                    safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
                    logger.warning(
                        "Unable to initialize isolated summary provider; using deterministic fallback: %s",
                        safe_err,
                    )
                    summary_provider = None

                if summary_provider is not None:

                    async def _stateless_summary_llm(req: LLMRequest) -> Any:
                        return await asyncio.wait_for(
                            summary_provider.generate(req),
                            timeout=SUMMARY_LLM_TIMEOUT_SECONDS,
                        )

                    llm_complete = _stateless_summary_llm

        summary = await generate_post_call_summary(
            call_id=session_id,
            agent_id=agent_id,
            agent_name=settings.agent_name,
            call_started_at=call_started_at,
            call_ended_at=call_ended_at,
            call_status=effective_call_status,
            call_duration_seconds=duration_seconds,
            messages=summary_messages,
            identity_verified=summary_verified,
            wrong_person_detected=bool(wrong_person_detected),
            authorized_context=authorized_context,
            llm_complete=llm_complete,
            secrets_to_redact=secrets_to_redact,
            final_stage=final_stage,
            workflow_progress=workflow_progress,
            summary_schema=summary_schema,
            agent_mode_label=getattr(settings, "agent_mode_label", None),
            summary_prompt_path=summary_prompt_path,
            withheld_values=tuple(withheld_values),
        )
        if storage_ready and storage is not None:
            upd_fn = getattr(storage, "update_conversation_summary", None)
            if callable(upd_fn):
                try:
                    upd_res = await upd_fn(session_id, summary.conversation_summary)
                    if not getattr(upd_res, "ok", False):
                        logger.warning(
                            "SQLite update_conversation_summary failed: %s",
                            sanitize_error_message(
                                str(getattr(upd_res, "error", "unknown")),
                                secrets=secrets_to_redact,
                            ),
                        )
                except Exception as exc:  # noqa: BLE001
                    safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
                    logger.warning("SQLite update_conversation_summary raised: %s", safe_err)
        export_summary_fn = resolve_main_attr(
            "export_post_call_summary_json",
            export_post_call_summary_json,
        )
        out_path = export_summary_fn(
            summary,
            export_dir=active_export_dir,
            secrets_to_redact=secrets_to_redact,
        )
        if exported_session_ids is not None:
            exported_session_ids.add(session_id)
        logger.info(
            "Post-call summary exported to %s (agent_id=%s, source=%s).",
            out_path,
            agent_id,
            summary.summary_source,
        )
        return out_path
    except Exception as exc:  # noqa: BLE001
        safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
        logger.warning("Post-call summary generation/export failed: %s", safe_err)
        return None
    finally:
        if summary_provider is not None:
            try:
                await summary_provider.close()
            except Exception as exc:  # noqa: BLE001
                safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
                logger.warning("Isolated summary provider close failed: %s", safe_err)
