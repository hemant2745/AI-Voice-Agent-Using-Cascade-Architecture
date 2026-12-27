"""Stage 4B DB snapshot loader, in-memory credential decryption, and context bridge."""

from __future__ import annotations

import sys
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import REPO_ROOT_DIR
from app.core.security import (
    CredentialConfigurationError,
    CredentialEncryptor,
    redact_sensitive_text,
)
from app.models.entities import (
    Campaign,
    CampaignStudent,
    ProviderProfile,
    Student,
    StudentAgentProfile,
)
from app.services.agent_schemas import build_runtime_student_dict


class BackendSnapshotError(RuntimeError):
    """Raised cleanly without secrets when campaign snapshot resolution fails."""


@dataclass(frozen=True)
class ResolvedProviderRuntime:
    """One provider configuration from `CampaignConfigSnapshot` with in-memory secret."""

    profile_id: str | None
    provider_type: str
    provider_name: str
    model_name: str
    voice_name: str | None
    configuration: dict[str, Any]
    credential_hint: str
    api_key: str = field(default="", repr=False)


@dataclass(frozen=True)
class CampaignRuntimeContextBundle:
    """Complete immutable snapshot payload + in-memory decrypted secrets for one call."""

    session_id: str
    campaign_id: str
    call_id: str | None
    agent_id: str
    agent_key: str
    agent_display_name: str
    provider_configuration_snapshot: dict[str, Any]
    prompt_configuration_snapshot: dict[str, Any]
    campaign_settings_snapshot: dict[str, Any]
    llm: ResolvedProviderRuntime
    stt: ResolvedProviderRuntime
    tts: ResolvedProviderRuntime
    telephony: ResolvedProviderRuntime | None = None
    student_data: dict[str, Any] | None = None
    decrypted_credentials: Mapping[str, str] = field(default_factory=dict, repr=False)

    def to_call_session_context(
        self,
        *,
        base_settings: Any | None = None,
        agents_dir: Path | None = None,
        require_telephony: bool = False,
    ) -> Any:
        """Build an engine `CallSessionContext` using `runtime.snapshot_builder`."""
        repo_root = str(REPO_ROOT_DIR)
        if repo_root not in sys.path:
            sys.path.append(repo_root)
        from runtime.snapshot_builder import build_call_session_context_from_snapshot

        return build_call_session_context_from_snapshot(
            session_id=self.session_id,
            provider_configuration_snapshot=self.provider_configuration_snapshot,
            prompt_configuration_snapshot=self.prompt_configuration_snapshot,
            campaign_settings_snapshot=self.campaign_settings_snapshot,
            decrypted_credentials=self.decrypted_credentials,
            campaign_id=self.campaign_id,
            call_id=self.call_id,
            student_data=self.student_data,
            base_settings=base_settings,
            agents_dir=agents_dir,
            require_telephony=require_telephony,
        )


def _student_to_runtime_dict(
    student: Student | None,
    *,
    agent_key: str = "sara_post_admission",
    profile_data: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    if student is None:
        return None
    return build_runtime_student_dict(
        student_id=str(student.id),
        student_name=student.student_name,
        phone_number=student.phone_number,
        email=student.email,
        course=student.course,
        university=student.university,
        qualification=student.qualification,
        additional_data=student.additional_data,
        agent_key=agent_key,
        profile_data=profile_data,
    )


def _resolve_profile_entry(
    raw_entry: Any,
    *,
    expected_type: str,
    profiles_by_id: Mapping[UUID, ProviderProfile],
    encryptor: CredentialEncryptor,
    required: bool,
) -> ResolvedProviderRuntime | None:
    if raw_entry is None:
        if required:
            raise BackendSnapshotError(
                f"Campaign snapshot is missing required '{expected_type}' provider configuration."
            )
        return None
    if not isinstance(raw_entry, Mapping):
        raise BackendSnapshotError(
            f"Campaign snapshot '{expected_type}' provider entry must be a JSON object."
        )

    provider_name = str(raw_entry.get("provider_name") or "").strip().lower()
    model_name = str(raw_entry.get("model_name") or "").strip()
    if not provider_name:
        raise BackendSnapshotError(
            f"Campaign snapshot '{expected_type}' entry is missing provider_name."
        )
    if required and not model_name:
        raise BackendSnapshotError(
            f"Campaign snapshot '{expected_type}' entry is missing model_name."
        )

    raw_pid = raw_entry.get("profile_id")
    profile_id_str = str(raw_pid).strip() if raw_pid else None
    profile_row: ProviderProfile | None = None
    if profile_id_str:
        try:
            profile_row = profiles_by_id.get(UUID(profile_id_str))
        except ValueError as exc:
            raise BackendSnapshotError(
                f"Invalid profile_id UUID in '{expected_type}' snapshot."
            ) from exc

    plaintext_secret = ""
    if profile_row is not None and profile_row.encrypted_credentials:
        try:
            plaintext_secret = encryptor.decrypt(profile_row.encrypted_credentials).strip()
        except CredentialConfigurationError as exc:
            raise BackendSnapshotError(
                redact_sensitive_text(
                    f"Unable to decrypt '{expected_type}' credentials: {exc}"
                )
            ) from exc

    if required and not plaintext_secret:
        raise BackendSnapshotError(
            f"Missing or empty encrypted credentials for snapshot '{expected_type}' provider '{provider_name}'."
        )

    raw_cfg = raw_entry.get("configuration")
    return ResolvedProviderRuntime(
        profile_id=profile_id_str,
        provider_type=expected_type,
        provider_name=provider_name,
        model_name=model_name,
        voice_name=(
            str(raw_entry.get("voice_name")).strip()
            if raw_entry.get("voice_name")
            else None
        ),
        configuration=dict(raw_cfg) if isinstance(raw_cfg, Mapping) else {},
        credential_hint=str(raw_entry.get("credential_hint") or ""),
        api_key=plaintext_secret,
    )


async def resolve_campaign_runtime_bundle(
    db: AsyncSession,
    *,
    campaign_id: UUID,
    encryptor: CredentialEncryptor,
    call_id: UUID | None = None,
    session_id: str | None = None,
    student_id: UUID | None = None,
    require_telephony: bool = False,
) -> CampaignRuntimeContextBundle:
    """Resolve an immutable `CampaignConfigSnapshot` and decrypt secrets strictly in memory.

    Provider models, voices, prompts, and agent metadata are read strictly from
    `CampaignConfigSnapshot`—never from mutated `ProviderProfile` or `Prompt` rows.
    `ProviderProfile` rows are queried solely to decrypt `encrypted_credentials`.
    """
    stmt = (
        select(Campaign)
        .options(selectinload(Campaign.agent), selectinload(Campaign.snapshot))
        .where(Campaign.id == campaign_id)
    )
    campaign = await db.scalar(stmt)
    if campaign is None:
        raise BackendSnapshotError(f"Campaign '{campaign_id}' not found.")
    if campaign.snapshot is None:
        raise BackendSnapshotError(
            f"Campaign '{campaign_id}' has no immutable configuration snapshot; failing closed."
        )

    snapshot = campaign.snapshot
    providers_snap = dict(snapshot.provider_configuration_snapshot or {})
    prompt_snap = dict(snapshot.prompt_configuration_snapshot or {})
    campaign_snap = dict(snapshot.campaign_settings_snapshot or {})

    prompt_content = str(prompt_snap.get("prompt_content") or "").strip()
    if not prompt_content:
        raise BackendSnapshotError(
            f"Campaign '{campaign_id}' prompt snapshot is missing prompt_content."
        )
    agent_key = str(
        campaign_snap.get("agent_key")
        or (campaign.agent.agent_key if campaign.agent else "")
    ).strip()
    if not agent_key:
        raise BackendSnapshotError(
            f"Campaign '{campaign_id}' settings snapshot is missing agent_key."
        )
    campaign_snap["agent_key"] = agent_key
    if not campaign_snap.get("agent_display_name") and campaign.agent is not None:
        campaign_snap["agent_display_name"] = campaign.agent.display_name

    # Collect referenced ProviderProfile IDs solely for credential decryption
    lookup_ids: list[UUID] = []
    for ptype in ("llm", "stt", "tts", "telephony"):
        entry = providers_snap.get(ptype)
        if isinstance(entry, Mapping) and entry.get("profile_id"):
            try:
                lookup_ids.append(UUID(str(entry["profile_id"])))
            except ValueError as exc:
                raise BackendSnapshotError(
                    f"Malformed provider profile_id in '{ptype}' snapshot."
                ) from exc

    profiles_by_id: dict[UUID, ProviderProfile] = {}
    if lookup_ids:
        rows = (
            await db.scalars(select(ProviderProfile).where(ProviderProfile.id.in_(lookup_ids)))
        ).all()
        profiles_by_id = {row.id: row for row in rows}

    llm_rt = _resolve_profile_entry(
        providers_snap.get("llm"),
        expected_type="llm",
        profiles_by_id=profiles_by_id,
        encryptor=encryptor,
        required=True,
    )
    stt_rt = _resolve_profile_entry(
        providers_snap.get("stt"),
        expected_type="stt",
        profiles_by_id=profiles_by_id,
        encryptor=encryptor,
        required=True,
    )
    tts_rt = _resolve_profile_entry(
        providers_snap.get("tts"),
        expected_type="tts",
        profiles_by_id=profiles_by_id,
        encryptor=encryptor,
        required=True,
    )
    tel_rt = _resolve_profile_entry(
        providers_snap.get("telephony"),
        expected_type="telephony",
        profiles_by_id=profiles_by_id,
        encryptor=encryptor,
        required=require_telephony,
    )
    assert llm_rt is not None and stt_rt is not None and tts_rt is not None

    student_row: Student | None = None
    profile_data: Mapping[str, Any] | None = None
    if student_id is not None:
        student_row = await db.get(Student, student_id)
        if student_row is None:
            raise BackendSnapshotError(f"Student '{student_id}' not found.")
        camp_stu = await db.scalar(
            select(CampaignStudent).where(
                CampaignStudent.campaign_id == campaign_id,
                CampaignStudent.student_id == student_id,
            )
        )
        if camp_stu is not None and isinstance(camp_stu.agent_context_snapshot, Mapping):
            profile_data = camp_stu.agent_context_snapshot
        else:
            agent_profile = await db.scalar(
                select(StudentAgentProfile).where(
                    StudentAgentProfile.student_id == student_id,
                    StudentAgentProfile.agent_key == agent_key,
                )
            )
            if agent_profile is not None:
                profile_data = agent_profile.profile_data

    decrypted_creds: dict[str, str] = {
        "llm": llm_rt.api_key,
        "stt": stt_rt.api_key,
        "tts": tts_rt.api_key,
    }
    if tel_rt is not None and tel_rt.api_key:
        decrypted_creds["telephony"] = tel_rt.api_key

    return CampaignRuntimeContextBundle(
        session_id=session_id or str(call_id or uuid.uuid4()),
        campaign_id=str(campaign.id),
        call_id=str(call_id) if call_id is not None else None,
        agent_id=str(campaign.agent_id),
        agent_key=agent_key,
        agent_display_name=str(
            campaign_snap.get("agent_display_name")
            or (campaign.agent.display_name if campaign.agent else agent_key)
        ),
        provider_configuration_snapshot=providers_snap,
        prompt_configuration_snapshot=prompt_snap,
        campaign_settings_snapshot=campaign_snap,
        llm=llm_rt,
        stt=stt_rt,
        tts=tts_rt,
        telephony=tel_rt,
        student_data=_student_to_runtime_dict(
            student_row,
            agent_key=agent_key,
            profile_data=profile_data,
        ),
        decrypted_credentials=decrypted_creds,
    )
