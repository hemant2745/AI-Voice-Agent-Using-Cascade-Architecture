from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.entities import (
    Agent,
    PlatformBudget,
    PlatformSetting,
    Prompt,
    PromptVersion,
    ProviderProfile,
)

logger = logging.getLogger("cv_platform_backend.discovery")

# Non-production folders or template folders must never appear as production UI agents.
EXCLUDED_AGENT_DIRS = frozenset({"my_test_agent", "_template"})

_AGENT_DESCRIPTIONS: dict[str, str] = {
    "sara_post_admission": (
        "Post-admission student verification, welcome call, counsellor feedback, mentor introduction, and document upload follow-up."
    ),
    "btech_qualification": (
        "Calls Diploma Holders of India Telegram leads, pitches 1:1 senior counsellor mentorship, and qualifies diploma/experience/B.Tech interest."
    ),
    "pre_admission": (
        "7-area pre-admission lead qualification covering program interest, highest qualification, motivation, timeline, budget, and universities."
    ),
    "sara_creator_club": (
        "Enrolled student outreach pitching College Vidya Creators Club short-video & referral incentives with mentor WhatsApp handoff."
    ),
}


@dataclass(frozen=True)
class DiscoveredAgentSpec:
    agent_key: str
    display_name: str
    description: str
    agent_type: str
    source_directory: str
    prompt_content: str
    prompt_category: str
    metadata: dict[str, Any]


def discover_production_agents(
    agents_dir: Path,
    prompts_dir: Path,
) -> list[DiscoveredAgentSpec]:
    """Read production agent definitions from `agents/` without mutating any repo file or env."""
    if not agents_dir.exists() or not agents_dir.is_dir():
        logger.warning("Agents discovery directory not found; returning empty catalog.")
        return []

    discovered: list[DiscoveredAgentSpec] = []
    repo_root = agents_dir.parent

    # 1. Discover JSON production agent profiles
    for json_path in sorted(agents_dir.glob("*.json")):
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping unreadable agent profile %s: %s", json_path.name, exc)
            continue

        if not isinstance(payload, dict):
            continue
        agent_key = str(payload.get("agent_id") or "").strip()
        if not agent_key or agent_key in EXCLUDED_AGENT_DIRS:
            continue
        if bool(payload.get("is_test")) or bool(payload.get("disabled")):
            continue

        agent_name = str(payload.get("agent_name") or "Sara").strip()
        mode_label = str(payload.get("mode_label") or agent_key).strip()
        display_name = f"{agent_name} — {mode_label}"
        role_adapter = str(payload.get("role_adapter") or "generic").strip()
        agent_type = "specialized" if role_adapter == "post_admission" else "generic"

        raw_prompt_rel = str(payload.get("prompt_path") or "").strip()
        prompt_text = ""
        if raw_prompt_rel:
            candidate = (repo_root / raw_prompt_rel).resolve()
            # Ensure path stays inside repo root
            if candidate.exists() and candidate.is_file() and repo_root.resolve() in candidate.parents:
                prompt_text = candidate.read_text(encoding="utf-8")

        if not prompt_text and prompts_dir.exists():
            fallback_prompt = prompts_dir / f"{agent_key}_system_prompt.txt"
            if fallback_prompt.exists():
                prompt_text = fallback_prompt.read_text(encoding="utf-8")

        metadata = {
            "aliases": payload.get("aliases", []),
            "mode_label": mode_label,
            "role_adapter": role_adapter,
            "context_fields": payload.get("context_fields", []),
            "close_on": payload.get("close_on", []),
            "opening_greeting": payload.get("opening_greeting"),
            "fallback_opening_greeting": payload.get("fallback_opening_greeting"),
            "proactive_opening": bool(payload.get("proactive_opening", False)),
            "accepts_student_file": bool(payload.get("accepts_student_file", False)),
            "summary_schema": payload.get("summary_schema"),
            "stt_language": payload.get("stt_language", "auto"),
            "tts_speaker": payload.get("tts_speaker"),
            "tts_language_mode": payload.get("tts_language_mode", "auto"),
            "tts_pace": payload.get("tts_pace", 1.0),
            "max_output_tokens": payload.get("max_output_tokens"),
            "runtime_metadata": payload.get("runtime_metadata", {}),
        }

        discovered.append(
            DiscoveredAgentSpec(
                agent_key=agent_key,
                display_name=display_name,
                description=_AGENT_DESCRIPTIONS.get(
                    agent_key,
                    f"Production voice agent configured from {json_path.name}.",
                ),
                agent_type=agent_type,
                source_directory=f"agents/{json_path.name}",
                prompt_content=prompt_text or f"System prompt placeholder for {display_name}.",
                prompt_category="System Prompt",
                metadata=metadata,
            )
        )

    # 2. Discover future folder-based production agents (explicitly skipping `_` / `.` / `my_test_agent`)
    for folder in sorted(agents_dir.iterdir(), key=lambda p: p.name.lower()):
        if not folder.is_dir():
            continue
        if folder.name.startswith(("_", ".")) or folder.name in EXCLUDED_AGENT_DIRS:
            continue
        prompt_file = folder / "prompt.md"
        env_file = folder / "agent.env"
        if not prompt_file.exists() or not env_file.exists():
            continue

        env_map: dict[str, str] = {}
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            env_map[k.strip().upper()] = v.strip()

        if env_map.get("IS_TEST", "").lower() in {"true", "1", "yes"}:
            continue
        agent_key = (env_map.get("AGENT_ID") or folder.name).strip()
        if any(a.agent_key == agent_key for a in discovered):
            continue

        agent_name = env_map.get("AGENT_NAME") or agent_key
        mode_label = env_map.get("MODE_LABEL") or "Folder Agent"
        discovered.append(
            DiscoveredAgentSpec(
                agent_key=agent_key,
                display_name=f"{agent_name} — {mode_label}",
                description=f"Folder-defined voice agent loaded from agents/{folder.name}/.",
                agent_type="generic",
                source_directory=f"agents/{folder.name}",
                prompt_content=prompt_file.read_text(encoding="utf-8"),
                prompt_category="System Prompt",
                metadata={
                    "aliases": [
                        a.strip() for a in env_map.get("ALIASES", "").split(",") if a.strip()
                    ],
                    "mode_label": mode_label,
                    "role_adapter": env_map.get("ROLE_ADAPTER", "generic"),
                    "context_fields": [
                        c.strip()
                        for c in env_map.get("CONTEXT_FIELDS", "").split(",")
                        if c.strip()
                    ],
                    "close_on": [
                        c.strip() for c in env_map.get("CLOSE_ON", "").split(",") if c.strip()
                    ],
                },
            )
        )

    return discovered


async def sync_discovered_agents_and_defaults(
    session: AsyncSession,
    *,
    agents_dir: Path,
    prompts_dir: Path,
) -> list[Agent]:
    """Sync production agents into DB idempotently without modifying existing prompt edits."""
    specs = discover_production_agents(agents_dir, prompts_dir)
    synced: list[Agent] = []

    for spec in specs:
        existing = await session.scalar(
            select(Agent).where(Agent.agent_key == spec.agent_key)
        )
        if existing is None:
            agent = Agent(
                agent_key=spec.agent_key,
                display_name=spec.display_name,
                description=spec.description,
                agent_type=spec.agent_type,
                source_directory=spec.source_directory,
                is_active=True,
                metadata_json=spec.metadata,
            )
            session.add(agent)
            await session.flush()

            prompt = Prompt(
                agent_id=agent.id,
                prompt_name=f"{spec.display_name} — Base System Prompt",
                prompt_category=spec.prompt_category,
                current_version=1,
                is_active=True,
            )
            session.add(prompt)
            await session.flush()

            version = PromptVersion(
                prompt_id=prompt.id,
                version_number=1,
                prompt_content=spec.prompt_content,
                status="published",
                change_note="Seeded read-only from repository prompt file",
                created_by="system_discovery",
            )
            session.add(version)
            synced.append(agent)
        else:
            existing.display_name = spec.display_name
            existing.description = spec.description
            existing.agent_type = spec.agent_type
            existing.source_directory = spec.source_directory
            existing.metadata_json = spec.metadata
            synced.append(existing)

    # Seed baseline provider profiles (placeholders only; zero real API keys)
    existing_profiles = (await session.scalars(select(ProviderProfile))).all()
    if not existing_profiles:
        session.add_all(
            [
                ProviderProfile(
                    name="Google Gemini 3.5 Flash-Lite (Default)",
                    provider_type="llm",
                    provider_name="gemini",
                    model_name="gemini-3.5-flash-lite",
                    voice_name=None,
                    configuration={"timeout_seconds": 45, "first_token_timeout_seconds": 6.0},
                    encrypted_credentials="",
                    credential_hint="",
                    is_default=True,
                    is_active=True,
                ),
                ProviderProfile(
                    name="Sarvam Saaras v4 (Default)",
                    provider_type="stt",
                    provider_name="sarvam",
                    model_name="saaras:v4",
                    voice_name=None,
                    configuration={"language": "auto", "mode": "codemix", "endpointing": "vad"},
                    encrypted_credentials="",
                    credential_hint="",
                    is_default=True,
                    is_active=True,
                ),
                ProviderProfile(
                    name="Sarvam Bulbul v4 Flash — Aparna",
                    provider_type="tts",
                    provider_name="sarvam",
                    model_name="bulbul:v4-flash",
                    voice_name="aparna_hi_customer",
                    configuration={"language_mode": "auto", "pace": 1.0},
                    encrypted_credentials="",
                    credential_hint="",
                    is_default=True,
                    is_active=True,
                ),
                ProviderProfile(
                    name="Telephony Placeholder (Unconnected)",
                    provider_type="telephony",
                    provider_name="exotel",
                    model_name="voice-bot-ws-v1",
                    voice_name=None,
                    configuration={"integrated": False, "note": "Phase 5 integration pending"},
                    encrypted_credentials="",
                    credential_hint="",
                    is_default=True,
                    is_active=False,
                ),
            ]
        )

    # Seed default budget if none exist
    existing_budget = await session.scalar(select(PlatformBudget).limit(1))
    if existing_budget is None:
        session.add(
            PlatformBudget(
                budget_name="Monthly AI Calling Budget (INR)",
                allocated_amount_inr=Decimal("25000.00"),
                is_active=True,
            )
        )

    # Seed default platform settings if missing
    existing_setting = await session.scalar(
        select(PlatformSetting).where(PlatformSetting.setting_key == "general")
    )
    if existing_setting is None:
        session.add(
            PlatformSetting(
                setting_key="general",
                setting_value={
                    "organization": "College Vidya",
                    "platform_name": "College Vidya AI Voice Calling Platform",
                    "default_language": "auto",
                    "default_timezone": "Asia/Kolkata",
                    "default_max_attempts": 3,
                    "default_retry_interval_minutes": 60,
                    "calling_window_start": "09:30",
                    "calling_window_end": "20:00",
                    "concurrency_status": "not_configured",
                },
            )
        )

    await session.commit()
    return synced
