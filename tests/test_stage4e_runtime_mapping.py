"""Stage 4E runtime compatibility and PII/URL TTS-blocking tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from engine.generic_role_adapter import GenericRoleAdapter
from workflows.models import StudentContext


def test_generic_role_adapter_blocks_telegram_invite_link_in_tts_even_after_verification() -> None:
    adapter = GenericRoleAdapter(
        context_data={
            "student_name": "Vikram Patel",
            "diploma_completed": True,
            "specialization": "Mechanical",
            "work_experience_years": 2,
            "telegram_invite_link": "https://t.me/+secret_diploma_group_999",
        },
        context_fields=(
            "student_name",
            "diploma_completed",
            "specialization",
            "work_experience_years",
            "telegram_invite_link",
        ),
        close_on=("wrong_person",),
        require_identity_verification=True,
    )
    # Confirm identity first
    adapter.prepare_turn("Haan main Vikram Patel bol raha hoon")
    assert adapter.identity_verified is True

    # Even after verification, any LLM output trying to speak the Telegram URL or secret token is blocked
    res_url = adapter.evaluate_output(
        "Aap yeh link join kar sakte hain https://t.me/+secret_diploma_group_999 thank you."
    )
    assert "https://t.me" not in res_url.text
    assert "+secret_diploma_group_999" not in res_url.text

    res_pure_url = adapter.evaluate_output("https://t.me/+secret_diploma_group_999")
    assert res_pure_url.blocked is True
    assert "secret_diploma_group_999" not in res_pure_url.text


def test_stage4e_runtime_student_dict_preserves_student_context_without_hardcoded_verification() -> None:
    backend_dir = str(Path(__file__).resolve().parents[1] / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    from app.services.agent_schemas import build_runtime_student_dict

    runtime_dict = build_runtime_student_dict(
        student_id="stu-4e-1",
        student_name="Aarav Sharma",
        phone_number="+91-9876543210",
        email="aarav@example.com",
        course=None,
        university=None,
        qualification=None,
        additional_data={"documents_status_known": True, "diploma_specialization": "Finance"},
        agent_key="sara_post_admission",
        profile_data={
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
            "assigned_mentor_name": "Rohan Verma",
            "mentor_is_verified": False,
            "creator_club_eligible": None,
        },
    )
    ctx = StudentContext.from_dict(runtime_dict)
    assert ctx.university_name == "Amity University Online"
    assert ctx.program_name == "Online MBA"
    assert ctx.specialization == "Finance"
    assert ctx.documents_known is True
    assert ctx.mentor is not None
    assert ctx.mentor.name == "Rohan Verma"
    assert ctx.mentor.is_verified is False
    assert ctx.mentor.has_verified_identity is False
    assert ctx.creator_club is not None
    assert ctx.creator_club.eligible is None


def test_backend_migration_0004_file_exists_and_depends_on_0003() -> None:
    mig_path = (
        Path(__file__).resolve().parents[1]
        / "backend"
        / "migrations"
        / "versions"
        / "20261226_0004_agent_student_profiles.py"
    )
    text = mig_path.read_text(encoding="utf-8")
    assert 'revision = "20261226_0004"' in text
    assert 'down_revision = "20261226_0003"' in text
    assert "student_agent_profiles" in text
    assert "DROP TABLE" not in text.upper() or "downgrade" in text
