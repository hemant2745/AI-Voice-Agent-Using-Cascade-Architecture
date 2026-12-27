"""Stage 4E backend tests: agent schemas, multi-profile storage, campaign validation, imports, and 10 mandatory corrections."""

from __future__ import annotations

import io

import pytest
from httpx import AsyncClient
from openpyxl import Workbook

from app.services.agent_schemas import (
    build_runtime_student_dict,
    get_agent_student_schema,
)


async def _seed_providers_and_prompt(api_client: AsyncClient, agent_id: str) -> tuple[str, str, str, str]:
    llm_prof = (
        await api_client.post(
            "/api/v1/providers",
            json={
                "name": "4E Gemini",
                "provider_type": "llm",
                "provider_name": "gemini",
                "model_name": "gemini-3.5-flash-lite",
                "api_key": "test-llm-key-4e-1234",
            },
        )
    ).json()["id"]
    stt_prof = (
        await api_client.post(
            "/api/v1/providers",
            json={
                "name": "4E Sarvam STT",
                "provider_type": "stt",
                "provider_name": "sarvam",
                "model_name": "saaras:v4",
                "api_key": "test-stt-key-4e-1234",
            },
        )
    ).json()["id"]
    tts_prof = (
        await api_client.post(
            "/api/v1/providers",
            json={
                "name": "4E Sarvam TTS",
                "provider_type": "tts",
                "provider_name": "sarvam",
                "model_name": "bulbul:v4-flash",
                "voice_name": "aparna_hi_customer",
                "api_key": "test-tts-key-4e-1234",
            },
        )
    ).json()["id"]
    prompt = (
        await api_client.post(
            "/api/v1/prompts",
            json={
                "agent_id": agent_id,
                "prompt_name": "Stage 4E Prompt",
                "prompt_category": "System Prompt",
                "prompt_content": "Namaste {{student_name}}, College Vidya mein aapka swagat hai.",
                "publish_immediately": True,
            },
        )
    ).json()["id"]
    return llm_prof, stt_prof, tts_prof, prompt


@pytest.mark.asyncio
async def test_agent_schema_endpoints_and_mandatory_corrections(api_client: AsyncClient) -> None:
    resp = await api_client.get("/api/v1/agents/schemas")
    assert resp.status_code == 200
    schemas = {item["agent_key"]: item for item in resp.json()}
    assert {
        "sara_post_admission",
        "btech_qualification",
        "pre_admission",
        "sara_creator_club",
    }.issubset(schemas.keys())

    # 1. Post-admission required fields & canonical normalization
    pa = schemas["sara_post_admission"]
    assert set(["student_name", "phone_number", "university_name", "program_name", "assigned_mentor_name"]).issubset(
        set(pa["required_fields"])
    )
    pa_fields = {f["key"]: f for f in pa["fields"]}
    assert "specialization" in pa_fields
    assert "diploma_specialization" not in pa_fields
    assert "documents_known" in pa_fields
    assert "documents_status_known" not in pa_fields
    assert pa_fields["mentor_is_verified"]["default_value"] is False
    assert pa_fields["creator_club_eligible"]["default_value"] is None
    assert pa_fields["university_name"]["field_type"] == "university_selector"
    assert pa_fields["program_name"]["field_type"] == "course_selector"

    # 2. B.Tech sensitive URL & canonical specialization
    bt = schemas["btech_qualification"]
    bt_fields = {f["key"]: f for f in bt["fields"]}
    assert "specialization" in bt_fields
    assert "diploma_specialization" not in bt_fields
    assert bt_fields["telegram_invite_link"]["sensitive"] is True
    assert bt_fields["telegram_invite_link"]["never_speak_tts"] is True

    # 3. Pre-admission requires course_name
    pre = schemas["pre_admission"]
    assert "course_name" in pre["required_fields"]

    # 4. Creator Club eligibility MUST default to None (unknown), NEVER True
    cc = schemas["sara_creator_club"]
    cc_fields = {f["key"]: f for f in cc["fields"]}
    assert cc_fields["creator_club_eligible"]["default_value"] is None
    assert cc_fields["creator_club_eligible"]["nullable"] is True


@pytest.mark.asyncio
async def test_multi_agent_profiles_aliases_and_runtime_mapping(api_client: AsyncClient) -> None:
    # Create student with B.Tech profile using legacy alias `diploma_specialization`
    create_btech = await api_client.post(
        "/api/v1/students",
        json={
            "student_name": "Vikram Alias",
            "phone_number": "9811002233",
            "agent_key": "btech_qualification",
            "agent_data": {
                "diploma_completed": True,
                "diploma_specialization": "Mechanical",
                "currently_working": True,
                "work_experience_years": 2.5,
                "telegram_invite_link": "https://t.me/+private_group_abc",
            },
        },
    )
    assert create_btech.status_code == 201
    stu = create_btech.json()
    btech_prof = stu["agent_profiles"]["btech_qualification"]
    assert btech_prof["profile_data"]["specialization"] == "Mechanical"
    assert "diploma_specialization" not in btech_prof["profile_data"]
    assert btech_prof["profile_data"]["work_experience_years"] == 2.5

    # Now add independent Post-Admission profile on the SAME student without clobbering B.Tech
    up_pa = await api_client.put(
        f"/api/v1/students/{stu['id']}/agent-profiles/sara_post_admission",
        json={
            "strict_required": True,
            "profile_data": {
                "university_name": "Amity University Online",
                "program_name": "Online MBA",
                "assigned_mentor_name": "Rohan Verma",
                "documents_status_known": True,
                "pending_documents": ["10th Marksheet", "DEB ID / ABC ID"],
            },
        },
    )
    assert up_pa.status_code == 200
    pa_data = up_pa.json()
    assert pa_data["is_complete"] is True
    assert pa_data["profile_data"]["documents_known"] is True
    assert "documents_status_known" not in pa_data["profile_data"]
    # Mandatory Correction #2: mentor_is_verified NEVER hardcoded True!
    assert pa_data["profile_data"]["mentor_is_verified"] is False
    # Mandatory Correction #1: creator_club_eligible stays None!
    assert pa_data["profile_data"]["creator_club_eligible"] is None

    # Fetch full student -> verify BOTH independent profiles coexist cleanly
    fetched = (await api_client.get(f"/api/v1/students/{stu['id']}")).json()
    assert "btech_qualification" in fetched["agent_profiles"]
    assert "sara_post_admission" in fetched["agent_profiles"]
    assert fetched["agent_profiles"]["btech_qualification"]["profile_data"]["specialization"] == "Mechanical"
    assert fetched["agent_profiles"]["sara_post_admission"]["profile_data"]["assigned_mentor_name"] == "Rohan Verma"

    # Verify runtime mapping respects mentor_is_verified=False and creator_club.eligible=None
    rt_pa = build_runtime_student_dict(
        student_id=stu["id"],
        student_name=stu["student_name"],
        phone_number="+91-9811002233",
        email=None,
        course=fetched["course"],
        university=fetched["university"],
        qualification=fetched["qualification"],
        additional_data={},
        agent_key="sara_post_admission",
        profile_data=fetched["agent_profiles"]["sara_post_admission"]["profile_data"],
    )
    assert rt_pa["mentor"]["name"] == "Rohan Verma"
    assert rt_pa["mentor"]["is_verified"] is False
    assert rt_pa["documents_known"] is True
    assert rt_pa["documents"] == [
        {"name": "10th Marksheet", "status": "pending"},
        {"name": "DEB ID / ABC ID", "status": "pending"},
    ]
    assert rt_pa["creator_club"]["eligible"] is None


@pytest.mark.asyncio
async def test_campaign_validation_blocks_incomplete_students_and_freezes_schema(
    api_client: AsyncClient,
) -> None:
    agents = {a["agent_key"]: a for a in (await api_client.get("/api/v1/agents")).json()["items"]}
    pa_agent = agents["sara_post_admission"]
    llm_id, stt_id, tts_id, prompt_id = await _seed_providers_and_prompt(api_client, pa_agent["id"])

    # Student missing mentor / university / program for sara_post_admission
    incomplete_stu = (
        await api_client.post(
            "/api/v1/students",
            json={"student_name": "Incomplete Lead", "phone_number": "9822001122"},
        )
    ).json()

    val_resp = await api_client.post(
        "/api/v1/campaigns/validate-students",
        json={"agent_id": pa_agent["id"], "student_ids": [incomplete_stu["id"]]},
    )
    assert val_resp.status_code == 200
    val_body = val_resp.json()
    assert val_body["all_valid"] is False
    assert val_body["invalid_count"] == 1
    assert set(val_body["results"][0]["missing_required_fields"]) == {
        "university_name",
        "program_name",
        "assigned_mentor_name",
    }

    # Authoritative backend rejects campaign creation cleanly with HTTP 422
    rejected = await api_client.post(
        "/api/v1/campaigns",
        json={
            "campaign_name": "Blocked Unvalidated PA Campaign",
            "agent_id": pa_agent["id"],
            "student_ids": [incomplete_stu["id"]],
            "llm_profile_id": llm_id,
            "stt_profile_id": stt_id,
            "tts_profile_id": tts_id,
            "prompt_id": prompt_id,
        },
    )
    assert rejected.status_code == 422
    detail = rejected.json()["detail"]
    assert detail["agent_key"] == "sara_post_admission"
    assert len(detail["invalid_students"]) == 1

    # Remediate only the Post-Admission profile -> validation passes & campaign succeeds
    fix_resp = await api_client.put(
        f"/api/v1/students/{incomplete_stu['id']}/agent-profiles/sara_post_admission",
        json={
            "strict_required": True,
            "profile_data": {
                "university_name": "Jain University Online",
                "program_name": "Online MBA",
                "assigned_mentor_name": "Sneha Iyer",
                "mentor_is_verified": True,
            },
        },
    )
    assert fix_resp.status_code == 200

    created = await api_client.post(
        "/api/v1/campaigns",
        json={
            "campaign_name": "Validated PA Campaign",
            "agent_id": pa_agent["id"],
            "student_ids": [incomplete_stu["id"]],
            "llm_profile_id": llm_id,
            "stt_profile_id": stt_id,
            "tts_profile_id": tts_id,
            "prompt_id": prompt_id,
        },
    )
    assert created.status_code == 201
    camp = created.json()
    frozen_settings = camp["snapshot"]["campaign_settings_snapshot"]
    assert frozen_settings["student_field_schema_version"] == "4e.1"
    assert frozen_settings["student_field_schema_snapshot"]["agent_key"] == "sara_post_admission"

    frozen_schema_resp = await api_client.get(f"/api/v1/campaigns/{camp['id']}/schema")
    assert frozen_schema_resp.status_code == 200
    assert frozen_schema_resp.json()["agent_key"] == "sara_post_admission"


@pytest.mark.asyncio
async def test_agent_aware_csv_and_xlsx_preview_and_import(api_client: AsyncClient) -> None:
    # Preview CSV for sara_post_admission with custom headers needing auto-mapping
    csv_payload = (
        "Full Name,Mobile,University,Course,Mentor Name,mentor_is_verified\n"
        "Meera Rao,+91-9833001122,Amity University Online,Online MBA,Karan Mehta,true\n"
        "Missing Mentor,+91-9833001133,Amity University Online,Online MBA,,false\n"
        "Meera Dup,+91-9833001122,Amity University Online,Online MBA,Karan Mehta,false\n"
    ).encode("utf-8")

    preview_resp = await api_client.post(
        "/api/v1/students/import/preview",
        files={"file": ("pa_leads.csv", csv_payload, "text/csv")},
        data={"agent_key": "sara_post_admission", "column_mapping": "{}"},
    )
    assert preview_resp.status_code == 200
    prev = preview_resp.json()
    assert prev["suggested_mapping"]["student_name"] == "Full Name"
    assert prev["suggested_mapping"]["phone_number"] == "Mobile"
    assert prev["suggested_mapping"]["assigned_mentor_name"] == "Mentor Name"
    assert prev["valid_rows"] == 1
    assert prev["invalid_rows"] == 1
    assert prev["duplicate_rows"] == 1

    # Import CSV with explicit agent_key
    imp_resp = await api_client.post(
        "/api/v1/students/import",
        files={"file": ("pa_leads.csv", csv_payload, "text/csv")},
        data={"agent_key": "sara_post_admission", "column_mapping": "{}"},
    )
    assert imp_resp.status_code == 200
    imp = imp_resp.json()
    assert imp["inserted"] == 1
    assert imp["invalid"] == 1
    assert imp["duplicate"] == 1

    meera_id = imp["inserted_student_ids"][0]
    meera = (await api_client.get(f"/api/v1/students/{meera_id}")).json()
    pa_prof = meera["agent_profiles"]["sara_post_admission"]["profile_data"]
    assert pa_prof["assigned_mentor_name"] == "Karan Mehta"
    assert pa_prof["mentor_is_verified"] is True

    # Import XLSX for btech_qualification using alias header `diploma_specialization`
    wb = Workbook()
    ws = wb.active
    ws.append(
        [
            "student_name",
            "phone_number",
            "diploma_completed",
            "diploma_specialization",
            "currently_working",
            "work_experience_years",
        ]
    )
    ws.append(["Rakesh Diploma", "9844001122", "yes", "Electrical", "yes", 3])
    buf = io.BytesIO()
    wb.save(buf)

    xlsx_resp = await api_client.post(
        "/api/v1/students/import",
        files={
            "file": (
                "btech.xlsx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
        data={"agent_key": "btech_qualification", "column_mapping": "{}"},
    )
    assert xlsx_resp.status_code == 200
    x_json = xlsx_resp.json()
    assert x_json["inserted"] == 1
    rakesh = (await api_client.get(f"/api/v1/students/{x_json['inserted_student_ids'][0]}")).json()
    bt_prof = rakesh["agent_profiles"]["btech_qualification"]["profile_data"]
    assert bt_prof["specialization"] == "Electrical"
    assert bt_prof["work_experience_years"] == 3


def test_default_fallback_schema_for_future_agent() -> None:
    dyn = get_agent_student_schema(
        "future_custom_agent",
        display_name="Sara — Future Agent",
        metadata={"context_fields": ["student_name", "custom_program", "invite_link"]},
    )
    fields = dyn.field_map
    assert "custom_program" in fields
    assert fields["invite_link"].never_speak_tts is True


@pytest.mark.asyncio
async def test_campaign_snapshot_immutability_and_runtime_student_context(
    api_client: AsyncClient,
) -> None:
    import sys
    from pathlib import Path
    from uuid import UUID

    from app.services.snapshot_context import resolve_campaign_runtime_bundle

    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from workflows.models import StudentContext

    app = api_client._transport.app  # type: ignore[attr-defined]
    agents = {a["agent_key"]: a for a in (await api_client.get("/api/v1/agents")).json()["items"]}
    pa_agent = agents["sara_post_admission"]
    llm_id, stt_id, tts_id, prompt_id = await _seed_providers_and_prompt(api_client, pa_agent["id"])

    stu = (
        await api_client.post(
            "/api/v1/students",
            json={
                "student_name": "Ananya Snapshot",
                "phone_number": "9855001122",
                "agent_key": "sara_post_admission",
                "agent_data": {
                    "university_name": "Amity University Online",
                    "program_name": "Online MBA",
                    "assigned_mentor_name": "Rohan Verma",
                    "mentor_is_verified": False,
                    "email": "ananya.snap@example.com",
                },
            },
        )
    ).json()

    created_camp = await api_client.post(
        "/api/v1/campaigns",
        json={
            "campaign_name": "Snapshot Immutability 4E",
            "agent_id": pa_agent["id"],
            "student_ids": [stu["id"]],
            "llm_profile_id": llm_id,
            "stt_profile_id": stt_id,
            "tts_profile_id": tts_id,
            "prompt_id": prompt_id,
        },
    )
    assert created_camp.status_code == 201
    camp_id = UUID(created_camp.json()["id"])

    # Mutate student profile AFTER campaign creation — must NOT affect frozen campaign snapshot
    mutated = await api_client.put(
        f"/api/v1/students/{stu['id']}/agent-profiles/sara_post_admission",
        json={
            "strict_required": True,
            "profile_data": {
                "university_name": "Manipal University Jaipur Online",
                "program_name": "Online MCA",
                "assigned_mentor_name": "Changed Mentor",
                "mentor_is_verified": True,
            },
        },
    )
    assert mutated.status_code == 200

    async with app.state.db_manager.session_factory() as db:
        bundle = await resolve_campaign_runtime_bundle(
            db,
            campaign_id=camp_id,
            encryptor=app.state.encryptor,
            student_id=UUID(stu["id"]),
        )
    assert bundle.student_data is not None
    assert bundle.campaign_settings_snapshot["student_field_schema_version"] == "4e.1"
    sc = StudentContext.from_dict(bundle.student_data)
    assert sc.university_name == "Amity University Online"
    assert sc.program_name == "Online MBA"
    assert sc.registered_email == "ananya.snap@example.com"
    assert sc.mentor is not None
    assert sc.mentor.name == "Rohan Verma"
    assert sc.mentor.is_verified is False
    assert sc.creator_club is not None
    assert sc.creator_club.eligible is None
