from __future__ import annotations

import io
from datetime import datetime, timezone
from decimal import Decimal
from uuid import UUID

import pytest
from httpx import AsyncClient
from openpyxl import Workbook

from app.models.entities import Call, PlatformBudget, UsageRecord


@pytest.mark.asyncio
async def test_health_endpoints_report_db_and_redis(api_client: AsyncClient) -> None:
    for path in ("/health", "/api/v1/health"):
        resp = await api_client.get(path)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["database"]["status"] == "healthy"
        assert body["redis"]["status"] == "healthy"


@pytest.mark.asyncio
async def test_agent_discovery_loads_four_production_agents_only(
    api_client: AsyncClient,
) -> None:
    resp = await api_client.get("/api/v1/agents")
    assert resp.status_code == 200
    items = resp.json()["items"]
    keys = {item["agent_key"] for item in items}
    assert {
        "sara_post_admission",
        "btech_qualification",
        "pre_admission",
        "sara_creator_club",
    }.issubset(keys)
    assert "my_test_agent" not in keys
    assert "_template" not in keys

    cfg = await api_client.get("/api/v1/agents/sara_post_admission/configuration")
    assert cfg.status_code == 200
    assert cfg.json()["agent_key"] == "sara_post_admission"

    missing = await api_client.get("/api/v1/agents/non_existent_agent")
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_provider_crud_encrypts_and_masks_credentials(
    api_client: AsyncClient,
) -> None:
    secret_key = "AIzaTestDummySecretKey987654321"
    create_resp = await api_client.post(
        "/api/v1/providers",
        json={
            "name": "Test Gemini Profile",
            "provider_type": "llm",
            "provider_name": "gemini",
            "model_name": "gemini-3.5-flash-lite",
            "api_key": secret_key,
            "is_default": False,
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["has_credentials"] is True
    assert secret_key not in str(created)
    assert created["masked_credential"].startswith("AIza")

    # Simulated connection check
    test_resp = await api_client.post(f"/api/v1/providers/{created['id']}/test")
    assert test_resp.status_code == 200
    assert test_resp.json()["simulated"] is True
    assert test_resp.json()["ok"] is True

    # Set default & update
    def_resp = await api_client.post(f"/api/v1/providers/{created['id']}/set-default")
    assert def_resp.status_code == 200
    assert def_resp.json()["is_default"] is True

    del_resp = await api_client.delete(f"/api/v1/providers/{created['id']}")
    assert del_resp.status_code == 204


@pytest.mark.asyncio
async def test_prompt_versioning_publish_and_restore(api_client: AsyncClient) -> None:
    agents_resp = await api_client.get("/api/v1/agents")
    agent_id = agents_resp.json()["items"][0]["id"]

    created = await api_client.post(
        "/api/v1/prompts",
        json={
            "agent_id": agent_id,
            "prompt_name": "Test Versioning Prompt",
            "prompt_category": "Conversation Prompt",
            "prompt_content": "Version 1 base prompt text",
            "publish_immediately": True,
        },
    )
    assert created.status_code == 201
    prompt_id = created.json()["id"]

    draft = await api_client.put(
        f"/api/v1/prompts/{prompt_id}",
        json={
            "prompt_content": "Version 2 draft text",
            "change_note": "Draft update",
        },
    )
    assert draft.status_code == 200
    assert draft.json()["current_version"] == 2
    assert draft.json()["latest_status"] == "draft"

    pub = await api_client.post(
        f"/api/v1/prompts/{prompt_id}/publish",
        json={
            "prompt_content": "Version 3 published text",
            "change_note": "Promoted v3",
        },
    )
    assert pub.status_code == 200
    assert pub.json()["current_version"] == 3
    assert pub.json()["latest_status"] == "published"

    versions = await api_client.get(f"/api/v1/prompts/{prompt_id}/versions")
    assert versions.status_code == 200
    ver_list = versions.json()
    v1_id = next(v["id"] for v in ver_list if v["version_number"] == 1)

    restored = await api_client.post(f"/api/v1/prompts/{prompt_id}/restore/{v1_id}")
    assert restored.status_code == 200
    # Restoring creates v4 without mutating v1 or v3!
    assert restored.json()["current_version"] == 4
    assert restored.json()["latest_content"] == "Version 1 base prompt text"


@pytest.mark.asyncio
async def test_student_crud_and_csv_xlsx_imports(api_client: AsyncClient) -> None:
    s1 = await api_client.post(
        "/api/v1/students",
        json={
            "student_name": "Aarav Test",
            "phone_number": "9876543210",
            "email": "aarav.test@example.invalid",
            "course": "Online MBA",
        },
    )
    assert s1.status_code == 201
    assert s1.json()["phone_last4"] == "3210"

    # Duplicate normalized phone rejected cleanly
    dup = await api_client.post(
        "/api/v1/students",
        json={"student_name": "Duplicate Phone", "phone_number": "+91-9876543210"},
    )
    assert dup.status_code == 409

    # Partial CSV import with valid, duplicate, and invalid rows
    csv_bytes = (
        "student_name,phone_number,course_name\n"
        "Vikram CSV,+91-9811112222,Online B.Tech\n"
        "Dup CSV,9876543210,Online MBA\n"
        "Bad Phone,12345,Online BBA\n"
    ).encode("utf-8")
    csv_resp = await api_client.post(
        "/api/v1/students/import",
        files={"file": ("leads.csv", csv_bytes, "text/csv")},
        data={"column_mapping": "{}"},
    )
    assert csv_resp.status_code == 200
    stats = csv_resp.json()
    assert stats["inserted"] == 1
    assert stats["duplicate"] == 1
    assert stats["invalid"] == 1
    assert stats["skipped"] == 2

    # Real XLSX import via openpyxl
    wb = Workbook()
    ws = wb.active
    ws.append(["student_name", "phone_number", "course_name"])
    ws.append(["Meera XLSX", "9822223333", "Online MCA"])
    buf = io.BytesIO()
    wb.save(buf)
    xlsx_resp = await api_client.post(
        "/api/v1/students/import",
        files={
            "file": (
                "leads.xlsx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
        data={"column_mapping": "{}"},
    )
    assert xlsx_resp.status_code == 200
    assert xlsx_resp.json()["inserted"] == 1


@pytest.mark.asyncio
async def test_campaign_creation_immutable_snapshot_and_lifecycle(
    api_client: AsyncClient,
) -> None:
    agents = (await api_client.get("/api/v1/agents")).json()["items"]
    agent = next(a for a in agents if a["agent_key"] == "btech_qualification")

    provs = (await api_client.get("/api/v1/providers")).json()["items"]
    llm_p = next(p for p in provs if p["provider_type"] == "llm")
    stt_p = next(p for p in provs if p["provider_type"] == "stt")
    tts_p = next(p for p in provs if p["provider_type"] == "tts")

    prompts = (await api_client.get(f"/api/v1/prompts?agent_id={agent['id']}")).json()["items"]
    prompt = prompts[0]

    stu = (
        await api_client.post(
            "/api/v1/students",
            json={"student_name": "Campaign Student", "phone_number": "9833334444"},
        )
    ).json()

    camp_resp = await api_client.post(
        "/api/v1/campaigns",
        json={
            "campaign_name": "Immutable Snapshot Test Campaign",
            "description": "Verifying snapshot isolation",
            "agent_id": agent["id"],
            "student_ids": [stu["id"]],
            "llm_profile_id": llm_p["id"],
            "stt_profile_id": stt_p["id"],
            "tts_profile_id": tts_p["id"],
            "prompt_id": prompt["id"],
        },
    )
    assert camp_resp.status_code == 201
    camp = camp_resp.json()
    camp_id = camp["id"]
    orig_model = camp["snapshot"]["provider_configuration_snapshot"]["llm"]["model_name"]
    orig_prompt = camp["snapshot"]["prompt_configuration_snapshot"]["prompt_content"]

    # Mutate global LLM profile AND global prompt AFTER campaign creation
    await api_client.put(
        f"/api/v1/providers/{llm_p['id']}",
        json={"model_name": "changed-global-model-later"},
    )
    await api_client.post(
        f"/api/v1/prompts/{prompt['id']}/publish",
        json={"prompt_content": "COMPLETELY CHANGED GLOBAL PROMPT"},
    )

    # Snapshot MUST remain untouched and secret-free
    snap = (await api_client.get(f"/api/v1/campaigns/{camp_id}/snapshot")).json()
    assert snap["provider_configuration_snapshot"]["llm"]["model_name"] == orig_model
    assert snap["prompt_configuration_snapshot"]["prompt_content"] == orig_prompt
    assert "encrypted_credentials" not in str(snap)

    # Lifecycle state transitions: queued -> paused -> queued -> stopped
    assert (await api_client.post(f"/api/v1/campaigns/{camp_id}/pause")).json()["status"] == "paused"
    assert (await api_client.post(f"/api/v1/campaigns/{camp_id}/resume")).json()["status"] == "queued"
    assert (await api_client.post(f"/api/v1/campaigns/{camp_id}/stop")).json()["status"] == "stopped"

    # Cannot resume a stopped campaign
    invalid_resume = await api_client.post(f"/api/v1/campaigns/{camp_id}/resume")
    assert invalid_resume.status_code == 409


@pytest.mark.asyncio
async def test_billing_inr_summary_and_settings_endpoints(
    api_client: AsyncClient,
) -> None:
    # Insert a usage record directly via test DB session to verify INR aggregation
    from app.api.deps import get_db_manager

    app = api_client._transport.app  # type: ignore[attr-defined]
    async with app.state.db_manager.session_factory() as session:
        session.add(
            UsageRecord(
                service_type="stt",
                usage_quantity=Decimal("10.0"),
                usage_unit="minutes",
                estimated_cost_inr=Decimal("12.50"),
                usage_timestamp=datetime.now(timezone.utc),
            )
        )
        await session.commit()

    summary = (await api_client.get("/api/v1/billing/summary")).json()
    assert summary["currency"] == "INR"
    assert summary["allocated_budget_inr"] == 25000.0
    assert summary["estimated_expenditure_inr"] == 12.5
    assert summary["invoiced_expenditure_inr"] is None
    assert summary["remaining_allocated_budget_inr"] == 24987.5
    assert summary["wallet_balance_status"] == "unavailable_not_connected"

    prov_bal = (await api_client.get("/api/v1/billing/providers")).json()
    assert all(p["wallet_status"] == "unavailable_not_connected" for p in prov_bal)
    assert all(p["actual_wallet_balance_inr"] is None for p in prov_bal)

    settings_get = await api_client.get("/api/v1/settings")
    assert settings_get.status_code == 200
    assert settings_get.json()["concurrency_status"] == "not_configured"

    settings_put = await api_client.put(
        "/api/v1/settings",
        json={
            "organization": "College Vidya",
            "platform_name": "College Vidya Voice Ops",
            "default_language": "hi-IN",
            "default_timezone": "Asia/Kolkata",
            "default_max_attempts": 4,
            "default_retry_interval_minutes": 30,
            "calling_window_start": "10:00",
            "calling_window_end": "19:30",
            "concurrency_status": "not_configured",
        },
    )
    assert settings_put.status_code == 200
    assert settings_put.json()["default_max_attempts"] == 4


@pytest.mark.asyncio
async def test_calls_empty_and_oversized_import_rejected(
    api_client: AsyncClient,
) -> None:
    calls_resp = await api_client.get("/api/v1/calls")
    assert calls_resp.status_code == 200
    assert calls_resp.json()["total"] == 0

    missing_call = await api_client.get("/api/v1/calls/00000000-0000-0000-0000-000000000099")
    assert missing_call.status_code == 404

    oversized_bytes = b"a" * (200 * 1024)
    too_big = await api_client.post(
        "/api/v1/students/import",
        files={"file": ("big.csv", oversized_bytes, "text/csv")},
    )
    assert too_big.status_code == 413

    bad_ext = await api_client.post(
        "/api/v1/students/import",
        files={"file": ("script.exe", b"mz", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400
