"""Stage 4B.1 backend tests: accurate cost_status, NULL unknown costs, and billing disclosures."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from uuid import UUID

import pytest
from httpx import AsyncClient
from sqlalchemy import text

from app.models.entities import Call, UsageRecord
from app.services.usage_persistence import persist_stt_usage_record


@pytest.mark.asyncio
async def test_cost_status_unknown_known_zero_and_calculated_aggregation(
    api_client: AsyncClient,
) -> None:
    """Verify NULL unknown costs, 0 known_zero costs, exclusion from totals, and budget disclosures."""
    app = api_client._transport.app  # type: ignore[attr-defined]
    agents = (await api_client.get("/api/v1/agents")).json()["items"]
    agent_id = UUID(agents[0]["id"])
    provs = (await api_client.get("/api/v1/providers")).json()["items"]
    stt_prof = next(p for p in provs if p["provider_type"] == "stt")
    llm_prof = next(p for p in provs if p["provider_type"] == "llm")

    async with app.state.db_manager.session_factory() as db:
        c_unk = Call(agent_id=agent_id, call_status="completed")
        c_zero = Call(agent_id=agent_id, call_status="failed")
        c_calc = Call(agent_id=agent_id, call_status="completed")
        db.add_all([c_unk, c_zero, c_calc])
        await db.commit()
        for c in (c_unk, c_zero, c_calc):
            await db.refresh(c)

        # 1. Unknown cost (no pricing configured) -> stored as SQL NULL, NOT 0
        rec_unk = await persist_stt_usage_record(
            db,
            call_id=c_unk.id,
            provider_profile_id=stt_prof["id"],
            stt_usage={
                "session_id": "s-4b1-unk",
                "provider_name": "sarvam",
                "model_name": "saaras:v4",
                "audio_duration_seconds": 15.0,
                "audio_duration_available": True,
            },
        )
        assert rec_unk.cost_status == "unknown"
        assert rec_unk.estimated_cost_inr is None

        # Verify raw DB column is NULL (not 0)
        raw_val = (
            await db.execute(
                text("SELECT estimated_cost_inr FROM usage_records WHERE id = :id"),
                {"id": rec_unk.id.hex},
            )
        ).scalar()
        assert raw_val is None

        # 2. Known-zero cost (explicit verified ₹0) -> stored cleanly as Decimal("0")
        rec_zero = await persist_stt_usage_record(
            db,
            call_id=c_zero.id,
            provider_profile_id=stt_prof["id"],
            stt_usage={
                "session_id": "s-4b1-zero",
                "provider_name": "sarvam",
                "model_name": "saaras:v4",
                "cost_status": "known_zero",
            },
        )
        assert rec_zero.cost_status == "known_zero"
        assert rec_zero.estimated_cost_inr == Decimal("0")

        # 3. Calculated cost (explicit valid rate applied) -> stored as calculated amount
        rec_calc = await persist_stt_usage_record(
            db,
            call_id=c_calc.id,
            provider_profile_id=stt_prof["id"],
            stt_usage={
                "session_id": "s-4b1-calc",
                "provider_name": "sarvam",
                "model_name": "saaras:v4",
                "audio_duration_seconds": 60.0,
                "audio_duration_available": True,
                "rate_per_minute_inr": 1.50,
            },
        )
        assert rec_calc.cost_status == "calculated"
        assert rec_calc.estimated_cost_inr == Decimal("1.5000")

        # 4. Also add a direct calculated LLM row to verify multi-service sum + legacy historical unknown row
        db.add(
            UsageRecord(
                provider_profile_id=UUID(llm_prof["id"]),
                service_type="llm",
                provider_name="gemini",
                model_name="gemini-3.5-flash-lite",
                usage_quantity=Decimal("1000"),
                usage_unit="tokens",
                cost_status="calculated",
                estimated_cost_inr=Decimal("10.0000"),
                usage_timestamp=datetime.now(timezone.utc),
            )
        )
        # Historical unknown record (explicitly unknown, cost NULL)
        db.add(
            UsageRecord(
                provider_profile_id=UUID(llm_prof["id"]),
                service_type="llm",
                provider_name="gemini",
                model_name="gemini-legacy",
                usage_quantity=Decimal("500"),
                usage_unit="tokens",
                cost_status="unknown",
                estimated_cost_inr=None,
                usage_timestamp=datetime.now(timezone.utc),
            )
        )
        await db.commit()

    # Check /api/v1/billing/summary
    summary = (await api_client.get("/api/v1/billing/summary")).json()
    assert summary["estimated_expenditure_inr"] == 11.5  # ONLY 1.5 + 10.0; unknown excluded!
    assert summary["by_service_type_inr"]["stt"] == 1.5
    assert summary["by_service_type_inr"]["llm"] == 10.0
    assert summary["remaining_allocated_budget_inr"] == 24988.5  # 25000 - 11.5
    assert summary["unpriced_usage_count"] == 2  # rec_unk + legacy unknown llm row
    assert summary["unpriced_by_service_type"]["stt"] == 1
    assert summary["unpriced_by_service_type"]["llm"] == 1
    assert summary["remaining_budget_is_reliable"] is False
    assert "unknown cost" in (summary["budget_reliability_note"] or "").lower()

    # Check /api/v1/billing/providers
    providers = (await api_client.get("/api/v1/billing/providers")).json()
    stt_bal = next(p for p in providers if p["provider_profile_id"] == stt_prof["id"])
    assert stt_bal["estimated_cost_inr"] == 1.5
    assert stt_bal["unpriced_usage_count"] == 1
    assert stt_bal["known_zero_usage_count"] == 1
    assert stt_bal["calculated_usage_count"] == 1

    # Check /api/v1/billing/usage serialization distinguishes unknown(None), known_zero(0.0), calculated(1.5)
    usage_items = (await api_client.get("/api/v1/billing/usage")).json()["items"]
    by_unit_or_status = {(item["cost_status"], item["estimated_cost_inr"]) for item in usage_items}
    assert ("unknown", None) in by_unit_or_status
    assert ("known_zero", 0.0) in by_unit_or_status
    assert ("calculated", 1.5) in by_unit_or_status
    assert ("calculated", 10.0) in by_unit_or_status


@pytest.mark.asyncio
async def test_orm_preserves_zero_cost_as_unknown_unless_explicitly_known_zero(
    api_client: AsyncClient,
) -> None:
    """Passing omitted cost_status with zero/None never marks usage as known_zero."""
    app = api_client._transport.app  # type: ignore[attr-defined]
    async with app.state.db_manager.session_factory() as db:
        ambiguous_zero = UsageRecord(
            service_type="tts",
            usage_quantity=Decimal("100"),
            usage_unit="characters",
            estimated_cost_inr=Decimal("0"),
            usage_timestamp=datetime.now(timezone.utc),
        )
        db.add(ambiguous_zero)
        await db.commit()
        await db.refresh(ambiguous_zero)
        assert ambiguous_zero.cost_status == "unknown"
        assert ambiguous_zero.estimated_cost_inr is None
