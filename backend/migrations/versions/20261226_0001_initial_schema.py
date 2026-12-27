"""Initial PostgreSQL schema for College Vidya AI Voice Calling Platform.

Revision ID: 20261226_0001
Revises: None
Create Date: 2026-12-26 12:55:00+00:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "20261226_0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    json_type = postgresql.JSONB(astext_type=sa.Text()).with_variant(sa.JSON(), "sqlite")

    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False, unique=True),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False, server_default="counselor"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("role IN ('admin', 'manager', 'counselor')", name="ck_users_role"),
    )
    op.create_index("ix_users_email", "users", ["email"])

    op.create_table(
        "agents",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("agent_key", sa.String(length=80), nullable=False, unique=True),
        sa.Column("display_name", sa.String(length=160), nullable=False),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
        sa.Column("agent_type", sa.String(length=32), nullable=False, server_default="generic"),
        sa.Column("source_directory", sa.String(length=255), nullable=False, server_default=""),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("metadata", json_type, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("agent_type IN ('specialized', 'generic')", name="ck_agents_type"),
    )
    op.create_index("ix_agents_key_active", "agents", ["agent_key", "is_active"])

    op.create_table(
        "provider_profiles",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("provider_type", sa.String(length=32), nullable=False),
        sa.Column("provider_name", sa.String(length=80), nullable=False),
        sa.Column("model_name", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("voice_name", sa.String(length=120), nullable=True),
        sa.Column("configuration", json_type, nullable=False),
        sa.Column("encrypted_credentials", sa.Text(), nullable=False, server_default=""),
        sa.Column("credential_hint", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("is_default", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "provider_type IN ('llm', 'stt', 'tts', 'telephony')",
            name="ck_provider_profiles_type",
        ),
    )
    op.create_index("ix_provider_profiles_type_default", "provider_profiles", ["provider_type", "is_default"])

    op.create_table(
        "prompts",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("agent_id", sa.Uuid(as_uuid=True), sa.ForeignKey("agents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("prompt_name", sa.String(length=180), nullable=False),
        sa.Column("prompt_category", sa.String(length=64), nullable=False, server_default="System Prompt"),
        sa.Column("current_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_prompts_agent_id", "prompts", ["agent_id"])

    op.create_table(
        "prompt_versions",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("prompt_id", sa.Uuid(as_uuid=True), sa.ForeignKey("prompts.id", ondelete="CASCADE"), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("prompt_content", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="draft"),
        sa.Column("change_note", sa.String(length=255), nullable=False, server_default=""),
        sa.Column("created_by", sa.String(length=120), nullable=False, server_default="system"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("prompt_id", "version_number", name="uq_prompt_version_number"),
        sa.CheckConstraint("status IN ('draft', 'published', 'archived')", name="ck_prompt_version_status"),
    )
    op.create_index("ix_prompt_versions_prompt_id", "prompt_versions", ["prompt_id"])

    op.create_table(
        "students",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("student_name", sa.String(length=160), nullable=False),
        sa.Column("phone_number", sa.String(length=32), nullable=False, unique=True),
        sa.Column("email", sa.String(length=255), nullable=True),
        sa.Column("course", sa.String(length=160), nullable=True),
        sa.Column("university", sa.String(length=180), nullable=True),
        sa.Column("qualification", sa.String(length=120), nullable=True),
        sa.Column("additional_data", json_type, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_students_name", "students", ["student_name"])
    op.create_index("ix_students_phone", "students", ["phone_number"])

    op.create_table(
        "campaigns",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("campaign_name", sa.String(length=200), nullable=False),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
        sa.Column("agent_id", sa.Uuid(as_uuid=True), sa.ForeignKey("agents.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="draft"),
        sa.Column("scheduled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_by", sa.String(length=120), nullable=False, server_default="system"),
        sa.Column("total_students", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("completed_calls", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("failed_calls", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("pending_calls", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('draft', 'scheduled', 'queued', 'running', 'paused', 'stopped', 'completed', 'failed')",
            name="ck_campaigns_status",
        ),
    )
    op.create_index("ix_campaigns_status_sched", "campaigns", ["status", "scheduled_at"])

    op.create_table(
        "campaign_students",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("campaign_id", sa.Uuid(as_uuid=True), sa.ForeignKey("campaigns.id", ondelete="CASCADE"), nullable=False),
        sa.Column("student_id", sa.Uuid(as_uuid=True), sa.ForeignKey("students.id", ondelete="CASCADE"), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="pending"),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_attempt_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("campaign_id", "student_id", name="uq_campaign_student_unique"),
    )
    op.create_index("ix_campaign_students_campaign_status", "campaign_students", ["campaign_id", "status"])

    op.create_table(
        "campaign_config_snapshots",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("campaign_id", sa.Uuid(as_uuid=True), sa.ForeignKey("campaigns.id", ondelete="CASCADE"), nullable=False, unique=True),
        sa.Column("provider_configuration_snapshot", json_type, nullable=False),
        sa.Column("prompt_configuration_snapshot", json_type, nullable=False),
        sa.Column("campaign_settings_snapshot", json_type, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "calls",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("campaign_id", sa.Uuid(as_uuid=True), sa.ForeignKey("campaigns.id", ondelete="SET NULL"), nullable=True),
        sa.Column("campaign_student_id", sa.Uuid(as_uuid=True), sa.ForeignKey("campaign_students.id", ondelete="SET NULL"), nullable=True),
        sa.Column("agent_id", sa.Uuid(as_uuid=True), sa.ForeignKey("agents.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("student_id", sa.Uuid(as_uuid=True), sa.ForeignKey("students.id", ondelete="SET NULL"), nullable=True),
        sa.Column("external_call_id", sa.String(length=120), nullable=True, unique=True),
        sa.Column("call_status", sa.String(length=40), nullable=False, server_default="pending"),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_seconds", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("transcript", json_type, nullable=False),
        sa.Column("summary", json_type, nullable=True),
        sa.Column("estimated_cost_inr", sa.Numeric(12, 4), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_calls_campaign_started", "calls", ["campaign_id", "started_at"])
    op.create_index("ix_calls_status", "calls", ["call_status"])

    op.create_table(
        "usage_records",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("provider_profile_id", sa.Uuid(as_uuid=True), sa.ForeignKey("provider_profiles.id", ondelete="SET NULL"), nullable=True),
        sa.Column("campaign_id", sa.Uuid(as_uuid=True), sa.ForeignKey("campaigns.id", ondelete="SET NULL"), nullable=True),
        sa.Column("call_id", sa.Uuid(as_uuid=True), sa.ForeignKey("calls.id", ondelete="SET NULL"), nullable=True),
        sa.Column("service_type", sa.String(length=32), nullable=False),
        sa.Column("usage_quantity", sa.Numeric(14, 4), nullable=False, server_default="0"),
        sa.Column("usage_unit", sa.String(length=32), nullable=False),
        sa.Column("estimated_cost_inr", sa.Numeric(12, 4), nullable=False, server_default="0"),
        sa.Column("invoiced_cost_inr", sa.Numeric(12, 4), nullable=True),
        sa.Column("usage_timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("service_type IN ('llm', 'stt', 'tts', 'telephony')", name="ck_usage_service_type"),
    )
    op.create_index("ix_usage_timestamp_type", "usage_records", ["usage_timestamp", "service_type"])

    op.create_table(
        "platform_budgets",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("budget_name", sa.String(length=160), nullable=False),
        sa.Column("allocated_amount_inr", sa.Numeric(14, 2), nullable=False),
        sa.Column("effective_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("effective_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "platform_settings",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("setting_key", sa.String(length=100), nullable=False, unique=True),
        sa.Column("setting_value", json_type, nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("platform_settings")
    op.drop_table("platform_budgets")
    op.drop_index("ix_usage_timestamp_type", table_name="usage_records")
    op.drop_table("usage_records")
    op.drop_index("ix_calls_status", table_name="calls")
    op.drop_index("ix_calls_campaign_started", table_name="calls")
    op.drop_table("calls")
    op.drop_table("campaign_config_snapshots")
    op.drop_index("ix_campaign_students_campaign_status", table_name="campaign_students")
    op.drop_table("campaign_students")
    op.drop_index("ix_campaigns_status_sched", table_name="campaigns")
    op.drop_table("campaigns")
    op.drop_index("ix_students_phone", table_name="students")
    op.drop_index("ix_students_name", table_name="students")
    op.drop_table("students")
    op.drop_index("ix_prompt_versions_prompt_id", table_name="prompt_versions")
    op.drop_table("prompt_versions")
    op.drop_index("ix_prompts_agent_id", table_name="prompts")
    op.drop_table("prompts")
    op.drop_index("ix_provider_profiles_type_default", table_name="provider_profiles")
    op.drop_table("provider_profiles")
    op.drop_index("ix_agents_key_active", table_name="agents")
    op.drop_table("agents")
    op.drop_index("ix_users_email", table_name="users")
    op.drop_table("users")
