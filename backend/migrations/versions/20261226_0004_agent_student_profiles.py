"""Stage 4E non-destructive schema addition for agent-specific student profiles.

Revision ID: 20261226_0004
Revises: 20261226_0003
Create Date: 2026-12-26

Preserves all existing `students`, `campaign_students`, and legacy columns
non-destructively while introducing `student_agent_profiles` and frozen
validation snapshots on `campaign_students`.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "20261226_0004"
down_revision = "20261226_0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    json_type = sa.JSON().with_variant(
        sa.dialects.postgresql.JSONB(astext_type=sa.Text()), "postgresql"
    )

    op.create_table(
        "student_agent_profiles",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "student_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("students.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("agent_key", sa.String(length=80), nullable=False),
        sa.Column("schema_version", sa.String(length=32), nullable=False, server_default="4e.1"),
        sa.Column("profile_data", json_type, nullable=False, server_default="{}"),
        sa.Column("is_complete", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("missing_required_fields", json_type, nullable=False, server_default="[]"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "student_id",
            "agent_key",
            name="uq_student_agent_profile_student_agent",
        ),
    )
    op.create_index(
        "ix_student_agent_profiles_agent_key",
        "student_agent_profiles",
        ["agent_key"],
    )

    op.add_column(
        "campaign_students",
        sa.Column("agent_context_snapshot", json_type, nullable=True),
    )
    op.add_column(
        "campaign_students",
        sa.Column(
            "validation_status",
            sa.String(length=32),
            nullable=False,
            server_default="valid",
        ),
    )


def downgrade() -> None:
    op.drop_column("campaign_students", "validation_status")
    op.drop_column("campaign_students", "agent_context_snapshot")
    op.drop_index("ix_student_agent_profiles_agent_key", table_name="student_agent_profiles")
    op.drop_table("student_agent_profiles")
