"""Add STT usage metadata columns and per-call idempotency index to usage_records.

Revision ID: 20261226_0002
Revises: 20261226_0001
Create Date: 2026-12-26 16:00:00+00:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "20261226_0002"
down_revision: Union[str, None] = "20261226_0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    json_type = postgresql.JSONB(astext_type=sa.Text()).with_variant(sa.JSON(), "sqlite")
    op.add_column("usage_records", sa.Column("provider_name", sa.String(length=80), nullable=True))
    op.add_column("usage_records", sa.Column("model_name", sa.String(length=120), nullable=True))
    op.add_column("usage_records", sa.Column("usage_metadata", json_type, nullable=True))
    op.create_index(
        "uq_usage_records_call_service",
        "usage_records",
        ["call_id", "service_type"],
        unique=True,
        sqlite_where=sa.text("call_id IS NOT NULL"),
        postgresql_where=sa.text("call_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_usage_records_call_service", table_name="usage_records")
    op.drop_column("usage_records", "usage_metadata")
    op.drop_column("usage_records", "model_name")
    op.drop_column("usage_records", "provider_name")
