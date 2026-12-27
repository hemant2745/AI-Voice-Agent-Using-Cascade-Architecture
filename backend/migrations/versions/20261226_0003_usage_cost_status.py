"""Add cost_status and make estimated_cost_inr nullable on usage_records.

Revision ID: 20261226_0003
Revises: 20261226_0002
Create Date: 2026-12-26 16:45:00+00:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20261226_0003"
down_revision: Union[str, None] = "20261226_0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Make estimated_cost_inr nullable so unknown costs are NULL rather than ₹0.
    op.alter_column(
        "usage_records",
        "estimated_cost_inr",
        existing_type=sa.Numeric(precision=12, scale=4),
        nullable=True,
        server_default=None,
    )
    op.add_column(
        "usage_records",
        sa.Column(
            "cost_status",
            sa.String(length=24),
            nullable=False,
            server_default="unknown",
        ),
    )
    # Preserve existing rows conservatively: positive costs remain 'calculated';
    # zero/null historical rows become 'unknown' with NULL cost rather than assuming free.
    op.execute(
        """
        UPDATE usage_records
        SET cost_status = CASE
            WHEN estimated_cost_inr IS NOT NULL AND estimated_cost_inr > 0 THEN 'calculated'
            ELSE 'unknown'
        END,
        estimated_cost_inr = CASE
            WHEN estimated_cost_inr IS NOT NULL AND estimated_cost_inr > 0 THEN estimated_cost_inr
            ELSE NULL
        END
        """
    )
    op.create_check_constraint(
        "ck_usage_cost_status",
        "usage_records",
        "cost_status IN ('known_zero', 'calculated', 'unknown')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_usage_cost_status", "usage_records", type_="check")
    op.execute("UPDATE usage_records SET estimated_cost_inr = 0 WHERE estimated_cost_inr IS NULL")
    op.alter_column(
        "usage_records",
        "estimated_cost_inr",
        existing_type=sa.Numeric(precision=12, scale=4),
        nullable=False,
        server_default="0",
    )
    op.drop_column("usage_records", "cost_status")
