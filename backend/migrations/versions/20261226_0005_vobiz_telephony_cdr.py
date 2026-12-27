"""Stage 5 Step 2 non-destructive schema addition for telephony CDR and quality metrics.

Revision ID: 20261226_0005
Revises: 20261226_0004
Create Date: 2026-12-26

Prepared only — DO NOT apply to the live database until explicitly approved.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "20261226_0005"
down_revision = "20261226_0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("calls", sa.Column("call_direction", sa.String(length=16), nullable=True))
    op.add_column("calls", sa.Column("telephony_provider", sa.String(length=64), nullable=True))
    op.add_column("calls", sa.Column("hangup_cause", sa.String(length=120), nullable=True))
    op.add_column("calls", sa.Column("hangup_source", sa.String(length=64), nullable=True))
    op.add_column("calls", sa.Column("recording_url", sa.String(length=512), nullable=True))
    op.add_column("calls", sa.Column("mos_score", sa.Float(), nullable=True))
    op.add_column("calls", sa.Column("jitter_ms", sa.Float(), nullable=True))
    op.add_column("calls", sa.Column("packet_loss_pct", sa.Float(), nullable=True))
    op.add_column(
        "calls",
        sa.Column("cdr_reconciliation_status", sa.String(length=32), nullable=True),
    )
    op.add_column(
        "calls",
        sa.Column("cdr_reconciled_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_calls_cdr_reconciliation",
        "calls",
        ["cdr_reconciliation_status", "telephony_provider"],
    )


def downgrade() -> None:
    op.drop_index("ix_calls_cdr_reconciliation", table_name="calls")
    op.drop_column("calls", "cdr_reconciled_at")
    op.drop_column("calls", "cdr_reconciliation_status")
    op.drop_column("calls", "packet_loss_pct")
    op.drop_column("calls", "jitter_ms")
    op.drop_column("calls", "mos_score")
    op.drop_column("calls", "recording_url")
    op.drop_column("calls", "hangup_source")
    op.drop_column("calls", "hangup_cause")
    op.drop_column("calls", "telephony_provider")
    op.drop_column("calls", "call_direction")
