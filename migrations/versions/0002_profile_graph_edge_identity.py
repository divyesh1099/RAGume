"""Enforce one logical graph edge per profile.

Revision ID: 0002_profile_graph_edge_identity
Revises: 0001_versioned_baseline
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "0002_profile_graph_edge_identity"
down_revision: str | None = "0001_versioned_baseline"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # The old rebuild normally emitted one row per logical edge, but clean any
    # historical duplicates before asking the database to enforce that rule.
    op.execute(
        sa.text(
            "DELETE FROM profile_graph_edges AS candidate "
            "WHERE EXISTS ("
            "SELECT 1 FROM profile_graph_edges AS keeper "
            "WHERE keeper.profile_id = candidate.profile_id "
            "AND keeper.source_node_id = candidate.source_node_id "
            "AND keeper.target_node_id = candidate.target_node_id "
            "AND keeper.relation_type = candidate.relation_type "
            "AND keeper.id < candidate.id"
            ")"
        )
    )
    with op.batch_alter_table("profile_graph_edges") as batch_op:
        batch_op.create_unique_constraint(
            "uq_profile_graph_edge_identity",
            ["profile_id", "source_node_id", "target_node_id", "relation_type"],
        )


def downgrade() -> None:
    with op.batch_alter_table("profile_graph_edges") as batch_op:
        batch_op.drop_constraint("uq_profile_graph_edge_identity", type_="unique")
