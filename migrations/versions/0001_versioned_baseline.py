"""Create the current schema or adopt the supported legacy SQLite schema.

Revision ID: 0001_versioned_baseline
Revises: None
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "0001_versioned_baseline"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_LEGACY_REQUIRED_COLUMNS: dict[str, set[str]] = {
    "users": {"id", "full_name", "email", "password_hash", "created_at", "updated_at"},
    "user_sessions": {"id", "user_id", "token_hash", "created_at", "last_seen_at", "expires_at"},
    "profiles": {"id", "name", "created_at", "updated_at"},
    "documents": {
        "id", "filename", "storage_path", "source_type", "mime_type", "checksum",
        "extracted_text", "parse_metadata", "created_at",
    },
    "chunks": {
        "id", "document_id", "chunk_index", "text", "token_count", "start_char",
        "end_char", "chunk_metadata", "created_at",
    },
    "chunk_embeddings": {"id", "chunk_id", "model", "dimensions", "vector", "created_at"},
    "claims": {
        "id", "document_id", "text", "normalized_text", "category", "skills", "confidence",
        "status", "support_chunk_ids", "rationale", "review_note", "created_at", "reviewed_at",
    },
    "profile_claims": {
        "id", "claim_id", "document_id", "text", "category", "skills", "confidence",
        "evidence", "created_at",
    },
    "structured_profile_claims": {
        "id", "profile_id", "document_id", "section", "field_name", "value_json", "value_text",
        "normalized_value", "source_text", "source_page", "source_bbox", "parser_name", "confidence",
        "status", "position", "created_at", "updated_at",
    },
    "canonical_values": {
        "id", "profile_id", "value_type", "canonical_value", "aliases_json", "source",
        "confidence", "created_at", "updated_at",
    },
    "correction_rules": {
        "id", "profile_id", "pattern", "field_type", "action", "target_value", "target_section",
        "confidence", "created_at",
    },
    "correction_embeddings": {
        "id", "profile_id", "embedding_kind", "text_hash", "text_value", "model", "dimensions",
        "vector", "hit_count", "created_at", "updated_at",
    },
    "claim_groups": {
        "id", "profile_id", "group_type", "canonical_key", "canonical_value",
        "canonical_value_json", "confidence", "merge_action", "review_reason", "status",
        "claim_ids_json", "group_metadata", "created_at", "updated_at",
    },
    "profile_anomalies": {
        "id", "profile_id", "claim_group_id", "anomaly_type", "severity", "message",
        "candidate_values_json", "recommended_action", "status", "created_at", "updated_at",
    },
    "profile_graph_nodes": {
        "id", "node_key", "node_type", "label", "weight", "node_metadata", "created_at",
    },
    "profile_graph_edges": {
        "id", "source_node_id", "target_node_id", "relation_type", "weight", "edge_metadata", "created_at",
    },
    "job_applications": {
        "id", "profile_id", "document_id", "job_url", "status", "current_step", "step_log",
        "error_message", "created_at", "updated_at",
    },
}

_LEGACY_UNIQUE_KEYS: dict[str, tuple[str, ...]] = {
    "users": ("email",),
    "user_sessions": ("token_hash",),
    "chunk_embeddings": ("chunk_id",),
    "profile_claims": ("claim_id",),
    "profile_graph_nodes": ("node_key",),
}


def _table_names() -> set[str]:
    return set(sa.inspect(op.get_bind()).get_table_names())


def _column_names(table_name: str) -> set[str]:
    return {column["name"] for column in sa.inspect(op.get_bind()).get_columns(table_name)}


def _validate_legacy_shape(existing_tables: set[str]) -> None:
    legacy_tables = existing_tables.intersection(_LEGACY_REQUIRED_COLUMNS)
    if not legacy_tables:
        return
    if op.get_bind().dialect.name != "sqlite":
        raise RuntimeError(
            "Automatic baseline adoption is limited to legacy SQLite databases. "
            "Validate this schema manually before stamping or upgrading it."
        )

    incompatible: list[str] = []
    bind = op.get_bind()
    integrity_result = bind.exec_driver_sql("PRAGMA quick_check").scalar()
    if integrity_result != "ok":
        incompatible.append(f"SQLite quick_check returned {integrity_result!r}")
    foreign_key_violation = bind.exec_driver_sql("PRAGMA foreign_key_check").first()
    if foreign_key_violation is not None:
        incompatible.append("SQLite foreign_key_check reported existing violations")

    for table_name in sorted(legacy_tables):
        missing = _LEGACY_REQUIRED_COLUMNS[table_name] - _column_names(table_name)
        if missing:
            incompatible.append(f"{table_name} missing {', '.join(sorted(missing))}")

    unique_keys = dict(_LEGACY_UNIQUE_KEYS)
    if "correction_embeddings" in legacy_tables:
        correction_columns = _column_names("correction_embeddings")
        if "provider" in correction_columns:
            unique_keys["correction_embeddings"] = (
                "profile_id", "embedding_kind", "text_hash", "provider", "model",
            )
        else:
            unique_keys["correction_embeddings"] = (
                "profile_id", "embedding_kind", "text_hash", "model",
            )

    for table_name, columns in unique_keys.items():
        if table_name not in legacy_tables:
            continue
        null_filter = " AND ".join(f"{column} IS NOT NULL" for column in columns)
        group_columns = ", ".join(columns)
        duplicate = bind.execute(
            sa.text(
                f"SELECT 1 FROM {table_name} WHERE {null_filter} "
                f"GROUP BY {group_columns} HAVING COUNT(*) > 1 LIMIT 1"
            )
        ).first()
        if duplicate is not None:
            incompatible.append(
                f"{table_name} contains duplicate values for unique key ({group_columns})"
            )
    if incompatible:
        raise RuntimeError(
            "Refusing to adopt an incompatible legacy database: " + "; ".join(incompatible)
        )


def _create_table_if_missing(table_name: str, *columns_and_constraints) -> None:
    if table_name in _table_names():
        return
    op.create_table(table_name, *columns_and_constraints)


def _ensure_index(
    index_name: str,
    table_name: str,
    columns: list[str],
    *,
    unique: bool = False,
) -> None:
    indexes = {index["name"] for index in sa.inspect(op.get_bind()).get_indexes(table_name)}
    if index_name not in indexes:
        op.create_index(index_name, table_name, columns, unique=unique)


def _create_schema_tables() -> None:
    _create_table_if_missing(
        "users",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("full_name", sa.String(length=120), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "profiles",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=True),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("profile_data", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "user_sessions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("token_hash", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "canonical_values",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("profile_id", sa.String(length=36), nullable=False),
        sa.Column("value_type", sa.String(length=50), nullable=False),
        sa.Column("canonical_value", sa.String(length=255), nullable=False),
        sa.Column("aliases_json", sa.JSON(), nullable=False),
        sa.Column("source", sa.String(length=80), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["profile_id"], ["profiles.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "claim_groups",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("profile_id", sa.String(length=36), nullable=False),
        sa.Column("group_type", sa.String(length=60), nullable=False),
        sa.Column("canonical_key", sa.String(length=255), nullable=False),
        sa.Column("canonical_value", sa.Text(), nullable=False),
        sa.Column("canonical_value_json", sa.JSON(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("merge_action", sa.String(length=80), nullable=False),
        sa.Column("review_reason", sa.String(length=120), nullable=True),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("claim_ids_json", sa.JSON(), nullable=False),
        sa.Column("group_metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["profile_id"], ["profiles.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "correction_embeddings",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("profile_id", sa.String(length=36), nullable=False),
        sa.Column("embedding_kind", sa.String(length=40), nullable=False),
        sa.Column("text_hash", sa.String(length=64), nullable=False),
        sa.Column("text_value", sa.Text(), nullable=False),
        sa.Column("provider", sa.String(length=40), nullable=False),
        sa.Column("model", sa.String(length=120), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        sa.Column("vector", sa.JSON(), nullable=False),
        sa.Column("hit_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["profile_id"], ["profiles.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "profile_id",
            "embedding_kind",
            "text_hash",
            "provider",
            "model",
            name="uq_correction_embedding_cache",
        ),
    )
    _create_table_if_missing(
        "correction_rules",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("profile_id", sa.String(length=36), nullable=False),
        sa.Column("pattern", sa.String(length=255), nullable=False),
        sa.Column("field_type", sa.String(length=50), nullable=False),
        sa.Column("action", sa.String(length=50), nullable=False),
        sa.Column("target_value", sa.String(length=255), nullable=True),
        sa.Column("target_section", sa.String(length=50), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["profile_id"], ["profiles.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "documents",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("profile_id", sa.String(length=36), nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("storage_path", sa.String(length=512), nullable=False),
        sa.Column("source_type", sa.String(length=50), nullable=False),
        sa.Column("mime_type", sa.String(length=150), nullable=True),
        sa.Column("checksum", sa.String(length=64), nullable=False),
        sa.Column("extracted_text", sa.Text(), nullable=False),
        sa.Column("parse_metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["profile_id"], ["profiles.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "profile_graph_nodes",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("profile_id", sa.String(length=36), nullable=False),
        sa.Column("node_key", sa.String(length=255), nullable=False),
        sa.Column("node_type", sa.String(length=50), nullable=False),
        sa.Column("label", sa.String(length=255), nullable=False),
        sa.Column("weight", sa.Float(), nullable=False),
        sa.Column("node_metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["profile_id"], ["profiles.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "chunks",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("start_char", sa.Integer(), nullable=False),
        sa.Column("end_char", sa.Integer(), nullable=False),
        sa.Column("chunk_metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "claims",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("normalized_text", sa.String(length=512), nullable=False),
        sa.Column("category", sa.String(length=50), nullable=False),
        sa.Column("skills", sa.JSON(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("support_chunk_ids", sa.JSON(), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=True),
        sa.Column("review_note", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "job_applications",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("profile_id", sa.String(length=36), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=True),
        sa.Column("job_url", sa.String(length=2048), nullable=False),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("current_step", sa.String(length=255), nullable=True),
        sa.Column("step_log", sa.JSON(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"]),
        sa.ForeignKeyConstraint(["profile_id"], ["profiles.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "profile_anomalies",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("profile_id", sa.String(length=36), nullable=False),
        sa.Column("claim_group_id", sa.String(length=36), nullable=True),
        sa.Column("anomaly_type", sa.String(length=80), nullable=False),
        sa.Column("severity", sa.String(length=24), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("candidate_values_json", sa.JSON(), nullable=False),
        sa.Column("recommended_action", sa.String(length=80), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["claim_group_id"], ["claim_groups.id"]),
        sa.ForeignKeyConstraint(["profile_id"], ["profiles.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "profile_graph_edges",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("profile_id", sa.String(length=36), nullable=False),
        sa.Column("source_node_id", sa.String(length=36), nullable=False),
        sa.Column("target_node_id", sa.String(length=36), nullable=False),
        sa.Column("relation_type", sa.String(length=80), nullable=False),
        sa.Column("weight", sa.Float(), nullable=False),
        sa.Column("edge_metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["profile_id"], ["profiles.id"]),
        sa.ForeignKeyConstraint(["source_node_id"], ["profile_graph_nodes.id"]),
        sa.ForeignKeyConstraint(["target_node_id"], ["profile_graph_nodes.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "structured_profile_claims",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("profile_id", sa.String(length=36), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("section", sa.String(length=50), nullable=False),
        sa.Column("field_name", sa.String(length=80), nullable=False),
        sa.Column("raw_value_json", sa.JSON(), nullable=False),
        sa.Column("value_json", sa.JSON(), nullable=False),
        sa.Column("value_text", sa.Text(), nullable=False),
        sa.Column("normalized_value", sa.String(length=512), nullable=False),
        sa.Column("source_text", sa.Text(), nullable=True),
        sa.Column("source_page", sa.Integer(), nullable=True),
        sa.Column("source_bbox", sa.JSON(), nullable=False),
        sa.Column("parser_name", sa.String(length=80), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("resolver_confidence", sa.Float(), nullable=False),
        sa.Column("resolver_action", sa.String(length=32), nullable=False),
        sa.Column("resolver_evidence", sa.JSON(), nullable=False),
        sa.Column("admission_status", sa.String(length=24), nullable=False),
        sa.Column("admission_reason", sa.String(length=120), nullable=True),
        sa.Column("admission_score", sa.Float(), nullable=False),
        sa.Column("suggested_section", sa.String(length=50), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"]),
        sa.ForeignKeyConstraint(["profile_id"], ["profiles.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "chunk_embeddings",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("chunk_id", sa.String(length=36), nullable=False),
        sa.Column("model", sa.String(length=100), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        sa.Column("vector", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["chunk_id"], ["chunks.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    _create_table_if_missing(
        "profile_claims",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("claim_id", sa.String(length=36), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("category", sa.String(length=50), nullable=False),
        sa.Column("skills", sa.JSON(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("evidence", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["claim_id"], ["claims.id"]),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"]),
        sa.PrimaryKeyConstraint("id"),
    )


def _add_legacy_columns_and_backfill() -> None:
    bind = op.get_bind()

    profile_columns = _column_names("profiles")
    if "user_id" not in profile_columns:
        op.add_column("profiles", sa.Column("user_id", sa.String(length=36), nullable=True))
    if "profile_data" not in profile_columns:
        op.add_column("profiles", sa.Column("profile_data", sa.JSON(), nullable=True))
    bind.execute(sa.text("UPDATE profiles SET profile_data = '{}' WHERE profile_data IS NULL"))

    default_profile_id = bind.execute(
        sa.text("SELECT id FROM profiles ORDER BY created_at ASC, name ASC LIMIT 1")
    ).scalar_one_or_none()
    tables = _table_names()
    tables_with_profile_backfills = [
        table_name
        for table_name in ("documents", "profile_graph_nodes", "profile_graph_edges")
        if table_name in tables
    ]
    needs_default_profile = False
    if default_profile_id is None:
        for table_name in tables_with_profile_backfills:
            if bind.execute(sa.text(f"SELECT 1 FROM {table_name} LIMIT 1")).scalar_one_or_none():
                needs_default_profile = True
                break
    if default_profile_id is None and needs_default_profile:
        default_profile_id = str(uuid.uuid4())
        bind.execute(
            sa.text(
                "INSERT INTO profiles (id, user_id, name, profile_data, created_at, updated_at) "
                "VALUES (:id, NULL, :name, :profile_data, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            ),
            {
                "id": default_profile_id,
                "name": "Primary Profile",
                "profile_data": "{}",
            },
        )

    if "documents" in tables:
        document_columns = _column_names("documents")
        if "profile_id" not in document_columns:
            op.add_column("documents", sa.Column("profile_id", sa.String(length=36), nullable=True))
        if default_profile_id is not None:
            bind.execute(
                sa.text(
                    "UPDATE documents SET profile_id = :profile_id "
                    "WHERE profile_id IS NULL OR profile_id = ''"
                ),
                {"profile_id": default_profile_id},
            )

    if "structured_profile_claims" in tables:
        structured_columns = _column_names("structured_profile_claims")
        additions = {
            "raw_value_json": sa.Column("raw_value_json", sa.JSON(), nullable=True),
            "resolver_confidence": sa.Column("resolver_confidence", sa.Float(), nullable=True),
            "resolver_action": sa.Column("resolver_action", sa.String(length=32), nullable=True),
            "resolver_evidence": sa.Column("resolver_evidence", sa.JSON(), nullable=True),
            "admission_status": sa.Column("admission_status", sa.String(length=24), nullable=True),
            "admission_reason": sa.Column("admission_reason", sa.String(length=120), nullable=True),
            "admission_score": sa.Column("admission_score", sa.Float(), nullable=True),
            "suggested_section": sa.Column("suggested_section", sa.String(length=50), nullable=True),
        }
        for column_name, column in additions.items():
            if column_name not in structured_columns:
                op.add_column("structured_profile_claims", column)
        bind.execute(
            sa.text(
                "UPDATE structured_profile_claims SET "
                "raw_value_json = COALESCE(raw_value_json, value_json), "
                "resolver_confidence = COALESCE(resolver_confidence, confidence, 0.0), "
                "resolver_action = COALESCE(resolver_action, 'keep'), "
                "resolver_evidence = COALESCE(resolver_evidence, '[]'), "
                "admission_status = COALESCE(admission_status, CASE "
                "WHEN status IN ('accepted', 'edited') THEN 'admit' "
                "WHEN status IN ('rejected', 'duplicate') THEN 'reject_noise' "
                "ELSE 'needs_review' END), "
                "admission_score = COALESCE(admission_score, resolver_confidence, confidence, 0.0)"
            )
        )

    if "correction_embeddings" in tables:
        correction_columns = _column_names("correction_embeddings")
        if "provider" not in correction_columns:
            op.add_column(
                "correction_embeddings",
                sa.Column("provider", sa.String(length=40), nullable=True),
            )
        bind.execute(
            sa.text(
                "UPDATE correction_embeddings SET provider = 'openai' "
                "WHERE provider IS NULL OR provider = ''"
            )
        )

    for table_name in ("profile_graph_nodes", "profile_graph_edges"):
        if table_name not in tables:
            continue
        if "profile_id" not in _column_names(table_name):
            op.add_column(table_name, sa.Column("profile_id", sa.String(length=36), nullable=True))
        if default_profile_id is not None:
            bind.execute(
                sa.text(
                    f"UPDATE {table_name} SET profile_id = :profile_id "
                    "WHERE profile_id IS NULL OR profile_id = ''"
                ),
                {"profile_id": default_profile_id},
            )


def _create_schema_indexes() -> None:
    indexes: list[tuple[str, str, list[str], bool]] = [
        ("ix_users_email", "users", ["email"], True),
        ("ix_profiles_name", "profiles", ["name"], False),
        ("ix_profiles_user_id", "profiles", ["user_id"], False),
        ("ix_user_sessions_token_hash", "user_sessions", ["token_hash"], True),
        ("ix_user_sessions_user_id", "user_sessions", ["user_id"], False),
        ("ix_canonical_values_canonical_value", "canonical_values", ["canonical_value"], False),
        ("ix_canonical_values_profile_id", "canonical_values", ["profile_id"], False),
        ("ix_canonical_values_value_type", "canonical_values", ["value_type"], False),
        ("ix_claim_groups_canonical_key", "claim_groups", ["canonical_key"], False),
        ("ix_claim_groups_group_type", "claim_groups", ["group_type"], False),
        ("ix_claim_groups_profile_id", "claim_groups", ["profile_id"], False),
        ("ix_claim_groups_status", "claim_groups", ["status"], False),
        ("ix_correction_embeddings_embedding_kind", "correction_embeddings", ["embedding_kind"], False),
        ("ix_correction_embeddings_profile_id", "correction_embeddings", ["profile_id"], False),
        ("ix_correction_embeddings_provider", "correction_embeddings", ["provider"], False),
        ("ix_correction_embeddings_text_hash", "correction_embeddings", ["text_hash"], False),
        ("ix_correction_rules_field_type", "correction_rules", ["field_type"], False),
        ("ix_correction_rules_pattern", "correction_rules", ["pattern"], False),
        ("ix_correction_rules_profile_id", "correction_rules", ["profile_id"], False),
        ("ix_documents_profile_id", "documents", ["profile_id"], False),
        ("ix_profile_graph_nodes_node_key", "profile_graph_nodes", ["node_key"], True),
        ("ix_profile_graph_nodes_node_type", "profile_graph_nodes", ["node_type"], False),
        ("ix_profile_graph_nodes_profile_id", "profile_graph_nodes", ["profile_id"], False),
        ("ix_chunks_document_id", "chunks", ["document_id"], False),
        ("ix_claims_document_id", "claims", ["document_id"], False),
        ("ix_claims_normalized_text", "claims", ["normalized_text"], False),
        ("ix_claims_status", "claims", ["status"], False),
        ("ix_job_applications_profile_id", "job_applications", ["profile_id"], False),
        ("ix_job_applications_status", "job_applications", ["status"], False),
        ("ix_profile_anomalies_anomaly_type", "profile_anomalies", ["anomaly_type"], False),
        ("ix_profile_anomalies_claim_group_id", "profile_anomalies", ["claim_group_id"], False),
        ("ix_profile_anomalies_profile_id", "profile_anomalies", ["profile_id"], False),
        ("ix_profile_anomalies_status", "profile_anomalies", ["status"], False),
        ("ix_profile_graph_edges_profile_id", "profile_graph_edges", ["profile_id"], False),
        ("ix_profile_graph_edges_relation_type", "profile_graph_edges", ["relation_type"], False),
        ("ix_profile_graph_edges_source_node_id", "profile_graph_edges", ["source_node_id"], False),
        ("ix_profile_graph_edges_target_node_id", "profile_graph_edges", ["target_node_id"], False),
        (
            "ix_structured_profile_claims_admission_status",
            "structured_profile_claims",
            ["admission_status"],
            False,
        ),
        ("ix_structured_profile_claims_document_id", "structured_profile_claims", ["document_id"], False),
        (
            "ix_structured_profile_claims_normalized_value",
            "structured_profile_claims",
            ["normalized_value"],
            False,
        ),
        ("ix_structured_profile_claims_profile_id", "structured_profile_claims", ["profile_id"], False),
        (
            "ix_structured_profile_claims_resolver_action",
            "structured_profile_claims",
            ["resolver_action"],
            False,
        ),
        ("ix_structured_profile_claims_section", "structured_profile_claims", ["section"], False),
        ("ix_structured_profile_claims_status", "structured_profile_claims", ["status"], False),
        ("ix_chunk_embeddings_chunk_id", "chunk_embeddings", ["chunk_id"], True),
        ("ix_profile_claims_claim_id", "profile_claims", ["claim_id"], True),
        ("ix_profile_claims_document_id", "profile_claims", ["document_id"], False),
    ]
    for index_name, table_name, columns, unique in indexes:
        _ensure_index(index_name, table_name, columns, unique=unique)


def upgrade() -> None:
    existing_tables = _table_names() - {"alembic_version"}
    _validate_legacy_shape(existing_tables)
    _create_schema_tables()
    _add_legacy_columns_and_backfill()
    _create_schema_indexes()


def downgrade() -> None:
    raise RuntimeError(
        "The baseline/adoption revision is intentionally irreversible. Restore a verified backup instead."
    )
