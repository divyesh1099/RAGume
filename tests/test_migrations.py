from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text

from app import models  # noqa: F401
from app.db import (
    Base,
    DatabaseMigrationError,
    get_database_migration_state,
    get_engine,
    init_db,
    init_engine,
)


def _database_url(path: Path) -> str:
    return f"sqlite:///{path}"


def _create_current_unversioned_database(path: Path) -> None:
    engine = create_engine(_database_url(path), future=True)
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO users "
                "(id, full_name, email, password_hash, created_at, updated_at) "
                "VALUES ('user-1', 'Legacy Owner', 'legacy@example.com', 'hash', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )
        )
    engine.dispose()


def _create_legacy_database(path: Path) -> None:
    engine = create_engine(_database_url(path), future=True)
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE profiles ("
                "id VARCHAR(36) PRIMARY KEY, "
                "name VARCHAR(120) NOT NULL UNIQUE, "
                "created_at DATETIME NOT NULL, "
                "updated_at DATETIME NOT NULL)"
            )
        )
        connection.execute(
            text(
                "CREATE TABLE documents ("
                "id VARCHAR(36) PRIMARY KEY, "
                "filename VARCHAR(255) NOT NULL, "
                "storage_path VARCHAR(512) NOT NULL, "
                "source_type VARCHAR(50) NOT NULL, "
                "mime_type VARCHAR(150), "
                "checksum VARCHAR(64) NOT NULL, "
                "extracted_text TEXT NOT NULL, "
                "parse_metadata JSON NOT NULL, "
                "created_at DATETIME NOT NULL)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO documents "
                "(id, filename, storage_path, source_type, mime_type, checksum, "
                "extracted_text, parse_metadata, created_at) "
                "VALUES ('document-1', 'resume.txt', '/tmp/resume.txt', 'upload', "
                "'text/plain', 'checksum', 'legacy resume', '{}', CURRENT_TIMESTAMP)"
            )
        )
    engine.dispose()


def test_fresh_database_upgrades_to_frozen_head_and_matches_models(tmp_path: Path) -> None:
    database_path = tmp_path / "fresh.db"
    init_engine(_database_url(database_path))

    before = get_database_migration_state()
    assert before.status == "empty"
    assert before.current_revisions == ()

    init_db(app_env="development")
    state = get_database_migration_state()
    assert state.status == "at_head"
    assert state.current_revisions == ("0002_profile_graph_edge_identity",)
    assert state.missing_tables == ()
    assert state.missing_columns == ()

    with get_engine().connect() as connection:
        differences = compare_metadata(MigrationContext.configure(connection), Base.metadata)
    assert differences == []

    # A production process may start only after the deployment migration is complete.
    init_db(app_env="production")


def test_production_startup_rejects_unversioned_schema_without_mutating_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "production-unversioned.db"
    _create_current_unversioned_database(database_path)
    init_engine(_database_url(database_path))

    with get_engine().connect() as connection:
        before_tables = set(inspect(connection).get_table_names())
        before_user = connection.execute(text("SELECT id, email FROM users")).one()

    monkeypatch.setenv("APP_ENV", "production")
    with pytest.raises(DatabaseMigrationError, match="alembic upgrade head") as exc_info:
        init_db()

    assert "Startup did not modify the schema" in str(exc_info.value)
    with get_engine().connect() as connection:
        assert set(inspect(connection).get_table_names()) == before_tables
        assert "alembic_version" not in before_tables
        assert connection.execute(text("SELECT id, email FROM users")).one() == before_user


def test_development_adopts_current_unversioned_database_without_losing_data(tmp_path: Path) -> None:
    database_path = tmp_path / "current-unversioned.db"
    _create_current_unversioned_database(database_path)
    init_engine(_database_url(database_path))

    assert get_database_migration_state().status == "unversioned"
    init_db(app_env="development")

    state = get_database_migration_state()
    assert state.is_at_head
    with get_engine().connect() as connection:
        assert connection.execute(text("SELECT email FROM users WHERE id = 'user-1'")).scalar_one() == (
            "legacy@example.com"
        )


def test_versioned_baseline_adopts_and_backfills_known_legacy_sqlite(tmp_path: Path) -> None:
    database_path = tmp_path / "legacy.db"
    _create_legacy_database(database_path)
    init_engine(_database_url(database_path))

    init_db(app_env="development")
    state = get_database_migration_state()
    assert state.is_at_head

    with get_engine().connect() as connection:
        profile_columns = {column["name"] for column in inspect(connection).get_columns("profiles")}
        document_columns = {column["name"] for column in inspect(connection).get_columns("documents")}
        assert {"user_id", "profile_data"}.issubset(profile_columns)
        assert "profile_id" in document_columns

        profile = connection.execute(
            text("SELECT id, user_id, profile_data FROM profiles")
        ).one()
        assert profile.user_id is None
        assert profile.profile_data == "{}"
        assert connection.execute(
            text("SELECT profile_id FROM documents WHERE id = 'document-1'")
        ).scalar_one() == profile.id
        assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == (
            "0002_profile_graph_edge_identity"
        )


def test_incompatible_legacy_shape_is_refused_before_application_tables_change(tmp_path: Path) -> None:
    database_path = tmp_path / "incompatible.db"
    engine = create_engine(_database_url(database_path), future=True)
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE profiles (id VARCHAR(36) PRIMARY KEY, name VARCHAR(120))"))
        connection.execute(text("INSERT INTO profiles (id, name) VALUES ('profile-1', 'Legacy')"))
    engine.dispose()
    init_engine(_database_url(database_path))

    with pytest.raises(RuntimeError, match="Refusing to adopt an incompatible legacy database"):
        init_db(app_env="development")

    with get_engine().connect() as connection:
        assert "users" not in inspect(connection).get_table_names()
        assert {column["name"] for column in inspect(connection).get_columns("profiles")} == {"id", "name"}
        assert connection.execute(text("SELECT name FROM profiles")).scalar_one() == "Legacy"
