from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from alembic.util.exc import CommandError
from sqlalchemy import create_engine, event, inspect
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    pass


_engine = None
_session_factory: sessionmaker[Session] | None = None
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_STRICT_MIGRATION_ENVIRONMENTS = {"production", "staging", "demo"}


class DatabaseMigrationError(RuntimeError):
    """Raised when application startup finds an unmanaged database schema."""


@dataclass(frozen=True)
class DatabaseMigrationState:
    status: str
    current_revisions: tuple[str, ...]
    head_revisions: tuple[str, ...]
    application_tables: tuple[str, ...]
    missing_tables: tuple[str, ...]
    missing_columns: tuple[str, ...]

    @property
    def is_at_head(self) -> bool:
        return self.status == "at_head"

    def as_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "current_revisions": list(self.current_revisions),
            "head_revisions": list(self.head_revisions),
            "application_tables": list(self.application_tables),
            "missing_tables": list(self.missing_tables),
            "missing_columns": list(self.missing_columns),
            "is_at_head": self.is_at_head,
        }


def _sqlite_database_path(database_url: str) -> Path | None:
    prefixes = ("sqlite:///", "sqlite+pysqlite:///")
    for prefix in prefixes:
        if not database_url.startswith(prefix):
            continue
        raw_path = database_url.removeprefix(prefix)
        if not raw_path or raw_path in {":memory:", "/:memory:"}:
            return None
        if raw_path.startswith("file:"):
            return None
        return Path(raw_path).expanduser()
    return None


def _ensure_database_parent(database_url: str) -> None:
    database_path = _sqlite_database_path(database_url)
    if database_path is None:
        return
    database_path.parent.mkdir(parents=True, exist_ok=True)


def _configure_sqlite_connection(engine) -> None:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, connection_record) -> None:  # noqa: ARG001
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
        finally:
            cursor.close()


def init_engine(database_url: str | None = None) -> None:
    global _engine, _session_factory

    if database_url is None:
        database_url = get_settings().database_url

    if _engine is not None:
        _engine.dispose()
    _ensure_database_parent(database_url)
    connect_args = {"check_same_thread": False, "timeout": 30} if database_url.startswith("sqlite") else {}
    _engine = create_engine(
        database_url,
        future=True,
        connect_args=connect_args,
        pool_pre_ping=True,
    )
    if database_url.startswith("sqlite"):
        _configure_sqlite_connection(_engine)
    _session_factory = sessionmaker(bind=_engine, autoflush=False, autocommit=False, future=True)


def get_engine():
    if _engine is None:
        init_engine()
    return _engine


def get_session() -> Generator[Session, None, None]:
    global _session_factory

    if _session_factory is None:
        init_engine()

    assert _session_factory is not None
    session = _session_factory()
    try:
        yield session
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()


def get_session_async() -> Generator[Session, None, None]:
    """FastAPI dependency retained under its historic name.

    It is intentionally synchronous so FastAPI owns it in the same worker
    thread as the blocking SQLAlchemy route handler.
    """
    global _session_factory

    if _session_factory is None:
        init_engine()

    assert _session_factory is not None
    session = _session_factory()
    try:
        yield session
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    global _session_factory

    if _session_factory is None:
        init_engine()

    assert _session_factory is not None
    session = _session_factory()
    try:
        yield session
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()


def _alembic_config() -> Config:
    config = Config(str(_PROJECT_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(_PROJECT_ROOT / "migrations"))
    return config


def get_database_migration_state(engine: Engine | None = None) -> DatabaseMigrationState:
    from app import models  # noqa: F401

    resolved_engine = engine or get_engine()
    script = ScriptDirectory.from_config(_alembic_config())
    head_revisions = tuple(sorted(script.get_heads()))
    expected_tables = set(Base.metadata.tables)

    with resolved_engine.connect() as connection:
        inspector = inspect(connection)
        actual_tables = set(inspector.get_table_names())
        application_tables = tuple(sorted(actual_tables.intersection(expected_tables)))
        missing_tables = tuple(sorted(expected_tables - actual_tables))
        missing_columns: list[str] = []
        for table_name in sorted(expected_tables.intersection(actual_tables)):
            actual_columns = {column["name"] for column in inspector.get_columns(table_name)}
            expected_columns = set(Base.metadata.tables[table_name].columns.keys())
            missing_columns.extend(
                f"{table_name}.{column_name}"
                for column_name in sorted(expected_columns - actual_columns)
            )
        migration_context = MigrationContext.configure(connection)
        current_revisions = tuple(sorted(migration_context.get_current_heads()))

    if current_revisions == head_revisions and not missing_tables and not missing_columns:
        status = "at_head"
    elif not current_revisions:
        status = "unversioned" if application_tables else "empty"
    elif missing_tables or missing_columns:
        status = "schema_incomplete"
    else:
        try:
            known_revisions = all(script.get_revision(revision) is not None for revision in current_revisions)
        except CommandError:
            known_revisions = False
        status = "behind" if known_revisions else "unknown_revision"

    return DatabaseMigrationState(
        status=status,
        current_revisions=current_revisions,
        head_revisions=head_revisions,
        application_tables=application_tables,
        missing_tables=missing_tables,
        missing_columns=tuple(missing_columns),
    )


def require_database_at_head(engine: Engine | None = None) -> DatabaseMigrationState:
    state = get_database_migration_state(engine)
    if state.is_at_head:
        return state

    current = ",".join(state.current_revisions) or state.status
    expected = ",".join(state.head_revisions) or "no migration head found"
    raise DatabaseMigrationError(
        "Database schema is not ready "
        f"(status={state.status}, current={current}, expected={expected}). "
        "Run `alembic upgrade head` as a deployment step before starting the application. "
        "Startup did not modify the schema."
    )


def upgrade_database(engine: Engine | None = None) -> DatabaseMigrationState:
    resolved_engine = engine or get_engine()
    config = _alembic_config()
    with resolved_engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
    return require_database_at_head(resolved_engine)


def init_db(*, app_env: str | None = None) -> None:
    from app import models  # noqa: F401

    configured_environment = app_env or os.environ.get("APP_ENV") or get_settings().app_env
    environment = configured_environment.strip().lower()
    engine = get_engine()
    if environment in _STRICT_MIGRATION_ENVIRONMENTS:
        require_database_at_head(engine)
        return
    upgrade_database(engine)
