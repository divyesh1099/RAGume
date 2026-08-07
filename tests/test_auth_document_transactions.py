from io import BytesIO
from pathlib import Path

import pytest
from fastapi import HTTPException, UploadFile
from sqlalchemy import func, select
from starlette.datastructures import Headers

from app.config import Settings
from app.db import init_db, init_engine, session_scope
from app.models import Document, Profile, User
from app.services.auth import create_user
from app.services.documents import ingest_uploaded_document


def _settings(tmp_path: Path, *, max_upload_size_mb: int = 25) -> Settings:
    return Settings(
        database_url=f"sqlite:///{tmp_path / 'transactions.db'}",
        uploads_dir=str(tmp_path / "uploads"),
        benchmark_reports_dir=str(tmp_path / "reports"),
        max_upload_size_mb=max_upload_size_mb,
        enable_llm_extractor=False,
        enable_embedding_retrieval=False,
        enable_local_embeddings=False,
        enable_resume_ner=False,
        enable_resume_gpt_formatter=False,
    )


def _initialize_database(settings: Settings) -> None:
    init_engine(settings.database_url)
    init_db()


def _create_profile(settings: Settings) -> str:
    _initialize_database(settings)
    with session_scope() as session:
        user = User(full_name="Upload Owner", email="upload-owner@example.com", password_hash="hash")
        session.add(user)
        session.flush()
        profile = Profile(user_id=user.id, name="Upload Profile", profile_data={})
        session.add(profile)
        session.flush()
        profile_id = profile.id
        session.commit()
    return profile_id


def _upload(content: bytes, *, filename: str = "resume.txt") -> UploadFile:
    return UploadFile(
        file=BytesIO(content),
        filename=filename,
        headers=Headers({"content-type": "text/plain"}),
    )


def test_first_registered_user_does_not_claim_unowned_legacy_profiles(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _initialize_database(settings)

    with session_scope() as session:
        legacy_profile = Profile(user_id=None, name="Unowned Legacy Profile", profile_data={})
        session.add(legacy_profile)
        session.flush()
        legacy_profile_id = legacy_profile.id
        session.commit()

    with session_scope() as session:
        user = create_user(
            session,
            full_name="First Registrant",
            email="first@example.com",
            password="supersecure123",
        )
        user_id = user.id
        session.commit()

    with session_scope() as session:
        legacy_profile = session.get(Profile, legacy_profile_id)
        assert legacy_profile is not None
        assert legacy_profile.user_id is None
        assert session.get(User, user_id) is not None


def test_upload_limit_is_enforced_while_streaming_without_content_length(tmp_path: Path) -> None:
    settings = _settings(tmp_path, max_upload_size_mb=1)
    profile_id = _create_profile(settings)
    upload = _upload(b"x" * (settings.max_upload_size_bytes + 1))
    assert upload.size is None

    with pytest.raises(HTTPException) as exc_info:
        with session_scope() as session:
            profile = session.get(Profile, profile_id)
            assert profile is not None
            ingest_uploaded_document(session, upload, settings, profile)

    assert exc_info.value.status_code == 413
    assert "upload limit" in str(exc_info.value.detail)
    assert not list(Path(settings.uploads_dir).rglob("*.txt"))
    with session_scope() as session:
        assert session.scalar(select(func.count(Document.id))) == 0


def test_parser_failure_removes_staged_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(tmp_path)
    profile_id = _create_profile(settings)

    def fail_to_parse(path: Path, *, limits=None):  # noqa: ARG001
        raise RuntimeError("parser failed")

    monkeypatch.setattr("app.services.documents.extract_text_from_path", fail_to_parse)

    with pytest.raises(RuntimeError, match="parser failed"):
        with session_scope() as session:
            profile = session.get(Profile, profile_id)
            assert profile is not None
            ingest_uploaded_document(session, _upload(b"valid-looking text"), settings, profile)

    assert not list(Path(settings.uploads_dir).rglob("*.txt"))
    with session_scope() as session:
        assert session.scalar(select(func.count(Document.id))) == 0


def test_downstream_failure_rolls_back_document_and_staged_file(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    profile_id = _create_profile(settings)
    storage_path: Path | None = None
    document_id: str | None = None

    with pytest.raises(RuntimeError, match="downstream failed"):
        with session_scope() as session:
            profile = session.get(Profile, profile_id)
            assert profile is not None
            document, _ = ingest_uploaded_document(
                session,
                _upload(b"Python engineer building reliable document ingestion services."),
                settings,
                profile,
            )
            document_id = document.id
            storage_path = Path(document.storage_path)
            assert storage_path.exists()
            raise RuntimeError("downstream failed")

    assert document_id is not None
    assert storage_path is not None
    assert not storage_path.exists()
    with session_scope() as session:
        assert session.get(Document, document_id) is None


def test_commit_preserves_ingested_document_and_file(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    profile_id = _create_profile(settings)

    with session_scope() as session:
        profile = session.get(Profile, profile_id)
        assert profile is not None
        document, _ = ingest_uploaded_document(
            session,
            _upload(b"Python engineer building reliable document ingestion services."),
            settings,
            profile,
        )
        document_id = document.id
        storage_path = Path(document.storage_path)
        session.commit()

    assert storage_path.exists()
    with session_scope() as session:
        assert session.get(Document, document_id) is not None


def test_nested_commit_does_not_finalize_upload_before_outer_transaction(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    profile_id = _create_profile(settings)

    with session_scope() as session:
        profile = session.get(Profile, profile_id)
        assert profile is not None
        document, _ = ingest_uploaded_document(
            session,
            _upload(b"Python engineer building reliable document ingestion services."),
            settings,
            profile,
        )
        document_id = document.id
        storage_path = Path(document.storage_path)
        with session.begin_nested():
            pass
        session.rollback()

    assert not storage_path.exists()
    with session_scope() as session:
        assert session.get(Document, document_id) is None


def test_nested_rollback_removes_only_uploads_staged_in_that_savepoint(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    profile_id = _create_profile(settings)

    with session_scope() as session:
        profile = session.get(Profile, profile_id)
        assert profile is not None
        outer_document, _ = ingest_uploaded_document(
            session,
            _upload(b"Outer transaction resume evidence.", filename="outer.txt"),
            settings,
            profile,
        )
        outer_document_id = outer_document.id
        outer_storage_path = Path(outer_document.storage_path)

        inner_document_id: str | None = None
        inner_storage_path: Path | None = None
        with pytest.raises(RuntimeError, match="savepoint failed"):
            with session.begin_nested():
                inner_document, _ = ingest_uploaded_document(
                    session,
                    _upload(b"Nested transaction resume evidence.", filename="inner.txt"),
                    settings,
                    profile,
                )
                inner_document_id = inner_document.id
                inner_storage_path = Path(inner_document.storage_path)
                raise RuntimeError("savepoint failed")

        assert outer_storage_path.exists()
        assert inner_storage_path is not None
        assert not inner_storage_path.exists()
        session.commit()

    assert inner_document_id is not None
    assert outer_storage_path.exists()
    with session_scope() as session:
        assert session.get(Document, outer_document_id) is not None
        assert session.get(Document, inner_document_id) is None
