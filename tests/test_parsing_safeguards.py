from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import fitz
import pytest
from docx import Document as DocxDocument
from fastapi import HTTPException, UploadFile
from sqlalchemy import func, select
from starlette.datastructures import Headers

from app.config import Settings
from app.db import init_db, init_engine, session_scope
from app.models import Document, Profile, User
from app.services import parsing
from app.services.chunking import chunk_document
from app.services.documents import ingest_uploaded_document
from app.services.job_descriptions import parse_uploaded_job_description
from app.services.parsing import extract_text_from_path
from app.services.parsing_limits import (
    DocumentLimitError,
    ParsingLimits,
    parsing_limits_from_settings,
)


class TrackingBytesIO(BytesIO):
    def __init__(self, content: bytes):
        super().__init__(content)
        self.total_bytes_returned = 0

    def read(self, size: int = -1) -> bytes:
        value = super().read(size)
        self.total_bytes_returned += len(value)
        return value


def _settings(tmp_path: Path, *, max_upload_size_mb: int = 1) -> Settings:
    return Settings(
        database_url=f"sqlite:///{tmp_path / 'parsing.db'}",
        uploads_dir=str(tmp_path / "uploads"),
        benchmark_reports_dir=str(tmp_path / "reports"),
        max_upload_size_mb=max_upload_size_mb,
        enable_llm_extractor=False,
        enable_embedding_retrieval=False,
        enable_local_embeddings=False,
        enable_resume_ner=False,
        enable_resume_gpt_formatter=False,
    )


def _upload(content: bytes, filename: str) -> UploadFile:
    return UploadFile(
        file=BytesIO(content),
        filename=filename,
        headers=Headers({"content-type": "application/octet-stream"}),
    )


def test_pdf_resource_settings_are_propagated_to_parsing_limits(tmp_path: Path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'settings.db'}",
        max_pdf_page_dimension=1_234.5,
        max_pdf_page_area=2_345_678.5,
        max_pdf_image_pixels=3_456_789,
        max_pdf_total_image_pixels=4_567_890,
    )

    limits = parsing_limits_from_settings(settings)

    assert limits.max_pdf_page_dimension == 1_234.5
    assert limits.max_pdf_page_area == 2_345_678.5
    assert limits.max_pdf_image_pixels == 3_456_789
    assert limits.max_pdf_total_image_pixels == 4_567_890


def test_job_description_stream_stops_after_first_byte_over_limit(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    source = TrackingBytesIO(b"x" * (settings.max_upload_size_bytes * 2))
    upload = UploadFile(
        file=source,
        filename="job.txt",
        headers=Headers({"content-type": "text/plain"}),
    )

    with pytest.raises(HTTPException) as exc_info:
        parse_uploaded_job_description(upload, settings)

    assert exc_info.value.status_code == 413
    assert source.total_bytes_returned == settings.max_upload_size_bytes + 1


def test_plain_text_extraction_reads_only_through_character_limit(tmp_path: Path) -> None:
    path = tmp_path / "large.txt"
    path.write_text("a" * 200, encoding="utf-8")
    limits = ParsingLimits(max_source_bytes=1_000, max_extracted_text_chars=64)

    with pytest.raises(DocumentLimitError, match="character limit"):
        extract_text_from_path(path, limits=limits)


def test_docx_compression_bomb_is_rejected_before_python_docx_loads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "bomb.docx"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types />")
        archive.writestr("word/document.xml", "A" * (2 * 1024 * 1024))

    def unexpected_docx_load(filename: str):  # noqa: ARG001
        pytest.fail("python-docx must not load an archive that failed preflight")

    monkeypatch.setattr(parsing, "DocxDocument", unexpected_docx_load)
    limits = ParsingLimits(
        max_source_bytes=4 * 1024 * 1024,
        max_archive_uncompressed_bytes=4 * 1024 * 1024,
        max_xml_part_bytes=3 * 1024 * 1024,
        max_archive_compression_ratio=5,
    )

    with pytest.raises(DocumentLimitError, match="compression ratio"):
        extract_text_from_path(path, limits=limits)


def test_valid_docx_within_limits_still_parses(tmp_path: Path) -> None:
    path = tmp_path / "resume.docx"
    document = DocxDocument()
    document.add_paragraph("Python engineer with document processing experience.")
    document.save(path)

    text, metadata = extract_text_from_path(
        path,
        limits=ParsingLimits(max_source_bytes=1024 * 1024),
    )

    assert "Python engineer" in text
    assert metadata["parser"] == "python-docx"
    assert metadata["archive_entry_count"] >= 2


def test_docx_entry_count_is_checked_before_central_directory_is_materialized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "too-many-entries.docx"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types />")
        archive.writestr("word/document.xml", "<document />")
        for index in range(5):
            archive.writestr(f"word/item-{index}.xml", "<item />")

    def unexpected_zip_load(filename: Path):  # noqa: ARG001
        pytest.fail("ZipFile must not materialize entries after the EOCD limit fails")

    monkeypatch.setattr(parsing, "ZipFile", unexpected_zip_load)
    limits = ParsingLimits(max_source_bytes=1024 * 1024, max_archive_entries=3)

    with pytest.raises(DocumentLimitError, match="entry limit"):
        extract_text_from_path(path, limits=limits)


def test_pdf_page_limit_cannot_fall_back_to_a_second_parser(tmp_path: Path) -> None:
    path = tmp_path / "many-pages.pdf"
    document = fitz.open()
    try:
        for page_number in range(3):
            page = document.new_page()
            page.insert_text((72, 72), f"Page {page_number + 1}")
        document.save(path)
    finally:
        document.close()

    limits = ParsingLimits(max_source_bytes=1024 * 1024, max_pages=2)
    with pytest.raises(DocumentLimitError, match="page limit"):
        extract_text_from_path(path, limits=limits)


def test_pdf_page_geometry_is_bounded_before_text_extraction(tmp_path: Path) -> None:
    path = tmp_path / "giant-page.pdf"
    document = fitz.open()
    try:
        document.new_page(width=20_000, height=100)
        document.save(path)
    finally:
        document.close()

    limits = ParsingLimits(
        max_source_bytes=1024 * 1024,
        max_pdf_page_dimension=10_000,
    )
    with pytest.raises(DocumentLimitError, match="geometry limit"):
        extract_text_from_path(path, limits=limits)


def test_chunk_generation_is_bounded_before_database_records_are_created(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    text = "\n\n".join("word " * 120 for _ in range(5))

    with pytest.raises(DocumentLimitError, match="chunk limit"):
        chunk_document(text, settings, max_chunks=2)


def test_document_limit_failure_removes_file_and_rolls_back_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    init_engine(settings.database_url)
    init_db(app_env="development")
    with session_scope() as session:
        user = User(full_name="Parser Owner", email="parser@example.com", password_hash="hash")
        session.add(user)
        session.flush()
        profile = Profile(user_id=user.id, name="Parser Profile", profile_data={})
        session.add(profile)
        session.flush()
        profile_id = profile.id
        session.commit()

    limits = ParsingLimits(
        max_source_bytes=settings.max_upload_size_bytes,
        max_extracted_text_chars=32,
    )
    monkeypatch.setattr(
        "app.services.documents.parsing_limits_from_settings",
        lambda resolved_settings: limits,
    )

    with pytest.raises(HTTPException) as exc_info:
        with session_scope() as session:
            profile = session.get(Profile, profile_id)
            assert profile is not None
            ingest_uploaded_document(
                session,
                _upload(b"a" * 100, "oversized-text.txt"),
                settings,
                profile,
            )

    assert exc_info.value.status_code == 413
    assert not list(Path(settings.uploads_dir).rglob("*.txt"))
    with session_scope() as session:
        assert session.scalar(select(func.count(Document.id))) == 0


def test_job_description_maps_extracted_text_limit_to_clean_413(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    limits = ParsingLimits(
        max_source_bytes=settings.max_upload_size_bytes,
        max_extracted_text_chars=32,
    )
    monkeypatch.setattr(
        "app.services.job_descriptions.parsing_limits_from_settings",
        lambda resolved_settings: limits,
    )

    with pytest.raises(HTTPException) as exc_info:
        parse_uploaded_job_description(_upload(b"a" * 100, "job.txt"), settings)

    assert exc_info.value.status_code == 413
    assert "character limit" in str(exc_info.value.detail)
