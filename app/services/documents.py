import re
from pathlib import Path

from fastapi import HTTPException, UploadFile
from sqlalchemy import event, update
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import Chunk, Document, JobApplication, Profile
from app.services.chunking import chunk_document
from app.services.embeddings import ensure_chunk_embeddings
from app.services.parsing import (
    UnsupportedDocumentError,
    compute_checksum,
    detect_mime_type,
    extract_text_from_path,
)
from app.services.parsing_limits import DocumentLimitError, parsing_limits_from_settings

_UPLOAD_READ_CHUNK_SIZE = 1024 * 1024
_PENDING_UPLOAD_PATHS_KEY = "pending_document_upload_paths"


def _sanitize_filename(filename: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", filename).strip("._")
    return cleaned or "document"


def _remove_upload_path(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return

    parent = path.parent
    try:
        if parent.exists() and not any(parent.iterdir()):
            parent.rmdir()
    except OSError:
        return


def _copy_upload_with_limit(
    upload_file: UploadFile,
    *,
    uploads_dir: Path,
    safe_filename: str,
    max_bytes: int,
) -> Path:
    """Copy an upload without ever accepting more than ``max_bytes`` bytes."""
    original_path = Path(safe_filename)
    stem = original_path.stem
    suffix = original_path.suffix
    sequence = 0

    while True:
        candidate_name = safe_filename if sequence == 0 else f"{stem}_{sequence}{suffix}"
        destination = uploads_dir / candidate_name
        try:
            handle = destination.open("xb")
            break
        except FileExistsError:
            sequence += 1

    bytes_written = 0
    try:
        with handle:
            while True:
                remaining = max_bytes - bytes_written
                chunk = upload_file.file.read(min(_UPLOAD_READ_CHUNK_SIZE, remaining + 1))
                if not chunk:
                    break
                if len(chunk) > remaining:
                    limit_mb = max_bytes / (1024 * 1024)
                    raise HTTPException(
                        status_code=413,
                        detail=f"{safe_filename} exceeds the {limit_mb:.0f} MB upload limit.",
                    )
                handle.write(chunk)
                bytes_written += len(chunk)
    except BaseException:
        _remove_upload_path(destination)
        raise

    return destination


def _stage_upload_until_transaction_finishes(session: Session, path: Path) -> None:
    pending_paths = session.info.setdefault(_PENDING_UPLOAD_PATHS_KEY, {})
    pending_paths[path] = session.get_nested_transaction()


def _discard_staged_upload(session: Session, path: Path) -> None:
    pending_paths = session.info.get(_PENDING_UPLOAD_PATHS_KEY)
    if pending_paths is not None:
        pending_paths.pop(path, None)
        if not pending_paths:
            session.info.pop(_PENDING_UPLOAD_PATHS_KEY, None)
    _remove_upload_path(path)


def _discard_all_staged_uploads(session: Session) -> None:
    pending_paths = session.info.pop(_PENDING_UPLOAD_PATHS_KEY, {})
    for path in pending_paths:
        _remove_upload_path(path)


@event.listens_for(Session, "after_commit")
def _keep_committed_uploads(session: Session) -> None:
    nested_transaction = session.get_nested_transaction()
    if nested_transaction is not None:
        pending_paths = session.info.get(_PENDING_UPLOAD_PATHS_KEY, {})
        parent = nested_transaction.parent
        parent_nested_transaction = parent if parent is not None and parent.nested else None
        for path, transaction in pending_paths.items():
            if transaction is nested_transaction:
                pending_paths[path] = parent_nested_transaction
        return
    session.info.pop(_PENDING_UPLOAD_PATHS_KEY, None)


@event.listens_for(Session, "after_rollback")
def _remove_rolled_back_uploads(session: Session) -> None:
    nested_transaction = session.get_nested_transaction()
    if nested_transaction is None:
        _discard_all_staged_uploads(session)
        return

    pending_paths = session.info.get(_PENDING_UPLOAD_PATHS_KEY, {})
    rolled_back_paths = [
        path for path, transaction in pending_paths.items() if transaction is nested_transaction
    ]
    for path in rolled_back_paths:
        pending_paths.pop(path, None)
        _remove_upload_path(path)
    if not pending_paths:
        session.info.pop(_PENDING_UPLOAD_PATHS_KEY, None)


@event.listens_for(Session, "after_transaction_end")
def _remove_uploads_when_session_closes(session: Session, transaction) -> None:
    # Session.close() rolls back implicitly without emitting after_rollback.
    # Flushes also end internal transactions, so only handle the outermost one.
    if transaction.parent is None and not session.in_transaction():
        _discard_all_staged_uploads(session)


def ingest_uploaded_document(
    session: Session,
    upload_file: UploadFile,
    settings: Settings,
    profile: Profile,
) -> tuple[Document, int]:
    parsing_limits = parsing_limits_from_settings(settings)
    uploads_dir = Path(settings.uploads_dir) / profile.id
    uploads_dir.mkdir(parents=True, exist_ok=True)

    safe_filename = _sanitize_filename(upload_file.filename or "document")
    destination = _copy_upload_with_limit(
        upload_file,
        uploads_dir=uploads_dir,
        safe_filename=safe_filename,
        max_bytes=parsing_limits.max_source_bytes,
    )
    _stage_upload_until_transaction_finishes(session, destination)

    try:
        extracted_text, parse_metadata = extract_text_from_path(destination, limits=parsing_limits)
    except DocumentLimitError as exc:
        _discard_staged_upload(session, destination)
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except UnsupportedDocumentError as exc:
        _discard_staged_upload(session, destination)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except BaseException:
        _discard_staged_upload(session, destination)
        raise

    try:
        if not extracted_text.strip():
            raise HTTPException(status_code=422, detail="The uploaded document did not produce any text.")

        checksum = compute_checksum(destination)
        mime_type = upload_file.content_type or detect_mime_type(destination)
        document = Document(
            profile_id=profile.id,
            filename=safe_filename,
            storage_path=str(destination),
            source_type="upload",
            mime_type=mime_type,
            checksum=checksum,
            extracted_text=extracted_text,
            parse_metadata=parse_metadata,
        )
        session.add(document)
        session.flush()

        chunks = chunk_document(
            extracted_text,
            settings,
            max_chunks=parsing_limits.max_chunks,
        )

        from app.services.embeddings import any_embedding_available, _effective_chunk_model_name
        chunk_records: list[Chunk] = []
        for index, item in enumerate(chunks):
            chunk_record = Chunk(
                document_id=document.id,
                chunk_index=index,
                text=item["text"],
                token_count=item["token_count"],
                start_char=item["start_char"],
                end_char=item["end_char"],
                chunk_metadata={
                    "source": "document_ingestion",
                    "strategy": item.get("strategy", "paragraph"),
                    "section": item.get("section"),
                },
            )
            session.add(chunk_record)
            chunk_records.append(chunk_record)

        session.flush()

        if chunk_records:
            try:
                ensure_chunk_embeddings(session, chunk_records, settings)
                embedding_on = any_embedding_available(settings)
                document.parse_metadata = {
                    **document.parse_metadata,
                    "embedding_status": "indexed" if embedding_on else "disabled",
                    "embedding_model": _effective_chunk_model_name(settings) if embedding_on else None,
                    "chunk_count": len(chunk_records),
                    "chunk_strategies": list({c.chunk_metadata.get("strategy", "paragraph") for c in chunk_records}),
                }
            except Exception as exc:
                document.parse_metadata = {
                    **document.parse_metadata,
                    "embedding_status": f"failed:{exc.__class__.__name__}",
                    "embedding_model": settings.openai_embedding_model,
                }

        session.flush()
        return document, len(chunks)
    except DocumentLimitError as exc:
        _discard_staged_upload(session, destination)
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except BaseException:
        _discard_staged_upload(session, destination)
        raise


def delete_document_evidence(session: Session, document: Document) -> str | None:
    storage_path = document.storage_path
    session.execute(
        update(JobApplication)
        .where(JobApplication.document_id == document.id)
        .values(document_id=None)
    )
    session.delete(document)
    session.flush()
    return storage_path


def cleanup_document_storage(storage_path: str | None) -> None:
    if not storage_path:
        return

    path = Path(storage_path)
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return

    parent = path.parent
    try:
        if parent.exists() and not any(parent.iterdir()):
            parent.rmdir()
    except OSError:
        return
