import re
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import HTTPException, UploadFile

from app.config import Settings
from app.services.parsing import UnsupportedDocumentError, extract_text_from_path
from app.services.parsing_limits import DocumentLimitError, parsing_limits_from_settings


_UPLOAD_READ_CHUNK_SIZE = 1024 * 1024


def _sanitize_filename(filename: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", filename).strip("._")
    return cleaned or "job_description"


def _copy_upload_with_limit(
    upload_file: UploadFile,
    destination: Path,
    *,
    max_bytes: int,
) -> None:
    bytes_written = 0
    try:
        with destination.open("xb") as handle:
            while True:
                remaining = max_bytes - bytes_written
                chunk = upload_file.file.read(min(_UPLOAD_READ_CHUNK_SIZE, remaining + 1))
                if not chunk:
                    break
                if len(chunk) > remaining:
                    limit_mb = max_bytes / (1024 * 1024)
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"{destination.name} exceeds the {limit_mb:.0f} MB upload limit."
                        ),
                    )
                handle.write(chunk)
                bytes_written += len(chunk)
    except BaseException:
        try:
            destination.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def parse_uploaded_job_description(upload_file: UploadFile, settings: Settings) -> tuple[str, dict, str]:
    safe_filename = _sanitize_filename(upload_file.filename or "job_description.txt")
    parsing_limits = parsing_limits_from_settings(settings)

    with TemporaryDirectory() as temp_dir:
        destination = Path(temp_dir) / safe_filename
        _copy_upload_with_limit(
            upload_file,
            destination,
            max_bytes=parsing_limits.max_source_bytes,
        )

        try:
            extracted_text, parse_metadata = extract_text_from_path(
                destination,
                limits=parsing_limits,
            )
        except DocumentLimitError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except UnsupportedDocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not extracted_text.strip():
            raise HTTPException(status_code=422, detail="The uploaded job description did not produce any text.")

        return extracted_text, parse_metadata, safe_filename
