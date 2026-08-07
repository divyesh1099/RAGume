import hashlib
import mimetypes
import struct
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

from docx import Document as DocxDocument
from pypdf import PdfReader

from app.services.parsing_limits import (
    DocumentLimitError,
    ParsingLimits,
    enforce_extracted_text_limits,
)
from app.services.pdf_layout import extract_pdf_layout


TEXT_LIKE_SUFFIXES = {
    ".txt",
    ".md",
    ".rst",
    ".json",
    ".yaml",
    ".yml",
    ".csv",
    ".log",
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
}

_ZIP_END_OF_CENTRAL_DIRECTORY = struct.Struct("<4s4H2LH")
_ZIP_END_SIGNATURE = b"PK\x05\x06"
_ZIP_MAX_COMMENT_BYTES = 65_535


class UnsupportedDocumentError(ValueError):
    pass


def detect_mime_type(path: Path) -> str | None:
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed


def compute_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_source_size(path: Path, limits: ParsingLimits) -> int:
    source_size = path.stat().st_size
    if source_size > limits.max_source_bytes:
        raise DocumentLimitError(
            f"{path.name} exceeds the configured source size limit "
            f"({limits.max_source_bytes:,} bytes)."
        )
    return source_size


def _read_plain_text(path: Path, limits: ParsingLimits) -> str:
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        content = handle.read(limits.max_extracted_text_chars + 1)
    enforce_extracted_text_limits(content, limits)
    return content


def _zip_entry_count_from_central_directory(path: Path, limits: ParsingLimits) -> int:
    file_size = path.stat().st_size
    tail_size = min(file_size, _ZIP_END_OF_CENTRAL_DIRECTORY.size + _ZIP_MAX_COMMENT_BYTES)
    with path.open("rb") as handle:
        handle.seek(file_size - tail_size)
        tail = handle.read(tail_size)

    record_offset = tail.rfind(_ZIP_END_SIGNATURE)
    if record_offset < 0 or record_offset + _ZIP_END_OF_CENTRAL_DIRECTORY.size > len(tail):
        raise UnsupportedDocumentError("The DOCX archive is malformed or incomplete.")

    (
        signature,
        disk_number,
        central_directory_disk,
        entries_on_disk,
        total_entries,
        central_directory_size,
        central_directory_offset,
        comment_length,
    ) = _ZIP_END_OF_CENTRAL_DIRECTORY.unpack_from(tail, record_offset)
    if signature != _ZIP_END_SIGNATURE:
        raise UnsupportedDocumentError("The DOCX archive is malformed or incomplete.")
    if disk_number != 0 or central_directory_disk != 0 or entries_on_disk != total_entries:
        raise UnsupportedDocumentError("Multi-disk DOCX archives are not supported.")
    if (
        total_entries == 0xFFFF
        or central_directory_size == 0xFFFFFFFF
        or central_directory_offset == 0xFFFFFFFF
    ):
        raise DocumentLimitError("ZIP64 DOCX archives are not accepted for safety reasons.")
    if record_offset + _ZIP_END_OF_CENTRAL_DIRECTORY.size + comment_length > len(tail):
        raise UnsupportedDocumentError("The DOCX archive comment is malformed.")
    if total_entries > limits.max_archive_entries:
        raise DocumentLimitError(
            "The DOCX archive exceeds the configured entry limit "
            f"({limits.max_archive_entries:,})."
        )
    if central_directory_size > limits.max_archive_directory_bytes:
        raise DocumentLimitError(
            "The DOCX central directory exceeds the configured size limit "
            f"({limits.max_archive_directory_bytes:,} bytes)."
        )
    end_record_offset = file_size - tail_size + record_offset
    if central_directory_offset + central_directory_size > end_record_offset:
        raise UnsupportedDocumentError("The DOCX central directory is malformed.")
    return total_entries


def _inspect_docx_archive(path: Path, limits: ParsingLimits) -> dict[str, int | float]:
    declared_entries = _zip_entry_count_from_central_directory(path, limits)
    try:
        with ZipFile(path) as archive:
            entries = archive.infolist()
    except BadZipFile as exc:
        raise UnsupportedDocumentError("The DOCX archive is malformed or incomplete.") from exc

    if len(entries) != declared_entries or len(entries) > limits.max_archive_entries:
        raise DocumentLimitError(
            "The DOCX archive exceeds the configured entry limit "
            f"({limits.max_archive_entries:,})."
        )

    total_uncompressed = 0
    total_compressed = 0
    entry_names: set[str] = set()
    for entry in entries:
        entry_path = PurePosixPath(entry.filename)
        if entry_path.is_absolute() or ".." in entry_path.parts:
            raise UnsupportedDocumentError("The DOCX archive contains an unsafe entry path.")
        if entry.flag_bits & 0x1:
            raise UnsupportedDocumentError("Encrypted DOCX archive entries are not supported.")

        entry_names.add(entry.filename)
        total_uncompressed += entry.file_size
        total_compressed += entry.compress_size
        if total_uncompressed > limits.max_archive_uncompressed_bytes:
            raise DocumentLimitError(
                "The DOCX archive exceeds the configured uncompressed size limit "
                f"({limits.max_archive_uncompressed_bytes:,} bytes)."
            )
        if entry.filename.lower().endswith((".xml", ".rels")) and entry.file_size > limits.max_xml_part_bytes:
            raise DocumentLimitError(
                "A DOCX XML part exceeds the configured size limit "
                f"({limits.max_xml_part_bytes:,} bytes)."
            )
        if entry.file_size >= 1024 * 1024:
            entry_ratio = entry.file_size / max(entry.compress_size, 1)
            if entry_ratio > limits.max_archive_compression_ratio:
                raise DocumentLimitError(
                    "The DOCX archive has a suspicious compression ratio "
                    f"(limit {limits.max_archive_compression_ratio:g}:1)."
                )

    if "[Content_Types].xml" not in entry_names or "word/document.xml" not in entry_names:
        raise UnsupportedDocumentError("The DOCX archive is missing required document parts.")

    compression_ratio = total_uncompressed / max(total_compressed, 1)
    if total_uncompressed >= 1024 * 1024 and compression_ratio > limits.max_archive_compression_ratio:
        raise DocumentLimitError(
            "The DOCX archive has a suspicious total compression ratio "
            f"(limit {limits.max_archive_compression_ratio:g}:1)."
        )
    return {
        "archive_entry_count": len(entries),
        "archive_uncompressed_bytes": total_uncompressed,
        "archive_compression_ratio": round(compression_ratio, 2),
    }


def _extract_docx(path: Path, limits: ParsingLimits) -> tuple[str, dict]:
    archive_metadata = _inspect_docx_archive(path, limits)
    try:
        document = DocxDocument(str(path))
        document_paragraphs = document.paragraphs
    except DocumentLimitError:
        raise
    except Exception as exc:
        raise UnsupportedDocumentError("The DOCX document could not be parsed safely.") from exc

    if len(document_paragraphs) > limits.max_docx_paragraphs:
        raise DocumentLimitError(
            "The DOCX document exceeds the configured paragraph limit "
            f"({limits.max_docx_paragraphs:,})."
        )

    paragraphs: list[str] = []
    extracted_characters = 0
    for paragraph in document_paragraphs:
        paragraph_text = paragraph.text
        if not paragraph_text.strip():
            continue
        extracted_characters += len(paragraph_text) + (1 if paragraphs else 0)
        if extracted_characters > limits.max_extracted_text_chars:
            raise DocumentLimitError(
                "Extracted text exceeds the configured character limit "
                f"({limits.max_extracted_text_chars:,})."
            )
        paragraphs.append(paragraph_text)

    text = "\n".join(paragraphs)
    enforce_extracted_text_limits(text, limits)
    return text, {
        "parser": "python-docx",
        "paragraph_count": len(paragraphs),
        **archive_metadata,
    }


def _pypdf_object_count(reader: PdfReader) -> int:
    xref = getattr(reader, "xref", {})
    if not isinstance(xref, dict):
        return 0
    return sum(len(entries) for entries in xref.values() if isinstance(entries, dict))


def _extract_pdf_with_pypdf(path: Path, limits: ParsingLimits) -> tuple[str, dict]:
    try:
        reader = PdfReader(str(path), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnsupportedDocumentError("Password-protected PDFs are not supported.")

        page_count = len(reader.pages)
        if page_count > limits.max_pages:
            raise DocumentLimitError(
                f"The PDF exceeds the configured page limit ({limits.max_pages:,})."
            )
        object_count = _pypdf_object_count(reader)
        if object_count > limits.max_pdf_objects:
            raise DocumentLimitError(
                f"The PDF exceeds the configured object limit ({limits.max_pdf_objects:,})."
            )

        pages: list[str] = []
        extracted_characters = 0
        for page in reader.pages:
            media_box = page.mediabox
            page_width = abs(float(media_box.width))
            page_height = abs(float(media_box.height))
            if (
                page_width > limits.max_pdf_page_dimension
                or page_height > limits.max_pdf_page_dimension
                or page_width * page_height > limits.max_pdf_page_area
            ):
                raise DocumentLimitError(
                    "A PDF page exceeds the configured geometry limit."
                )
            page_text = page.extract_text() or ""
            extracted_characters += len(page_text) + (2 if pages else 0)
            if extracted_characters > limits.max_extracted_text_chars:
                raise DocumentLimitError(
                    "Extracted text exceeds the configured character limit "
                    f"({limits.max_extracted_text_chars:,})."
                )
            pages.append(page_text)
    except (DocumentLimitError, UnsupportedDocumentError):
        raise
    except Exception as exc:
        raise UnsupportedDocumentError("The PDF could not be parsed safely.") from exc

    text = "\n\n".join(pages)
    enforce_extracted_text_limits(text, limits)
    return text, {
        "parser": "pypdf",
        "page_count": page_count,
        "pdf_object_count": object_count,
    }


def extract_text_from_path(
    path: Path,
    *,
    limits: ParsingLimits | None = None,
) -> tuple[str, dict]:
    resolved_limits = limits or ParsingLimits()
    source_size = _ensure_source_size(path, resolved_limits)
    suffix = path.suffix.lower()

    if suffix in TEXT_LIKE_SUFFIXES:
        content = _read_plain_text(path, resolved_limits)
        return content, {
            "parser": "plain_text",
            "source_size_bytes": source_size,
            "extracted_character_count": len(content),
        }

    if suffix == ".pdf":
        try:
            layout = extract_pdf_layout(path, limits=resolved_limits)
            enforce_extracted_text_limits(layout["text"], resolved_limits)
            return layout["text"], {
                "parser": layout["parser"],
                "page_count": layout["page_count"],
                "block_count": layout["block_count"],
                "link_count": layout["link_count"],
                "pdf_object_count": layout.get("pdf_object_count", 0),
                "embedded_resource_count": layout.get("embedded_resource_count", 0),
                "image_pixel_count": layout.get("image_pixel_count", 0),
                "source_size_bytes": source_size,
            }
        except DocumentLimitError:
            raise
        except Exception:
            text, metadata = _extract_pdf_with_pypdf(path, resolved_limits)
            return text, {**metadata, "source_size_bytes": source_size}

    if suffix == ".docx":
        text, metadata = _extract_docx(path, resolved_limits)
        return text, {**metadata, "source_size_bytes": source_size}

    raise UnsupportedDocumentError(f"Unsupported document type: {suffix or 'unknown'}")
