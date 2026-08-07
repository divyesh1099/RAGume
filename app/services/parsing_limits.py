from __future__ import annotations

from dataclasses import dataclass
from typing import Any


MEBIBYTE = 1024 * 1024


class DocumentLimitError(ValueError):
    """Raised when parsing would exceed a configured resource boundary."""


@dataclass(frozen=True)
class ParsingLimits:
    max_source_bytes: int = 25 * MEBIBYTE
    max_extracted_text_chars: int = 2_000_000
    max_pages: int = 100
    max_chunks: int = 5_000
    max_archive_entries: int = 2_048
    max_archive_directory_bytes: int = 8 * MEBIBYTE
    max_archive_uncompressed_bytes: int = 64 * MEBIBYTE
    max_archive_compression_ratio: float = 200.0
    max_xml_part_bytes: int = 16 * MEBIBYTE
    max_pdf_objects: int = 100_000
    max_pdf_page_dimension: float = 10_000.0
    max_pdf_page_area: float = 25_000_000.0
    max_pdf_image_pixels: int = 40_000_000
    max_pdf_total_image_pixels: int = 100_000_000
    max_layout_items: int = 50_000
    max_embedded_resources: int = 10_000
    max_docx_paragraphs: int = 50_000
    max_text_lines: int = 50_000
    max_text_segments: int = 100_000


def _positive_int(settings: Any, name: str, default: int) -> int:
    value = getattr(settings, name, default)
    return max(1, int(value))


def _positive_float(settings: Any, name: str, default: float) -> float:
    value = getattr(settings, name, default)
    return max(1.0, float(value))


def parsing_limits_from_settings(settings: Any) -> ParsingLimits:
    uncompressed_bytes = getattr(settings, "max_document_uncompressed_bytes", None)
    if uncompressed_bytes is None:
        uncompressed_mebibytes = _positive_int(settings, "max_document_uncompressed_mb", 64)
        uncompressed_bytes = uncompressed_mebibytes * MEBIBYTE

    archive_directory_bytes = getattr(settings, "max_document_archive_directory_bytes", None)
    if archive_directory_bytes is None:
        archive_directory_mebibytes = _positive_int(
            settings,
            "max_document_archive_directory_mb",
            8,
        )
        archive_directory_bytes = archive_directory_mebibytes * MEBIBYTE

    xml_part_bytes = getattr(settings, "max_document_xml_part_bytes", None)
    if xml_part_bytes is None:
        xml_part_mebibytes = _positive_int(settings, "max_document_xml_part_mb", 16)
        xml_part_bytes = xml_part_mebibytes * MEBIBYTE

    return ParsingLimits(
        max_source_bytes=_positive_int(settings, "max_upload_size_bytes", 25 * MEBIBYTE),
        max_extracted_text_chars=_positive_int(settings, "max_extracted_text_chars", 2_000_000),
        max_pages=_positive_int(settings, "max_document_pages", 100),
        max_chunks=_positive_int(settings, "max_document_chunks", 5_000),
        max_archive_entries=_positive_int(settings, "max_document_archive_entries", 2_048),
        max_archive_directory_bytes=max(1, int(archive_directory_bytes)),
        max_archive_uncompressed_bytes=max(1, int(uncompressed_bytes)),
        max_archive_compression_ratio=_positive_float(
            settings,
            "max_document_compression_ratio",
            200.0,
        ),
        max_xml_part_bytes=max(1, int(xml_part_bytes)),
        max_pdf_objects=_positive_int(settings, "max_pdf_objects", 100_000),
        max_pdf_page_dimension=_positive_float(settings, "max_pdf_page_dimension", 10_000.0),
        max_pdf_page_area=_positive_float(settings, "max_pdf_page_area", 25_000_000.0),
        max_pdf_image_pixels=_positive_int(settings, "max_pdf_image_pixels", 40_000_000),
        max_pdf_total_image_pixels=_positive_int(
            settings,
            "max_pdf_total_image_pixels",
            100_000_000,
        ),
        max_layout_items=_positive_int(settings, "max_document_layout_items", 50_000),
        max_embedded_resources=_positive_int(settings, "max_document_embedded_resources", 10_000),
        max_docx_paragraphs=_positive_int(settings, "max_docx_paragraphs", 50_000),
        max_text_lines=_positive_int(settings, "max_extracted_text_lines", 50_000),
        max_text_segments=_positive_int(settings, "max_extracted_text_segments", 100_000),
    )


def enforce_extracted_text_limits(text: str, limits: ParsingLimits) -> None:
    if len(text) > limits.max_extracted_text_chars:
        raise DocumentLimitError(
            "Extracted text exceeds the configured character limit "
            f"({limits.max_extracted_text_chars:,})."
        )

    line_count = text.count("\n") + 1
    if line_count > limits.max_text_lines:
        raise DocumentLimitError(
            "Extracted text exceeds the configured line limit "
            f"({limits.max_text_lines:,})."
        )

    segment_count = sum(text.count(boundary) for boundary in (". ", "! ", "? "))
    if segment_count > limits.max_text_segments:
        raise DocumentLimitError(
            "Extracted text exceeds the configured segment limit "
            f"({limits.max_text_segments:,})."
        )
