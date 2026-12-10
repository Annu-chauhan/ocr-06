"""PDF validation: extension, size, header, openability, encryption, page loadability."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from src.ingestion.exceptions import (
    CorruptedPDFError,
    EmptyFileError,
    EncryptedPDFError,
    FileTooLargeError,
    FileUnreadableError,
    NoPagesError,
    NotAPDFError,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"
HEADER_SEARCH_BYTES = 1024  # spec allows junk before the header within the first 1 KB


@dataclass
class PDFInfo:
    page_count: int
    pdf_version: str | None
    title: str | None
    author: str | None
    producer: str | None
    creator: str | None
    warnings: list[str] = field(default_factory=list)


def _clean(value: object) -> str | None:
    return str(value).strip() or None if value else None


def validate_pdf(path: Path, max_size_bytes: int) -> PDFInfo:
    """Raise a specific PDFValidationError subclass, or return basic document info."""
    if path.suffix.lower() != ".pdf":
        raise UnsupportedFileTypeError(f"Unsupported extension '{path.suffix}' (expected .pdf)")
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            head = fh.read(HEADER_SEARCH_BYTES)
    except OSError as exc:
        raise FileUnreadableError(f"Cannot read file: {exc}") from exc
    if size == 0:
        raise EmptyFileError("File is empty")
    if size > max_size_bytes:
        raise FileTooLargeError(f"File is {size} bytes; limit is {max_size_bytes}")
    if PDF_MAGIC not in head:
        raise NotAPDFError("Missing %PDF- header; file is not a PDF")

    pymupdf.TOOLS.reset_mupdf_warnings()
    try:
        # Open from memory (size already capped): a failed open on a *path* leaks the file
        # handle on Windows, which keeps corrupted uploads locked and undeletable.
        doc = pymupdf.open(stream=path.read_bytes(), filetype="pdf")
    except OSError as exc:
        raise FileUnreadableError(f"Cannot read file: {exc}") from exc
    except Exception as exc:  # pymupdf raises FileDataError / RuntimeError variants
        raise CorruptedPDFError(f"PDF could not be opened: {exc}") from exc

    with doc:
        if doc.needs_pass or doc.is_encrypted:
            raise EncryptedPDFError("PDF is password-protected (not supported)")
        if doc.page_count == 0:
            raise NoPagesError("PDF contains no pages")

        warnings: list[str] = []
        for i in range(doc.page_count):
            try:
                doc.load_page(i).get_text("text")
            except Exception as exc:
                raise CorruptedPDFError(f"Page {i + 1} could not be loaded: {exc}") from exc
        if doc.is_repaired:
            warnings.append("PDF structure was damaged and repaired by MuPDF on open")
        mupdf_warn = pymupdf.TOOLS.mupdf_warnings()
        if mupdf_warn:
            warnings.append(f"MuPDF warnings: {mupdf_warn[:500]}")

        meta = doc.metadata or {}
        fmt = meta.get("format") or ""
        return PDFInfo(
            page_count=doc.page_count,
            pdf_version=fmt.replace("PDF ", "") or None,
            title=_clean(meta.get("title")),
            author=_clean(meta.get("author")),
            producer=_clean(meta.get("producer")),
            creator=_clean(meta.get("creator")),
            warnings=warnings,
        )
