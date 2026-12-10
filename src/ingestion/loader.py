"""PDF ingestion: discovery, hashing, document ID, validation, metadata + status persistence."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from pydantic import BaseModel

from src.config.settings import Settings
from src.ingestion.exceptions import FileUnreadableError, PDFValidationError
from src.ingestion.registry import DocumentRegistry
from src.ingestion.validator import validate_pdf
from src.models.document import DocumentMetadata, ProcessingStatus

logger = logging.getLogger(__name__)

_IGNORED_NAMES = {".gitkeep", "desktop.ini", "thumbs.db"}


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def make_document_id(sha256: str) -> str:
    """Content-derived ID (decision D2): identical bytes always map to the same document."""
    return f"DOC_{sha256[:12]}"


def discover_files(input_dir: Path) -> list[Path]:
    """All candidate files under input_dir (non-PDFs are included so they get an explicit failure record)."""
    if not input_dir.exists():
        return []
    return sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.name.lower() not in _IGNORED_NAMES and not p.name.startswith(".")
    )


class IngestionResult(BaseModel):
    metadata: DocumentMetadata
    is_duplicate: bool = False

    @property
    def ok(self) -> bool:
        return self.metadata.status == ProcessingStatus.VALIDATED


class IngestionService:
    def __init__(self, settings: Settings, registry: DocumentRegistry) -> None:
        self.settings = settings
        self.registry = registry

    def ingest_file(self, path: Path, reprocess: bool = False) -> IngestionResult:
        """`reprocess=True` (CLI --force) skips the duplicate shortcut for already-processed content."""
        try:
            sha = compute_sha256(path)
            size = path.stat().st_size
        except OSError as exc:
            err = FileUnreadableError(str(exc))
            self.registry.record_failure(
                filename=path.name, document_id=None, stage="ingestion", error=str(err), code=err.code
            )
            meta = DocumentMetadata(
                document_id="UNKNOWN", filename=path.name, source_path=path, file_size_bytes=0,
                sha256="", status=ProcessingStatus.FAILED, error=f"{err.code}: {err}",
            )
            return IngestionResult(metadata=meta)

        doc_id = make_document_id(sha)
        existing = self.registry.get(doc_id)
        if existing is not None and not reprocess and self.registry.is_processed(doc_id):
            logger.info("Duplicate: %s has same content as already-processed %s (%s)", path.name, doc_id, existing.filename)
            return IngestionResult(
                metadata=existing.model_copy(update={"status": ProcessingStatus.DUPLICATE}), is_duplicate=True
            )

        meta = DocumentMetadata(
            document_id=doc_id, filename=path.name, source_path=path, file_size_bytes=size, sha256=sha
        )
        try:
            info = validate_pdf(path, self.settings.max_file_size_bytes)
        except PDFValidationError as exc:
            meta = meta.with_status(ProcessingStatus.FAILED, f"{exc.code}: {exc}")
            meta.is_encrypted = exc.code == "encrypted_pdf"
            self.registry.save(meta)
            self.registry.record_failure(
                filename=path.name, document_id=doc_id, stage="validation", error=str(exc), code=exc.code
            )
            return IngestionResult(metadata=meta)

        meta = meta.model_copy(
            update={
                "page_count": info.page_count,
                "pdf_version": info.pdf_version,
                "title": info.title,
                "author": info.author,
                "producer": info.producer,
                "creator": info.creator,
                "warnings": info.warnings,
            }
        ).with_status(ProcessingStatus.VALIDATED)
        for w in info.warnings:
            logger.warning("%s (%s): %s", doc_id, path.name, w)
        self.registry.save(meta)
        logger.info("Ingested %s as %s (%d pages)", path.name, doc_id, meta.page_count)
        return IngestionResult(metadata=meta)

    def ingest_directory(self, input_dir: Path | None = None) -> list[IngestionResult]:
        return [self.ingest_file(p) for p in discover_files(input_dir or self.settings.input_dir)]
