"""Document-level contracts: metadata and processing status."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field


class ProcessingStatus(StrEnum):
    UPLOADED = "uploaded"
    VALIDATED = "validated"
    PROCESSING = "processing"
    COMPLETED = "completed"
    COMPLETED_WITH_REVIEW = "completed_with_review"
    FAILED = "failed"
    DUPLICATE = "duplicate"
    # Left in PROCESSING by a server that stopped mid-run (no active worker). Not final: re-upload
    # (or Reprocess) runs it again. Metadata and any outputs are kept.
    INTERRUPTED = "interrupted"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class DocumentMetadata(BaseModel):
    document_id: str
    filename: str
    source_path: Path
    file_size_bytes: int = Field(ge=0)
    sha256: str
    page_count: int = Field(default=0, ge=0)
    pdf_version: str | None = None
    title: str | None = None
    author: str | None = None
    producer: str | None = None
    creator: str | None = None
    is_encrypted: bool = False
    status: ProcessingStatus = ProcessingStatus.UPLOADED
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    ingested_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    processing_owner: str | None = None  # "api:<pid>" / "cli:<pid>" of the run that set PROCESSING

    def with_status(self, status: ProcessingStatus, error: str | None = None) -> DocumentMetadata:
        return self.model_copy(update={"status": status, "error": error, "updated_at": utc_now()})
