"""Safe handling of user uploads: extension, streamed size cap, PDF integrity, per-document storage.

Reuses the pipeline's own validator (`validate_pdf`) and content-hash document IDs, so an
upload is rejected for exactly the same reasons the pipeline would reject it.
"""

from __future__ import annotations

import logging
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

from src.config.settings import Settings
from src.ingestion import DocumentRegistry, compute_sha256, make_document_id
from src.ingestion.exceptions import PDFValidationError
from src.ingestion.validator import validate_pdf
from src.utils.fileio import safe_name

logger = logging.getLogger(__name__)

DOC_ID_RE = re.compile(r"^DOC_[0-9a-f]{12}$")
CHUNK = 1024 * 1024
INCOMING = ".incoming"

# validator error code -> HTTP status
_STATUS_BY_CODE = {
    "unsupported_extension": 415,
    "not_a_pdf": 415,
    "empty_file": 400,
    "file_too_large": 413,
    "unreadable_file": 400,
    "corrupted_pdf": 422,
    "encrypted_pdf": 422,
    "no_pages": 422,
}


class UploadError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


@dataclass
class StoredUpload:
    document_id: str
    path: Path
    filename: str
    size_bytes: int
    page_count: int


def is_valid_document_id(document_id: str) -> bool:
    return bool(DOC_ID_RE.fullmatch(document_id))


def upload_dir_for(settings: Settings, document_id: str) -> Path:
    if not is_valid_document_id(document_id):
        raise ValueError("invalid document id")
    return settings.uploads_dir / document_id


def stored_pdf(settings: Settings, document_id: str) -> Path | None:
    d = upload_dir_for(settings, document_id)
    pdfs = sorted(d.glob("*.pdf")) if d.is_dir() else []
    return pdfs[0] if pdfs else None


async def store_upload(upload: UploadFile, settings: Settings, registry: DocumentRegistry) -> StoredUpload:
    original = Path(upload.filename or "").name  # strip any client-supplied directories
    if not original:
        raise UploadError(400, "missing_filename", "No file name was provided")
    if Path(original).suffix.lower() != ".pdf":
        raise UploadError(415, "unsupported_extension", f"Only .pdf files are accepted (got '{Path(original).suffix or 'none'}')")

    incoming = settings.uploads_dir / INCOMING
    incoming.mkdir(parents=True, exist_ok=True)
    tmp = incoming / f"{uuid.uuid4().hex}.pdf"
    size = 0
    try:
        with tmp.open("wb") as fh:
            while chunk := await upload.read(CHUNK):
                size += len(chunk)
                if size > settings.max_file_size_bytes:
                    raise UploadError(413, "file_too_large",
                                      f"File exceeds the {settings.max_file_size_mb:g} MB limit")
                fh.write(chunk)
        try:
            info = validate_pdf(tmp, settings.max_file_size_bytes)
        except PDFValidationError as exc:
            registry.record_failure(filename=original, document_id=None, stage="upload_validation",
                                    error=str(exc), code=exc.code)
            raise UploadError(_STATUS_BY_CODE.get(exc.code, 422), exc.code, str(exc)) from exc

        document_id = make_document_id(compute_sha256(tmp))
        dest_dir = upload_dir_for(settings, document_id)
        dest_dir.mkdir(parents=True, exist_ok=True)
        existing = stored_pdf(settings, document_id)
        if existing is not None:  # identical bytes already stored: keep the first copy
            path = existing
        else:
            path = dest_dir / f"{safe_name(Path(original).stem)}.pdf"
            shutil.move(str(tmp), path)
        logger.info("Stored upload %s as %s (%d bytes, %d pages)", original, document_id, size, info.page_count)
        return StoredUpload(document_id=document_id, path=path, filename=original, size_bytes=size,
                            page_count=info.page_count)
    finally:
        tmp.unlink(missing_ok=True)
