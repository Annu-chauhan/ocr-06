"""Document status registry: one JSON file per document in output/metadata (decision D3)."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.models.document import DocumentMetadata, ProcessingStatus, utc_now
from src.utils.fileio import atomic_write_text, safe_name, write_model_json
from src.utils.process import pid_alive

logger = logging.getLogger(__name__)

FINAL_SUCCESS_STATES = {ProcessingStatus.COMPLETED, ProcessingStatus.COMPLETED_WITH_REVIEW}
STATUS_FILE = re.compile(r"^DOC_[0-9a-f]+\.json$")  # status records only, not *_metrics.json etc.
INTERRUPTED_ERROR = ("interrupted: processing stopped because the server restarted while this document was "
                     "being processed (no active worker). Metadata and outputs were kept; upload the file "
                     "again (with Reprocess if outputs exist) to process it.")


def owner_is_gone(meta: DocumentMetadata, alive: Callable[[int], bool] = pid_alive) -> bool:
    """Startup-recovery rule for a PROCESSING record: missing (or unparsable) owner => orphaned;
    "api:<pid>" / "cli:<pid>" => orphaned only if that process is no longer running. A live or
    reused PID counts as alive, so the record is left unchanged."""
    owner = meta.processing_owner
    if not owner:
        return True
    _, _, pid_text = owner.partition(":")
    try:
        pid = int(pid_text)
    except ValueError:
        return True
    return not alive(pid)


class DocumentRegistry:
    def __init__(self, metadata_dir: Path, failed_dir: Path) -> None:
        self.metadata_dir = metadata_dir
        self.failed_dir = failed_dir

    def path_for(self, document_id: str) -> Path:
        return self.metadata_dir / f"{document_id}.json"

    def get(self, document_id: str) -> DocumentMetadata | None:
        path = self.path_for(document_id)
        if not path.exists():
            return None
        try:
            return DocumentMetadata.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            logger.error("Registry entry %s is unreadable: %s", path, exc)
            return None

    def is_processed(self, document_id: str) -> bool:
        meta = self.get(document_id)
        return meta is not None and meta.status in FINAL_SUCCESS_STATES

    def save(self, metadata: DocumentMetadata) -> None:
        """Status records are state, so they are updated in place (atomically)."""
        write_model_json(self.path_for(metadata.document_id), metadata)

    def record_failure(
        self, *, filename: str, document_id: str | None, stage: str, error: str, code: str,
        stages: list[dict[str, Any]] | None = None,
    ) -> Path:
        """Write a failure record to output/failed. Never overwrites: each failure gets its own file.
        `stages` (the pipeline stage trace) adds which stages completed and which were not executed."""
        stem = document_id or safe_name(Path(filename).stem)
        ts = utc_now().strftime("%Y%m%dT%H%M%S%f")
        path = self.failed_dir / f"{stem}_{ts}.json"
        payload = {
            "document_id": document_id,
            "filename": filename,
            "stage": stage,
            "code": code,
            "error": error,
            "failed_at": utc_now().isoformat(),
        }
        if stages is not None:
            payload["completed_stages"] = [s["name"] for s in stages if s["status"] == "completed"]
            payload["not_executed_stages"] = [s["name"] for s in stages if s["status"] == "not_executed"]
            payload["stages"] = stages
        atomic_write_text(path, json.dumps(payload, indent=2), overwrite=False)
        logger.error("Document %s failed at %s [%s]: %s", document_id or filename, stage, code, error)
        return path

    def mark_interrupted(self, is_orphaned: Callable[[DocumentMetadata], bool]) -> list[str]:
        """Mark documents left in PROCESSING with no active worker as INTERRUPTED.
        Only the status record is updated (atomically); no metadata, intermediate file or output is
        deleted. `is_orphaned` decides per record (e.g. skip documents a live CLI run may own)."""
        marked: list[str] = []
        left: list[str] = []
        if not self.metadata_dir.is_dir():
            return marked
        for path in sorted(self.metadata_dir.iterdir()):
            if not STATUS_FILE.match(path.name):
                continue
            meta = self.get(path.stem)
            if meta is None or meta.status != ProcessingStatus.PROCESSING:
                continue
            if not is_orphaned(meta):
                logger.info("Leaving %s in 'processing': owner %s is still running",
                            meta.document_id, meta.processing_owner)
                left.append(meta.document_id)
                continue
            self.save(meta.with_status(ProcessingStatus.INTERRUPTED, INTERRUPTED_ERROR))
            logger.warning("Marked %s (%s) as interrupted: it was left in 'processing' since %s (owner %s)",
                           meta.document_id, meta.filename, meta.updated_at.isoformat(), meta.processing_owner or "unknown")
            marked.append(meta.document_id)
        logger.info("Startup recovery: %d document(s) found in 'processing': %d marked interrupted %s, "
                    "%d left unchanged (owner still running) %s; no files, cache entries or job records deleted",
                    len(marked) + len(left), len(marked), marked, len(left), left)
        return marked
