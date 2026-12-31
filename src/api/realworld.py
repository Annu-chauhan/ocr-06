"""Real-world evaluation API (Phase A): human verification of extracted elements and metrics from those records.

Read:   GET  /api/realworld/taxonomy
        GET  /api/realworld/documents/{id}/annotations?mode=visible|screen_blind
        GET  /api/realworld/documents/{id}/history[?element_id=]
        GET  /api/realworld/metrics                      computed now from the stored verification records
        GET  /api/realworld/runs[/{run_id}]              saved evaluation snapshots (history / trend)
Write:  POST /api/realworld/documents/{id}/elements/{element_id}/verify   one reviewer verdict for one element
        POST /api/realworld/documents/{id}/document-type                  reviewer-assigned document type
        POST /api/realworld/runs                                           save a NEW evaluation snapshot

There is deliberately no bulk, import or prefill route: every verification is one explicit reviewer action.
Authorization follows the server-wide rules (src/api/security.py). Nothing here reprocesses a document, changes the
pipeline's outputs, reads the legacy reference files or calls an LLM.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from src.api.uploads import is_valid_document_id, upload_dir_for
from src.config.settings import Settings
from src.evaluation import realworld as rw
from src.ingestion.registry import DocumentRegistry
from src.monitoring.audit import AuditLog


class VerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verified_class: str | None = None
    status: str | None = None
    reviewer: str
    review_mode: str
    element_sha256: str
    based_on: str | None = None
    note: str | None = None


class DocumentTypeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_type: str
    reviewer: str
    based_on: str | None = None


def build_realworld_router(settings: Settings, registry: DocumentRegistry, audit: AuditLog) -> APIRouter:
    router = APIRouter(prefix="/api/realworld")
    store = rw.AnnotationStore(settings.realworld_annotations_dir)

    def doc_or_404(document_id: str) -> None:
        if not is_valid_document_id(document_id) or not upload_dir_for(settings, document_id).is_dir():
            raise HTTPException(status_code=404, detail="Unknown document")

    def http(exc: rw.RealWorldError) -> HTTPException:
        return HTTPException(status_code=exc.status,
                             detail={"error": exc.code, "message": str(exc), "current": exc.current})

    @router.get("/taxonomy")
    def taxonomy() -> dict[str, Any]:
        return rw.taxonomy()

    @router.get("/documents/{document_id}/annotations")
    def annotations(document_id: str, mode: str = Query("visible", pattern="^(visible|screen_blind)$")
                    ) -> dict[str, Any]:
        doc_or_404(document_id)
        try:
            return rw.document_annotations(store, settings.metadata_dir, document_id, mode)
        except rw.RealWorldError as exc:
            raise http(exc) from None

    @router.get("/documents/{document_id}/history")
    def history(document_id: str, element_id: str | None = Query(None, max_length=100)) -> dict[str, Any]:
        doc_or_404(document_id)
        return rw.document_history(store, settings.metadata_dir, document_id, element_id)

    @router.post("/documents/{document_id}/elements/{element_id}/verify")
    def verify(document_id: str, element_id: str, body: VerifyRequest) -> JSONResponse:
        doc_or_404(document_id)
        try:
            record, duplicate = rw.submit_verification(store, settings.metadata_dir, document_id, element_id,
                                                       body.model_dump())
        except rw.RealWorldError as exc:
            raise http(exc) from None
        if not duplicate:  # no reviewer name and no document text in the audit log
            audit.record("realworld_verification", document_id=document_id, element_id=element_id,
                         status=record["status"], review_mode=record["review_mode"])
        return JSONResponse(status_code=200 if duplicate else 201, content={"record": record, "duplicate": duplicate})

    @router.post("/documents/{document_id}/document-type")
    def document_type(document_id: str, body: DocumentTypeRequest) -> JSONResponse:
        doc_or_404(document_id)
        try:
            record, duplicate = rw.submit_document_type(store, settings.metadata_dir, document_id, body.model_dump())
        except rw.RealWorldError as exc:
            raise http(exc) from None
        if not duplicate:
            audit.record("realworld_document_type", document_id=document_id, document_type=record["document_type"])
        return JSONResponse(status_code=200 if duplicate else 201, content={"record": record, "duplicate": duplicate})

    def filenames() -> dict[str, str | None]:
        out = {}
        for doc in rw.uploaded_document_ids(settings.uploads_dir):
            meta = registry.get(doc)
            out[doc] = meta.filename if meta else None
        return out

    @router.get("/metrics")
    def metrics() -> dict[str, Any]:
        return rw.compute_metrics(store, settings.metadata_dir, settings.uploads_dir, filenames())

    @router.post("/runs", status_code=201)
    def save_run() -> dict[str, Any]:
        m = rw.compute_metrics(store, settings.metadata_dir, settings.uploads_dir, filenames())
        run = rw.save_run(settings.evaluation_dir, m)
        audit.record("realworld_run_saved", run_id=run["run_id"])
        return rw._run_headline(run)

    @router.get("/runs")
    def runs() -> dict[str, Any]:
        return {"runs": rw.list_runs(settings.evaluation_dir)}

    @router.get("/runs/{run_id}")
    def run(run_id: str) -> dict[str, Any]:
        r = rw.get_run(settings.evaluation_dir, run_id)
        if r is None:
            raise HTTPException(status_code=404, detail="Unknown run")
        return r

    return router
