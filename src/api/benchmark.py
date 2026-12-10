"""Model Evaluation & Benchmarking API.

Read:   GET  /api/evaluation/summary                              KPI cards + per-document benchmark status
        GET  /api/evaluation/documents/{id}/ground-truth          stored reference data (draft or verified)
        GET  /api/evaluation/documents/{id}/runs[/{run_id}]       evaluation history / one full run
        GET  /api/evaluation/documents/{id}/compare?a=&b=          compare two runs
Write:  PUT  /api/evaluation/documents/{id}/ground-truth          save a draft (clears any verification)
        POST /api/evaluation/documents/{id}/ground-truth/import   save an imported JSON file as a draft
        POST /api/evaluation/documents/{id}/ground-truth/prefill  draft from the extraction output (unconfirmed)
        POST /api/evaluation/documents/{id}/ground-truth/verify   explicit verification {verified_by, content_sha256}
        POST /api/evaluation/documents/{id}/evaluate              evaluate the current output against verified data

Authorization: the server-wide rules (src/api/security.py): the access token when PDFI_API_AUTH_TOKEN is set,
otherwise loopback-only access; state-changing requests must come from an allowed origin. Evaluation never
reprocesses a document and never changes the pipeline's outputs.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query

from src.api.kpis import _ocr_confidence
from src.api.review import _read_json
from src.api.uploads import is_valid_document_id, upload_dir_for
from src.config.settings import Settings
from src.evaluation import benchmark as bm
from src.evaluation.ground_truth import EXTRACTION_COMPONENTS, METHOD, read_ground_truth
from src.ingestion.registry import DocumentRegistry
from src.monitoring.audit import AuditLog

NO_BENCHMARK = "No verified benchmark available"


def build_benchmark_router(settings: Settings, registry: DocumentRegistry, audit: AuditLog) -> APIRouter:
    router = APIRouter(prefix="/api/evaluation")

    def doc_or_404(document_id: str) -> None:
        if not is_valid_document_id(document_id) or not upload_dir_for(settings, document_id).is_dir():
            raise HTTPException(status_code=404, detail="Unknown document")

    def bad(exc: bm.BenchmarkError) -> HTTPException:
        return HTTPException(status_code=422, detail=str(exc))

    def uploaded_ids() -> list[str]:
        d = settings.uploads_dir
        return sorted(x.name for x in d.iterdir() if x.is_dir() and is_valid_document_id(x.name)) if d.is_dir() else []

    @router.get("/summary")
    def summary() -> dict[str, Any]:
        docs, latest = [], []
        for i in uploaded_ids():
            meta = registry.get(i)
            status = bm.ground_truth_status(settings, i)
            runs = bm.list_runs(settings, i)
            run = bm.get_run(settings, i, runs[0]["run_id"]) if runs and status["state"] == "verified" else None
            current = bool(run and run["ground_truth"]["content_sha256"] == status.get("content_sha256"))
            docs.append({"document_id": i, "filename": meta.filename if meta else None,
                         "status": meta.status.value if meta else "unknown",
                         "has_output": (settings.metadata_dir / f"{i}_normalized.json").exists(),
                         "ground_truth": status, "runs": len(runs), "latest_run": runs[0] if runs else None,
                         "latest_run_uses_current_ground_truth": current})
            if run and current:
                latest.append(run)
        comps: dict[str, dict[str, Any]] = {}
        for k in (*EXTRACTION_COMPONENTS, "classification"):
            cs = [r["result"]["components"][k] for r in latest if k in r["result"]["components"]]
            correct, evaluated = sum(c["correct"] for c in cs), sum(c["evaluated"] for c in cs)
            scores = [c["score"] for c in cs if c["score"] is not None]
            comps[k] = {"value": round(sum(scores) / len(scores), 4) if scores else None, "documents": len(cs),
                        "evaluated": evaluated, "correct": correct,
                        "incorrect": sum(c["incorrect"] for c in cs), "unit": cs[0]["unit"] if cs else None}
        overall = [r["result"]["accuracy"] for r in latest if r["result"]["accuracy"] is not None]
        ocr = [_ocr_confidence(_read_json(settings.metadata_dir / f"{r['document_id']}_normalized.json") or {})
               for r in latest]
        weighted = [o for o in ocr if o["value"] is not None and o["words"]]
        return {
            "available": bool(latest), "message": None if latest else NO_BENCHMARK,
            "benchmark_documents": len(latest),
            "overall_accuracy": round(sum(overall) / len(overall), 4) if overall else None,
            "components": comps,
            "totals": {"evaluated_items": sum(r["result"]["totals"]["evaluated_items"] for r in latest),
                       "correct": sum(r["result"]["totals"]["correct"] for r in latest),
                       "incorrect": sum(r["result"]["totals"]["incorrect"] for r in latest)},
            "ocr_confidence": {
                "value": (round(sum(o["value"] * o["words"] for o in weighted) / sum(o["words"] for o in weighted), 4)
                          if weighted else None),
                "note": "Tesseract's own confidence on the benchmark documents; shown for context, not accuracy"},
            "method": {**METHOD, "aggregation": "Each card is the mean of the per-document scores of the latest "
                       "evaluation run of each document with verified ground truth (runs made with an older "
                       "version of the reference data are excluded). Counts are summed."},
            "documents": docs,
        }

    @router.get("/documents/{document_id}/ground-truth")
    def get_ground_truth(document_id: str) -> dict[str, Any]:
        doc_or_404(document_id)
        gt, reason = read_ground_truth(settings.ground_truth_dir, document_id)
        return {"status": bm.ground_truth_status(settings, document_id), "ground_truth": gt, "reason": reason}

    @router.put("/documents/{document_id}/ground-truth")
    def put_ground_truth(document_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        doc_or_404(document_id)
        try:
            status = bm.save_draft(settings, document_id, payload)
        except bm.BenchmarkError as exc:
            raise bad(exc) from None
        audit.record("ground_truth_saved", document_id=document_id)
        return status

    @router.post("/documents/{document_id}/ground-truth/import")
    def import_ground_truth(document_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """An imported file is always stored as an unverified draft, whatever its own `verified` field says."""
        doc_or_404(document_id)
        if payload.get("document_id") not in (None, document_id):
            raise HTTPException(status_code=422, detail="the imported file belongs to a different document")
        try:
            status = bm.save_draft(settings, document_id, payload, origin="imported")
        except bm.BenchmarkError as exc:
            raise bad(exc) from None
        audit.record("ground_truth_imported", document_id=document_id)
        return status

    @router.post("/documents/{document_id}/ground-truth/prefill")
    def prefill(document_id: str) -> dict[str, Any]:
        doc_or_404(document_id)
        normalized = _read_json(settings.metadata_dir / f"{document_id}_normalized.json")
        if not normalized:
            raise HTTPException(status_code=422, detail="no extraction output to start from")
        classification = _read_json(settings.metadata_dir / f"{document_id}_classification.json")
        try:
            status = bm.prefill_from_extraction(settings, document_id, normalized, classification)
        except bm.BenchmarkError as exc:
            raise bad(exc) from None
        audit.record("ground_truth_prefilled", document_id=document_id)
        return status

    @router.post("/documents/{document_id}/ground-truth/verify")
    def verify(document_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        doc_or_404(document_id)
        try:
            status = bm.verify(settings, document_id, str(payload.get("verified_by") or ""),
                               payload.get("content_sha256"))
        except bm.BenchmarkError as exc:
            raise bad(exc) from None
        audit.record("ground_truth_verified", document_id=document_id)
        return status

    @router.post("/documents/{document_id}/evaluate")
    def evaluate(document_id: str) -> dict[str, Any]:
        doc_or_404(document_id)
        try:
            run = bm.run_evaluation(settings, document_id)
        except bm.BenchmarkError as exc:
            raise bad(exc) from None
        audit.record("evaluation_run", document_id=document_id, run_id=run["run_id"])
        return run

    @router.get("/documents/{document_id}/runs")
    def runs(document_id: str) -> list[dict[str, Any]]:
        doc_or_404(document_id)
        return bm.list_runs(settings, document_id)

    @router.get("/documents/{document_id}/runs/{run_id}")
    def run(document_id: str, run_id: str) -> dict[str, Any]:
        doc_or_404(document_id)
        r = bm.get_run(settings, document_id, run_id)
        if r is None:
            raise HTTPException(status_code=404, detail="Unknown evaluation run")
        return r

    @router.get("/documents/{document_id}/compare")
    def compare(document_id: str, a: str = Query(...), b: str = Query(...)) -> dict[str, Any]:
        doc_or_404(document_id)
        ra, rb = bm.get_run(settings, document_id, a), bm.get_run(settings, document_id, b)
        if ra is None or rb is None:
            raise HTTPException(status_code=404, detail="Unknown evaluation run")
        return bm.compare_runs(ra, rb)

    return router
