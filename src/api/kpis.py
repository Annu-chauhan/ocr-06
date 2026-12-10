"""Operational KPI endpoints: per-document and portfolio figures computed from the saved pipeline outputs.

Only measured processing facts are reported here. Extraction accuracy needs verified ground truth and lives on the
Model Evaluation & Benchmarking page (src/api/benchmark.py). OCR confidence is Tesseract's own word confidence,
labelled as such, never accuracy. Missing data is reported as null (shown as N/A), never estimated.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from src.api.review import _read_json, review_elements
from src.api.uploads import is_valid_document_id, upload_dir_for
from src.config.settings import Settings
from src.ingestion.registry import DocumentRegistry

OCR_NOTE = "Tesseract's self-reported word confidence; not a measure of accuracy"
DURATION_NOTE = "sum of pipeline stage times of the latest run"
SUCCEEDED = ("completed", "completed_with_review")
FINISHED = (*SUCCEEDED, "failed")

DEFINITIONS = {
    "ocr_confidence": "Word-weighted mean of Tesseract's own word confidence over all OCR'd pages "
                      "(sum of page mean x words / total words). Tesseract's estimate, not accuracy. "
                      "N/A when no page needed OCR.",
    "total_pages": "Pages of the documents whose extraction output exists.",
    "elements_extracted": "Extracted elements with content (text, table cells or key-value pairs); image "
                          "placeholders and empty elements are not counted.",
    "elements_needing_review": "Extracted elements flagged for human review by classification (needs_review) "
                               "or listed in the document's review file.",
    "processing_seconds": "Sum of the pipeline stage times of each document's latest run.",
    "processing_success_rate": "Documents that finished successfully (completed or completed with review) / "
                               "documents whose processing finished (those + failed). Documents still queued, "
                               "processing or interrupted are not counted. N/A when none has finished.",
}


def _ocr_confidence(normalized: dict[str, Any]) -> dict[str, Any]:
    pages = normalized.get("pages", [])
    q = [p["ocr_quality"] for p in pages if p.get("ocr_quality") and p["ocr_quality"].get("words")]
    if q:
        words = sum(x["words"] for x in q)
        mean = sum(x["mean_word_confidence"] * x["words"] for x in q) / words
        return {"value": round(mean / 100, 4), "method": "word-weighted mean over OCR pages", "ocr_pages": len(q),
                "words": words, "note": OCR_NOTE}
    confs = [e["confidence"] for p in pages for e in p.get("elements", [])
             if e.get("source") == "tesseract" and isinstance(e.get("confidence"), (int, float))]
    if confs:  # outputs written before per-page OCR quality existed
        return {"value": round(sum(confs) / len(confs), 4), "method": "mean of OCR element confidences (older output)",
                "ocr_pages": len({e["page_number"] for p in pages for e in p.get("elements", [])
                                  if e.get("source") == "tesseract"}), "words": None, "note": OCR_NOTE}
    return {"value": None, "method": None, "ocr_pages": 0, "words": 0, "note": "no OCR was used for this document"}


def document_kpis(settings: Settings, registry: DocumentRegistry, document_id: str) -> dict[str, Any]:
    meta = registry.get(document_id)
    md = settings.metadata_dir
    normalized = _read_json(md / f"{document_id}_normalized.json")
    metrics = _read_json(md / f"{document_id}_metrics.json") or {}
    base = {"document_id": document_id, "filename": meta.filename if meta else None,
            "status": meta.status.value if meta else "unknown"}
    if not normalized:
        return {**base, "processed": False, "total_pages": meta.page_count if meta else None}
    elements = review_elements(settings, document_id, None)["elements"]
    timings = metrics.get("timings_seconds") or {}
    return {
        **base, "processed": True,
        "total_pages": len(normalized.get("pages", [])) or (meta.page_count if meta else None),
        "elements_total": len(elements),
        "elements_extracted": sum(1 for e in elements if e["element_type"] != "IMAGE" and (e["text"] or "").strip()),
        "elements_needing_review": sum(1 for e in elements if e["review_status"] == "needs_review"),
        "review_items": metrics.get("review_items"),
        "ocr_confidence": _ocr_confidence(normalized),
        "processing_seconds": round(sum(v for v in timings.values() if isinstance(v, (int, float))), 3) if timings else None,
        "processing_note": DURATION_NOTE,
    }


def build_kpi_router(settings: Settings, registry: DocumentRegistry) -> APIRouter:
    router = APIRouter()

    def uploaded_ids() -> list[str]:
        d = settings.uploads_dir
        return sorted(x.name for x in d.iterdir() if x.is_dir() and is_valid_document_id(x.name)) if d.is_dir() else []

    @router.get("/api/documents/{document_id}/kpis")
    def one(document_id: str) -> dict[str, Any]:
        if not is_valid_document_id(document_id) or not upload_dir_for(settings, document_id).is_dir():
            raise HTTPException(status_code=404, detail="Unknown document")
        return document_kpis(settings, registry, document_id)

    @router.get("/api/kpis")
    def portfolio() -> dict[str, Any]:
        docs = [document_kpis(settings, registry, i) for i in uploaded_ids()]
        done = [d for d in docs if d.get("processed")]
        ocr = [d["ocr_confidence"] for d in done if d["ocr_confidence"]["value"] is not None]
        weighted = [o for o in ocr if o["words"]]
        statuses = [d["status"] for d in docs]
        finished = sum(s in FINISHED for s in statuses)
        succeeded = sum(s in SUCCEEDED for s in statuses)
        return {
            "documents": len(docs), "processed": len(done),
            "total_pages": sum(d["total_pages"] or 0 for d in done),
            "elements_extracted": sum(d["elements_extracted"] for d in done),
            "elements_needing_review": sum(d["elements_needing_review"] for d in done),
            "processing_seconds": (round(sum(d["processing_seconds"] or 0 for d in done), 3)
                                   if any(d.get("processing_seconds") is not None for d in done) else None),
            "processing_success_rate": {
                "value": round(succeeded / finished, 4) if finished else None,
                "succeeded": succeeded, "failed": finished - succeeded, "finished": finished,
                "not_counted": {s: statuses.count(s) for s in sorted(set(statuses) - set(FINISHED))}},
            "ocr_confidence": {
                "value": (round(sum(o["value"] * o["words"] for o in weighted) / sum(o["words"] for o in weighted), 4)
                          if weighted else None),
                "documents_with_ocr": len(ocr),
                "method": "word-weighted over documents with per-page OCR quality" if weighted else None,
                "note": OCR_NOTE},
            "definitions": DEFINITIONS,
            "per_document": docs,
        }

    return router
