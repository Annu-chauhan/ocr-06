"""Side-by-side review API: page images, thumbnails and search rendered from the stored PDF (PyMuPDF), plus the
extracted elements joined with their classification and review status.

Everything comes from the stored upload and the pipeline's saved outputs; nothing is synthesised. Highlight boxes
are produced only where the coordinate mapping is verified (see `display_box`); otherwise the element carries
`box: null` and a `box_reason`. Page numbers are the PDF's own 1-based page numbers, as stored by the pipeline.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pymupdf
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from src.api.uploads import is_valid_document_id, stored_pdf, upload_dir_for
from src.config.settings import Settings
from src.monitoring.audit import AuditLog

logger = logging.getLogger(__name__)

MIN_ZOOM, MAX_ZOOM = 0.25, 4.0
MAX_RENDER_SIDE_PX = 5000  # a page image is never rendered larger than this (memory bound)
THUMB_WIDTH_PX = 120
SEARCH_MAX_QUERY = 100
SEARCH_MAX_HITS = 500
SOURCES_WITH_VERIFIED_ROTATION = {"pymupdf"}  # text coordinates mapped with page.rotation_matrix (tested)
# PyMuPDF objects must not be shared between threads; every request opens the PDF under this lock.
_PDF_LOCK = threading.Lock()


@contextmanager
def open_pdf(path: Path) -> Iterator[pymupdf.Document]:
    with _PDF_LOCK:
        doc = pymupdf.open(path)
        try:
            yield doc
        finally:
            doc.close()


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Could not read %s: %s", path.name, type(exc).__name__)
        return None


# ---------------- page geometry ----------------

def page_geometry(page: pymupdf.Page) -> dict[str, Any]:
    r = page.rect  # visible page (CropBox), rotation applied
    return {
        "page_number": page.number + 1,
        "width": round(r.width, 2), "height": round(r.height, 2),
        "rotation": page.rotation,
        "cropped": page.cropbox != page.mediabox,
    }


def display_box(coords: dict[str, float] | None, source: str, page: pymupdf.Page) -> tuple[list[float] | None, str | None]:
    """Element coordinates -> box on the displayed (rendered) page, in points, or (None, reason).

    Verified on synthetic pages (tests/test_review_api.py):
      * PyMuPDF text: relative to the visible page, unrotated -> multiply by page.rotation_matrix.
      * OCR (tesseract): measured on the rendered visible page -> direct, only when the page is not rotated.
      * pdfplumber tables: direct, only on pages that are neither rotated nor cropped.
    Anything else is not drawn rather than guessed."""
    if not coords:
        return None, "no coordinates recorded for this element"
    rect = pymupdf.Rect(coords["x0"], coords["y0"], coords["x1"], coords["y1"])
    rotated, cropped = page.rotation != 0, page.cropbox != page.mediabox
    if source in SOURCES_WITH_VERIFIED_ROTATION:
        rect = rect * page.rotation_matrix
    elif source == "tesseract":
        if rotated:
            return None, "OCR coordinates on rotated pages are not verified"
    elif source == "pdfplumber":
        if rotated or cropped:
            return None, "table coordinates on rotated or cropped pages are not verified"
    else:
        return None, f"coordinate mapping for source '{source}' is not verified"
    rect.normalize()
    if rect.is_empty or not rect.intersects(page.rect):
        return None, "coordinates fall outside the visible page"
    return [round(v, 2) for v in (rect & page.rect)], None


# ---------------- elements ----------------

REVIEW_STATUS = {True: "needs_review", False: "ok"}


def review_elements(settings: Settings, document_id: str, pdf_path: Path | None) -> dict[str, Any]:
    md = settings.metadata_dir
    normalized = _read_json(md / f"{document_id}_normalized.json")
    if not normalized:
        raise HTTPException(status_code=404, detail="No extraction results for this document")
    cls = {c["element_id"]: c for c in (_read_json(md / f"{document_id}_classification.json") or {}).get("elements", [])}
    review = _read_json(settings.review_dir / f"{document_id}_review.json") or {}
    reasons: dict[str, list[str]] = {}
    for item in review.get("items", []):
        if item.get("element_id"):
            reasons.setdefault(item["element_id"], []).append(item.get("code") or item.get("reason") or "review")

    with (open_pdf(pdf_path) if pdf_path else _no_pdf()) as doc:
        out = []
        for page in normalized.get("pages", []):
            pg = doc[page["page_number"] - 1] if doc is not None and page["page_number"] <= doc.page_count else None
            for e in page.get("elements", []):
                c = cls.get(e["element_id"], {})
                attrs = e.get("attributes") or {}
                box, why = (display_box(e.get("coordinates"), e.get("source", ""), pg) if pg is not None
                            else (None, "original PDF not available"))
                needs = bool(c.get("needs_review")) or e["element_id"] in reasons
                out.append({
                    "element_id": e["element_id"],
                    "page_number": e["page_number"],
                    "element_type": e["element_type"],
                    "text": e.get("content", ""),
                    "extraction_source": e.get("source"),
                    "extraction_confidence": e.get("confidence"),  # OCR confidence (0-1) for OCR elements, else null
                    "category": c.get("category"),
                    "classification_confidence": c.get("confidence"),
                    "classification_method": c.get("method"),
                    "classification_reason": c.get("reason"),
                    "review_status": REVIEW_STATUS[needs],
                    "review_reasons": reasons.get(e["element_id"], []),
                    "coordinates": e.get("coordinates"),
                    "box": box, "box_reason": why,
                    "table_rows": attrs.get("rows"),
                    "key_values": [{"key": p.get("key"), "value": p.get("value")} for p in attrs.get("pairs", [])] or None,
                    "heading_level": attrs.get("heading_level"),
                    # Separate semantic pass (null for documents processed before it existed)
                    "semantic_label": attrs.get("semantic_label"),
                    "semantic_reason": attrs.get("semantic_reason"),
                    "flags": [f for f in ("image_text", "ocr_unreliable", "heading_suppressed", "toc_entries",
                                          "figure_text") if attrs.get(f)],
                })
        return {"document_id": document_id, "count": len(out), "elements": out}


def page_details(settings: Settings, document_id: str) -> dict[int, dict[str, Any]]:
    """Per page, from the pipeline's saved outputs: page-type detection, OCR quality and element count.
    Pages missing from the outputs (e.g. extraction never ran) get None values."""
    md = settings.metadata_dir
    detection = {p["page_number"]: p for p in (_read_json(md / f"{document_id}_pages.json") or {}).get("pages", [])}
    normalized = {p["page_number"]: p for p in (_read_json(md / f"{document_id}_normalized.json") or {}).get("pages", [])}
    out: dict[int, dict[str, Any]] = {}
    for n in set(detection) | set(normalized):
        d, q = detection.get(n), normalized.get(n)
        signals = (d or {}).get("signals") or {}
        out[n] = {
            "detection": {
                "page_type": d.get("page_type"), "confidence": d.get("confidence"),
                "visible_text_chars": signals.get("visible_text_chars"),
                "image_area_ratio": signals.get("image_area_ratio"),
                "reasons": d.get("reasons") or [],
                "needs_additional_analysis": d.get("needs_additional_analysis"),
            } if d else None,
            # Tesseract's own word confidence (0-100, word-weighted); not an accuracy measure.
            "ocr_quality": (q or {}).get("ocr_quality"),
            "element_count": len(q.get("elements", [])) if q else None,
        }
    return out


@contextmanager
def _no_pdf() -> Iterator[None]:
    yield None


# ---------------- router ----------------

def build_review_router(settings: Settings, audit: AuditLog) -> APIRouter:
    router = APIRouter()

    def pdf_or_404(document_id: str) -> Path:
        if not is_valid_document_id(document_id) or not upload_dir_for(settings, document_id).is_dir():
            raise HTTPException(status_code=404, detail="Unknown document")
        pdf = stored_pdf(settings, document_id)
        if pdf is None:
            raise HTTPException(status_code=404, detail="Original PDF not available")
        return pdf

    def page_or_404(doc: pymupdf.Document, page_number: int) -> pymupdf.Page:
        if not 1 <= page_number <= doc.page_count:
            raise HTTPException(status_code=404, detail=f"Page {page_number} does not exist (1-{doc.page_count})")
        return doc[page_number - 1]

    def png(pix: pymupdf.Pixmap) -> Response:
        return Response(pix.tobytes("png"), media_type="image/png",
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @router.get("/api/documents/{document_id}/viewer")
    def viewer(document_id: str) -> dict[str, Any]:
        with open_pdf(pdf_or_404(document_id)) as doc:
            info = {"document_id": document_id, "page_count": doc.page_count, "pages": [page_geometry(p) for p in doc]}
        details = page_details(settings, document_id)
        for p in info["pages"]:
            p.update(details.get(p["page_number"], {"detection": None, "ocr_quality": None, "element_count": None}))
        audit.record("review_opened", document_id=document_id)
        return info

    @router.get("/api/documents/{document_id}/pages/{page_number}/image")
    def page_image(document_id: str, page_number: int, zoom: float = Query(1.5)) -> Response:
        with open_pdf(pdf_or_404(document_id)) as doc:
            page = page_or_404(doc, page_number)
            z = min(MAX_ZOOM, max(MIN_ZOOM, zoom))
            z = min(z, MAX_RENDER_SIDE_PX / max(page.rect.width, page.rect.height))
            image = png(page.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False))
        audit.record("page_rendered", document_id=document_id, page=page_number)
        return image

    @router.get("/api/documents/{document_id}/pages/{page_number}/thumbnail")
    def thumbnail(document_id: str, page_number: int) -> Response:
        with open_pdf(pdf_or_404(document_id)) as doc:
            page = page_or_404(doc, page_number)
            z = THUMB_WIDTH_PX / max(1.0, page.rect.width)
            return png(page.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False))

    @router.get("/api/documents/{document_id}/search")
    def search(document_id: str, q: str = Query(..., min_length=1, max_length=SEARCH_MAX_QUERY)) -> dict[str, Any]:
        """Text search in the PDF's own text layer (scanned pages without a text layer cannot be searched).
        The query is never logged."""
        hits: list[dict[str, Any]] = []
        with open_pdf(pdf_or_404(document_id)) as doc:
            for page in doc:
                for r in page.search_for(q):
                    box = r * page.rotation_matrix
                    hits.append({"page_number": page.number + 1, "box": [round(v, 2) for v in box]})
                    if len(hits) >= SEARCH_MAX_HITS:
                        break
                if len(hits) >= SEARCH_MAX_HITS:
                    break
        audit.record("search", document_id=document_id, hits=len(hits))
        return {"hits": hits, "truncated": len(hits) >= SEARCH_MAX_HITS,
                "scope": "PDF text layer only; scanned pages without a text layer are not searchable here"}

    @router.get("/api/documents/{document_id}/elements")
    def elements(document_id: str, page: int | None = Query(None, ge=1)) -> dict[str, Any]:
        pdf = pdf_or_404(document_id)
        data = review_elements(settings, document_id, pdf)
        if page is not None:
            data["elements"] = [e for e in data["elements"] if e["page_number"] == page]
            data["count"] = len(data["elements"])
        return data

    return router
