"""Page-level DIGITAL / SCANNED / MIXED / UNKNOWN detection using PyMuPDF signals.

Each page is decided independently (a PDF may mix page kinds). Uncertain pages are marked
UNKNOWN and flagged `needs_additional_analysis`.

Decorative full-page backgrounds (e.g. a PowerPoint slide template) are recognised document-wide
and excluded from the image coverage, so they neither make a page MIXED nor get OCR'd. A
full-page image is decorative only if it covers >= 90% of the page, is reused on >= 3 pages or has
low visual detail, AND the page has selectable visible text and no OCR text layer. Genuine scans
(no visible text) and searchable scans (invisible OCR layer) are therefore never affected.
"""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import pymupdf

from src.config.settings import Settings
from src.models.detection import DocumentDetection, PageDetection, PageSignals, PageType

logger = logging.getLogger(__name__)

INVISIBLE_RENDER_MODE = 3
VECTOR_HEAVY_DRAWINGS = 50
LOW_CONFIDENCE = 0.7

BACKGROUND_MIN_COVERAGE = 0.9
BACKGROUND_MIN_REUSE_PAGES = 3
# "Low visual detail": evidence from a real slide template = edge density 0.0038, almost no dark ink.
# A scan of even a few text lines has dark ink above LOW_DETAIL_MAX_DARK_RATIO.
LOW_DETAIL_MAX_EDGE_DENSITY = 0.005
LOW_DETAIL_MAX_DARK_RATIO = 0.002
_DETAIL_MAX_SIDE = 1600  # downscale large images before measuring


def image_detail(doc: pymupdf.Document, xref: int) -> tuple[float, float] | None:
    """(edge density, dark-pixel ratio) of an embedded image, or None if it cannot be decoded."""
    try:
        pix = pymupdf.Pixmap(doc, xref)
        if pix.alpha:
            pix = pymupdf.Pixmap(pix, 0)
        if pix.colorspace is None or pix.colorspace.n != 1:
            pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
        while max(pix.width, pix.height) > _DETAIL_MAX_SIDE:
            pix.shrink(1)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[..., 0]
    except Exception as exc:  # unusual image types / masks: treat as not low-detail (safe side)
        logger.debug("image %d not measurable: %s", xref, exc)
        return None
    if arr.size == 0 or arr.shape[1] < 2:
        return None
    edges = float((np.abs(np.diff(arr.astype(np.int16), axis=1)) > 40).mean())
    return edges, float((arr < 96).mean())


def find_background_candidates(doc: pymupdf.Document) -> dict[int, str]:
    """Document-wide: xref -> reason for full-page images that look decorative (reused or low detail).
    The per-page guards (visible text, no OCR layer) are applied in measure_page."""
    pages_by_xref: dict[int, set[int]] = defaultdict(set)
    for page in doc:
        area = page.rect.get_area() or 1.0
        for info in page.get_image_info(xrefs=True):
            xref = info.get("xref") or 0
            if xref > 0 and (pymupdf.Rect(info["bbox"]) & page.rect).get_area() / area >= BACKGROUND_MIN_COVERAGE:
                pages_by_xref[xref].add(page.number)
    out: dict[int, str] = {}
    for xref, pages in pages_by_xref.items():
        if len(pages) >= BACKGROUND_MIN_REUSE_PAGES:
            out[xref] = f"same image reused as full-page background on {len(pages)} pages"
            continue
        detail = image_detail(doc, xref)
        if detail and detail[0] <= LOW_DETAIL_MAX_EDGE_DENSITY and detail[1] <= LOW_DETAIL_MAX_DARK_RATIO:
            out[xref] = f"low-detail full-page image (edge density {detail[0]:.4f}, dark ink {detail[1]:.4f})"
    return out


def _rect_area_ratio(rects: list[pymupdf.Rect], page_rect: pymupdf.Rect) -> tuple[float, float]:
    """(approximate union ratio capped at 1, largest single ratio) of rects clipped to the page."""
    page_area = page_rect.get_area() or 1.0
    areas = [(r & page_rect).get_area() for r in rects if not (r & page_rect).is_empty]
    if not areas:
        return 0.0, 0.0
    return min(1.0, sum(areas) / page_area), max(areas) / page_area


# Compatibility default only: production passes settings.detect_min_text_chars (PDFI_DETECT_MIN_TEXT_CHARS). Keep in sync with src/config/settings.py.
def measure_page(
    page: pymupdf.Page, backgrounds: dict[int, str] | None = None, min_text_chars: int = 25
) -> PageSignals:
    """`backgrounds`: document-wide decorative candidates (find_background_candidates)."""
    visible = invisible = 0
    try:
        for span in page.get_texttrace():
            n = sum(1 for ch in span.get("chars", ()) if chr(ch[0]).strip())
            if span.get("type") == INVISIBLE_RENDER_MODE or span.get("opacity", 1) == 0:
                invisible += n
            else:
                visible += n
    except Exception as exc:  # fall back to plain text extraction
        logger.debug("texttrace failed on page %d: %s", page.number + 1, exc)
        visible = len("".join(page.get_text("text").split()))

    text_rects = [pymupdf.Rect(b[:4]) for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    # Guards: only a page with selectable visible text and no OCR text layer can have a decorative
    # background (genuine scans and searchable scans keep their page image as content).
    backgrounds = backgrounds or {}
    eligible = visible >= min_text_chars and invisible < min_text_chars
    page_area = page.rect.get_area() or 1.0
    image_rects: list[pymupdf.Rect] = []
    bg_rects: list[pymupdf.Rect] = []
    bg_xrefs: list[int] = []
    for info in page.get_image_info(xrefs=True):
        rect = pymupdf.Rect(info["bbox"])
        xref = info.get("xref") or 0
        if (eligible and xref in backgrounds
                and (rect & page.rect).get_area() / page_area >= BACKGROUND_MIN_COVERAGE):
            bg_rects.append(rect)
            bg_xrefs.append(xref)
        else:
            image_rects.append(rect)
    text_ratio, _ = _rect_area_ratio(text_rects, page.rect)
    img_ratio, largest = _rect_area_ratio(image_rects, page.rect)
    bg_ratio, _ = _rect_area_ratio(bg_rects, page.rect)
    try:
        drawings = len(page.get_cdrawings())
    except Exception:
        drawings = 0

    return PageSignals(
        visible_text_chars=visible,
        invisible_text_chars=invisible,
        text_area_ratio=round(text_ratio, 4),
        image_count=len(image_rects),
        image_area_ratio=round(img_ratio, 4),
        largest_image_ratio=round(largest, 4),
        drawing_count=drawings,
        width=page.rect.width,
        height=page.rect.height,
        background_image_count=len(bg_rects),
        background_image_ratio=round(bg_ratio, 4),
        background_image_xrefs=sorted(set(bg_xrefs)),
        background_reason="; ".join(dict.fromkeys(backgrounds[x] for x in bg_xrefs)) or None,
    )


def classify_signals(page_number: int, s: PageSignals, settings: Settings) -> PageDetection:
    t_min, scan_r, mix_r = (
        settings.detect_min_text_chars,
        settings.detect_scanned_image_ratio,
        settings.detect_mixed_image_ratio,
    )
    reasons: list[str] = []
    has_text = s.visible_text_chars >= t_min

    if has_text and s.image_area_ratio >= scan_r:
        ptype, conf = PageType.MIXED, 0.8
        reasons.append(f"{s.visible_text_chars} visible chars + images cover {s.image_area_ratio:.0%} of page")
    elif has_text and s.image_area_ratio >= mix_r:
        ptype, conf = PageType.MIXED, 0.7
        reasons.append(f"digital text + image region ({s.image_area_ratio:.0%}) that may contain text")
    elif has_text:
        ptype, conf = PageType.DIGITAL, 0.95 if s.visible_text_chars >= 4 * t_min else 0.85
        reasons.append(f"{s.visible_text_chars} extractable visible chars, images {s.image_area_ratio:.0%}")
    elif s.image_area_ratio >= scan_r:
        ptype, conf = PageType.SCANNED, 0.9
        reasons.append(f"little/no visible text; image covers {s.image_area_ratio:.0%} of page")
        if s.invisible_text_chars:
            reasons.append(f"has invisible OCR text layer ({s.invisible_text_chars} chars); re-OCR for consistency")
    elif s.image_area_ratio >= mix_r:
        ptype, conf = PageType.UNKNOWN, 0.4
        reasons.append(f"little text and partial image coverage ({s.image_area_ratio:.0%}); needs OCR check")
    elif s.visible_text_chars > 0 and s.drawing_count < VECTOR_HEAVY_DRAWINGS:
        ptype, conf = PageType.DIGITAL, 0.6
        reasons.append(f"sparse digital text ({s.visible_text_chars} chars), no significant images")
    elif s.drawing_count >= VECTOR_HEAVY_DRAWINGS:
        ptype, conf = PageType.UNKNOWN, 0.3
        reasons.append(f"{s.drawing_count} vector drawings, almost no text: text may be outlined paths")
    else:
        ptype, conf = PageType.UNKNOWN, 0.5
        reasons.append("no text, images or drawings detected (blank page?)")

    if s.background_image_count:
        reasons.append(f"decorative full-page background excluded from image coverage ({s.background_reason})")

    return PageDetection(
        page_number=page_number,
        page_type=ptype,
        confidence=conf,
        reasons=reasons,
        signals=s,
        needs_additional_analysis=ptype == PageType.UNKNOWN or conf < LOW_CONFIDENCE,
    )


class PageDetector:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def detect_page(self, page: pymupdf.Page, backgrounds: dict[int, str] | None = None) -> PageDetection:
        signals = measure_page(page, backgrounds, self.settings.detect_min_text_chars)
        return classify_signals(page.number + 1, signals, self.settings)

    def detect(self, doc: pymupdf.Document, document_id: str) -> DocumentDetection:
        backgrounds = find_background_candidates(doc)
        pages = [self.detect_page(page, backgrounds) for page in doc]
        result = DocumentDetection(document_id=document_id, pages=pages)
        excluded = sum(1 for p in pages if p.signals.background_image_count)
        if excluded:
            logger.info("%s: decorative background excluded on %d page(s)", document_id, excluded)
        logger.info("%s page types: %s", document_id, result.summary())
        return result
