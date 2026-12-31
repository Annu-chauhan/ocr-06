"""Routes each page to the right parser based on its detected type and merges results
into the normalized PageExtraction contract with stable element IDs."""

from __future__ import annotations

import difflib
import logging
import re
from pathlib import Path

import pdfplumber
import pymupdf

from src.config.settings import Settings
from src.detection.page_detector import BACKGROUND_MIN_COVERAGE
from src.models.detection import DocumentDetection, PageDetection, PageType
from src.models.elements import (
    OCR_UNRELIABLE_PAGE,
    BoundingBox,
    DocumentExtraction,
    Element,
    ElementType,
    ExtractionSource,
    PageExtraction,
)
from src.parsing.digital import DigitalParser
from src.parsing.figures import build_figures
from src.parsing.ocr import OCRError, OCRParser

logger = logging.getLogger(__name__)

OCR_DUPLICATE_OVERLAP = 0.5
MIN_OCR_REGION_RATIO = 0.02
OCR_DUPLICATE_WORD_SHARE = 0.8   # OCR block whose words are (almost) all in overlapping digital text
OCR_DUPLICATE_SIMILARITY = 0.8   # near-identical text of two overlapping OCR blocks
TABLE_DUPLICATE_OVERLAP = 0.8


def make_element_id(document_id: str, page_number: int, index: int) -> str:
    return f"{document_id}_P{page_number:03d}_E{index:03d}"


def merge_regions(rects: list[pymupdf.Rect]) -> list[pymupdf.Rect]:
    """Union overlapping rectangles (transitively) so every area is OCR'd exactly once."""
    merged = [pymupdf.Rect(r) for r in rects]
    changed = True
    while changed:
        changed = False
        out: list[pymupdf.Rect] = []
        for r in merged:
            for i, m in enumerate(out):
                if r.intersects(m):
                    out[i] = m | r
                    changed = True
                    break
            else:
                out.append(r)
        merged = out
    return merged


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _filled_cells(e: Element) -> int:
    return sum(1 for row in e.attributes.get("rows", []) for c in row if c)


def dedupe_ocr(ocr: list[Element], digital_text: list[Element]) -> list[Element]:
    """Drop OCR elements that duplicate digital text or another OCR element (content preserved:
    a dropped element's text exists in the element that is kept)."""
    kept: list[Element] = []
    tables = sorted((o for o in ocr if o.element_type == ElementType.TABLE), key=_filled_cells, reverse=True)
    texts = [o for o in ocr if o.element_type != ElementType.TABLE]
    for t in tables:
        if t.coordinates and any(  # pre-existing rule: OCR output mostly covered by digital text
            d.coordinates and t.coordinates.overlap_fraction(d.coordinates) > OCR_DUPLICATE_OVERLAP for d in digital_text
        ):
            continue
        if t.coordinates and any(
            k.coordinates and max(t.coordinates.overlap_fraction(k.coordinates),
                                  k.coordinates.overlap_fraction(t.coordinates)) > TABLE_DUPLICATE_OVERLAP
            for k in kept
        ):
            continue
        kept.append(t)
    kept_texts: list[Element] = []
    for o in texts:
        c = o.coordinates
        if c is None:
            kept_texts.append(o)
            continue
        near = [d for d in digital_text if d.coordinates and c.intersection_area(d.coordinates) > 0]
        if any(c.overlap_fraction(d.coordinates) > OCR_DUPLICATE_OVERLAP for d in near):
            continue
        words = _words(o.content)
        digital_words = {w for d in near for w in _words(d.content)}
        if words and sum(w in digital_words for w in words) / len(words) >= OCR_DUPLICATE_WORD_SHARE:
            continue
        norm = " ".join(words)
        if any(
            k.coordinates and max(c.overlap_fraction(k.coordinates), k.coordinates.overlap_fraction(c)) > OCR_DUPLICATE_OVERLAP
            and difflib.SequenceMatcher(None, norm, " ".join(_words(k.content))).ratio() >= OCR_DUPLICATE_SIMILARITY
            for k in kept_texts
        ):
            continue
        kept_texts.append(o)
    return kept + kept_texts


def ocr_page_quality(elements: list[Element], unreliable_page_below: float,
                     regions: list[dict] | None = None) -> dict | None:
    """Word-weighted OCR confidence of a page (None when the page has no OCR output).

    Tesseract's own engine confidence, not accuracy: each element's confidence is the mean of its word
    confidences (words with conf -1 or empty text are ignored at OCR time), and the page value is the
    word-weighted mean of those, i.e. the mean over all of the page's words. `regions` (optional, one dict per
    OCR pass) adds diagnostics: PSM, DPI, preprocessing steps and timings; existing keys keep their meaning."""
    ocr = [e for e in elements if e.source == ExtractionSource.TESSERACT and "ocr_word_count" in e.attributes]
    words = sum(int(e.attributes["ocr_word_count"]) for e in ocr)
    if not ocr or not words:
        return None
    mean = sum(float(e.attributes["ocr_mean_confidence"]) * int(e.attributes["ocr_word_count"]) for e in ocr) / words
    return {
        "mean_word_confidence": round(mean, 2), "words": words, "ocr_elements": len(ocr),
        "unreliable_elements": sum(bool(e.attributes.get("ocr_unreliable")) for e in ocr),
        "unreliable_page": mean < unreliable_page_below,
        **(_ocr_diagnostics(regions) if regions else {}),
    }


def _ocr_diagnostics(regions: list[dict]) -> dict:
    steps = sorted({s for r in regions for s in r.get("preprocessing", [])})
    out = {
        "psm": sorted({r["psm"] for r in regions}), "dpi": sorted({r["dpi"] for r in regions}),
        "preprocessing": steps, "ocr_passes": len(regions),
        "preprocess_seconds": round(sum(r.get("preprocess_ms", 0) for r in regions) / 1000, 3),
        "ocr_seconds": round(sum(r.get("ocr_ms", 0) for r in regions) / 1000, 3),
    }
    orientations = [r["orientation"] for r in regions if r.get("orientation")]
    if orientations:
        out["orientation"] = orientations
    fallbacks = [r["threshold_fallback"] for r in regions if r.get("threshold_fallback")]
    if fallbacks:
        out["threshold_fallback"] = fallbacks
    return out


def applied_page_rotation(elements: list[Element]) -> int:
    """Clockwise rotation (90/180/270) that OCR orientation correction applied to this whole page, else 0.

    Only a page whose text elements all come from OCR and all report the same applied rotation qualifies (a scanned
    or OCR-fallback page with the opt-in PDFI_OCR_ORIENTATION). Mixed pages and region OCR never qualify."""
    text = [e for e in elements if e.element_type != ElementType.IMAGE]
    if not text or any(e.source != ExtractionSource.TESSERACT for e in text):
        return 0
    rotations = {int((e.attributes.get("ocr_orientation") or {}).get("applied") or 0) for e in text}
    return rotations.pop() if len(rotations) == 1 and rotations <= {90, 180, 270} else 0


def _upright_point(x: float, y: float, w: float, h: float, rotation: int) -> tuple[float, float]:
    """Page-space point -> the upright (orientation-corrected) frame, for a page rotated clockwise by `rotation`."""
    if rotation == 90:
        return h - y, x
    if rotation == 180:
        return w - x, h - y
    if rotation == 270:
        return y, w - x
    return x, y


def upright_box(c: BoundingBox, w: float, h: float, rotation: int) -> BoundingBox:
    """A page-space box in the upright frame of a page rotated clockwise by `rotation` (page size w x h)."""
    pts = [_upright_point(x, y, w, h, rotation) for x, y in ((c.x0, c.y0), (c.x1, c.y0), (c.x0, c.y1), (c.x1, c.y1))]
    return BoundingBox(x0=min(p[0] for p in pts), y0=min(p[1] for p in pts),
                       x1=max(p[0] for p in pts), y1=max(p[1] for p in pts))


def element_upright_rotation(e: Element) -> int:
    """The rotation of the upright frame an element was ordered in (S6, opt-in), else 0."""
    if not e.attributes.get("reading_order_frame"):
        return 0
    return int((e.attributes.get("ocr_orientation") or {}).get("applied") or 0)


def reading_order(elements: list[Element], page_size: tuple[float, float] | None = None,
                  rotation: int = 0) -> list[Element]:
    """Top-to-bottom, then left-to-right. With a rotation (opt-in PDFI_OCR_UPRIGHT_LAYOUT) the order is taken
    in the upright frame of the orientation-corrected page; coordinates stay in page space either way."""
    upright = bool(rotation and page_size)

    def key(e: Element) -> tuple[float, float]:
        c = e.coordinates
        if not c:
            return (float("inf"), float("inf"))
        if not upright:
            return (round(c.y0, 0), c.x0)
        u = upright_box(c, page_size[0], page_size[1], rotation)
        return (round(u.y0, 0), u.x0)

    return sorted(elements, key=key)


class DocumentParser:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.digital = DigitalParser()
        self.ocr = OCRParser(settings)

    def _ocr(self, page: pymupdf.Page, doc_id: str, warnings: list[str], clip: pymupdf.Rect | None = None,
             stats: list[dict] | None = None) -> list[Element]:
        try:
            return self.ocr.parse_region(page, doc_id, clip, diagnostics=warnings, stats=stats)
        except OCRError as exc:
            warnings.append(f"ocr_failed: {exc}")
            logger.error("%s page %d: %s", doc_id, page.number + 1, exc)
            return []

    def parse_page(
        self, page: pymupdf.Page, plumber_page: pdfplumber.page.Page | None, det: PageDetection, doc_id: str
    ) -> PageExtraction:
        warnings: list[str] = []
        elements: list[Element] = []
        sources: set[ExtractionSource] = set()
        ocr_stats: list[dict] = []  # one entry per OCR pass on this page (diagnostics only)
        vector_figures: list[dict] = []  # S3: vector figure candidates from the digital parser

        if det.page_type in (PageType.DIGITAL, PageType.MIXED, PageType.UNKNOWN):
            digital, w = self.digital.parse_page(page, plumber_page, doc_id, figure_candidates=vector_figures)
            warnings += w
            elements += digital

        if det.page_type == PageType.SCANNED:
            elements = self._ocr(page, doc_id, warnings, stats=ocr_stats)
        elif det.page_type == PageType.MIXED:
            # OCR only meaningful content images, each pixel once; drop OCR output that repeats
            # digital text or other OCR output.
            page_area = page.rect.get_area() or 1.0
            background = set(det.signals.background_image_xrefs)
            digital_text = [e for e in elements if e.element_type != ElementType.IMAGE]
            regions: list[pymupdf.Rect] = []
            skipped_bg = 0
            for img in (e for e in elements if e.element_type == ElementType.IMAGE):
                rect = pymupdf.Rect(img.coordinates.x0, img.coordinates.y0, img.coordinates.x1, img.coordinates.y1)
                ratio = rect.get_area() / page_area
                if img.attributes.get("xref") in background and ratio >= BACKGROUND_MIN_COVERAGE:
                    img.attributes["decorative_background"] = True  # kept as an element, not OCR'd
                    skipped_bg += 1
                    continue
                if ratio >= MIN_OCR_REGION_RATIO:
                    regions.append(rect)
            merged = merge_regions(regions)
            ocr_out: list[Element] = []
            for rect in merged:
                for o in self._ocr(page, doc_id, warnings, clip=rect, stats=ocr_stats):
                    o.attributes["ocr_region"] = [round(v, 1) for v in rect]
                    ocr_out.append(o)
            kept = dedupe_ocr(ocr_out, digital_text)
            elements += kept
            if skipped_bg or len(merged) != len(regions) or len(kept) != len(ocr_out):
                warnings.append(
                    f"ocr_regions: {len(regions)} content image region(s) -> {len(merged)} OCR pass(es); "
                    f"{skipped_bg} decorative background(s) not OCR'd; "
                    f"{len(ocr_out) - len(kept)} duplicate OCR element(s) removed")
        elif det.page_type == PageType.UNKNOWN:
            text_chars = sum(len(e.content) for e in elements if e.element_type != ElementType.IMAGE)
            if text_chars < self.settings.detect_min_text_chars:
                ocr_elements = self._ocr(page, doc_id, warnings, stats=ocr_stats)
                warnings.append(f"UNKNOWN page resolved by OCR fallback ({len(ocr_elements)} blocks)")
                elements = [e for e in elements if e.element_type == ElementType.IMAGE] + ocr_elements
            else:
                warnings.append("UNKNOWN page resolved by digital extraction")

        rotation = applied_page_rotation(elements) if self.settings.ocr_upright_layout else 0
        ordered = reading_order(elements, (page.rect.width, page.rect.height), rotation)
        if rotation:  # S6: marks the page for the structure pass (no column detection in the rotated frame)
            for el in ordered:
                el.attributes["reading_order_frame"] = f"upright_{rotation}cw"
        for i, el in enumerate(ordered, start=1):
            el.element_id = make_element_id(doc_id, det.page_number, i)
            sources.add(el.source)
        if not any(e.element_type != ElementType.IMAGE for e in ordered):
            warnings.append("no_text_extracted")
        try:  # S3: page-level figure entities; additive, they only reference elements by ID
            figures = build_figures(page, ordered, vector_figures, doc_id, det.page_number)
        except Exception as exc:
            warnings.append(f"figure_entities_failed: {exc}")
            logger.warning("%s page %d: figure entities failed: %s", doc_id, det.page_number, exc)
            figures = []
        quality = ocr_page_quality(ordered, self.settings.ocr_unreliable_page_confidence, ocr_stats)
        if quality and quality["unreliable_page"]:
            warnings.append(
                f"{OCR_UNRELIABLE_PAGE}: mean OCR word confidence {quality['mean_word_confidence']:.0f} < "
                f"{self.settings.ocr_unreliable_page_confidence:.0f} over {quality['words']} words; possible "
                f"handwriting or illegible scan; {quality['unreliable_elements']}/{quality['ocr_elements']} OCR "
                "element(s) marked unreliable (kept, listed separately, sent to review)")

        return PageExtraction(
            document_id=doc_id,
            page_number=det.page_number,
            page_type=det.page_type,
            width=page.rect.width,
            height=page.rect.height,
            elements=ordered,
            sources_used=sorted(sources),
            warnings=warnings,
            ocr_quality=quality,
            figures=figures,
        )

    def parse(self, path: Path, detection: DocumentDetection) -> DocumentExtraction:
        doc_id = detection.document_id
        pages: list[PageExtraction] = []
        with pymupdf.open(path) as doc, pdfplumber.open(path) as pdf:
            for det in detection.pages:
                page = doc[det.page_number - 1]
                plumber_page = pdf.pages[det.page_number - 1] if det.page_type != PageType.SCANNED else None
                pages.append(self.parse_page(page, plumber_page, det, doc_id))
        return DocumentExtraction(document_id=doc_id, pages=pages)
