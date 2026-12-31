"""Fix #2: decorative full-page backgrounds, OCR region selection/merging (no document-specific data)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from src.detection import PageDetector
from src.models.detection import PageType
from src.models.elements import ElementType, ExtractionSource
from src.parsing import DocumentParser
from tests.conftest import requires_tesseract

SLIDE = pymupdf.Rect(0, 0, 960, 540)


def _png(draw, w: float = 640, h: float = 360, dpi: int = 72) -> bytes:
    d = pymupdf.open()
    p = d.new_page(width=w, height=h)
    draw(p)
    png = p.get_pixmap(dpi=dpi).tobytes("png")
    d.close()
    return png


def _template(p: pymupdf.Page) -> None:  # low-detail pastel slide template
    p.draw_rect(p.rect, color=None, fill=(0.97, 0.96, 0.99))
    p.draw_circle((40, 40), 90, color=None, fill=(0.93, 0.92, 0.97))


def _detailed(p: pymupdf.Page) -> None:  # text-rich image (not low detail)
    for i in range(16):
        p.insert_text((20, 22 + i * 21), f"Line {i} of a scanned document with plenty of readable text", fontsize=13)


def _screenshot(p: pymupdf.Page) -> None:
    for i, line in enumerate(("Category Name   Seller   OEM", "Domestic Coal   17   0", "Passenger Car   10   10")):
        p.insert_text((20, 50 + i * 40), line, fontsize=22)


SLIDE_TEXT = "Business opportunities for sellers on the marketplace portal"


def _deck(path: Path, pages: int, background: bytes | None, *, visible: str | None = SLIDE_TEXT,
          invisible: str | None = None, screenshot: pymupdf.Rect | None = None, reuse: bool = True) -> Path:
    doc = pymupdf.open()
    bg_xref = shot_xref = 0
    shot = _png(_screenshot, 500, 260, dpi=144) if screenshot else None
    for _ in range(pages):
        page = doc.new_page(width=SLIDE.width, height=SLIDE.height)
        if background:
            bg_xref = page.insert_image(SLIDE, xref=bg_xref) if (reuse and bg_xref) else page.insert_image(SLIDE, stream=background)
        if shot:
            shot_xref = page.insert_image(screenshot, xref=shot_xref) if shot_xref else page.insert_image(screenshot, stream=shot)
        if visible:
            page.insert_text((60, 80), visible, fontsize=20)
        if invisible:
            page.insert_text((60, 300), invisible, fontsize=11, render_mode=3)
    doc.save(path)
    doc.close()
    return path


def _detect(path: Path, settings):
    with pymupdf.open(path) as doc:
        return PageDetector(settings).detect(doc, "DOC_BG").pages


# ---------------- detection ----------------

def test_reused_template_background_with_selectable_text_is_digital(tmp_path, settings):
    pages = _detect(_deck(tmp_path / "d.pdf", 3, _png(_detailed)), settings)
    for p in pages:
        assert p.page_type == PageType.DIGITAL
        s = p.signals
        assert s.background_image_count == 1 and s.background_image_ratio == 1.0 and s.image_area_ratio == 0
        assert "reused as full-page background on 3 pages" in s.background_reason
        assert any("decorative full-page background excluded" in r for r in p.reasons)


def test_low_detail_background_on_single_page_is_excluded(tmp_path, settings):
    (p,) = _detect(_deck(tmp_path / "d.pdf", 1, _png(_template)), settings)
    assert p.page_type == PageType.DIGITAL and "low-detail" in p.signals.background_reason


def test_detailed_full_page_image_on_one_page_is_kept_as_content(tmp_path, settings):
    (p,) = _detect(_deck(tmp_path / "d.pdf", 1, _png(_detailed)), settings)
    assert p.page_type == PageType.MIXED and p.signals.background_image_count == 0
    assert p.signals.image_area_ratio == 1.0


def test_two_page_reuse_is_not_enough(tmp_path, settings):
    pages = _detect(_deck(tmp_path / "d.pdf", 2, _png(_detailed)), settings)
    assert [p.page_type for p in pages] == [PageType.MIXED, PageType.MIXED]


def test_full_page_scans_stay_scanned_even_if_image_is_reused(tmp_path, settings):
    pages = _detect(_deck(tmp_path / "d.pdf", 3, _png(_detailed), visible=None), settings)
    assert all(p.page_type == PageType.SCANNED and p.signals.background_image_count == 0 for p in pages)


def test_searchable_scans_keep_their_page_image(tmp_path, settings):
    ocr_layer = "Invisible OCR text layer of a searchable scanned page " * 3
    pages = _detect(_deck(tmp_path / "d.pdf", 3, _png(_detailed), visible=None, invisible=ocr_layer), settings)
    for p in pages:
        assert p.page_type == PageType.SCANNED and p.signals.background_image_count == 0
        assert any("invisible OCR text layer" in r for r in p.reasons)


def test_visible_text_plus_ocr_layer_is_never_treated_as_background(tmp_path, settings):
    ocr_layer = "Invisible OCR text layer of a searchable scanned page " * 3
    pages = _detect(_deck(tmp_path / "d.pdf", 3, _png(_detailed), invisible=ocr_layer), settings)
    assert all(p.page_type == PageType.MIXED and p.signals.background_image_count == 0 for p in pages)


def test_screenshot_on_template_slide_is_still_mixed(tmp_path, settings):
    shot = pymupdf.Rect(100, 150, 600, 410)  # 24% of the slide
    pages = _detect(_deck(tmp_path / "d.pdf", 3, _png(_template), screenshot=shot), settings)
    for p in pages:
        assert p.page_type == PageType.MIXED and p.signals.background_image_count == 1
        assert p.signals.image_area_ratio == pytest.approx(shot.get_area() / SLIDE.get_area(), abs=0.01)


# ---------------- parsing: only content images are OCR'd, each area once ----------------

def _parse_spying(path: Path, settings):
    with pymupdf.open(path) as doc:
        det = PageDetector(settings).detect(doc, "DOC_BG")
    parser = DocumentParser(settings)
    calls: list[pymupdf.Rect | None] = []
    original = parser.ocr.parse_region

    def spy(page, doc_id, clip=None, diagnostics=None, **kwargs):
        calls.append(clip)
        return original(page, doc_id, clip, diagnostics=diagnostics, **kwargs)

    parser.ocr.parse_region = spy
    return parser.parse(path, det), calls


@requires_tesseract
def test_template_background_not_ocrd_but_screenshot_text_is(tmp_path, settings):
    shot = pymupdf.Rect(100, 150, 600, 410)
    ex, calls = _parse_spying(_deck(tmp_path / "d.pdf", 3, _png(_template), screenshot=shot), settings)
    assert len(calls) == 3  # one OCR pass per page: the screenshot only
    assert all(c is not None and abs(c.get_area() - shot.get_area()) < 1 for c in calls)
    for page in ex.pages:
        ocr_text = " ".join(e.content for e in page.elements if e.source == ExtractionSource.TESSERACT)
        assert "Domestic" in ocr_text and "Passenger" in ocr_text
        assert sum(SLIDE_TEXT in e.content for e in page.elements) == 1  # digital text not duplicated
        bg = [e for e in page.elements if e.element_type == ElementType.IMAGE and e.attributes.get("decorative_background")]
        assert len(bg) == 1  # background kept as an element, flagged, not OCR'd
        assert any("decorative background(s) not OCR'd" in w for w in page.warnings)


@requires_tesseract
def test_overlapping_images_are_ocrd_once_without_duplicates(tmp_path, settings):
    doc = pymupdf.open()
    page = doc.new_page(width=SLIDE.width, height=SLIDE.height)
    page.insert_text((60, 80), SLIDE_TEXT, fontsize=20)
    page.insert_image(pymupdf.Rect(100, 150, 600, 410), stream=_png(_screenshot, 500, 260, dpi=144))
    page.insert_image(pymupdf.Rect(520, 120, 760, 260), stream=_png(_template, 240, 140))  # overlaps the first
    path = tmp_path / "overlap.pdf"
    doc.save(path)
    doc.close()
    ex, calls = _parse_spying(path, settings)
    assert ex.pages[0].page_type == PageType.MIXED
    assert len(calls) == 1  # the two overlapping regions were merged into one OCR pass
    ocr = [e for e in ex.pages[0].elements if e.source == ExtractionSource.TESSERACT]
    assert " ".join(e.content for e in ocr).count("Domestic") == 1
