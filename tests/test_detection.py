from __future__ import annotations

import pymupdf
import pytest

from src.config.settings import Settings
from src.detection import PageDetector, classify_signals
from src.models.detection import PageSignals, PageType


def _types(path, settings: Settings) -> list[str]:
    with pymupdf.open(path) as doc:
        return [p.page_type.value for p in PageDetector(settings).detect(doc, "DOC_T").pages]


@pytest.mark.parametrize("fixture", ["digital_pdf", "table_pdf", "scanned_pdf", "mixed_pdf", "multipage_pdf"])
def test_detection_matches_ground_truth(fixture, request, settings: Settings):
    path, truth = request.getfixturevalue(fixture)
    assert _types(path, settings) == truth.page_types


def test_mixed_pdf_is_decided_per_page(mixed_pdf, settings: Settings):
    assert _types(mixed_pdf[0], settings) == ["DIGITAL", "SCANNED", "MIXED"]


def test_blank_page_is_unknown_not_scanned(settings: Settings):
    doc = pymupdf.open()
    doc.new_page()
    det = PageDetector(settings).detect(doc, "DOC_B").pages[0]
    assert det.page_type == PageType.UNKNOWN
    assert det.needs_additional_analysis


def test_no_text_without_images_is_not_scanned(settings: Settings):
    s = PageSignals(visible_text_chars=0, drawing_count=200, width=595, height=842)
    det = classify_signals(1, s, settings)
    assert det.page_type == PageType.UNKNOWN


def test_scanned_page_with_invisible_text_layer(settings: Settings):
    s = PageSignals(visible_text_chars=0, invisible_text_chars=900, image_area_ratio=1.0, image_count=1)
    det = classify_signals(1, s, settings)
    assert det.page_type == PageType.SCANNED
    assert any("invisible" in r for r in det.reasons)


def test_small_image_with_no_text_needs_analysis(settings: Settings):
    det = classify_signals(1, PageSignals(image_area_ratio=0.3, image_count=1), settings)
    assert det.page_type == PageType.UNKNOWN and det.needs_additional_analysis
