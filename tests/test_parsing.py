from __future__ import annotations

import difflib
import re

import numpy as np
import pymupdf

from src.config.settings import Settings
from src.detection import PageDetector
from src.evaluation import synthetic
from src.models.elements import DocumentExtraction, ElementType, ExtractionSource
from src.parsing import DocumentParser
from src.parsing.ruling import detect_and_remove_lines, find_grids
from tests.conftest import requires_tesseract


def _parse(path, settings: Settings) -> DocumentExtraction:
    with pymupdf.open(path) as doc:
        det = PageDetector(settings).detect(doc, "DOC_TEST")
    return DocumentParser(settings).parse(path, det)


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def _similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def test_digital_text_blocks_with_provenance(digital_pdf, settings):
    ex = _parse(digital_pdf[0], settings)
    els = ex.elements
    ids = [e.element_id for e in els]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"DOC_TEST_P\d{3}_E\d{3}", i) for i in ids)
    assert all(e.coordinates is not None and e.source == ExtractionSource.PYMUPDF for e in els)
    for page, truth in zip(ex.pages, digital_pdf[1].page_texts, strict=True):
        extracted = _norm(" ".join(e.content for e in page.elements))
        missing = [ln for ln in truth.splitlines() if _norm(ln) not in extracted]
        assert not missing, missing
    assert ex.pages[0].elements[0].content == "ACME Corporation - Confidential"  # reading order: header first


def test_digital_table_extracted_by_pdfplumber(table_pdf, settings):
    ex = _parse(table_pdf[0], settings)
    tables = [e for e in ex.elements if e.element_type == ElementType.TABLE]
    assert len(tables) == 1
    assert tables[0].source == ExtractionSource.PDFPLUMBER
    assert tables[0].attributes["rows"] == synthetic.TABLE_ROWS
    # table text must not also appear as separate text blocks (no duplication)
    others = [e.content for e in ex.elements if e.element_type != ElementType.TABLE]
    assert not any("Scanning service" in c for c in others)


@requires_tesseract
def test_scanned_pdf_ocr_text_accuracy(scanned_pdf, settings):
    ex = _parse(scanned_pdf[0], settings)
    for page, truth in zip(ex.pages, scanned_pdf[1].page_texts, strict=True):
        assert all(e.source == ExtractionSource.TESSERACT for e in page.elements)
        text = "\n".join(e.content for e in page.elements)
        assert _similarity(text, truth) > 0.85
        assert all(e.confidence is not None for e in page.elements)


@requires_tesseract
def test_mixed_pdf_page_by_page(mixed_pdf, settings):
    ex = _parse(mixed_pdf[0], settings)
    p1, p2, p3 = ex.pages
    assert p1.sources_used == [ExtractionSource.PYMUPDF]
    assert p2.sources_used == [ExtractionSource.TESSERACT]
    tables = [e for e in p2.elements if e.element_type == ElementType.TABLE]
    assert len(tables) == 1
    cells = [c for row in tables[0].attributes["rows"] for c in row]
    truth = [c for row in synthetic.TABLE_ROWS for c in row]
    exact = sum(1 for a, b in zip(cells, truth, strict=False) if a == b) / len(truth)
    assert exact >= 0.8, tables[0].attributes["rows"]
    assert set(p3.sources_used) == {ExtractionSource.PYMUPDF, ExtractionSource.TESSERACT}
    p3_text = " ".join(e.content for e in p3.elements)
    assert "Approval Note" in p3_text and "3. Signatures" in p3_text
    assert p3_text.count("The services include") == 1  # no OCR duplicate of digital text


def test_ocr_failure_is_recorded_not_raised(scanned_pdf, tmp_path):
    s = Settings(_env_file=None, output_dir=tmp_path, tesseract_cmd=str(tmp_path / "missing.exe"), ocr_max_retries=1)
    ex = _parse(scanned_pdf[0], s)
    assert all(any(w.startswith("ocr_failed") for w in p.warnings) for p in ex.pages)
    assert all("no_text_extracted" in p.warnings for p in ex.pages)


def test_ruling_grid_detection():
    img = np.full((400, 600), 255, dtype=np.uint8)
    for y in (50, 120, 190, 260):
        img[y:y + 2, 40:560] = 0
    for x in (40, 300, 559):
        img[50:262, x:x + 2] = 0
    cleaned, h, v = detect_and_remove_lines(img)
    grids = find_grids(h, v)
    assert len(grids) == 1
    assert len(grids[0].row_edges) == 4 and len(grids[0].col_edges) == 3
    assert (cleaned < 128).sum() == 0  # all lines removed
