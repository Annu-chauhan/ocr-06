from __future__ import annotations

import pymupdf

from src.config.settings import Settings
from src.detection import PageDetector
from src.layout import LayoutAnalyzer, parse_key_values
from src.models.elements import DocumentExtraction, ElementType
from src.parsing import DocumentParser
from tests.conftest import requires_tesseract


def _layout(path, settings: Settings) -> DocumentExtraction:
    with pymupdf.open(path) as doc:
        det = PageDetector(settings).detect(doc, "DOC_L")
    return LayoutAnalyzer().analyze(DocumentParser(settings).parse(path, det))


def _types_by_text(ex: DocumentExtraction) -> dict[str, ElementType]:
    return {e.content.splitlines()[0]: e.element_type for e in ex.elements}


EXPECTED = {
    "ACME Corporation - Confidential": ElementType.HEADER,
    "Service Agreement": ElementType.HEADING,
    "1. Payment Terms": ElementType.HEADING,
    "2. Scope of Services": ElementType.HEADING,
    "Invoice Number: INV-2024-001": ElementType.KEY_VALUE,
    "- Document ingestion and validation": ElementType.LIST,
    "Page 1 of 2": ElementType.FOOTER,
}


def test_digital_layout_elements(digital_pdf, settings):
    types = _types_by_text(_layout(digital_pdf[0], settings))
    for text, etype in EXPECTED.items():
        assert types[text] == etype, (text, types.get(text))
    para = next(t for t in types if t.startswith("This Service Agreement"))
    assert types[para] == ElementType.PARAGRAPH


@requires_tesseract
def test_scanned_layout_elements(scanned_pdf, settings):
    types = _types_by_text(_layout(scanned_pdf[0], settings))
    for text in ("Service Agreement", "1. Payment Terms", "Invoice Number: INV-2024-001", "Page 1 of 2"):
        assert types.get(text) == EXPECTED[text], (text, types.get(text))


def test_key_value_pairs_preserved(digital_pdf, settings):
    kv = next(e for e in _layout(digital_pdf[0], settings).elements if e.element_type == ElementType.KEY_VALUE)
    keys = [p["key"] for p in kv.attributes["pairs"]]
    assert keys == ["Invoice Number", "Invoice Date", "Customer", "Total Amount"]


def test_kv_parser_rejects_sentences():
    pairs, unparsed = parse_key_values(["Note: payment must be completed within thirty days of receipt of the invoice and all supporting documents"])
    assert pairs == [] and len(unparsed) == 1
