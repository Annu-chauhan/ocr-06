from __future__ import annotations

import pytest

from src.extraction import clean_text, extract_structured, extract_unstructured, to_markdown
from src.extraction.structured import split_header
from src.models.classification import Category, ClassificationMethod, ClassificationResult
from src.models.elements import Element, ElementType, ExtractionSource
from src.models.records import Provenance, Severity, TableRecord
from src.validation import parse_date, parse_number, validate_table, validate_unstructured


def el(eid, etype, content, page=1, **attrs) -> Element:
    return Element(element_id=eid, document_id="D", page_number=page, element_type=etype, content=content,
                   source=ExtractionSource.PYMUPDF, attributes=attrs)


def res(eid, cat, review=False) -> ClassificationResult:
    return ClassificationResult(element_id=eid, category=cat, confidence=0.9, method=ClassificationMethod.RULE,
                                reason="t", needs_review=review)


PROV = Provenance(document_id="D", page_number=1, element_id="E1", source=ExtractionSource.PDFPLUMBER)


# ---------- cleaning / unstructured ----------

def test_clean_text_dehyphenates_and_normalizes():
    assert clean_text("docu-\nment  pro­cessing\x07\n  text") == "document processing text"
    assert clean_text("ACME-\nCorp") == "ACME-\nCorp".replace("\n", " ")  # capitalised: keep hyphen


def test_sections_reconstructed_with_page_refs():
    els = [
        el("H0", ElementType.HEADER, "ACME"),
        el("E1", ElementType.HEADING, "Intro", heading_level=1),
        el("E2", ElementType.PARAGRAPH, "First para."),
        el("E3", ElementType.HEADING, "Terms", page=2, heading_level=2),
        el("E4", ElementType.PARAGRAPH, "Pay in 30 days.", page=2),
        el("E5", ElementType.LIST, "- a\n- b", page=3),
        el("S1", ElementType.TABLE, "x"),
    ]
    results = {e.element_id: res(e.element_id, Category.UNSTRUCTURED) for e in els}
    results["S1"] = res("S1", Category.STRUCTURED)
    out = extract_unstructured("D", els, results)
    assert out.title == "Intro"
    assert [s.heading for s in out.sections] == ["Intro", "Terms"]
    terms = out.sections[1]
    assert (terms.page_start, terms.page_end) == (2, 3)
    assert [p["element_id"] for p in terms.paragraphs] == ["E4", "E5"]
    assert out.page_furniture[0]["element_id"] == "H0"
    md = to_markdown(out)
    assert "## Terms" in md and "- a\n- b" in md and "p.2 E4" in md


# ---------- structured ----------

def test_header_inference():
    header, body, inferred = split_header([["Item", "Qty"], ["Pen", "2"]])
    assert inferred and header == ["Item", "Qty"] and body == [["Pen", "2"]]
    header, body, inferred = split_header([["1", "2"], ["3", "4"]])
    assert not inferred and header == ["column_1", "column_2"] and len(body) == 2


def test_structured_extraction_paths():
    els = [
        el("T", ElementType.TABLE, "...", rows=[["A", "B"], ["1", "2"]]),
        el("K", ElementType.KEY_VALUE, "Invoice: 7", pairs=[{"key": "Invoice", "value": "7", "line": "Invoice: 7"}], unparsed_lines=[]),
        el("P", ElementType.PARAGRAPH, "Item    Qty\nPen    2\nInk    3"),
        el("R", ElementType.PARAGRAPH, "Ref 2231 rev B"),
        el("U", ElementType.PARAGRAPH, "Some narrative."),
    ]
    results = {e.element_id: res(e.element_id, Category.STRUCTURED) for e in els}
    results["U"] = res("U", Category.UNSTRUCTURED)
    out = extract_structured("D", els, results)
    assert [t.provenance.element_id for t in out.tables] == ["T", "P"]
    assert out.tables[1].header == ["Item", "Qty"]
    assert [kv.key for kv in out.key_values] == ["Invoice"]
    assert [r.provenance.element_id for r in out.raw_records] == ["R"]  # kept, not dropped


# ---------- validation ----------

@pytest.mark.parametrize(("raw", "num"), [("1,250.00", 1250.0), ("$ 3.50", 3.5), ("(20)", -20.0), ("12%", 12.0), ("abc", None)])
def test_parse_number(raw, num):
    assert parse_number(raw) == num


@pytest.mark.parametrize("raw", ["2024-03-15", "15/03/2024", "March 15, 2024", "15 Mar 2024"])
def test_parse_date_ok(raw):
    assert parse_date(raw) is not None


def test_parse_date_bad():
    assert parse_date("2024-13-45") is None


def test_table_validation_detects_errors():
    t = TableRecord(provenance=PROV, table_index=1, header=["Item", "Qty", "Date"], rows=[
        ["Pen", "2", "2024-03-01"],
        ["Ink", "three", "2024-03-02"],
        ["Pad", "4", "31/31/2024"],
        ["Pen", "2", "2024-03-01"],
        ["Cap", None],
    ])
    codes = {(i.code, i.severity) for i in validate_table(t)}
    assert ("invalid_number", Severity.ERROR) in codes
    assert ("invalid_date", Severity.ERROR) in codes
    assert ("duplicate_row", Severity.WARNING) in codes
    assert ("ragged_row", Severity.WARNING) in codes


def test_valid_table_has_no_errors():
    t = TableRecord(provenance=PROV, table_index=1, header=["Item", "Unit Price"], rows=[["Pen", "0.50"], ["Ink", "1.25"]])
    assert [i for i in validate_table(t) if i.severity == Severity.ERROR] == []


def test_unstructured_validation():
    els = [el("E1", ElementType.PARAGRAPH, "Bad �� text"), el("E2", ElementType.PARAGRAPH, "ok", page=9)]
    out = extract_unstructured("D", els, {e.element_id: res(e.element_id, Category.UNSTRUCTURED) for e in els})
    codes = {i.code for i in validate_unstructured(out, page_count=2)[0]}
    assert {"encoding_replacement_chars", "invalid_page_reference"} <= codes
