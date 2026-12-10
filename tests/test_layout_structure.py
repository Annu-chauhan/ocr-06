"""Layout structure fixes: image-region text is never promoted to a heading, and the all-caps heading rule
requires mostly letters. Elements are built in memory; no PDF, OCR or LLM is used."""

from __future__ import annotations

import pytest

from src.classification.rules import RuleBasedClassifier
from src.extraction.unstructured import extract_unstructured, to_markdown
from src.layout.analyzer import (
    HEADING_SUPPRESSED_IMAGE,
    HEADING_SUPPRESSED_UNRELIABLE,
    LayoutAnalyzer,
    is_caps_heading,
)
from src.models.classification import Category
from src.models.detection import PageType
from src.models.elements import (
    BoundingBox,
    DocumentExtraction,
    Element,
    ElementType,
    ExtractionSource,
    PageExtraction,
)

REGION = [100.0, 300.0, 500.0, 500.0]


def block(content: str, eid: str, *, y0: float = 300, font_size: float = 10.0, bold: bool = False,
          source: ExtractionSource = ExtractionSource.PYMUPDF, region: list[float] | None = None,
          confidence: float | None = None, unreliable: bool = False, page: int = 1) -> Element:
    lines = content.splitlines() or [content]
    attrs = {"font_size": font_size, "is_bold": bold, "line_count": len(lines), "lines": lines}
    if source == ExtractionSource.TESSERACT:
        attrs.update({"ocr_mean_confidence": (confidence or 0.9) * 100, "ocr_word_count": len(content.split()),
                      "ocr_unreliable": unreliable})
    if region:
        attrs["ocr_region"] = region
    return Element(element_id=eid, document_id="D", page_number=page, element_type=ElementType.TEXT_BLOCK,
                   content=content, source=source, confidence=confidence,
                   coordinates=BoundingBox(x0=100, y0=y0, x1=480, y1=y0 + 14), attributes=attrs)


def body(n: int, source: ExtractionSource, start: int = 0, **kw) -> list[Element]:
    return [block(f"Body text line number {i} that reads like an ordinary sentence of the document",
                  f"D_P001_B{start + i:03d}", y0=150 + i * 20, source=source, **kw) for i in range(n)]


def analyze(elements: list[Element], page_type: PageType = PageType.MIXED) -> list[Element]:
    page = PageExtraction(document_id="D", page_number=1, page_type=page_type, width=595, height=842,
                          elements=elements)
    LayoutAnalyzer().analyze(DocumentExtraction(document_id="D", pages=[page]))
    return elements


# ---------------- all-caps guard ----------------

@pytest.mark.parametrize("text", ["BY PHILIP KIELY", "TERMS AND CONDITIONS", "SECTION A - GENERAL",
                                  "Q3 2024 RESULTS", "ANNEX II", "PART 2 PAYMENT TERMS"])
def test_caps_heading_positive(text):
    assert is_caps_heading(text)


@pytest.mark.parametrize("text", ["4.1\nCUDA..........................................96", "(C). 9000",
                                  "INR 50,000/-", "(A) 10 (B) 20", "CUDA", "2024 - 25 - Q3", "Mixed Case Title",
                                  "", "12.5% (B)"])
def test_caps_heading_negative(text):
    assert not is_caps_heading(text)


def test_mostly_symbol_caps_line_is_not_a_heading_but_caps_title_is():
    els = body(6, ExtractionSource.PYMUPDF) + [
        block("5.2.3\t EAGLE.....................................................133", "D_P001_E001", y0=600,
              font_size=10.0),
        block("GENERAL CONDITIONS", "D_P001_E002", y0=650, font_size=10.0),
    ]
    analyze(els, PageType.DIGITAL)
    assert els[-2].element_type == ElementType.PARAGRAPH
    assert els[-1].element_type == ElementType.HEADING and els[-1].attributes["layout_reason"] == "all-caps short line"


# ---------------- image-region text ----------------

def test_image_region_text_is_never_a_heading():
    ocr = ExtractionSource.TESSERACT
    big = block("Speculative Decoding", "D_P001_E001", y0=320, font_size=40, source=ocr, region=REGION)
    caps = block("CLOSED MODELS", "D_P001_E002", y0=360, source=ocr, region=REGION)
    els = body(6, ocr, region=REGION) + [big, caps]
    analyze(els)
    for e in (big, caps):
        assert e.element_type == ElementType.PARAGRAPH
        assert e.attributes["heading_suppressed"] == HEADING_SUPPRESSED_IMAGE
        assert e.attributes["image_text"] is True


def test_image_text_preserves_content_ids_coordinates_and_provenance():
    e = block("ARITHMETIC INTENSITY", "D_P001_E007", y0=420, source=ExtractionSource.TESSERACT, region=REGION,
              confidence=0.91)
    before = (e.element_id, e.content, e.coordinates.model_dump(), e.source, e.confidence, list(REGION))
    analyze(body(4, ExtractionSource.TESSERACT, region=REGION) + [e])
    assert (e.element_id, e.content, e.coordinates.model_dump(), e.source, e.confidence,
            e.attributes["ocr_region"]) == before


def test_key_value_and_list_detection_still_work_inside_image_regions():
    ocr = ExtractionSource.TESSERACT
    kv = block("Invoice No: INV-0042\nTotal: 1,250.00\nDue date: 2025-01-31", "D_P001_E001", source=ocr,
               region=REGION)
    lst = block("- first item here\n- second item here\n- third item here", "D_P001_E002", y0=400,
                source=ocr, region=REGION)
    analyze([kv, lst])
    assert kv.element_type == ElementType.KEY_VALUE and len(kv.attributes["pairs"]) == 3
    assert lst.element_type == ElementType.LIST
    assert kv.attributes["image_text"] is True


def test_table_elements_inside_image_regions_are_untouched():
    t = Element(element_id="D_P001_E001", document_id="D", page_number=1, element_type=ElementType.TABLE,
                content="a | b\n1 | 2", source=ExtractionSource.TESSERACT,
                attributes={"rows": [["a", "b"], ["1", "2"]], "n_rows": 2, "n_cols": 2, "ocr_region": REGION})
    analyze([t])
    assert t.element_type == ElementType.TABLE


def test_scanned_page_ocr_headings_keep_existing_behaviour():
    ocr = ExtractionSource.TESSERACT
    title = block("Section Two", "D_P001_E001", y0=120, font_size=30, source=ocr)  # no ocr_region: full-page OCR
    caps = block("TERMS AND CONDITIONS", "D_P001_E002", y0=700, source=ocr)
    els = body(6, ocr) + [title, caps]
    analyze(els, PageType.SCANNED)
    assert title.element_type == ElementType.HEADING and "image_text" not in title.attributes
    assert caps.element_type == ElementType.HEADING


def test_digital_headings_keep_existing_behaviour_next_to_image_text():
    heading = block("Speculative Decoding", "D_P001_E001", y0=100, font_size=14)
    label = block("DRAFT TOKENS", "D_P001_E002", y0=350, source=ExtractionSource.TESSERACT, region=REGION)
    els = body(6, ExtractionSource.PYMUPDF) + body(3, ExtractionSource.TESSERACT, start=10, region=REGION)
    analyze(els + [heading, label])
    assert heading.element_type == ElementType.HEADING
    assert label.element_type == ElementType.PARAGRAPH


def test_unreliable_reason_takes_precedence():
    e = block("09) 9 tr _", "D_P001_E001", font_size=30, source=ExtractionSource.TESSERACT, region=REGION,
              confidence=0.2, unreliable=True)
    analyze(body(4, ExtractionSource.TESSERACT, region=REGION) + [e])
    assert e.attributes["heading_suppressed"] == HEADING_SUPPRESSED_UNRELIABLE


# ---------------- classification and output ----------------

def test_suppressed_image_label_is_unstructured_without_llm():
    e = block("CLOSED MODELS", "D_P001_E001", source=ExtractionSource.TESSERACT, region=REGION)
    analyze(body(4, ExtractionSource.TESSERACT, region=REGION) + [e])
    r = RuleBasedClassifier(0.75).classify(e)
    assert r.category == Category.UNSTRUCTURED and "image region" in r.reason


def test_other_image_text_still_uses_normal_rules():
    e = block("[ 644, 2251, 15009, 3727 ]\n[ 15592, 10721, 5043, 13 ]", "D_P001_E001",
              source=ExtractionSource.TESSERACT, region=REGION)
    analyze([e])
    assert "heading_suppressed" not in e.attributes
    assert RuleBasedClassifier(0.75).classify(e).reason.startswith(("rule suggestion", "numeric"))


def test_image_text_is_kept_in_text_output_and_marked():
    ocr = ExtractionSource.TESSERACT
    heading = block("Speculative Decoding", "D_P001_E001", y0=100, font_size=14)
    label = block("DRAFT TOKENS", "D_P001_E002", y0=350, source=ocr, region=REGION)
    els = body(6, ExtractionSource.PYMUPDF) + [heading, label]
    analyze(els)
    rules = RuleBasedClassifier(0.75)
    results = {e.element_id: rules.classify(e) for e in els}
    out = extract_unstructured("D", els, results)
    paras = [p for s in out.sections for p in s.paragraphs if p["element_id"] == "D_P001_E002"]
    assert paras and paras[0]["text"] == "DRAFT TOKENS" and paras[0]["image_text"] is True
    assert [s.heading for s in out.sections if s.heading] == ["Speculative Decoding"]
    assert "D_P001_E002 · image text -->" in to_markdown(out)


# ---------------- table of contents ----------------

from src.extraction.structured import extract_structured  # noqa: E402
from src.layout.analyzer import parse_toc_entries  # noqa: E402

TOC_TEXTS = [
    "Preface . . . . . . . . . . . . . . . . . . . xi",
    "Chapter 1: Getting Started ............................ 1",
    "1.1\nScale and Specialization..............................3",
    "4.1\nCUDA..............................................96",
    "5.2.3\t EAGLE.............................................133",
    "Appendix A: Glossary …………………………………… 241",
    "Index ________________________________ 250",
]


def toc_page(texts=TOC_TEXTS, page_count: int = 260, extra: list[Element] | None = None) -> list[Element]:
    els = [block(t, f"D_P001_T{i:03d}", y0=120 + i * 30, font_size=9.0) for i, t in enumerate(texts)]
    els += extra or []
    page = PageExtraction(document_id="D", page_number=1, page_type=PageType.DIGITAL, width=595, height=842,
                          elements=els)
    pages = [page] + [PageExtraction(document_id="D", page_number=n, page_type=PageType.DIGITAL, width=595,
                                     height=842, elements=[]) for n in range(2, page_count + 1)]
    LayoutAnalyzer().analyze(DocumentExtraction(document_id="D", pages=pages))
    return els


@pytest.mark.parametrize("text, label, title, ref", [
    ("4.1\nCUDA..........96", "4.1", "CUDA", "96"),
    ("5.2.3\t EAGLE..........133", "5.2.3", "EAGLE", "133"),
    ("Chapter 0: Inference..........1", "Chapter 0", "Inference", "1"),
    ("Appendix A: Inference Glossary.......241", "Appendix A", "Inference Glossary", "241"),
    ("Preface . . . . . xi", None, "Preface", "xi"),
    ("Index ________ 250", None, "Index", "250"),
    ("Methods ------- 12", None, "Methods", "12"),
    ("Results ··········· 14", None, "Results", "14"),
    ("Discussion …… 20", None, "Discussion", "20"),
])
def test_toc_line_variants_parse(text, label, title, ref):
    [entry] = parse_toc_entries(text.splitlines(), 259)
    assert (entry["label"], entry["title"], entry["page_ref"]) == (label, title, ref)


@pytest.mark.parametrize("text", [
    "Total ........ 1,250.00",            # amount with separators/decimals
    "Revenue ........ 1250",              # beyond page count + margin
    "Name ..........",                    # form blank, no page reference
    "1.1 Intro .... 3\n1.2 Scope .... 9\n1.3 Terms .... 5",  # page references decrease
    "See the results below ... and more text follows here",
    "Payment is due within 30 days. Late fees apply.",
])
def test_non_toc_lines_rejected(text):
    assert parse_toc_entries(text.splitlines(), 259) is None


def test_toc_entries_classified_consistently_and_never_headings_or_key_values():
    els = toc_page()
    rules = RuleBasedClassifier(0.75)
    for e in els:
        assert e.element_type in (ElementType.PARAGRAPH, ElementType.LIST), e.content
        assert e.attributes["layout_reason"] == "table-of-contents entry"
        r = rules.classify(e)
        assert (r.category, r.reason) == (Category.UNSTRUCTURED, "table-of-contents entry")
    cuda = next(e for e in els if "CUDA" in e.content)
    assert cuda.attributes["toc_entries"][0] == {"label": "4.1", "title": "CUDA", "page_ref": "96", "page_value": 96,
                                                 "line": "4.1\nCUDA..............................................96"}


def test_single_leader_line_without_page_support_is_not_toc():
    lone = toc_page(texts=["Total amount due ........ 42"]) + toc_page(texts=["Intro .... 3", "Scope .... 9"])
    assert all("toc_entries" not in e.attributes for e in lone)


def test_multi_entry_block_counts_as_page_evidence():
    [e] = toc_page(texts=["1 Intro .... 3\n2 Scope .... 9\n3 Terms .... 15"])
    assert e.element_type == ElementType.LIST and len(e.attributes["toc_entries"]) == 3


def test_toc_preserves_text_ids_coordinates_and_provenance():
    els = [block(t, f"D_P001_T{i:03d}", y0=120 + i * 30) for i, t in enumerate(TOC_TEXTS)]
    before = [(e.element_id, e.content, e.coordinates.model_dump(), e.source) for e in els]
    page = PageExtraction(document_id="D", page_number=1, page_type=PageType.DIGITAL, width=595, height=842,
                          elements=els)
    LayoutAnalyzer().analyze(DocumentExtraction(document_id="D", pages=[page]))
    assert [(e.element_id, e.content, e.coordinates.model_dump(), e.source) for e in els] == before


def test_toc_entry_in_top_margin_is_not_a_header():
    els = toc_page(texts=["Contents overview ........ 2", *TOC_TEXTS[1:4]])
    els_top = [block("Chapter 9: Late Topics ........ 200", "D_P001_X001", y0=20)]
    page = PageExtraction(document_id="D", page_number=1, page_type=PageType.DIGITAL, width=595, height=842,
                          elements=els_top + [block(t, f"D_P001_T{i:03d}", y0=120 + i * 30)
                                              for i, t in enumerate(TOC_TEXTS[1:4])])
    LayoutAnalyzer().analyze(DocumentExtraction(document_id="D", pages=[page] + [
        PageExtraction(document_id="D", page_number=n, page_type=PageType.DIGITAL, width=595, height=842,
                       elements=[]) for n in range(2, 260)]))
    assert els_top[0].attributes["layout_reason"] == "table-of-contents entry"
    assert all(e.attributes["layout_reason"] == "table-of-contents entry" for e in els)


def test_toc_never_produces_structured_records_and_is_grouped_in_markdown():
    heading = block("Table of Contents", "D_P001_H001", y0=90, font_size=12)
    body_after = block("Preface", "D_P001_H002", y0=700, font_size=14)
    text_after = block("This book explains how inference systems are built and operated in practice today.",
                       "D_P001_Z001", y0=730)
    els = toc_page(extra=[body_after, text_after])
    els = [heading] + els
    page = PageExtraction(document_id="D", page_number=1, page_type=PageType.DIGITAL, width=595, height=842,
                          elements=els)
    for e in els:  # re-run layout with the heading included
        e.element_type = ElementType.TEXT_BLOCK
        for k in ("toc_entries", "layout_reason", "heading_level"):
            e.attributes.pop(k, None)
    LayoutAnalyzer().analyze(DocumentExtraction(document_id="D", pages=[page] + [
        PageExtraction(document_id="D", page_number=n, page_type=PageType.DIGITAL, width=595, height=842,
                       elements=[]) for n in range(2, 260)]))
    rules = RuleBasedClassifier(0.75)
    results = {e.element_id: rules.classify(e) for e in els}
    s = extract_structured("D", els, results)
    assert not s.tables and not s.key_values and not s.raw_records
    out = extract_unstructured("D", els, results)
    headings = [sec.heading for sec in out.sections]
    assert headings == ["Table of Contents", "Preface"]  # the document's own TOC heading is reused
    toc = out.sections[0]
    assert len(toc.paragraphs) == len(TOC_TEXTS) and all(p.get("toc_entries") for p in toc.paragraphs)
    md = to_markdown(out)
    assert "- 4.1 CUDA......" in md and "- 5.2.3 EAGLE....." in md
    assert md.count("## Table of Contents") == 1 and md.count("Table of Contents") == 1


def test_toc_without_contents_heading_gets_dedicated_section():
    intro = block("Overview", "D_P001_H001", y0=90, font_size=14)
    els = toc_page(extra=[])
    for e in [intro] + els:
        e.element_type = ElementType.TEXT_BLOCK
        for k in ("toc_entries", "layout_reason", "heading_level"):
            e.attributes.pop(k, None)
    page = PageExtraction(document_id="D", page_number=1, page_type=PageType.DIGITAL, width=595, height=842,
                          elements=[intro] + els)
    LayoutAnalyzer().analyze(DocumentExtraction(document_id="D", pages=[page] + [
        PageExtraction(document_id="D", page_number=n, page_type=PageType.DIGITAL, width=595, height=842,
                       elements=[]) for n in range(2, 260)]))
    rules = RuleBasedClassifier(0.75)
    out = extract_unstructured("D", [intro] + els, {e.element_id: rules.classify(e) for e in [intro] + els})
    assert [s.heading for s in out.sections] == ["Overview", "Table of Contents"]
