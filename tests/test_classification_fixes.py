"""S2 classification fixes: one regression test (or more) per failure found by the S1 semantic benchmark.

F1  colon titles became KEY_VALUE           F2  captions became KEY_VALUE
F3  abstract bled into later sections        F4  semantic labels unused by the rules (needless LLM calls)
F8  large title in the top margin -> HEADER  F12 tick labels / side-by-side diagram labels missed as figure text
TITLE  page- / slide-level titles (semantic label PAGE_TITLE; evaluation class TITLE)
Synthetic PDFs are built in tmp only; nothing is read from or written to the project's data folders.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from src.classification.rules import SEMANTIC_UNSTRUCTURED, RuleBasedClassifier
from src.detection import PageDetector
from src.evaluation.semantic_benchmark import SEMANTIC_TO_CLASS, evaluate, predicted_class
from src.evaluation.semantic_dataset import build_dataset
from src.layout import LayoutAnalyzer
from src.layout.analyzer import FIGURE_REASON_DRAWING, figure_text_reason, is_colon_title
from src.models.classification import Category
from src.models.elements import BoundingBox, Element, ElementType, ExtractionSource
from src.parsing import DocumentParser
from src.parsing.digital import FIGURE_AXIS_LABEL_GAP_PT, _axis_label_blocks, mark_figure_regions

BODY = {ExtractionSource.PYMUPDF: 10.0}
PAGE_H = 842.0
RULES = RuleBasedClassifier(0.75)


def _el(text: str, bbox=(50, 300, 400, 315), etype=ElementType.TEXT_BLOCK, eid="D_P001_E001", **attrs) -> Element:
    attrs.setdefault("font_size", 10.0)
    attrs.setdefault("lines", text.splitlines())
    return Element(element_id=eid, document_id="D", page_number=1, element_type=etype, content=text,
                   source=ExtractionSource.PYMUPDF, coordinates=BoundingBox.from_tuple(bbox), attributes=attrs)


def _layout(e: Element, repeated: set[str] | None = None) -> tuple[ElementType, str, dict]:
    return LayoutAnalyzer().classify_block(e, PAGE_H, BODY, repeated or set())


def _analyze(settings, path: Path):
    with pymupdf.open(path) as doc:
        detection = PageDetector(settings).detect(doc, "DOC_s2")
    return LayoutAnalyzer().analyze(DocumentParser(settings).parse(path, detection))


def _find(extraction, text: str, page: int | None = None) -> Element:
    hits = [e for e in extraction.elements if text in e.content and (page is None or e.page_number == page)]
    assert hits, f"no element contains {text!r}"
    return hits[0]


# ---------------- F1: colon titles ----------------

def test_f1_heading_sized_colon_title_is_a_heading_not_key_value():
    etype, reason, extra = _layout(_el("Layout Signals: A Study of Element Classification", font_size=18.0,
                                       is_bold=True))
    assert etype == ElementType.HEADING and "colon title" in reason and extra["heading_level"] == 1


@pytest.mark.parametrize("text,size,bold", [
    ("Invoice No: 4471", 10.0, True),            # bold body-size field label: key-value
    ("Total: 1,250.00 EUR", 14.0, True),         # large, but the value is a number
    ("Name: John Smith", 14.0, False),           # large, but the value is short
    ("Order number: 4471\nSupplier: Northwind Ltd", 10.0, False),
])
def test_f1_key_value_fields_stay_key_value(text, size, bold):
    assert _layout(_el(text, font_size=size, is_bold=bold))[0] == ElementType.KEY_VALUE


def test_f1_is_colon_title():
    assert is_colon_title("Layout Signals: A Study of Element Classification")
    assert not is_colon_title("Figure 1: Macro-F1 of the three classifiers.")  # caption
    assert not is_colon_title("Notes:")
    assert not is_colon_title("Total: 1,250.00 EUR")


# ---------------- F2: captions ----------------

@pytest.mark.parametrize("text", ["Figure 1: Macro-F1 of the three classifiers.", "Table 2: Output by line.",
                                  "Fig. 3: Overview", "Table 1: Scores per class."])
def test_f2_captions_are_text_not_key_value(text):
    etype, reason, _ = _layout(_el(text, font_size=9.0))
    assert etype == ElementType.PARAGRAPH and reason == "caption pattern"


def test_f2_caption_is_rule_classified_unstructured():
    e = _el("Table 1: Scores per class.", etype=ElementType.PARAGRAPH, semantic_label="CAPTION")
    r = RULES.classify(e)
    assert r.category == Category.UNSTRUCTURED and r.confidence >= 0.75


# ---------------- F8: title in the top margin ----------------

def test_f8_large_title_in_top_margin_is_not_a_header():
    e = _el("Quarterly Operations Report", bbox=(50, 24, 320, 51), font_size=20.0, is_bold=True)
    etype, _, extra = _layout(e)
    assert etype == ElementType.HEADING and extra["heading_level"] == 1


def test_f8_small_top_margin_text_and_repeated_large_text_stay_headers():
    small = _el("Journal of Synthetic Studies, Vol. 3", bbox=(50, 21, 174, 32), font_size=8.0)
    assert _layout(small)[0] == ElementType.HEADER
    big = _el("ACME Annual Report", bbox=(50, 24, 320, 51), font_size=20.0, is_bold=True)
    assert _layout(big, repeated={"acme annual report"})[0] == ElementType.HEADER


# ---------------- F12: figure text ----------------

def test_f12_side_by_side_diagram_labels_count_as_one_visual_line():
    e = _el("Parse\nLayout\nClassify\nExport", bbox=(68, 373, 465, 386), font_size=9.0, font_name="Helvetica",
            figure_region=[34, 329, 561, 431], figure_region_kind="drawing",
            line_info=[{"i": 0, "n": 4, "bbox": [68, 373, 465, 386], "size": 9.0, "bold": False}])
    assert figure_text_reason(e, 10.0, "helvetica") == FIGURE_REASON_DRAWING
    stacked = _el("one\ntwo\nthree\nfour", font_size=9.0, figure_region=[0, 0, 600, 800],
                  figure_region_kind="drawing")  # four printed lines: still too long for figure text
    assert figure_text_reason(stacked, 10.0, "helvetica") is None


def _tick(text, x0, y0, eid):
    return _el(text, bbox=(x0, y0, x0 + 6 * len(text), y0 + 10), eid=eid, font_size=7.0)


def test_f12_aligned_tick_labels_outside_the_margin_are_marked():
    area = (336.0, 185.0, 540.0, 310.0)  # chart paths start at the axis
    ticks = [_tick(t, 314, y, f"T{k}") for k, (t, y) in enumerate(zip(["100", "75", "50", "25", "0"],
                                                                       [190, 219, 248, 277, 305]))]
    mark_figure_regions(ticks, [area], [], 595 * 842)
    assert all(t.attributes.get("figure_region_kind") == "drawing" for t in ticks)
    assert all(t.attributes.get("figure_region_match") == "axis tick labels"
               for t in ticks if t.content in ("0", "25"))


def test_f12_axis_rule_needs_aligned_numeric_labels_near_the_area():
    area = (336.0, 185.0, 540.0, 310.0)
    lone = [_tick("7", 314, 250, "L")]  # a single number beside a chart: not a tick column
    assert _axis_label_blocks(lone, area) == []
    words = [_tick("Rules", 280, 200, "W1"), _tick("Model", 280, 250, "W2")]  # not numeric
    assert _axis_label_blocks(words, area) == []
    far = [_tick("10", 336 - FIGURE_AXIS_LABEL_GAP_PT - 30, y, f"F{y}") for y in (200, 250)]
    assert _axis_label_blocks(far, area) == []
    below = [_tick(t, x, 318, f"B{x}") for t, x in (("2024", 360), ("2025", 430), ("2026", 500))]
    assert len(_axis_label_blocks(below, area)) == 3  # x-axis row below the chart


# ---------------- F3: abstract boundary (synthetic PDF) ----------------

def _abstract_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((150, 80), "A Synthetic Paper Title", fontsize=18, fontname="hebo")
    p.insert_text((146, 185), "Abstract", fontsize=11, fontname="hebo")  # centred over the left column
    p.insert_textbox(pymupdf.Rect(50, 192, 287, 282), "We compare rule based, model based and hybrid classifiers "
                     "for document elements and report accuracy on every class we measured.", fontsize=10,
                     fontname="helv")
    p.insert_text((50, 300), "1 Introduction", fontsize=11, fontname="hebo")  # left-aligned: x-range differs
    p.insert_textbox(pymupdf.Rect(50, 308, 287, 392), "Documents mix titles, headings, figures and tables, so a "
                     "pipeline that only extracts text loses their structure and meaning.", fontsize=10,
                     fontname="helv")
    p.insert_textbox(pymupdf.Rect(50, 400, 287, 470), "A second introduction paragraph continues the section "
                     "with more ordinary body text about the problem setting.", fontsize=10, fontname="helv")
    p.insert_text((50, 768), "1 Code and data are available from the authors on request.", fontsize=7,
                  fontname="helv")
    doc.save(path)
    return path


def test_f3_abstract_stops_at_the_next_heading_in_its_column(settings, tmp_path):
    ex = _analyze(settings, _abstract_pdf(tmp_path / "abstract.pdf"))
    assert _find(ex, "We compare rule based").attributes["semantic_label"] == "ABSTRACT"
    assert _find(ex, "Documents mix titles").attributes["semantic_label"] == "PARAGRAPH"
    assert _find(ex, "A second introduction").attributes["semantic_label"] == "PARAGRAPH"
    assert _find(ex, "Code and data").attributes["semantic_label"] != "ABSTRACT"  # footnote


# ---------------- TITLE: page- / slide-level titles (synthetic PDFs) ----------------

def _deck(path: Path, landscape: bool, titles: list[str], numbered: bool = False) -> Path:
    doc = pymupdf.open()
    w, h = (842, 595) if landscape else (595, 842)
    p = doc.new_page(width=w, height=h)
    p.insert_text((150, 250), "Annual Review 2026", fontsize=36, fontname="hebo")
    p.insert_text((150, 300), "Strategy Team", fontsize=14, fontname="helv")
    for k, title in enumerate(titles):
        p = doc.new_page(width=w, height=h)
        p.insert_text((50, 80), f"{k + 2} {title}" if numbered else title, fontsize=28, fontname="hebo")
        p.insert_textbox(pymupdf.Rect(50, 110, 500, 300), "- Demand grew in all regions\n- Prices stayed stable\n"
                         "- Two competitors left the market", fontsize=16, fontname="helv")
    doc.save(path)
    return path


def test_title_slide_titles_are_page_titles_not_headings(settings, tmp_path):
    ex = _analyze(settings, _deck(tmp_path / "deck.pdf", True, ["Market Overview", "Next Steps"]))
    for text in ("Market Overview", "Next Steps"):
        e = _find(ex, text)
        assert e.element_type == ElementType.HEADING  # layout type unchanged
        assert e.attributes["semantic_label"] == "PAGE_TITLE" and predicted_class(e) == "TITLE"
    assert _find(ex, "Annual Review 2026").attributes["semantic_label"] == "TITLE"
    assert predicted_class(_find(ex, "Annual Review 2026")) == "DOCUMENT_TITLE"


def test_title_repeated_portrait_page_titles(settings, tmp_path):
    ex = _analyze(settings, _deck(tmp_path / "portrait.pdf", False, ["Sales Dashboard", "Cost Dashboard"]))
    assert _find(ex, "Sales Dashboard").attributes["semantic_label"] == "PAGE_TITLE"


def test_title_section_heading_starting_one_page_is_not_a_page_title(settings, tmp_path):
    path = tmp_path / "chapters.pdf"
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((50, 80), "Field Study Report", fontsize=24, fontname="hebo")
    for k in range(3):  # pages 2-4: only page 2 starts with a heading
        p = doc.new_page()
        if k == 0:
            p.insert_text((50, 80), "Background", fontsize=16, fontname="hebo")
        p.insert_textbox(pymupdf.Rect(50, 100, 545, 300), "Ordinary body text continues here with several "
                         "sentences of content. It describes the study in plain words.", fontsize=10,
                         fontname="helv")
    doc.save(path)
    ex = _analyze(settings, path)
    assert _find(ex, "Background").attributes["semantic_label"].startswith("HEADING_")


def test_title_numbered_slide_headings_stay_headings(settings, tmp_path):
    ex = _analyze(settings, _deck(tmp_path / "numbered.pdf", True, ["Results", "Discussion"], numbered=True))
    assert _find(ex, "2 Results").attributes["semantic_label"].startswith("HEADING_")


def test_title_label_maps_to_the_approved_taxonomy():
    assert SEMANTIC_TO_CLASS["PAGE_TITLE"] == "TITLE" and SEMANTIC_TO_CLASS["TITLE"] == "DOCUMENT_TITLE"


# ---------------- F4: semantic labels in the rules ----------------

@pytest.mark.parametrize("label", sorted(SEMANTIC_UNSTRUCTURED))
def test_f4_semantic_labels_decide_short_fragments(label):
    e = _el("Maria Rossi1, Kenji Tanaka2", etype=ElementType.PARAGRAPH, semantic_label=label)
    r = RULES.classify(e)
    assert r.category == Category.UNSTRUCTURED and f"semantic label {label}" in r.reason


def test_f4_confident_text_decisions_are_unchanged():
    text = ("We compare rule based, model based and hybrid classifiers for document elements. The hybrid approach "
            "keeps the speed of rules.")
    labelled = RULES.classify(_el(text, etype=ElementType.PARAGRAPH, semantic_label="ABSTRACT"))
    plain = RULES.classify(_el(text, etype=ElementType.PARAGRAPH))
    assert (labelled.category, labelled.confidence, labelled.reason) == (plain.category, plain.confidence,
                                                                         plain.reason)


def test_f4_structured_types_and_tabular_text_are_never_overridden():
    kv = _el("Corresponding author: maria@example.org", etype=ElementType.KEY_VALUE, semantic_label="EMAIL",
             pairs=[{"key": "Corresponding author", "value": "maria@example.org"}], unparsed_lines=[])
    assert RULES.classify(kv).category == Category.STRUCTURED
    table = "Name    Role    Site\nAnna    Lead    Berlin\nBen     Dev     Paris"
    assert RULES.classify(_el(table, etype=ElementType.PARAGRAPH, semantic_label="AUTHOR")).category \
        == Category.STRUCTURED


def test_f4_uncertain_elements_without_evidence_still_go_to_the_llm():
    for label in (None, "PARAGRAPH", "LIST", "HEADER"):
        e = _el("Received 3 March 2026; accepted 9 May 2026", etype=ElementType.PARAGRAPH,
                **({"semantic_label": label} if label else {}))
        assert RULES.classify(e).category == Category.AMBIGUOUS


# ---------------- ground truth: the S1 dataset (digital documents) ----------------

# Errors that remain after S2 on the digital documents, all in deferred work (S3 figure entities, S4 metadata /
# footnote / signature / stamp, S5 rule-only tables, F13 reference lists, F14 equation threshold, "Page x of y" merged
# into the footer block). Any other error is a regression.
KNOWN_DEFERRED = {
    ("paper", 1, "DOCUMENT_METADATA", "PARAGRAPH"), ("paper", 1, "FOOTNOTE", "PARAGRAPH"),
    ("paper", 1, "CHART", "MISSING"), ("paper", 2, "LIST", "PARAGRAPH"), ("paper", 2, "FIGURE", "MISSING"),
    ("paper", 2, "EQUATION", "PARAGRAPH"), ("report", 1, "DOCUMENT_METADATA", "PARAGRAPH"),
    ("report", 1, "PAGE_NUMBER", "FOOTER"), ("report", 2, "TABLE", "MISSING"), ("report", 2, "FOOTNOTE", "PARAGRAPH"),
    ("report", 2, "PAGE_NUMBER", "FOOTER"), ("slides", 2, "CHART", "MISSING"),
    ("form", 1, "SIGNATURE", "DOCUMENT_METADATA"), ("form", 1, "STAMP", "FIGURE_TEXT"),
}


@pytest.fixture(scope="module")
def gt_result(tmp_path_factory):
    from src.config.settings import Settings
    folder = tmp_path_factory.mktemp("semgt")
    s = Settings(_env_file=None, llm_model=None, cache_enabled=False)
    return evaluate(s, build_dataset(folder, ["paper.pdf", "report.pdf", "slides.pdf", "form.pdf"]))


def test_gt_no_errors_outside_the_deferred_list(gt_result):
    errors = {(e["document"], e["page"], e["class"], e["predicted"]) for e in gt_result["errors"]}
    assert errors <= KNOWN_DEFERRED, sorted(errors - KNOWN_DEFERRED)


def test_gt_rules_make_no_wrong_category_decision_and_routing_is_correct(gt_result):
    assert gt_result["category"]["wrong"] == []  # F1 / F2: colon title and captions were STRUCTURED
    assert gt_result["routing"]["wrong"] == []  # F8: the report title was routed as HEADER


def test_gt_fixed_classes(gt_result):
    per_class = gt_result["metrics"]["all"]["per_class"]
    for cls in ("TITLE", "ABSTRACT", "DOCUMENT_TITLE", "CAPTION", "HEADING", "SUBHEADING"):
        assert per_class[cls]["f1"] == 1.0, cls
    assert per_class["FIGURE_TEXT"]["recall"] == 1.0
