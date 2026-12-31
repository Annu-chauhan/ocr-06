"""Phase 1 layout fixes and semantic labels, on synthetic PDFs built in tmp only.

E1: repeated header/footer text only counts inside the margin zones (chart numbers mid-page are not furniture).
E2: figure text (vector-chart labels, tick numbers, rotated labels) is never a heading, header/footer or key-value.
Semantic labels: a separate pass writing attributes.semantic_label / semantic_reason; it never changes element_type,
element IDs, coordinates or content, and heading_level keeps its layout meaning.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pymupdf
import pytest

from src.classification.rules import RuleBasedClassifier
from src.detection import PageDetector
from src.extraction import extract_structured, extract_unstructured
from src.extraction.unstructured import FIGURE_TEXT_TITLE, to_markdown, to_text
from src.layout import LayoutAnalyzer
from src.layout import analyzer as analyzer_module
from src.layout.analyzer import FIGURE_REASON_DRAWING, FIGURE_REASON_IMAGE, figure_text_reason, font_family_key
from src.layout.semantic import assign_semantic_labels
from src.models.classification import Category, ClassificationMethod
from src.models.elements import BoundingBox, Element, ElementType, ExtractionSource
from src.parsing import DocumentParser
from src.parsing import digital as digital_module
from src.parsing.digital import mark_figure_regions
from src.validation.text import check_preservation

ABSTRACT = ("We study how page images can carry long textual context for language models. The method compresses "
            "many text tokens into few vision tokens and keeps decoding accuracy high on the benchmark documents.")
INTRO = ("Large language models struggle with long inputs because compute grows with sequence length. We revisit "
         "optical compression and measure what fraction of the text can be recovered from rendered pages.")
BODY = ("Prior systems render documents at fixed resolution. This section describes the background needed for the "
        "experiments that follow, including the datasets and the evaluation protocol used throughout.")
BODY2 = ("The details of the encoder are given here. Each page is tiled, encoded and pooled before decoding, and the "
         "token budget is fixed for every resolution mode reported in the tables.")
SIDE = ("The chart on the left compares accuracy across methods. Values are averaged over three runs with "
        "different seeds, and error bars are omitted for clarity in this synthetic example.")


def _paper(path: Path) -> Path:
    doc = pymupdf.open()
    # ---- page 1: two-column paper front page
    p = doc.new_page()
    p.insert_text((50, 30), "Optical Compression Study", fontsize=8, fontname="helv")  # running header
    p.insert_text((70, 90), "Optical Compression: A Study of Context", fontsize=17, fontname="hebo")
    p.insert_text((70, 125), "Jane Doe1, John Smith2, Ana de la Cruz1", fontsize=11, fontname="helv")
    p.insert_text((70, 150), "1 Department of Computer Science, Example University", fontsize=9, fontname="helv")
    p.insert_text((70, 172), "{jane, john}@example.edu", fontsize=9, fontname="helv")
    p.insert_text((140, 215), "Abstract", fontsize=12, fontname="hebo")
    p.insert_textbox(pymupdf.Rect(50, 225, 290, 330), ABSTRACT, fontsize=10, fontname="helv")
    p.insert_text((310, 215), "1 Introduction", fontsize=12, fontname="hebo")
    p.insert_textbox(pymupdf.Rect(310, 225, 550, 330), INTRO, fontsize=10, fontname="helv")
    p.insert_text((50, 360), "1.1 Background", fontsize=10, fontname="hebo")
    p.insert_textbox(pymupdf.Rect(50, 370, 290, 450), BODY, fontsize=10, fontname="helv")
    p.insert_text((50, 480), "1.1.1 Details", fontsize=10, fontname="hebo")
    p.insert_textbox(pymupdf.Rect(50, 490, 290, 570), BODY2, fontsize=10, fontname="helv")
    p.insert_text((310, 360), "Figure 1: Overview of the pipeline.", fontsize=9, fontname="helv")
    p.insert_text((330, 400), "a + b = g", fontsize=11, fontname="symb")  # Symbol font: a math font
    p.insert_textbox(pymupdf.Rect(310, 430, 550, 500), "Table 1 shows the results for every method on the "
                     "benchmark set.", fontsize=10, fontname="helv")
    p.insert_text((310, 530), "Table 1: Results by method.", fontsize=9, fontname="helv")
    p.insert_text((25, 700), "arXiv:2501.00001 [cs.CV] 1 Jan 2025", fontsize=14, fontname="tiro", rotate=90)
    p.insert_text((295, 820), "1", fontsize=9, fontname="helv")
    # ---- page 2: vector chart, a lone number, a rules-only table, a decorated title, a framed note
    p = doc.new_page()
    p.insert_text((50, 30), "Optical Compression Study", fontsize=8, fontname="helv")
    p.draw_line((120, 120), (120, 330))  # y axis
    p.draw_line((120, 330), (370, 330))  # x axis
    for y, label in zip((150, 195, 240, 285), ("80", "60", "40", "20")):
        p.draw_line((120, y), (370, y), color=(0.8, 0.8, 0.8), width=0.5)  # grid line
        p.draw_line((114, y), (120, y))  # tick mark
        p.insert_text((100, y + 3), label, fontsize=7, fontname="helv")  # tick number left of the axis
    for k in range(5):
        p.draw_rect(pymupdf.Rect(140 + k * 45, 330 - (40 + k * 30), 170 + k * 45, 330), fill=(0.2, 0.4, 0.8))
    p.insert_text((180, 140), "Accuracy by Method", fontsize=10, fontname="hebo")  # bold label inside the chart
    p.insert_text((250, 320), "Query: shown values", fontsize=7, fontname="helv")  # key-value shaped label
    p.insert_text((150, 345), "Method A", fontsize=7, fontname="tiro")  # x-axis label below the axis
    p.insert_textbox(pymupdf.Rect(400, 120, 560, 330), SIDE, fontsize=10, fontname="helv")
    p.insert_text((450, 600), "75", fontsize=10, fontname="helv")  # lone number mid-page, no drawing nearby
    for i in range(9):  # striped table drawn with horizontal rules only
        y = 400 + i * 20
        p.draw_line((100, y), (350, y), width=0.5)
        if i < 8:
            p.insert_text((110, y + 14), f"Method {chr(65 + i)}   {90 - i}.{i}", fontsize=9, fontname="helv")
    p.draw_rect(pymupdf.Rect(120, 660, 430, 735), fill=(0.95, 0.95, 0.9))  # slide-like panel behind a large title
    for k in range(10):  # decorative dots along its edges
        p.draw_circle((135 + k * 30, 668), 4, fill=(0.9, 0.5, 0.1))
        p.draw_circle((135 + k * 30, 727), 4, fill=(0.9, 0.5, 0.1))
    p.insert_text((150, 702), "Large Bold Statement", fontsize=17, fontname="hebo")
    p.draw_rect(pymupdf.Rect(100, 748, 300, 770))  # frame around a short bold note
    p.insert_text((110, 764), "Important reminder", fontsize=10, fontname="hebo")
    p.insert_text((400, 650), "Contact: help@example.org", fontsize=9, fontname="helv")
    p.insert_text((295, 820), "2", fontsize=9, fontname="helv")
    doc.save(path)
    doc.close()
    return path


def _parse(settings, path: Path):
    with pymupdf.open(path) as doc:
        detection = PageDetector(settings).detect(doc, "DOC_test")
    return DocumentParser(settings).parse(path, detection)


@pytest.fixture()
def paper(tmp_path):
    return _paper(tmp_path / "paper.pdf")


@pytest.fixture()
def analyzed(settings, paper):
    return LayoutAnalyzer().analyze(_parse(settings, paper))


def _find(extraction, text: str, page: int | None = None) -> Element:
    hits = [e for e in extraction.elements if text in e.content and (page is None or e.page_number == page)]
    assert hits, f"no element contains {text!r}"
    return hits[0]


def _label(extraction, text: str, page: int | None = None) -> str:
    return _find(extraction, text, page).attributes.get("semantic_label")


# ---------------- semantic labels: one positive test per label ----------------

def test_title_single_and_not_every_large_bold_text(analyzed):
    title = _find(analyzed, "Optical Compression: A Study")
    assert title.attributes["semantic_label"] == "TITLE"
    assert [e.element_id for e in analyzed.elements if e.attributes.get("semantic_label") == "TITLE"] == [title.element_id]
    big = _find(analyzed, "Large Bold Statement")  # 17 pt bold on page 2: a heading, never a second title
    assert big.element_type == ElementType.HEADING and big.attributes["semantic_label"].startswith("HEADING_")


def test_heading_levels_from_numbering(analyzed):
    assert _label(analyzed, "1 Introduction") == "HEADING_1"
    assert _label(analyzed, "1.1 Background") == "HEADING_2"
    assert _label(analyzed, "1.1.1 Details") == "HEADING_3"


def test_heading_level_attribute_unchanged(analyzed):
    """heading_level keeps its layout meaning (1 only for >= 1.5x body size); the hierarchy is in semantic_label."""
    intro = _find(analyzed, "1 Introduction")
    assert intro.attributes["heading_level"] == 2 and intro.attributes["semantic_label"] == "HEADING_1"
    assert "numbering 1" in intro.attributes["semantic_reason"]


def test_author_affiliation_email(analyzed):
    assert _label(analyzed, "Jane Doe1") == "AUTHOR"
    assert _label(analyzed, "Department of Computer Science") == "AFFILIATION"
    assert _label(analyzed, "@example.edu") == "EMAIL"
    assert _find(analyzed, "Jane Doe1").attributes["semantic_lines"] == ["AUTHOR"]


def test_email_only_element_anywhere(analyzed):
    contact = _find(analyzed, "help@example.org")
    assert contact.attributes["semantic_label"] == "EMAIL"
    assert contact.element_type == ElementType.KEY_VALUE  # coarse type unchanged by the semantic pass


def test_abstract_same_column_only(analyzed):
    assert _label(analyzed, "We study how page images") == "ABSTRACT"
    assert _label(analyzed, "Large language models struggle") == "PARAGRAPH"  # right column: not abstract


def test_caption_and_not_a_sentence_mentioning_a_table(analyzed):
    assert _label(analyzed, "Figure 1: Overview") == "CAPTION"
    assert _label(analyzed, "Table 1: Results by method") == "CAPTION"
    assert _label(analyzed, "Table 1 shows the results") == "PARAGRAPH"


def test_equation_from_math_font(analyzed):
    eq = next(e for e in analyzed.elements if e.attributes.get("font_name") == "Symbol")
    assert eq.attributes["math_font_share"] == 1.0
    assert eq.attributes["semantic_label"] == "EQUATION"


def test_equation_from_symbols_without_math_font():
    e = Element(element_id="D_P001_E001", document_id="D", page_number=1, element_type=ElementType.PARAGRAPH,
                content="x^2 + y^2 = z^2", source=ExtractionSource.PYMUPDF)
    from src.layout.semantic import equation_reason
    assert equation_reason(e)
    e2 = e.model_copy(update={"content": "The total is 5 = five items in the list today."})
    assert equation_reason(e2) is None


def test_page_numbers_and_running_header(analyzed):
    for page in (1, 2):
        footer = next(e for e in analyzed.elements if e.page_number == page and e.content.strip() == str(page))
        assert footer.element_type == ElementType.FOOTER and footer.attributes["semantic_label"] == "PAGE_NUMBER"
        header = _find(analyzed, "Optical Compression Study", page)
        assert header.element_type == ElementType.HEADER and header.attributes["semantic_label"] == "HEADER"


def test_every_element_has_a_known_label(analyzed):
    from src.layout.semantic import SEMANTIC_LABELS
    for e in analyzed.elements:
        assert e.attributes["semantic_label"] in SEMANTIC_LABELS and e.attributes["semantic_reason"]


# ---------------- E1 / E2 regressions ----------------

def test_e1_lone_number_mid_page_is_not_furniture(analyzed):
    lone = next(e for e in analyzed.elements if e.page_number == 2 and e.content.strip() == "75")
    assert lone.element_type not in (ElementType.HEADER, ElementType.FOOTER)


def test_e1_old_rule_would_have_made_it_furniture(analyzed):
    """Documents the bug: the digit-masked signature of '75' equals the page numbers' signature ('#')."""
    from src.layout.analyzer import _signature
    assert _signature("75") == _signature("2") == "#"


@pytest.mark.parametrize("text", ["80", "60", "40", "20"])
def test_e2_chart_tick_numbers_are_figure_text(analyzed, text):
    tick = next(e for e in analyzed.elements if e.page_number == 2 and e.content.strip() == text)
    assert tick.element_type == ElementType.PARAGRAPH
    assert tick.attributes["figure_text"] is True and tick.attributes["semantic_label"] == "FIGURE_TEXT"
    assert tick.attributes["figure_text_reason"] == FIGURE_REASON_DRAWING


def test_e2_bold_chart_label_is_not_a_heading(analyzed):
    label = _find(analyzed, "Accuracy by Method")
    assert label.element_type == ElementType.PARAGRAPH and label.attributes["figure_text"] is True


def test_e2_key_value_shaped_chart_label_is_not_key_value(analyzed):
    q = _find(analyzed, "Query: shown values")
    assert q.element_type == ElementType.PARAGRAPH and q.attributes["figure_text"] is True


def test_e2_axis_label_below_axis_and_rotated_stamp(analyzed):
    axis = next(e for e in analyzed.elements if e.page_number == 2 and e.content.strip() == "Method A")
    assert axis.attributes["figure_text"] is True  # below the x axis, inside the label margin
    stamp = _find(analyzed, "arXiv:2501.00001")
    assert stamp.attributes["rotated_text"] is True and stamp.attributes["figure_text"] is True
    assert stamp.element_type == ElementType.PARAGRAPH  # was KEY_VALUE-shaped ("arXiv: ...")


def test_e2_rules_only_table_framed_note_and_decorated_title_are_not_figure_text(analyzed):
    rows = [e for e in analyzed.elements if e.page_number == 2 and "Method B" in e.content]
    assert rows and not any(e.attributes.get("figure_text") for e in rows)
    note = _find(analyzed, "Important reminder")
    assert not note.attributes.get("figure_text") and note.element_type == ElementType.HEADING
    big = _find(analyzed, "Large Bold Statement")
    assert big.attributes.get("figure_region_kind") == "drawing"  # inside the decoration...
    assert not big.attributes.get("figure_text")  # ...but heading-sized body-font text keeps the normal rules
    side = _find(analyzed, "The chart on the left")
    assert not side.attributes.get("figure_text") and side.attributes["semantic_label"] == "PARAGRAPH"


def test_e2_image_areas_need_small_short_text():
    img = Element(element_id="D_P001_E010", document_id="D", page_number=1, element_type=ElementType.IMAGE,
                  content="[image]", source=ExtractionSource.PYMUPDF,
                  coordinates=BoundingBox(x0=100, y0=100, x1=400, y1=300))

    def block(text, size):
        return Element(element_id="", document_id="D", page_number=1, element_type=ElementType.TEXT_BLOCK,
                       content=text, source=ExtractionSource.PYMUPDF,
                       coordinates=BoundingBox(x0=120, y0=120, x1=300, y1=140),
                       attributes={"font_size": size, "lines": [text], "font_name": "Helvetica"})

    small, large = block("photo credit", 7), block("Quarterly Highlights", 18)
    mark_figure_regions([small, large], [], [img], 595 * 842)
    assert small.attributes["figure_region_kind"] == large.attributes["figure_region_kind"] == "image"
    assert figure_text_reason(small, 10.0, "helvetica") == FIGURE_REASON_IMAGE
    assert figure_text_reason(large, 10.0, "helvetica") is None  # slide title over a picture keeps normal rules


def test_rotated_page_text_is_not_rotated_text(settings, tmp_path):
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_textbox(pymupdf.Rect(50, 50, 500, 300), BODY + " " + BODY2, fontsize=10, fontname="helv")
    p.insert_text((50, 350), "Short label", fontsize=10, fontname="helv")
    p.set_rotation(90)
    path = tmp_path / "rotated.pdf"
    doc.save(path)
    doc.close()
    extraction = LayoutAnalyzer().analyze(_parse(settings, path))
    assert extraction.elements and not any(e.attributes.get("rotated_text") for e in extraction.elements)


def test_font_family_key():
    assert font_family_key("ABCDEF+Helvetica-Bold") == font_family_key("Helvetica") == "helvetica"
    assert font_family_key("TimesNewRomanPS-BoldMT") == "timesnewroman"
    assert font_family_key(None) is None


# ---------------- classification and outputs ----------------

def test_figure_text_is_rule_classified_never_ambiguous(analyzed):
    rules = RuleBasedClassifier(0.75)
    figure = [e for e in analyzed.elements if e.attributes.get("figure_text")]
    assert len(figure) >= 7
    for e in figure:
        r = rules.classify(e)
        # AMBIGUOUS is what sends an element to the cache/LLM: figure text never reaches it
        assert r.category == Category.UNSTRUCTURED and r.method == ClassificationMethod.RULE and r.confidence == 0.8


def test_figure_text_kept_out_of_flow_but_exported_and_preserved(analyzed):
    rules = RuleBasedClassifier(0.75)
    results = {e.element_id: rules.classify(e) for e in analyzed.elements}
    structured = extract_structured("DOC_test", analyzed.elements, results)
    unstructured = extract_unstructured("DOC_test", analyzed.elements, results)
    figure_ids = {e.element_id for e in analyzed.elements if e.attributes.get("figure_text")}
    in_sections = {p["element_id"] for s in unstructured.sections for p in s.paragraphs}
    in_sections |= {s.heading_element_id for s in unstructured.sections}
    assert not figure_ids & in_sections
    furniture = {f["element_id"]: f for f in unstructured.page_furniture}
    assert figure_ids <= set(furniture) and all(furniture[i]["figure_text"] for i in figure_ids)
    md, txt = to_markdown(unstructured), to_text(unstructured)
    assert f"## {FIGURE_TEXT_TITLE}" in md and FIGURE_TEXT_TITLE.upper() in txt
    for i in figure_ids:
        assert i in md and i in txt
    review_ids = {i for i, r in results.items() if r.category == Category.AMBIGUOUS}
    assert check_preservation(analyzed, structured, unstructured, review_ids) == []


# ---------------- invariance: IDs, coordinates, content, coarse types ----------------

def _identity(extraction):
    return [(e.element_id, e.element_type, e.coordinates, e.content, e.source) for e in extraction.elements]


def test_parser_hints_add_remove_or_move_nothing(settings, paper, monkeypatch):
    with_hints = _parse(settings, paper)
    monkeypatch.setattr(digital_module, "drawing_figure_areas", lambda *a, **k: [])
    monkeypatch.setattr(digital_module, "mark_rotated_text", lambda *a, **k: None)
    without = _parse(settings, paper)
    assert _identity(with_hints) == _identity(without)
    assert any(e.attributes.get("figure_region") for e in with_hints.elements)


def test_semantic_pass_changes_no_type_id_coordinate_or_content(settings, paper, monkeypatch):
    labelled = LayoutAnalyzer().analyze(_parse(settings, paper))
    monkeypatch.setattr(analyzer_module, "assign_semantic_labels", lambda *a, **k: {})
    unlabelled = LayoutAnalyzer().analyze(_parse(settings, paper))
    assert _identity(labelled) == _identity(unlabelled)
    assert not any("semantic_label" in e.attributes for e in unlabelled.elements)
    # running the pass again on a copy is idempotent and still touches only the semantic attributes
    again = copy.deepcopy(labelled)
    body = LayoutAnalyzer()._body_sizes(_parse(settings, paper).elements)  # as analyze() does: before layout
    assign_semantic_labels(again, body)
    assert _identity(again) == _identity(labelled)
    assert [e.attributes["semantic_label"] for e in again.elements] == \
        [e.attributes["semantic_label"] for e in labelled.elements]


def test_documents_without_new_hints_keep_old_layout(settings, paper):
    """Saved outputs from older code have no figure_region/rotated_text: E2 then changes nothing."""
    extraction = _parse(settings, paper)
    for e in extraction.elements:
        for k in ("figure_region", "figure_region_kind", "rotated_text"):
            e.attributes.pop(k, None)
    analyzed = LayoutAnalyzer().analyze(extraction)
    assert not any(e.attributes.get("figure_text") for e in analyzed.elements)
