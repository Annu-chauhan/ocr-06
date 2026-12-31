"""S4 special elements: FOOTNOTE, DOCUMENT_METADATA (semantic label METADATA), SIGNATURE, STAMP.

Positive cases and the look-alikes that must keep their class: numbered body text at the page foot, page numbers,
repeated footers, dates in key-values and body text, a bare rule under a heading, stacked rules, coloured headings,
callout boxes, links and logos. Synthetic PDFs are built in tmp only; nothing is read from or written to the
project's data folders. SIGNATURE means a detected signature region (line + ink or label), not handwriting recognition.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pymupdf
import pytest

from src.classification.rules import RuleBasedClassifier
from src.config.settings import Settings
from src.detection import PageDetector
from src.evaluation.semantic_benchmark import evaluate
from src.evaluation.semantic_dataset import build_dataset
from src.extraction import extract_unstructured
from src.layout import LayoutAnalyzer
from src.layout.semantic import footnote_reason, metadata_fields, metadata_reason
from src.models.classification import Category
from src.models.elements import BoundingBox, Element, ElementType, ExtractionSource, PageExtraction, PageType
from src.models.records import UnstructuredOutput
from src.parsing import DocumentParser
from src.parsing.marks import mark_signatures, mark_stamps, signature_lines

BODY = {ExtractionSource.PYMUPDF: 10.0}


def _el(text: str, bbox=(50, 760, 300, 770), etype=ElementType.PARAGRAPH, eid="D_P001_E001", page=1,
        **attrs) -> Element:
    attrs.setdefault("font_size", 7.0)
    attrs.setdefault("lines", text.splitlines())
    return Element(element_id=eid, document_id="D", page_number=page, element_type=etype, content=text,
                   source=ExtractionSource.PYMUPDF, coordinates=BoundingBox.from_tuple(bbox), attributes=attrs)


def _page(*elements: Element, number: int = 1) -> PageExtraction:
    return PageExtraction(document_id="D", page_number=number, page_type=PageType.DIGITAL, width=595, height=842,
                          elements=list(elements))


def _line(x0, y0, x1, y1, width=0.5, color=(0, 0, 0)) -> dict:
    return {"items": [("l", (x0, y0), (x1, y1))], "rect": (x0, y0, x1, y1), "width": width, "color": color}


def _curve(p0, p1, p2, p3) -> dict:
    xs, ys = [p[0] for p in (p0, p1, p2, p3)], [p[1] for p in (p0, p1, p2, p3)]
    return {"items": [("c", p0, p1, p2, p3)], "rect": (min(xs), min(ys), max(xs), max(ys)), "width": 1.2,
            "color": (0, 0, 0)}


def _rect(x0, y0, x1, y1, color) -> dict:
    return {"items": [("re", (x0, y0, x1, y1), 1)], "rect": (x0, y0, x1, y1), "width": 2.0, "color": color}


# ---------------- footnotes ----------------

@pytest.mark.parametrize("text", ["1 Code and data are available on request.", "* Yield excludes maintenance periods.",
                                  "(2) Plant 4 was closed for two days.", "12 Figures are rounded to whole units."])
def test_footnote_markers_at_the_page_foot(text):
    e = _el(text)
    assert footnote_reason(e, _page(e), BODY)


@pytest.mark.parametrize("text,attrs,etype", [
    ("3 Lines were stopped twice for maintenance.", {"font_size": 10.0}, ElementType.PARAGRAPH),  # body size
    ("1 Code and data are available on request.", {"layout_reason": "repeated across pages"}, ElementType.FOOTER),
    ("Page 1 of 2", {}, ElementType.FOOTER),
    ("1. Introduction to the study", {}, ElementType.PARAGRAPH),  # numbered list / heading, not a marker
    ("2026 results were better than expected.", {}, ElementType.PARAGRAPH),
    ("1,204 units were produced in total.", {}, ElementType.PARAGRAPH),
    ("Table 2: Output by line.", {}, ElementType.PARAGRAPH),
    ("1 Ok", {}, ElementType.PARAGRAPH),  # too short
])
def test_footnote_look_alikes(text, attrs, etype):
    e = _el(text, etype=etype, **attrs)
    assert footnote_reason(e, _page(e), BODY) is None


def test_footnote_must_be_at_the_foot_of_the_page_and_last_in_its_column():
    high = _el("1 Code and data are available on request.", bbox=(50, 300, 300, 310))
    assert footnote_reason(high, _page(high), BODY) is None
    note = _el("1 Code and data are available on request.", bbox=(50, 700, 300, 710))
    below = _el("Body text continues here after the note in the same column.", bbox=(50, 730, 400, 744),
                eid="D_P001_E002", font_size=10.0)
    assert footnote_reason(note, _page(note, below), BODY) is None
    other_column = _el("Body text in the other column.", bbox=(320, 730, 545, 744), eid="D_P001_E002", font_size=10.0)
    assert footnote_reason(note, _page(note, other_column), BODY)


# ---------------- metadata ----------------

def test_metadata_fields():
    f = metadata_fields("Ref. QA-2026-0147 | Revision 3 | Issued 2 February 2026")
    assert f["document_id"] == "QA-2026-0147" and f["version"] == "3"
    assert f["dates"] == [{"date": "2 February 2026", "role": "issued"}]
    f = metadata_fields("Version 2.1, 14 March 2026, prepared by the operations team")
    assert f["version"] == "2.1" and f["prepared_by"] == "the operations team"
    f = metadata_fields("Received 3 March 2026; accepted 9 May 2026")
    assert [d["role"] for d in f["dates"]] == ["received", "accepted"]


def test_metadata_line_near_the_top_of_the_title_page():
    e = _el("Version 2.1, 14 March 2026, prepared by the operations team", bbox=(50, 60, 400, 70), font_size=9.0)
    found = metadata_reason(e, _page(e), None)
    assert found and found[1]["version"] == "2.1"


@pytest.mark.parametrize("text,bbox,etype,page", [
    ("Due date: 30 April 2026", (50, 120, 300, 132), ElementType.KEY_VALUE, 1),  # key-value fields stay KEY_VALUE
    ("The revised procedure was issued to all sites on 3 March 2026 and applies from the next audit cycle onwards "
     "as agreed with the board.", (50, 120, 545, 150), ElementType.PARAGRAPH, 1),  # body sentence
    ("Version 2.1, 14 March 2026", (50, 500, 300, 512), ElementType.PARAGRAPH, 1),  # far below the top
    ("Version 2.1, 14 March 2026", (50, 60, 300, 72), ElementType.PARAGRAPH, 2),  # not the title page
    ("Version history and release notes", (50, 60, 300, 72), ElementType.PARAGRAPH, 1),  # keyword, no value
    ("The reference model was updated.", (50, 60, 300, 72), ElementType.PARAGRAPH, 1),
])
def test_metadata_look_alikes(text, bbox, etype, page):
    e = _el(text, bbox=bbox, etype=etype, page=page, font_size=10.0)
    assert metadata_reason(e, _page(e, number=page), None) is None


# ---------------- signatures ----------------

def test_signature_line_with_vector_ink_marks_the_name_below():
    name = _el("J. Smith, Finance Director", bbox=(50, 343, 165, 357), font_size=10.0)
    paths = [_curve((60, 330), (90, 305), (120, 350), (170, 320)), _line(50, 340, 230, 340)]
    assert mark_signatures([name], [], paths, 595 * 842) == 1
    sig = name.attributes["signature"]
    assert sig["ink"] == "vector strokes" and sig["label"] is None and sig["line"] == [50, 340, 230, 340]


def test_bare_rule_is_not_a_signature():
    text = _el("Copies go to the plant office and the archive.", bbox=(50, 413, 248, 427), font_size=10.0)
    assert mark_signatures([text], [], [_line(50, 408, 250, 408)], 595 * 842) == 0
    assert "signature" not in text.attributes


def test_stacked_rules_and_grids_are_not_signature_lines():
    stacked = [_line(50, 200, 300, 200), _line(50, 220, 300, 220)]
    assert signature_lines(stacked) == []
    grid = [_line(50, 200, 300, 200), {"items": [("l", (50, 180), (50, 260))], "rect": (50, 180, 50, 260),
                                        "width": 0.5, "color": (0, 0, 0)}]
    assert signature_lines(grid) == []
    assert signature_lines([_line(50, 200, 90, 200)]) == []  # too short (a footnote rule)


def test_signature_picture_above_a_line():
    img = Element(element_id="D_P001_E009", document_id="D", page_number=1, element_type=ElementType.IMAGE,
                  content="[image]", source=ExtractionSource.PYMUPDF,
                  coordinates=BoundingBox.from_tuple((330, 245, 480, 288)))
    name = _el("K. Osei, Plant Manager", bbox=(320, 293, 440, 307), font_size=10.0)
    assert mark_signatures([name], [img], [_line(320, 290, 520, 290)], 595 * 842) == 1
    assert name.attributes["signature"]["ink"] == "image" and img.attributes["signature_ink"] is True


def test_typed_signature_line_with_label():
    label = _el("Signed ______________________", bbox=(60, 330, 216, 344), font_size=10.0)
    name = _el("M. Chen, Witness", bbox=(60, 348, 139, 362), eid="D_P001_E002", font_size=10.0)
    assert mark_signatures([label, name], [], [], 595 * 842) == 1
    assert label.attributes["signature"]["label"].startswith("Signed") and "signature" in name.attributes


def test_side_by_side_signature_names_in_one_element():
    names = _el("A. Rivera, Quality Lead\nK. Osei, Plant Manager", bbox=(60, 253, 423, 267), font_size=10.0)
    paths = [_curve((70, 240), (95, 212), (125, 255), (180, 228)), _line(60, 250, 240, 250),
             _curve((330, 240), (355, 212), (385, 255), (440, 228)), _line(320, 250, 520, 250)]
    assert mark_signatures([names], [], paths, 595 * 842) == 2
    assert names.attributes["signature"]["region"][2] >= 520  # one block, the evidence of both lines


# ---------------- stamps ----------------

RED, BLUE = "#cc1919", "#1933b2"


def test_framed_coloured_stamp_wording():
    t = _el("RECEIVED", bbox=(380, 479, 472, 504), font_size=18.0, text_color=BLUE)
    assert mark_stamps([t], [_rect(360, 470, 530, 530, (0.1, 0.2, 0.7))]) == 1
    assert t.attributes["stamp"]["evidence"] == ["coloured text", "same-colour frame", "stamp wording or date"]


def test_rotated_coloured_stamp_without_frame():
    t = _el("PAID", bbox=(121, 488, 169, 523), font_size=18.0, text_color=RED, rotated_text=True)
    assert mark_stamps([t], []) == 1


@pytest.mark.parametrize("text,attrs,paths", [
    ("Open actions", {"text_color": RED}, []),  # coloured heading
    ("Results are provisional until the board review.", {"text_color": BLUE},
     [_rect(50, 352, 545, 380, (0.1, 0.2, 0.7))]),  # coloured callout box: frame + colour, no stamp wording
    ("APPROVED", {"text_color": "#000000", "rotated_text": True}, [_rect(40, 740, 320, 790, (0, 0, 0))]),  # black
    ("Full results at www.example.org", {"text_color": BLUE}, []),  # link
    ("RECEIVED", {"text_color": BLUE}, [_rect(40, 740, 320, 790, (0.8, 0.1, 0.1))]),  # frame of another colour
])
def test_stamp_look_alikes(text, attrs, paths):
    t = _el(text, **attrs)
    assert mark_stamps([t], paths) == 0


# ---------------- pipeline (special.pdf) ----------------

@pytest.fixture(scope="module")
def special():
    folder = Path(tempfile.mkdtemp(prefix="s4special"))
    path = build_dataset(folder, ["special.pdf"])[0][0]
    s = Settings(_env_file=None, llm_model=None, cache_enabled=False)
    with pymupdf.open(path) as doc:
        det = PageDetector(s).detect(doc, "SEM_special")
    return LayoutAnalyzer().analyze(DocumentParser(s).parse(path, det))


def _label(ex, text: str) -> str:
    e = next(e for e in ex.elements if text in e.content)
    return e.attributes.get("semantic_label")


def test_special_document_labels(special):
    expected = {"Ref. QA-2026-0147": "METADATA", "Prepared by the audit office": "METADATA",
                "1 Sampling followed": "FOOTNOTE", "(2) Plant 4": "FOOTNOTE", "A. Rivera, Quality Lead": "SIGNATURE",
                "K. Osei, Plant Manager": "SIGNATURE", "Signed ___": "SIGNATURE", "M. Chen, Witness": "SIGNATURE",
                "RECEIVED": "STAMP", "16 FEB 2026": "STAMP", "PAID": "STAMP",
                # look-alikes keep their class
                "Inspection date": "KEY_VALUE", "The revised procedure": "PARAGRAPH",
                "Results are provisional": "PARAGRAPH", "Full results are published": "PARAGRAPH",
                "3 Lines were stopped": "PARAGRAPH", "Copies go to the plant office": "PARAGRAPH",
                "Open actions": "HEADING_1", "Distribution": "HEADING_1"}
    assert {t: _label(special, t) for t in expected} == expected


def test_signature_picture_is_not_a_figure_and_stamps_do_not_rank_headings(special):
    img = next(e for e in special.elements if e.element_type == ElementType.IMAGE and e.page_number == 2)
    assert img.attributes.get("signature_ink") and img.attributes["semantic_label"] == "SIGNATURE"
    assert all(img.element_id not in f.image_element_ids for f in special.figures)
    assert [f.kind for f in special.pages[0].figures] == ["image"]  # the logo stays an image figure
    assert _label(special, "Approval") == "HEADING_1"


def test_special_labels_are_rule_decided_unstructured(special):
    rules = RuleBasedClassifier(0.75)
    for e in special.elements:
        if e.attributes.get("semantic_label") in ("FOOTNOTE", "METADATA", "SIGNATURE", "STAMP") \
                and e.element_type != ElementType.IMAGE:
            assert rules.classify(e).category == Category.UNSTRUCTURED, e.content


def test_unstructured_output_lists_special_elements(special):
    rules = RuleBasedClassifier(0.75)
    u = extract_unstructured(special.document_id, special.elements,
                             {e.element_id: rules.classify(e) for e in special.elements})
    by_label: dict[str, list[dict]] = {}
    for s in u.special_elements:
        by_label.setdefault(s["label"], []).append(s)
    assert {k: len(v) for k, v in by_label.items()} == {"METADATA": 2, "FOOTNOTE": 2, "SIGNATURE": 5, "STAMP": 3}
    meta = by_label["METADATA"][0]
    assert meta["fields"]["document_id"] == "QA-2026-0147" and meta["fields"]["version"] == "3"
    assert {s["ink"] for s in by_label["SIGNATURE"]} == {"vector strokes", "image", None}
    assert all(s["region"] for s in by_label["STAMP"])
    assert UnstructuredOutput.model_validate({"document_id": "D"}).special_elements == []  # older outputs load


def test_text_colour_attribute_is_recorded(special):
    assert next(e for e in special.elements if e.content == "RECEIVED").attributes["text_color"] == "#1933b2"
    assert next(e for e in special.elements if "Scope" == e.content).attributes["text_color"] == "#000000"


# ---------------- ground truth (sem-gt-v3) ----------------

@pytest.fixture(scope="module")
def gt_result():
    folder = Path(tempfile.mkdtemp(prefix="s4gt"))
    s = Settings(_env_file=None, llm_model=None, cache_enabled=False)
    return evaluate(s, build_dataset(folder, ["paper.pdf", "report.pdf", "report_scanned.pdf", "form.pdf",
                                              "special.pdf", "special_scanned.pdf"]))


def test_gt_special_classes_digital_and_no_false_positives(gt_result):
    for cls, m in gt_result["special"].items():
        assert m["false_positives"] == 0, (cls, m["false_positive_list"])
        digital = [r for r in gt_result["items"] if r["class"] == cls and r["source"] == "digital"]
        assert digital and all(r["predicted"] == cls for r in digital), cls


def test_gt_footnotes_and_metadata_also_on_scanned_pages(gt_result):
    for cls in ("FOOTNOTE", "DOCUMENT_METADATA"):
        assert gt_result["special"][cls]["recall"] == 1.0


def test_gt_rules_and_routing(gt_result):
    assert gt_result["category"]["wrong"] == [] and gt_result["routing"]["wrong"] == []
