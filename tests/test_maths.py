"""S9 stage 3: mathematical expressions. Sub/superscripts (math_text), equation forms (mapping, qualifier, equation
number, scripts), KEY_VALUE protection, equation fragment groups and inline maths spans, on synthetic input only.
Content, element IDs, coordinates and element types (except maths lines no longer read as key: value) are unchanged."""

from __future__ import annotations

import copy

import pymupdf
import pytest

from src.config.settings import Settings
from src.detection import PageDetector
from src.layout import LayoutAnalyzer, parse_key_values
from src.layout.semantic import assign_equation_groups, equation_reason, inline_math_spans
from src.models.detection import PageType
from src.models.elements import BoundingBox, DocumentExtraction, Element, ElementType, ExtractionSource, PageExtraction
from src.parsing import DocumentParser
from src.parsing.digital import script_markup

MATH = "dsf"


def _pdf(tmp_path, draw) -> DocumentExtraction:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_font(fontname=MATH, fontbuffer=pymupdf.Font("cjk").buffer)
    draw(page)
    path = tmp_path / "m.pdf"
    doc.save(path)
    s = Settings(_env_file=None)
    with pymupdf.open(path) as d:
        detection = PageDetector(s).detect(d, "M")
    return LayoutAnalyzer().analyze(DocumentParser(s).parse(path, detection))


def _parts(page, x, y, parts, size=11.0):
    font = pymupdf.Font("cjk")
    for text, kind in parts:
        fs = size * 0.7 if kind else size
        dy = 0.25 * size if kind == "sub" else -0.35 * size if kind == "sup" else 0.0
        page.insert_text((x, y + dy), text, fontsize=fs, fontname=MATH)
        x += font.text_length(text, fs) + (0.5 if kind else 0.0)


def _by_text(ex: DocumentExtraction, start: str) -> Element:
    return next(e for e in ex.elements if e.content.startswith(start))


# --- parser: math_text ---------------------------------------------------------------------------------------------
def test_script_markup_marks_sub_and_superscripts():
    spans = [{"text": "T", "size": 11.0, "origin": (0, 100.0)}, {"text": "img", "size": 7.7, "origin": (0, 102.75)},
             {"text": " = mc", "size": 11.0, "origin": (0, 100.0)}, {"text": "2", "size": 7.7, "origin": (0, 96.2)}]
    assert script_markup(spans) == ("T_{img} = mc^{2}", True)
    same = [{"text": "Plain text", "size": 10.0, "origin": (0, 50.0)}, {"text": " small", "size": 8.0,
                                                                         "origin": (0, 50.2)}]
    assert script_markup(same) == ("Plain text small", False)  # smaller but on the baseline: not a script


def test_math_text_is_added_without_changing_content(tmp_path):
    def draw(p):
        _parts(p, 230, 150, [("T", ""), ("img", "sub"), (" = k + |q|", "")])
        _parts(p, 240, 250, [("E = mc", ""), ("2", "sup")])
        _parts(p, 50, 350, [("Maria Rossi", ""), ("1", "sup"), (", Kenji Tanaka and Ana Silva of Example", "")])
    ex = _pdf(tmp_path, draw)
    eq = _by_text(ex, "Timg")
    assert eq.content == "Timg = k + |q|" and eq.attributes["math_text"] == "T_{img} = k + |q|"
    assert _by_text(ex, "E = mc2").attributes["math_text"] == "E = mc^{2}"
    author = _by_text(ex, "Maria")
    assert "math_text" not in author.attributes  # a footnote-style superscript in prose is not maths


# --- equation forms ------------------------------------------------------------------------------------------------
def _el(eid, text, box=(50, 100, 300, 112), etype=ElementType.PARAGRAPH, **attrs) -> Element:
    a = {"semantic_label": attrs.pop("label", "PARAGRAPH"), "font_size": 10.0, **attrs}
    return Element(element_id=eid, document_id="D", page_number=1, element_type=etype, content=text,
                   source=ExtractionSource.PYMUPDF, coordinates=BoundingBox.from_tuple(box), attributes=a)


@pytest.mark.parametrize("text, attrs, why", [
    ("f : X → Y", {}, "function mapping"),
    ("Timg = k + |q|,\nwith k ≪ m possible in practice.", {}, "followed by a short qualifier"),
    ("E = mc2\n(3)", {"math_text": "E = mc^{2}\n(3)"}, "relation with sub/superscripts"),
    ("E = mc2", {"math_text": "E = mc^{2}"}, "relation with sub/superscripts"),
    ("y = ax\n(4)", {}, "math symbols"),
])
def test_equation_forms(text, attrs, why):
    assert why in (equation_reason(_el("E", text, **attrs)) or "")


@pytest.mark.parametrize("text", [
    "Results improved by 5% (p < 0.05) across all runs, see Section 2.",
    "The total = the sum of all line items shown in the invoice above.",
    "Timg = k + |q|,\nwith k ≪ m possible in practice, which we confirm on every dataset in all of the settings.",
    "Name: John Smith",
    "Version 2 (1)",
])
def test_not_equations(text):
    assert equation_reason(_el("E", text)) is None


# --- KEY_VALUE protection --------------------------------------------------------------------------------------------
def test_maths_mapping_is_not_a_key_value_pair():
    pairs, unparsed = parse_key_values(["f : X → Y", "g: x ↦ x = 1", "x: 5", "Temperature: ≤ 25 °C",
                                        "Visual tokens: 256"])
    assert [p["key"] for p in pairs] == ["x", "Temperature", "Visual tokens"]
    assert unparsed == ["f : X → Y", "g: x ↦ x = 1"]


def test_mapping_line_is_typed_paragraph_and_labelled_equation(tmp_path):
    ex = _pdf(tmp_path, lambda p: (p.insert_text((250, 360), "f : X → Y", fontsize=11, fontname=MATH),
                                   p.insert_textbox(pymupdf.Rect(50, 380, 300, 420),
                                                    "Dataset: Synthetic contexts\nVisual tokens: 256", fontsize=10)))
    f = _by_text(ex, "f : X")
    assert f.element_type == ElementType.PARAGRAPH and f.attributes["semantic_label"] == "EQUATION"
    assert _by_text(ex, "Dataset").element_type == ElementType.KEY_VALUE


# --- equation fragments and groups --------------------------------------------------------------------------------
def _page(els) -> PageExtraction:
    return PageExtraction(document_id="D", page_number=1, page_type=PageType.DIGITAL, width=595, height=842,
                          elements=els)


def test_fraction_fragments_share_one_group_and_ids_are_kept():
    num = _el("E1", "Ttext", (243, 246, 270, 258), math_text="T_{text}")
    main = _el("E2", "ρ = ≈ m / k", (210, 255, 320, 267), label="EQUATION")
    den = _el("E3", "Timg", (246, 266, 266, 280), math_text="T_{img}")
    where = _el("E4", "where", (200, 282, 230, 294))  # no maths evidence: stays a paragraph
    far = _el("E5", "a + b = c", (230, 400, 300, 412), label="EQUATION")  # another equation further down
    page = _page([num, main, den, where, far])
    before = copy.deepcopy([(e.element_id, e.content, e.coordinates) for e in page.elements])
    counts = assign_equation_groups(page)
    assert (counts["fragments"], counts["groups"]) == (2, 1)
    assert [e.attributes.get("equation_group") for e in page.elements] == ["E1", "E1", "E1", None, None]
    assert [e.attributes["semantic_label"] for e in page.elements] == ["EQUATION"] * 3 + ["PARAGRAPH", "EQUATION"]
    assert [(e.element_id, e.content, e.coordinates) for e in page.elements] == before
    assign_equation_groups(page)  # idempotent
    assert [e.attributes.get("equation_group") for e in page.elements] == ["E1", "E1", "E1", None, None]


# --- inline maths ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, spans", [
    ("the query has |q| tokens, with k ≪ m in practice.", ["|q|", "k ≪ m"]),
    ("reads all m + |q| tokens", ["m + |q|"]),
    ("a ratio of ρ ≈ m / k when m ≫ |q| holds.", ["ρ ≈ m / k", "m ≫ |q|"]),
    ("significant (p < 0.05) for x1 = 2 and y' = 3.", ["p < 0.05", "x1 = 2", "y' = 3"]),
    ("The 2024-2025 budget rose by 5% to 3.2 million (see Table 2), mail info@example.org.", []),
    ("Section 3.1 compares models A and B on pages 10-12 and 10 - 12 of the report.", []),
    ("a well-known e-mail, a self-test and I/O speed", []),
])
def test_inline_math_spans(text, spans):
    found = inline_math_spans(text)
    assert [s["text"] for s in found] == spans
    assert all(text[s["start"]:s["end"]] == s["text"] for s in found)


def test_inline_spans_on_paragraphs_only_and_content_unchanged(tmp_path):
    body = "Rendering costs k visual tokens, so k ≪ m holds whenever the context is long enough."
    ex = _pdf(tmp_path, lambda p: p.insert_textbox(pymupdf.Rect(50, 80, 545, 120), body, fontsize=10, fontname=MATH))
    e = _by_text(ex, "Rendering")
    assert e.content.replace("\n", " ") == body
    assert e.attributes["semantic_label"] == "PARAGRAPH"
    assert [s["text"] for s in e.attributes["math_spans"]] == ["k ≪ m"]
