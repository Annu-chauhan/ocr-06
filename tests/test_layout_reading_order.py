"""Phase 2 reading structure (E3-E6) and rule-only table detection, on synthetic PDFs built in tmp only.

E3: visual lines (attributes.line_info); content and lines unchanged.
E4: column-aware reading order (attributes.reading_index) only with sufficient gutter evidence, else geometric order.
E5: continues_from / continued_by; JSON keeps separate elements, Markdown / TXT join the text.
E6: run-in headings and paragraph breaks inside a block.
Rule-only tables: detection only (attributes.rule_table_candidate); no element is created, removed or changed.
Reading order is checked by content sequence, never by element IDs.
"""

from __future__ import annotations

import copy
import re
from collections import Counter
from pathlib import Path

import pymupdf
import pytest

from src.detection import PageDetector
from src.evaluation import synthetic
from src.extraction import extract_structured, extract_unstructured
from src.extraction.unstructured import _join, _parts, to_markdown, to_text
from src.layout import LayoutAnalyzer
from src.layout import analyzer as analyzer_module
from src.layout.structure import (STRUCTURE_KEYS, assign_reading_order, assign_structure, find_gutter,
                                  link_continuations, paragraph_structure, reading_sequence)
from src.models.classification import Category, ClassificationMethod, ClassificationResult
from src.models.elements import BoundingBox, DocumentExtraction, Element, ElementType, ExtractionSource, PageExtraction
from src.models.detection import PageType
from src.parsing import DocumentParser
from src.parsing import digital as digital_module
from src.parsing.digital import visual_lines

W, H, M, GUT, FS, LEAD = 612, 792, 54, 18, 10, 13
COLW = (W - 2 * M - GUT) / 2

INTRO = ("This synthetic document tests column aware reading order. The introduction spans the full width of the "
         "page and must be read before both columns.")
ALPHA1 = ("Alpha paragraph one begins the left column. It explains the purpose of the study in plain words and "
          "continues for several lines so that the column has real body text.")
ALPHA2 = ("Alpha paragraph two describes the setup and the sample that was collected for the analysis, and the "
          "results of the")
CONT_COL = "experiment were consistent across all of the runs that we performed in the laboratory over the year."
RUNIN_HEAD, RUNIN_BODY = "Method.", "We measured each sample twice and recorded the mean value of both measurements."
RUNIN2_HEAD, RUNIN2_BODY = "Results.", "The mean values agree within one percent for every sample."
INDENTED = "Further work will extend the method to larger samples and to longer periods of time."
BETA = "Beta paragraph closes the right column and notes that every measurement was repeated twice."
CLOSING = ("The closing paragraph spans the full width again and is read after both columns, and it continues on "
           "the next page where the remaining words of this")
CONT_PAGE = "sentence appear at the top of the second page."
NO_JOIN_A = "The scores improve with each method and the combined method is clearly the best of the three"
NO_JOIN_B = "Overall the approach works well on every sample that we tested."
TIGHT_A = "A short paragraph ends here."
TIGHT_B = ("The next paragraph starts on the following line with no extra gap and continues long enough to wrap "
           "onto another line of text.")


def _wrap(text, width, font="helv", fs=FS, first_indent=0.0):
    lines, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        limit = width - (first_indent if not lines else 0)
        if not cur or pymupdf.get_text_length(t, fontname=font, fontsize=fs) <= limit:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _para(page, x, y, width, text, font="helv", fs=FS, indent=0.0):
    for i, ln in enumerate(_wrap(text, width, font, fs, indent)):
        page.insert_text((x + (indent if i == 0 else 0), y), ln, fontname=font, fontsize=fs)
        y += LEAD if fs <= 11 else fs * 1.3
    return y


def _runin(page, x, y, width, head, body):
    hw = pymupdf.get_text_length(head + " ", fontname="hebo", fontsize=FS)
    page.insert_text((x, y), head, fontname="hebo", fontsize=FS)
    lines = _wrap(body, width, first_indent=hw)
    page.insert_text((x + hw, y), lines[0], fontname="helv", fontsize=FS)
    for ln in lines[1:]:
        y += LEAD
        page.insert_text((x, y), ln, fontname="helv", fontsize=FS)
    return y + LEAD


def _two_column(path: Path) -> Path:
    """Page 1: full-width title + intro, two columns, full-width closing paragraph that continues on page 2.
    Left column ends mid-sentence (continues at the top of the right column); the right column has a block with two
    run-in paragraphs and an indented paragraph whose first line PyMuPDF splits into its own block.
    Page 2: page continuation, a table drawn with horizontal rules only, a non-continuation, a tight paragraph break."""
    doc = pymupdf.open()
    p = doc.new_page(width=W, height=H)
    title = "Two Column Study of Reading Order"
    p.insert_text(((W - pymupdf.get_text_length(title, fontname="hebo", fontsize=16)) / 2, 80), title,
                  fontname="hebo", fontsize=16)
    top = _para(p, M, 115, W - 2 * M, INTRO) + 16
    lx, rx = M, M + COLW + GUT
    y = _para(p, lx, top + 4, COLW, "1 Introduction", font="hebo", fs=12) + 6
    y = _para(p, lx, y, COLW, ALPHA1) + 14
    left_end = _para(p, lx, y, COLW, ALPHA2)
    y = _para(p, rx, top + 4, COLW, CONT_COL) + 14
    y = _runin(p, rx, y, COLW, RUNIN_HEAD, RUNIN_BODY)
    y = _runin(p, rx, y, COLW, RUNIN2_HEAD, RUNIN2_BODY) + 14
    y = _para(p, rx, y, COLW, INDENTED, indent=18) + 14
    right_end = _para(p, rx, y, COLW, BETA)
    _para(p, M, max(left_end, right_end) + 16, W - 2 * M, CLOSING)
    p.insert_text((W / 2, H - 30), "1", fontname="helv", fontsize=9)
    p2 = doc.new_page(width=W, height=H)
    y = _para(p2, M, 80, W - 2 * M, CONT_PAGE) + 14
    y = _para(p2, M, y, W - 2 * M, "2 Results", font="hebo", fs=12) + 8
    rows = [("Method", "Score"), ("Baseline", "71.2"), ("Improved", "84.5"), ("Combined", "88.0")]
    p2.draw_line((M, y - 10), (M + 300, y - 10), width=0.8)
    for i, row in enumerate(rows):
        for x, cell in zip((M, M + 200), row):
            p2.insert_text((x, y), cell, fontname="hebo" if i == 0 else "helv", fontsize=FS)
        if i == 0:
            p2.draw_line((M, y + 4), (M + 300, y + 4), width=0.5)
        y += 16
    p2.draw_line((M, y - 10), (M + 300, y - 10), width=0.8)
    y = _para(p2, M, y + 14, W - 2 * M, NO_JOIN_A) + 14
    y = _para(p2, M, y, W - 2 * M, NO_JOIN_B) + 14
    y = _para(p2, M, y, W - 2 * M, TIGHT_A)
    _para(p2, M, y, W - 2 * M, TIGHT_B)
    p2.insert_text((W / 2, H - 30), "2", fontname="helv", fontsize=9)
    doc.save(path)
    doc.close()
    return path


def _parse(settings, path: Path):
    with pymupdf.open(path) as doc:
        detection = PageDetector(settings).detect(doc, "DOC_test")
    return DocumentParser(settings).parse(path, detection)


def _results(extraction) -> dict[str, ClassificationResult]:
    """Final categories without an LLM: tables / key-values structured, everything else unstructured."""
    return {e.element_id: ClassificationResult(
        element_id=e.element_id, confidence=0.9, method=ClassificationMethod.RULE, reason="test",
        category=Category.STRUCTURED if e.element_type in (ElementType.TABLE, ElementType.KEY_VALUE)
        else Category.UNSTRUCTURED) for e in extraction.elements}


def _unstructured(extraction):
    return extract_unstructured("DOC_test", extraction.elements, _results(extraction))


@pytest.fixture()
def two_column(tmp_path):
    return _two_column(tmp_path / "two_column.pdf")


@pytest.fixture()
def analyzed(settings, two_column):
    return LayoutAnalyzer().analyze(_parse(settings, two_column))


def _find(extraction, text: str) -> Element:
    hits = [e for e in extraction.elements if e.content.replace("\n", " ").startswith(text)]
    assert hits, f"no element starts with {text!r}"
    return hits[0]


def _identity(extraction):
    return [(e.element_id, e.element_type, e.coordinates, e.content, e.source, e.page_number)
            for e in extraction.elements]


# ---------------- E4: reading order (by content, not IDs) ----------------

def test_two_column_page_reads_full_width_left_right_then_full_width(analyzed):
    page1 = [e for e in reading_sequence(analyzed.elements) if e.page_number == 1]
    flat = [e.content.replace("\n", " ") for e in page1]
    order = ["Two Column Study", INTRO[:30], "1 Introduction", ALPHA1[:30], ALPHA2[:30], CONT_COL[:30],
             RUNIN_HEAD, "Further work", "samples and to longer", BETA[:30], CLOSING[:30], "1"]
    positions = [next(i for i, t in enumerate(flat) if t == o or (len(o) > 1 and t.startswith(o))) for o in order]
    assert positions == sorted(positions) and len(page1) == len(order)
    assert {e.attributes["reading_order_method"] for e in page1} == {"columns"}
    assert _find(analyzed, ALPHA1[:30]).attributes["reading_column"] == "left"
    assert _find(analyzed, CONT_COL[:30]).attributes["reading_column"] == "right"
    assert _find(analyzed, INTRO[:30]).attributes["reading_column"] == "full"
    # the geometric (ID) order interleaves the columns: the right column's first paragraph comes before ALPHA1
    ids = [e.element_id for e in analyzed.elements if e.page_number == 1]
    assert ids.index(_find(analyzed, CONT_COL[:30]).element_id) < ids.index(_find(analyzed, ALPHA1[:30]).element_id)


def test_single_column_page_keeps_geometric_order(analyzed):
    page2 = [e for e in analyzed.elements if e.page_number == 2]
    assert [e.attributes["reading_index"] for e in page2] == list(range(len(page2)))
    assert {e.attributes["reading_order_method"] for e in page2} == {"geometric"}
    assert not any("reading_column" in e.attributes for e in page2)


def test_reading_index_is_a_permutation_per_page(analyzed):
    for page in analyzed.pages:
        assert sorted(e.attributes["reading_index"] for e in page.elements) == list(range(len(page.elements)))


def _el(eid, page, text, bbox, etype=ElementType.PARAGRAPH, size=10.0, font="Helvetica", label="PARAGRAPH", **attrs):
    lines = text.split("\n")
    return Element(element_id=eid, document_id="D", page_number=page, element_type=etype, content=text,
                   source=ExtractionSource.PYMUPDF, coordinates=BoundingBox.from_tuple(bbox),
                   attributes={"font_size": size, "font_name": font, "lines": lines, "semantic_label": label, **attrs})


LONG = "word " * 40 + "end.\nmore words on the next line."


def _page(elements, number=1):
    return PageExtraction(document_id="D", page_number=number, page_type=PageType.DIGITAL, width=W, height=H,
                          elements=elements)


def test_side_by_side_key_values_are_not_columns():
    els = [_el(f"E{i}", 1, "Name: A\nDate: B", (M, 100 + 40 * i, 250, 130 + 40 * i), etype=ElementType.KEY_VALUE)
           for i in range(3)]
    els += [_el(f"F{i}", 1, "Total: 1\nTax: 2", (340, 100 + 40 * i, 550, 130 + 40 * i), etype=ElementType.KEY_VALUE)
            for i in range(3)]
    page = _page(els)
    assert find_gutter(page) is None
    assert assign_reading_order(page) == "geometric"


def test_column_evidence_needs_two_blocks_per_side():
    page = _page([_el("A", 1, LONG, (M, 100, 290, 300)), _el("B", 1, LONG, (M, 320, 290, 500)),
                  _el("C", 1, LONG, (320, 100, 558, 300))])
    assert find_gutter(page) is None


def test_three_columns_fall_back_to_geometric():
    xs = [(M, 210), (225, 380), (395, 558)]
    page = _page([_el(f"{k}{i}", 1, LONG, (x0, 100 + 210 * i, x1, 300 + 210 * i))
                  for k, (x0, x1) in zip("ABC", xs) for i in range(2)])
    assert find_gutter(page) is None


def test_narrow_body_paragraph_across_the_gutter_falls_back_to_geometric():
    els = [_el(f"L{i}", 1, LONG, (M, 100 + 150 * i, 290, 230 + 150 * i)) for i in range(2)]
    els += [_el(f"R{i}", 1, LONG, (320, 100 + 150 * i, 558, 230 + 150 * i)) for i in range(2)]
    els.append(_el("X", 1, LONG, (200, 420, 420, 520)))  # a block straddling the gutter, not full width
    assert find_gutter(_page(els)) is None


def test_constructed_two_column_page_with_full_width_band():
    els = [_el("T", 1, "Title of the page", (150, 50, 460, 70), etype=ElementType.HEADING),
           _el("L1", 1, LONG, (M, 100, 290, 200)), _el("R1", 1, LONG, (320, 100, 558, 200)),
           _el("L2", 1, LONG, (M, 210, 290, 300)), _el("R2", 1, LONG, (320, 210, 558, 300)),
           _el("FIG", 1, "[image]", (M, 320, 558, 420), etype=ElementType.IMAGE),
           _el("L3", 1, LONG, (M, 440, 290, 560)), _el("R3", 1, LONG, (320, 440, 558, 560)),
           _el("FOOT", 1, "1", (300, 760, 310, 770), etype=ElementType.FOOTER)]
    stored = [e.element_id for e in els]
    page = _page(els)
    assert assign_reading_order(page) == "columns"
    assert [e.element_id for e in reading_sequence(page.elements)] == \
        ["T", "L1", "L2", "R1", "R2", "FIG", "L3", "R3", "FOOT"]
    assert [e.element_id for e in page.elements] == stored  # the element list itself is never reordered


def test_reading_sequence_keeps_stored_order_without_reading_index():
    els = [_el("A", 1, "a", (M, 300, 100, 310)), _el("B", 1, "b", (M, 100, 100, 110))]
    assert [e.element_id for e in reading_sequence(els)] == ["A", "B"]  # older outputs: unchanged
    els[0].attributes["reading_index"] = 1  # only some elements of the page have it: unchanged too
    assert [e.element_id for e in reading_sequence(els)] == ["A", "B"]
    els[1].attributes["reading_index"] = 0
    assert [e.element_id for e in reading_sequence(els)] == ["B", "A"]
    mixed = [_el("P1", 1, "x", (M, 1, 9, 9)), _el("P2", 2, "y", (M, 1, 9, 9)), _el("P1b", 1, "z", (M, 1, 9, 9))]
    assert reading_sequence(mixed) == mixed  # not grouped by page: stored order


# ---------------- E5: continuation ----------------

def test_continuations_found_across_column_page_and_split_line(analyzed):
    alpha2, cont = _find(analyzed, ALPHA2[:30]), _find(analyzed, CONT_COL[:30])
    assert alpha2.attributes["continued_by"] == cont.element_id
    assert cont.attributes["continues_from"] == alpha2.element_id
    assert cont.attributes["continuation_reason"] == "column_break"
    closing, cont_page = _find(analyzed, CLOSING[:30]), _find(analyzed, CONT_PAGE[:30])
    assert closing.attributes["continued_by"] == cont_page.element_id
    assert cont_page.attributes["continuation_reason"] == "page_break"
    first, rest = _find(analyzed, "Further work"), _find(analyzed, "samples and to longer")
    assert first.attributes["continued_by"] == rest.element_id
    assert rest.attributes["continuation_reason"] == "line_split"
    links = [e for e in analyzed.elements if "continues_from" in e.attributes]
    assert len(links) == 3  # NO_JOIN_A -> NO_JOIN_B (uppercase start) is not linked
    assert "continued_by" not in _find(analyzed, NO_JOIN_A[:30]).attributes


def _seq(a_text, b_text, *, b_page=2, b_size=10.0, b_label="PARAGRAPH", between=(), cols=(None, None),
         b_box=(M, 80, 558, 120)):
    a = _el("A", 1, a_text, (M, 600, 558, 640), reading_column=cols[0])
    b = _el("B", b_page, b_text, b_box, size=b_size, label=b_label, reading_column=cols[1])
    for e in (a, b):
        if e.attributes["reading_column"] is None:
            del e.attributes["reading_column"]
    return [a, *between, b]


@pytest.mark.parametrize("kwargs, b_text", [
    ({}, "Experiment results were consistent."),                          # uppercase start
    ({"b_size": 12.0}, "experiment results were consistent."),           # different font size
    ({"b_label": "ABSTRACT"}, "experiment results were consistent."),     # different semantic label
    ({"between": [_el("H", 2, "2 Results", (M, 60, 200, 75), etype=ElementType.HEADING, label="HEADING_1")]},
     "experiment results were consistent."),                              # heading in between
    ({"b_page": 1, "cols": ("right", "full"), "b_box": (M, 660, 558, 700)},
     "experiment results were consistent."),                              # right column -> full width
    ({"b_page": 1, "b_box": (M, 700, 558, 740)}, "experiment results were consistent."),  # same column, gap
])
def test_no_false_continuation(kwargs, b_text):
    seq = _seq("the results of the", b_text, **kwargs)
    assert link_continuations(seq) == 0
    assert not any("continues_from" in e.attributes or "continued_by" in e.attributes for e in seq)


def test_sentence_end_is_not_continued():
    assert link_continuations(_seq("the results were final.", "experiment results were consistent.")) == 0


def test_continuation_over_a_figure_on_the_same_page():
    fig = _el("FIG", 1, "[image]", (M, 650, 558, 700), etype=ElementType.IMAGE, label="IMAGE")
    seq = _seq("the results of the", "experiment were consistent.", b_page=1, between=[fig],
               b_box=(M, 710, 558, 740))
    assert link_continuations(seq) == 1
    assert seq[-1].attributes["continuation_reason"] == "interrupted"


def test_json_keeps_elements_separate_markdown_and_txt_join(analyzed):
    out = _unstructured(analyzed)
    paras = [p for s in out.sections for p in s.paragraphs]
    alpha2 = next(p for p in paras if p["text"].startswith(ALPHA2[:30]))
    cont = next(p for p in paras if p["text"].startswith(CONT_COL[:30]))
    assert alpha2["text"] == ALPHA2 and cont["text"] == CONT_COL  # JSON: original elements, unchanged text
    assert alpha2["continued_by"] == cont["element_id"] and cont["continues_from"] == alpha2["element_id"]
    md, txt = to_markdown(out), to_text(out)
    for joined in (f"{ALPHA2} {CONT_COL}", f"{CLOSING} {CONT_PAGE}", INDENTED):
        assert joined in md and joined in txt
    assert f"<!-- p.1 {alpha2['element_id']} → p.1 {cont['element_id']} -->" in md
    assert f"{CLOSING} {CONT_PAGE}  [p.1-2]" in txt
    assert f"{NO_JOIN_A} {NO_JOIN_B}" not in md


def test_join_rejoins_hyphenated_words_like_clean_text():
    assert _join("the com-", "putation ends") == "the computation ends"
    assert _join("the results of the", "experiment") == "the results of the experiment"
    assert _join("well-", "Known") == "well- Known"


# ---------------- E6: run-in headings and paragraph breaks ----------------

def test_runin_headings_and_breaks_inside_a_block(analyzed):
    method = _find(analyzed, RUNIN_HEAD)
    assert method.attributes["runin_heading"] == [{"line": 0, "text": "Method."},
                                                  {"line": 2, "text": "Results."}]
    assert method.attributes["paragraph_breaks"] == [2]
    tight = _find(analyzed, TIGHT_A)
    assert tight.attributes["paragraph_breaks"] == [1] and "runin_heading" not in tight.attributes
    md, txt = to_markdown(_unstructured(analyzed)), to_text(_unstructured(analyzed))
    assert f"**{RUNIN_HEAD}** {RUNIN_BODY}\n\n**{RUNIN2_HEAD}** {RUNIN2_BODY}" in md
    assert f"{RUNIN_HEAD} {RUNIN_BODY}\n\n{RUNIN2_HEAD} {RUNIN2_BODY}" in txt and "**" not in txt
    assert f"{TIGHT_A}\n\n{TIGHT_B}" in md


def _info(lines_x, size=10.0, width=500.0, lead=None):
    return [{"i": k, "n": 1, "bbox": [x, 100 + 13 * k, x + w, 113 + 13 * k], "size": size, "bold": False,
             **({"lead_bold": lead[k]} if lead and lead[k] else {})}
            for k, (x, w) in enumerate(lines_x)]


def test_first_line_indent_starts_a_paragraph():
    text = "end of one paragraph.\nIndented start of the next\nparagraph continues here"
    e = _el("E", 1, text, (M, 100, 558, 140), line_info=_info([(M, 480), (M + 18, 460), (M, 480)]))
    assert paragraph_structure(e) == ([1], [])


def test_no_break_after_hyphen_or_without_return_to_margin():
    text = "a line that ends with a hy-\nphenated word on the next line"
    e = _el("E", 1, text, (M, 100, 558, 140), line_info=_info([(M, 480), (M + 18, 460)]))
    assert paragraph_structure(e) == ([], [])
    e = _el("E", 1, "first line.\nSecond indented\nalso indented", (M, 100, 558, 140),
            line_info=_info([(M, 480), (M + 18, 460), (M + 18, 460)]))
    assert paragraph_structure(e) == ([], [])  # hanging / block indent, not a first-line indent


def test_runin_needs_sentence_end_before_it():
    text = "the line before has no end\nBold. lead text follows here"
    e = _el("E", 1, text, (M, 100, 558, 140), line_info=_info([(M, 480), (M, 480)], lead=[None, "Bold."]))
    assert paragraph_structure(e) == ([], [])


def test_parts_never_change_the_text():
    e = _el("E", 1, "a hyphen-\nated word", (M, 100, 558, 140), paragraph_breaks=[1])
    assert _parts(e, "a hyphenated word") is None  # splitting would turn "hyphenated" into "hyphen- ated"


# ---------------- E3: visual lines ----------------

def _frag(i, x0, x1, baseline, text, bold=False):
    span = {"text": text, "size": 10.0, "flags": 16 if bold else 0, "font": "Helvetica-Bold" if bold else "Helvetica",
            "origin": (x0, baseline)}
    return {"i": i, "bbox": [x0, baseline - 8, x1, baseline + 2], "size": 10.0, "baseline": baseline, "spans": [span]}


def test_visual_lines_merge_same_baseline_fragments():
    info = visual_lines([_frag(0, 54, 100, 100, "Name.", bold=True), _frag(1, 104, 300, 100.5, "the value"),
                         _frag(2, 54, 300, 113, "next line")])
    assert [(v["i"], v["n"]) for v in info] == [(0, 2), (2, 1)]
    assert info[0]["lead_bold"] == "Name." and info[0]["bbox"] == [54, 92, 300, 102.5]
    assert "lead_bold" not in info[1]


def test_line_info_counts_match_lines(analyzed):
    for e in analyzed.elements:
        info = e.attributes.get("line_info")
        if info:
            assert sum(v["n"] for v in info) == len(e.attributes["lines"])
            assert e.content == "\n".join(e.attributes["lines"])


# ---------------- rule-only tables: detection only ----------------

def test_rule_only_table_becomes_a_table_element(analyzed):
    # S5: the rule-only table is a TABLE element (it was detection-only before); its text blocks are merged into it
    tables = [e for e in analyzed.elements if e.element_type == ElementType.TABLE]
    assert len(tables) == 1
    t = tables[0]
    assert t.attributes["table_method"] == "horizontal_rules"
    assert t.attributes["rows"] == [["Method", "Score"], ["Baseline", "71.2"], ["Improved", "84.5"], ["Combined", "88.0"]]
    assert sorted(m.split("\n")[0] for m in t.attributes["merged_text_blocks"]) == ["Baseline", "Combined", "Improved",
                                                                                   "Method"]
    assert not any(e.attributes.get("rule_table_candidate") for e in analyzed.elements)


def test_rule_table_detection_adds_removes_or_changes_nothing(settings, two_column, monkeypatch):
    with_hints = _parse(settings, two_column)
    monkeypatch.setattr(digital_module, "rule_table_candidates", lambda *a, **k: [])
    without = _parse(settings, two_column)
    assert _identity(with_hints) == _identity(without)
    a = LayoutAnalyzer().analyze(with_hints)
    b = LayoutAnalyzer().analyze(without)
    assert [e.element_type for e in a.elements] == [e.element_type for e in b.elements]
    assert extract_structured("D", a.elements, _results(a)) == extract_structured("D", b.elements, _results(b))


def test_no_rule_table_without_aligned_columns(tmp_path, settings):
    doc = pymupdf.open()
    p = doc.new_page(width=W, height=H)
    for k, y in enumerate((100, 200, 300)):  # three separator rules with ordinary paragraphs between them
        p.draw_line((M, y), (W - M, y), width=0.5)
        _para(p, M, y + 20, W - 2 * M, ALPHA1 if k % 2 else BETA)
    doc.save(tmp_path / "rules.pdf")
    ex = _parse(settings, tmp_path / "rules.pdf")
    assert not any("rule_table_candidate" in e.attributes for e in ex.elements)


# ---------------- invariance and preservation ----------------

def _structure_free(extraction):
    clone = copy.deepcopy(extraction)
    for e in clone.elements:
        for k in STRUCTURE_KEYS:
            e.attributes.pop(k, None)
    return clone


def test_structure_pass_changes_no_type_id_coordinate_content_or_label(settings, two_column, monkeypatch):
    with_pass = LayoutAnalyzer().analyze(_parse(settings, two_column))
    monkeypatch.setattr(analyzer_module, "assign_structure", lambda *a, **k: Counter())
    without = LayoutAnalyzer().analyze(_parse(settings, two_column))
    assert _identity(with_pass) == _identity(without)
    for a, b in zip(with_pass.elements, without.elements):
        assert {k: v for k, v in a.attributes.items() if k not in STRUCTURE_KEYS} == b.attributes


def test_structure_pass_is_idempotent(analyzed):
    again = copy.deepcopy(analyzed)
    assign_structure(again)
    assert [e.attributes for e in again.elements] == [e.attributes for e in analyzed.elements]


def _md_words(md: str) -> Counter:
    words = []
    for ln in md.splitlines():
        if ln.startswith("<!--"):
            continue
        words += re.sub(r"^#+\s", "", ln).replace("**", "").split()
    return Counter(words)


def _txt_words(txt: str) -> Counter:
    return Counter(w.lower() for w in re.sub(r"\[p\.\d+(?:-\d+)?\]", " ", txt).split())


def test_no_text_lost_or_duplicated_in_markdown_and_txt(analyzed, two_column):
    with pymupdf.open(two_column) as doc:
        layer = Counter(w[4] for page in doc for w in page.get_text("words"))
    out = _unstructured(analyzed)
    furniture = Counter(w for f in out.page_furniture for w in f["text"].split())
    # S5: table cells go to the structured output (the rule-only table is a TABLE element)
    tables = Counter(w for e in analyzed.elements if e.element_type == ElementType.TABLE
                     for row in e.attributes["rows"] for c in row if c for w in c.split())
    md_words = _md_words(to_markdown(out)) + furniture + tables  # furniture: the page-number footers
    assert md_words == layer
    assert sum(len(w) * n for w, n in md_words.items()) == sum(len(w) * n for w, n in layer.items())
    txt_words = _txt_words(to_text(out)) + Counter(w.lower() for w in (furniture + tables).elements())
    assert txt_words == Counter(w.lower() for w in layer.elements())  # TXT upper-cases section headings


@pytest.mark.parametrize("make", [synthetic.make_digital_report, synthetic.make_multipage,
                                  synthetic.make_question_paper, synthetic.make_math_page])
def test_single_column_markdown_and_txt_are_byte_identical(settings, tmp_path, make):
    pdf = tmp_path / "doc.pdf"
    make(pdf)
    ex = LayoutAnalyzer().analyze(_parse(settings, pdf))
    assert {e.attributes["reading_order_method"] for e in ex.elements} == {"geometric"}
    before = _structure_free(ex)
    new, old = _unstructured(ex), _unstructured(before)
    assert to_markdown(new) == to_markdown(old)
    assert to_text(new) == to_text(old)


def test_markdown_of_older_outputs_is_unchanged(analyzed):
    old = _structure_free(analyzed)  # an older normalized output: no reading structure attributes
    seq = [e.element_id for e in reading_sequence(old.elements)]
    assert seq == [e.element_id for e in old.elements]
    md = to_markdown(_unstructured(old))
    assert "→" not in md and "**" not in md


def test_document_model_round_trip_keeps_structure(analyzed):
    restored = DocumentExtraction.model_validate_json(analyzed.model_dump_json())
    assert to_markdown(_unstructured(restored)) == to_markdown(_unstructured(analyzed))
