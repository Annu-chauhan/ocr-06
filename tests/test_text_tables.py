"""S5 tables without a full grid: horizontal-rule (booktabs) tables and borderless aligned-column tables.

Covers column segmentation (left / right aligned, empty cells, a spanning header), the look-alikes that must stay text
(two-column running text, key-value blocks, contents lines, bullet lists, two-column lists without a header, figure
areas), duplicates with grid tables, captions above / below (also on pages without figures), structured output and the
fallback when detection fails. Synthetic PDFs are built in tmp only.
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
from src.extraction import extract_structured
from src.layout import LayoutAnalyzer
from src.models.elements import BoundingBox, ElementType
from src.parsing import DocumentParser
from src.parsing.text_tables import aligned_tables, columns, grid, line_cells, rule_tables, word_lines


def _w(x0: float, y: float, text: str, size: float = 10.0) -> tuple:
    """A word at baseline-ish y (height ~ size); width ~ 0.5 x size per character."""
    return (x0, y - size, x0 + 0.5 * size * len(text), y, text, 0, 0, 0)


def _row(y: float, cells: list[tuple[float, str]]) -> list[tuple]:
    out = []
    for x, text in cells:
        for k, word in enumerate(text.split()):
            out.append(_w(x + sum(0.5 * 10 * (len(p) + 1) for p in text.split()[:k]), y, word))
    return out


def _words(rows: list[list[tuple[float, str]]], y0: float = 200, step: float = 16) -> list[tuple]:
    return [w for k, r in enumerate(rows) for w in _row(y0 + k * step, r)]


# ---------------- column segmentation ----------------

def test_cells_split_on_wide_gaps_only():
    cells = line_cells(sorted(_row(100, [(50, "Lead time (days)"), (250, "Orders")]), key=lambda w: w[0]))
    assert [c[2] for c in cells] == ["Lead time (days)", "Orders"]


def test_right_aligned_numbers_and_empty_cells_and_spanning_header():
    rows_words = [[(50, "Line"), (130, "Week 1"), (200, "Week 2")],
                  [(50, "A"), (150, "3"), (220, "5")],
                  [(50, "B"), (145, "12")],  # empty last cell
                  [(50, "C"), (140, "100"), (215, "20")]]
    rows = [line_cells(ln) for ln in word_lines(_words(rows_words))]
    cols = columns(rows)
    assert len(cols) == 3
    table = grid(rows, cols)
    assert table == [["Line", "Week 1", "Week 2"], ["A", "3", "5"], ["B", "12", None], ["C", "100", "20"]]


# ---------------- borderless tables ----------------

SUPPLIERS = [[(54, "Supplier"), (160, "Region"), (250, "Lead time (days)"), (380, "Orders")],
             [(54, "Contoso"), (160, "East"), (330, "21"), (390, "85")],
             [(54, "Fabrikam"), (160, "South"), (335, "9"), (385, "240")],
             [(54, "Litware"), (160, "West"), (330, "30"), (390, "42")]]


def test_borderless_table_with_four_columns():
    out = aligned_tables(_words(SUPPLIERS), [], "D", 1, 0)
    assert len(out) == 1
    t = out[0]
    assert t.element_type == ElementType.TABLE and t.attributes["table_method"] == "aligned_columns"
    assert t.attributes["rows"][0] == ["Supplier", "Region", "Lead time (days)", "Orders"]
    assert t.attributes["rows"][2] == ["Fabrikam", "South", "9", "240"]


def test_two_columns_need_a_text_header_over_numbers():
    with_header = [[(54, "Method"), (200, "Score")], [(54, "Baseline"), (200, "71.2")],
                   [(54, "Improved"), (200, "84.5")], [(54, "Combined"), (200, "88.0")]]
    assert len(aligned_tables(_words(with_header), [], "D", 1, 0)) == 1
    no_header = with_header[1:] + [[(54, "Extra"), (200, "90.1")]]
    assert aligned_tables(_words(no_header), [], "D", 1, 0) == []  # ambiguous list: stays text


@pytest.mark.parametrize("rows", [
    # two columns of running text side by side
    [[(50, "The first site changed its tooling in week two"), (305, "The second site kept its tooling but added")],
     [(50, "and saw fewer defects from then on and the counts"), (305, "a manual check at the end of the line which")],
     [(50, "stayed comparable for the whole period of study"), (305, "found most defects before shipping the parts")]],
    # aligned key-value block
    [[(54, "Prepared for:"), (170, "Plant 4")], [(54, "Audit period:"), (170, "January 2026")],
     [(54, "Contact:"), (170, "Quality office")], [(54, "Site:"), (170, "York")]],
    # contents with dot leaders
    [[(54, "Introduction"), (200, "........"), (400, "3")], [(54, "Method"), (200, "........"), (400, "5")],
     [(54, "Results"), (200, "........"), (400, "9")]],
    # bullet list with aligned values
    [[(54, "Item"), (100, "Description"), (250, "Count")], [(54, "•"), (100, "Units checked"), (250, "1,240")],
     [(54, "•"), (100, "Units rejected"), (250, "37")], [(54, "•"), (100, "Units reworked"), (250, "21")]],
    # too few rows
    [[(54, "Shift"), (150, "Units"), (250, "Yield")], [(54, "Early"), (150, "4,210"), (250, "97.2")]],
])
def test_borderless_look_alikes_stay_text(rows):
    assert aligned_tables(_words(rows), [], "D", 1, 0) == []


def test_borderless_tables_skip_excluded_areas():
    area = BoundingBox(x0=40, y0=150, x1=500, y1=300)  # e.g. a figure or an existing grid table
    assert aligned_tables(_words(SUPPLIERS), [area], "D", 1, 0) == []


# ---------------- rule tables ----------------

def test_rule_table_from_rules_and_words():
    words = _words([[(54, "Line"), (154, "Units"), (254, "Yield")], [(54, "A"), (154, "12,400"), (254, "97.1")],
                    [(54, "B"), (154, "11,950"), (254, "96.4")]], y0=186, step=17)
    rules = [[(50, 172, 350, 172), (50, 190, 350, 190), (50, 230, 350, 230)]]
    out = rule_tables(words, rules, [], "D", 1, 0)
    assert len(out) == 1 and out[0].attributes["table_method"] == "horizontal_rules"
    assert out[0].attributes["rows"] == [["Line", "Units", "Yield"], ["A", "12,400", "97.1"], ["B", "11,950", "96.4"]]
    assert out[0].attributes["table_evidence"]["rules"] == 3


def test_rules_around_a_single_text_column_are_not_a_table():
    words = _words([[(54, "Notes for the reader of this section")], [(54, "More notes follow on the next line")]],
                   y0=186, step=17)
    assert rule_tables(words, [[(50, 172, 350, 172), (50, 190, 350, 190), (50, 230, 350, 230)]], [], "D", 1, 0) == []


# ---------------- pipeline (tables.pdf) ----------------

@pytest.fixture(scope="module")
def tables_doc():
    folder = Path(tempfile.mkdtemp(prefix="s5tables"))
    path = build_dataset(folder, ["tables.pdf"])[0][0]
    s = Settings(_env_file=None, llm_model=None, cache_enabled=False)
    with pymupdf.open(path) as doc:
        det = PageDetector(s).detect(doc, "SEM_tables")
    return LayoutAnalyzer().analyze(DocumentParser(s).parse(path, det))


def _tables(ex):
    return [e for e in ex.elements if e.element_type == ElementType.TABLE]


def test_tables_document_finds_each_table_once(tables_doc):
    found = [(t.page_number, t.attributes.get("table_method", "pdfplumber"), t.attributes["n_rows"],
              t.attributes["n_cols"]) for t in _tables(tables_doc)]
    assert found == [(1, "horizontal_rules", 4, 4), (1, "aligned_columns", 5, 4), (2, "horizontal_rules", 4, 4),
                     (2, "pdfplumber", 3, 3)]


def test_table_cells_and_empty_cell(tables_doc):
    t1, t2, t3, _ = _tables(tables_doc)
    assert t1.attributes["rows"][1] == ["Early", "4,210", "97.2", "1.5"]
    assert t2.attributes["rows"][4] == ["Northwind", "North", "14", "120"]
    assert t3.attributes["rows"][2] == ["B", "1", None, "4"]


def test_table_captions_above_and_below_also_without_figures(tables_doc):
    by_id = {e.element_id: e for e in tables_doc.elements}
    caps = [(by_id[t.attributes["caption_element_id"]].content.strip(), t.attributes["caption_position"])
            for t in _tables(tables_doc)]
    assert caps == [("Table 1: Output by shift.", "above"), ("Table 2: Supplier lead times.", "below"),
                    ("Table 3: Defects by line and week.", "above"), ("Table 4: Sites.", "above")]
    assert all(not p.figures for p in tables_doc.pages)  # linked although no page has a figure


def test_table_text_blocks_are_merged_not_lost(tables_doc):
    t1 = _tables(tables_doc)[0]
    merged = " ".join(t1.attributes.get("merged_text_blocks", []))
    for cell in ("Early", "4,210", "Downtime (h)"):
        assert cell in merged
    assert not any(e.element_type != ElementType.TABLE and "4,210" in e.content for e in tables_doc.elements)


def test_look_alikes_in_tables_document_are_not_tables(tables_doc):
    table_text = " ".join(t.content for t in _tables(tables_doc))
    for text in ("Prepared for:", "Units checked", "The first site changed", "The second site kept"):
        assert text not in table_text


def test_structured_output_for_new_tables(tables_doc):
    rules = RuleBasedClassifier(0.75)
    results = {e.element_id: rules.classify(e) for e in tables_doc.elements}
    out = extract_structured(tables_doc.document_id, tables_doc.elements, results)
    assert [t.caption for t in out.tables] == ["Table 1: Output by shift.", "Table 2: Supplier lead times.",
                                               "Table 3: Defects by line and week.", "Table 4: Sites."]
    assert out.tables[1].header == ["Supplier", "Region", "Lead time (days)", "Orders"]
    assert out.tables[2].rows[1] == ["B", "1", None, "4"]


def test_detection_failure_keeps_the_text(monkeypatch, tmp_path):
    import src.parsing.text_tables as tt

    def boom(*a, **k):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(tt, "rule_tables", boom)
    path = build_dataset(tmp_path, ["tables.pdf"])[0][0]
    s = Settings(_env_file=None, llm_model=None, cache_enabled=False)
    with pymupdf.open(path) as doc:
        det = PageDetector(s).detect(doc, "D")
    ex = DocumentParser(s).parse(path, det)
    assert any(w.startswith("text_table_detection_failed") for p in ex.pages for w in p.warnings)
    assert any("4,210" in e.content for e in ex.elements if e.element_type != ElementType.TABLE)


# ---------------- ground truth (sem-gt-v4) ----------------

@pytest.fixture(scope="module")
def gt_result():
    folder = Path(tempfile.mkdtemp(prefix="s5gt"))
    s = Settings(_env_file=None, llm_model=None, cache_enabled=False)
    return evaluate(s, build_dataset(folder, ["paper.pdf", "report.pdf", "figures.pdf", "tables.pdf"]))


def test_gt_tables(gt_result):
    t = gt_result["tables"]
    assert (t["precision"], t["recall"], t["false_positives"]) == (1.0, 1.0, 0)
    assert t["row_count_accuracy"] == t["column_count_accuracy"] == t["cell_exact_accuracy"] == 1.0
    assert t["caption_accuracy"] == 1.0 and t["mean_iou"] >= 0.9


def test_gt_no_wrong_rule_category(gt_result):
    assert gt_result["category"]["wrong"] == []
