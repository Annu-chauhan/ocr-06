"""sem-gt-v5 / sem-eval-v5 (S9): ground-truth integrity for the new documents and the structure metrics (reading
order, columns, continuation links, equation groups, math_text, inline maths, text preservation)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from src.classification.rules import RuleBasedClassifier
from src.evaluation.semantic_benchmark import match_document, structure_document_rows, structure_metrics
from src.evaluation.semantic_dataset import MAKERS, GTDocument, GTItem
from src.models.detection import PageType
from src.models.elements import BoundingBox, DocumentExtraction, Element, ElementType, ExtractionSource, PageExtraction

V5 = ("twocol.pdf", "threecol.pdf", "equations.pdf", "mixed.pdf")


@pytest.fixture(scope="module")
def v5(tmp_path_factory):
    folder = tmp_path_factory.mktemp("semgt5")
    return {name: (folder / name, MAKERS[name](folder / name)) for name in V5}


def test_v5_documents_are_ordered_and_labelled_consistently(v5):
    for name, (path, gt) in v5.items():
        assert gt.ordered and gt.columns, name
        texts = {i.text for i in gt.items if i.text}
        for i in gt.items:
            assert i.continues is None or i.continues in texts, (name, i.text)
        groups = [i.group for i in gt.items if i.group]
        assert all(groups.count(g) >= 2 for g in groups), name
        with pymupdf.open(path) as doc:
            assert doc.page_count == gt.pages and set(gt.columns) <= set(range(1, gt.pages + 1))
    assert {gt.source for _, gt in v5.values()} == {"digital", "mixed"}
    assert sum(1 for _, gt in v5.values() for i in gt.items if i.continues) == 3
    eq = v5["equations.pdf"][1]
    assert sum(1 for i in eq.items if i.math_text and ("_{" in i.math_text or "^{" in i.math_text)) == 6
    assert [i.math for i in eq.items if i.math is not None] == [["|q|", "k ≪ m"], ["m + |q|"], [], [],
                                                                ["ρ ≈ m / k", "m ≫ |q|"]]


def test_v5_maths_and_scripts_are_in_the_text_layer(v5):
    path, gt = v5["equations.pdf"]
    with pymupdf.open(path) as doc:
        page = doc[0]
        flat = "".join(page.get_text().split())
        for i in gt.items:
            assert "".join(i.text.split()) in flat, i.text
        sizes = {round(s["size"], 1) for b in page.get_text("dict")["blocks"] for ln in b.get("lines", [])
                 for s in ln["spans"] if s["text"].strip() in ("img", "text", "2")}
        assert sizes == {7.7}  # sub/superscripts are drawn smaller than the 11 pt baseline text


# --- metrics on hand-made extractions ----------------------------------------------------------------------------
def _el(eid: str, text: str, box, **attrs) -> Element:
    return Element(element_id=eid, document_id="D", page_number=attrs.pop("page", 1),
                   element_type=attrs.pop("etype", ElementType.PARAGRAPH), content=text,
                   source=attrs.pop("source", ExtractionSource.PYMUPDF), coordinates=BoundingBox.from_tuple(box),
                   attributes=attrs)


def _pdf(tmp_path: Path, pages: list[list[tuple[tuple[float, float], str]]]) -> Path:
    doc = pymupdf.open()
    for lines in pages:
        p = doc.new_page(width=595, height=842)
        for xy, text in lines:
            p.insert_text(xy, text, fontsize=10)
    path = tmp_path / "d.pdf"
    doc.save(path)
    return path


def _run(tmp_path, gt, elements_by_page, pdf_lines):
    ex = DocumentExtraction(document_id="D", pages=[
        PageExtraction(document_id="D", page_number=n, page_type=PageType.DIGITAL, width=595, height=842,
                       elements=els) for n, els in enumerate(elements_by_page, 1)])
    rows, _, _ = match_document(gt, ex, RuleBasedClassifier(0.75))
    return structure_metrics(structure_document_rows(_pdf(tmp_path, pdf_lines), gt, ex, rows))


A = "the approach is therefore highly desirable for"
B = "improving model efficiency at the same time."
C = "An unrelated closing paragraph of the page."


def test_reading_order_columns_and_continuation(tmp_path):
    gt = GTDocument("d", "digital", 1, [GTItem(1, "PARAGRAPH", text=A), GTItem(1, "PARAGRAPH", text=B, continues=A),
                                        GTItem(1, "PARAGRAPH", text=C)], ordered=True, columns={1: 2})
    good = [_el("E1", A, (50, 600, 280, 620), reading_index=0, reading_order_method="columns", reading_column="left",
                continued_by="E2"),
            _el("E2", B, (310, 100, 540, 120), reading_index=1, reading_order_method="columns", reading_column="right",
                continues_from="E1", continuation_reason="column_break"),
            _el("E3", C, (310, 140, 540, 160), reading_index=2, reading_order_method="columns", reading_column="right")]
    lines = [[((50, 610), A), ((310, 110), B), ((310, 150), C)]]
    m = _run(tmp_path, gt, [good], lines)
    assert m["reading_order"]["pairwise_accuracy"] == 1.0 and m["reading_order"]["pages_fully_correct"] == 1
    assert m["columns"]["accuracy"] == 1.0
    assert (m["continuation"]["true_positives"], m["continuation"]["false_positives"]) == (1, 0)

    bad = [_el("E1", A, (50, 600, 280, 620), reading_index=2, reading_order_method="geometric"),
           _el("E2", B, (310, 100, 540, 120), reading_index=0, reading_order_method="geometric"),
           _el("E3", C, (310, 140, 540, 160), reading_index=1, reading_order_method="geometric",
               continues_from="E2", continuation_reason="line_split")]
    m = _run(tmp_path, gt, [bad], lines)
    assert m["reading_order"]["pairwise_accuracy"] == pytest.approx(1 / 3, abs=1e-3)
    assert m["columns"]["errors"][0]["predicted"] == 1
    c = m["continuation"]
    assert (c["true_positives"], c["false_positives"], c["false_negatives"]) == (0, 1, 1)


def test_equation_groups_math_text_inline_maths(tmp_path):
    gt = GTDocument("d", "digital", 1, [
        GTItem(1, "EQUATION", text="Ttext", group="g", math_text="T_{text}"),
        GTItem(1, "EQUATION", text="rho = m / k", group="g", math_text="rho = m / k"),
        GTItem(1, "PARAGRAPH", text="so that k << m holds for every request", math=["k << m"]),
        GTItem(1, "PARAGRAPH", text="The 2024-2025 budget rose by 5 percent overall", math=[])], ordered=True)
    els = [_el("E1", "Ttext", (240, 250, 270, 258), equation_group="EQ1", math_text="T_{text}"),
           _el("E2", "rho = m / k", (200, 260, 320, 270), equation_group="EQ1"),
           _el("E3", "so that k << m holds for every request", (50, 300, 540, 312),
               math_spans=[{"start": 8, "end": 14, "text": "k << m"}]),
           _el("E4", "The 2024-2025 budget rose by 5 percent overall", (50, 330, 540, 342),
               math_spans=[{"start": 4, "end": 13, "text": "2024-2025"}])]
    lines = [[((240, 255), "Ttext"), ((200, 268), "rho = m / k"), ((50, 310), "so that k << m holds for every request"),
              ((50, 340), "The 2024-2025 budget rose by 5 percent overall")]]
    eq = _run(tmp_path, gt, [els], lines)["equations"]
    assert eq["group_accuracy"] == 1.0
    assert (eq["math_text_correct"], eq["math_text_items"], eq["script_items_correct"]) == (2, 2, 1)
    assert (eq["inline_found"], eq["inline_expected"], eq["inline_false_positives"]) == (1, 1, 1)

    els[1].attributes["equation_group"] = "EQ2"  # fragments in different groups
    del els[0].attributes["math_text"]  # scripts lost: the content "Ttext" is compared instead
    eq = _run(tmp_path, gt, [els], lines)["equations"]
    assert eq["group_accuracy"] == 0.0 and eq["script_items_correct"] == 0


def test_text_preservation_counts_missing_and_duplicated_but_not_ocr(tmp_path):
    gt = GTDocument("d", "digital", 1, [GTItem(1, "PARAGRAPH", text="alpha beta gamma delta"),
                                        GTItem(1, "PARAGRAPH", text="epsilon zeta")])
    els = [_el("E1", "alpha beta gamma", (50, 100, 300, 112)),  # "delta" lost
           _el("E2", "epsilon zeta", (50, 130, 300, 142)),
           _el("E3", "epsilon", (50, 160, 300, 172)),  # duplicated text
           _el("E4", "picture words", (50, 200, 300, 212), source=ExtractionSource.TESSERACT)]  # OCR: not a duplicate
    tp = _run(tmp_path, gt, [els], [[((50, 110), "alpha beta gamma delta"), ((50, 140), "epsilon zeta")]])
    tp = tp["text_preservation"]
    assert (tp["missing_gt_tokens"], tp["missing_text_layer_tokens"], tp["duplicated_tokens"]) == (1, 1, 1)
    assert tp["problems"][0]["missing_gt_examples"] == ["delta"] and tp["problems"][0]["ocr_tokens"] == 2
