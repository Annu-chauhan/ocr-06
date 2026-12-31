"""Semantic ground-truth dataset and benchmark (S1): metric maths, matching, dataset integrity, run isolation."""

from __future__ import annotations

import json
from collections import Counter

import pymupdf
import pytest

from src.classification.rules import RuleBasedClassifier
from src.evaluation.semantic_benchmark import (MISSING, SEMANTIC_TO_CLASS, classification_metrics, match_document,
                                               predicted_class, routing_metrics, run_semantic_benchmark)
from src.evaluation.semantic_dataset import CLASSES, DATASET_VERSION, MAKERS, GTDocument, GTItem, build_dataset
from src.layout.semantic import SEMANTIC_LABELS
from src.models.detection import PageType
from src.models.elements import BoundingBox, DocumentExtraction, Element, ElementType, ExtractionSource, PageExtraction


def test_metrics_match_hand_computed_values():
    pairs = [("HEADING", "HEADING")] * 3 + [("HEADING", "PARAGRAPH")] + [("PARAGRAPH", "PARAGRAPH")] * 2 + \
        [("CAPTION", MISSING)]
    m = classification_metrics(pairs)
    h, p, c = m["per_class"]["HEADING"], m["per_class"]["PARAGRAPH"], m["per_class"]["CAPTION"]
    assert (h["precision"], h["recall"], h["support"]) == (1.0, 0.75, 4)
    assert (p["precision"], p["recall"]) == (round(2 / 3, 4), 1.0)
    assert (c["precision"], c["recall"], c["f1"]) == (0.0, 0.0, 0.0)
    f1_h, f1_p = 2 * 0.75 / 1.75, 2 * (2 / 3) / (5 / 3)
    assert m["macro_f1"] == round((f1_h + f1_p + 0) / 3, 4)
    assert m["weighted_f1"] == round((f1_h * 4 + f1_p * 2) / 7, 4)
    assert m["accuracy"] == round(5 / 7, 4)
    cm = m["confusion"]
    assert cm["rows"] == ["HEADING", "PARAGRAPH", "CAPTION"] and cm["columns"][-1] == MISSING
    assert sum(map(sum, cm["counts"])) == 7


def test_every_semantic_label_maps_to_a_known_class():
    for label in SEMANTIC_LABELS:
        assert SEMANTIC_TO_CLASS.get(label, label) in CLASSES, label


def _el(eid, text, bbox, etype=ElementType.PARAGRAPH, label=None):
    attrs = {"semantic_label": label} if label else {}
    return Element(element_id=eid, document_id="D", page_number=1, element_type=etype, content=text,
                   source=ExtractionSource.PYMUPDF, coordinates=BoundingBox.from_tuple(bbox), attributes=attrs)


def _extraction(elements):
    return DocumentExtraction(document_id="D", pages=[PageExtraction(
        document_id="D", page_number=1, page_type=PageType.DIGITAL, width=595, height=842, elements=elements)])


def test_matching_text_region_and_missing():
    els = [_el("E1", "Results by method", (50, 50, 200, 65), ElementType.HEADING, "HEADING_2"),
           _el("E2", "Some body text that is long enough here.", (50, 70, 500, 120)),
           _el("T1", "a | b", (50, 200, 300, 260), ElementType.TABLE, "TABLE"),
           _el("X", "stray", (50, 700, 90, 710))]
    els[2].attributes.update(n_rows=2, n_cols=2)  # a real 2x2 table (rule-decided STRUCTURED)
    gt = GTDocument("d", "digital", 1, [
        GTItem(1, "SUBHEADING", text="Results by method"),
        GTItem(1, "PARAGRAPH", text="Some body text that is long enough here."),
        GTItem(1, "TABLE", bbox=(48, 198, 302, 262)),
        GTItem(1, "CHART", bbox=(300, 300, 500, 450)),
        GTItem(1, "CAPTION", text="Figure 9: nowhere on the page"),
    ])
    rows, unlabelled, calls = match_document(gt, _extraction(els), RuleBasedClassifier(0.75))
    assert [r["predicted"] for r in rows] == ["SUBHEADING", "PARAGRAPH", "TABLE", MISSING, MISSING]
    assert [u["element_id"] for u in unlabelled] == ["X"]
    assert calls == 1  # "stray": a short fragment the rules leave ambiguous


def test_predicted_class_falls_back_to_layout_type():
    assert predicted_class(_el("E", "x", (0, 0, 1, 1), ElementType.FOOTER)) == "FOOTER"
    assert predicted_class(_el("E", "x", (0, 0, 1, 1), ElementType.PARAGRAPH, "TITLE")) == "DOCUMENT_TITLE"


def test_routing_counts_furniture_mismatches():
    rows = [{"class": "DOCUMENT_TITLE", "element_type": "HEADER", "document": "r", "page": 1, "text": "T"},
            {"class": "PAGE_NUMBER", "element_type": "FOOTER", "document": "r", "page": 1, "text": "1"},
            {"class": "PARAGRAPH", "element_type": "PARAGRAPH", "document": "r", "page": 1, "text": "p"}]
    rt = routing_metrics(rows)
    assert (rt["checked_items"], rt["correct"]) == (3, 2) and rt["wrong"][0]["class"] == "DOCUMENT_TITLE"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return build_dataset(tmp_path_factory.mktemp("semgt"))


def test_dataset_labels_are_valid_and_cover_the_taxonomy(dataset):
    counts = Counter(i.cls for _, gt in dataset for i in gt.items)
    assert set(counts) <= set(CLASSES)
    assert set(CLASSES) - set(counts) == set()  # every class has at least one labelled item
    assert {gt.source for _, gt in dataset} == {"digital", "scanned", "mixed"}  # v5 adds mixed.pdf


def test_labelled_text_exists_in_the_digital_pdfs(dataset):
    for path, gt in dataset:
        if gt.source != "digital":
            continue
        with pymupdf.open(path) as doc:
            assert doc.page_count == gt.pages
            for item in gt.items:
                page = doc[item.page - 1]
                if item.text:
                    found = " ".join(item.text.split()) in " ".join(page.get_text().split())
                    if item.math_text is not None:  # v5: maths drawn part by part (scripts) has no fixed spacing
                        found = found or "".join(item.text.split()) in "".join(page.get_text().split())
                    assert found, (gt.name, item.text)
                else:
                    assert page.rect.contains(pymupdf.Rect(item.bbox)), (gt.name, item.bbox)


def test_run_writes_a_new_folder_and_never_overwrites(settings):
    p1, root1 = run_semantic_benchmark(settings, log=lambda _: None, names=["form.pdf"], label="t")
    p2, root2 = run_semantic_benchmark(settings, log=lambda _: None, names=["form.pdf"], label="t")
    assert root1 != root2 and root1.parent == root2.parent == settings.evaluation_dir
    for root in (root1, root2):
        assert {f.name for f in root.iterdir()} == {"dataset", "results.json", "summary.md"}
    stored = json.loads((root1 / "results.json").read_text(encoding="utf-8"))
    assert stored["dataset_version"] == DATASET_VERSION and stored["llm_used"] is False
    assert stored["metrics"]["all"]["items"] == len(MAKERS["form.pdf"](root1 / "check.pdf").items)
    gt = json.loads((root1 / "dataset" / "ground_truth.json").read_text(encoding="utf-8"))
    assert gt["documents"][0]["name"] == "form"
    assert p1["metrics"] == p2["metrics"]  # deterministic
