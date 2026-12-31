"""S3 figure and chart detection: page-level figure entities, kinds, text roles and caption links.

Covers: vector charts (bar / line), flow diagrams, embedded photos, raster charts, a photo with vector callouts (one
entity, not two), captions above / below, table captions, one-to-one caption pairing, chart text roles, the numeric
side column next to a chart (must stay a paragraph), text frames (not figures), outputs and backward compatibility.
Synthetic PDFs are built in tmp only; nothing is read from or written to the project's data folders.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf
import pytest

from src.classification.rules import RuleBasedClassifier
from src.config.settings import Settings
from src.detection import PageDetector
from src.evaluation.semantic_benchmark import evaluate
from src.evaluation.semantic_dataset import build_dataset
from src.extraction import extract_structured, extract_unstructured, to_markdown, to_text
from src.layout import LayoutAnalyzer
from src.layout.figures import _caption_links, _kind
from src.models.elements import (BoundingBox, Element, ElementType, ExtractionSource, Figure, PageExtraction,
                                 PageType)
from src.models.records import StructuredOutput, TableRecord, UnstructuredOutput
from src.parsing import DocumentParser

FIGURE_ID_RE = re.compile(r"^[A-Za-z0-9_]+_P\d{3}_F\d{3}$")


def _settings() -> Settings:
    return Settings(_env_file=None, llm_model=None, cache_enabled=False)


def _analyze(path: Path, doc_id: str):
    s = _settings()
    with pymupdf.open(path) as doc:
        detection = PageDetector(s).detect(doc, doc_id)
    return LayoutAnalyzer().analyze(DocumentParser(s).parse(path, detection))


def _find(extraction, text: str, page: int | None = None) -> Element:
    hits = [e for e in extraction.elements if e.content.strip() == text and (page is None or e.page_number == page)]
    hits = hits or [e for e in extraction.elements if text in e.content and (page is None or e.page_number == page)]
    assert hits, f"no element contains {text!r}"
    return hits[0]


def _figure_at(extraction, page: int, x: float, y: float) -> Figure:
    hits = [f for f in extraction.pages[page - 1].figures if f.bbox.x0 <= x <= f.bbox.x1 and f.bbox.y0 <= y <= f.bbox.y1]
    assert len(hits) == 1, f"expected one figure at ({x}, {y}) on page {page}, got {len(hits)}"
    return hits[0]


@pytest.fixture(scope="module")
def docs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("s3figs")
    built = dict((p.stem, p) for p, _ in build_dataset(folder, ["figures.pdf", "raster.pdf", "paper.pdf"]))
    return {name: _analyze(path, f"SEM_{name}") for name, path in built.items()}


# ---------------- detection and kinds ----------------

def test_vector_line_and_bar_charts_are_charts_with_their_type(docs):
    ex = docs["figures"]
    line = _figure_at(ex, 1, 180, 230)
    bar = _figure_at(ex, 1, 425, 245)
    assert (line.kind, line.chart_type, line.source) == ("chart", "line", "vector")
    assert (bar.kind, bar.chart_type, bar.source) == ("chart", "bar", "vector")
    assert line.evidence["axes"] and line.evidence["series_lines"] >= 1
    assert bar.evidence["axes"] and bar.evidence["bars"] >= 2


def test_flow_diagram_is_a_diagram_without_chart_type(docs):
    f = _figure_at(docs["figures"], 2, 250, 125)
    assert (f.kind, f.chart_type, f.source) == ("diagram", None, "vector")
    assert len(f.evidence["boxes"]) >= 2 and f.evidence["arrowheads"] >= 1


def test_embedded_photo_is_an_image_figure(docs):
    f = _figure_at(docs["figures"], 2, 150, 300)
    assert (f.kind, f.chart_type, f.source) == ("image", None, "raster")
    assert len(f.image_element_ids) == 1


def test_photo_with_vector_callouts_is_one_figure_not_two(docs):
    page = docs["figures"].pages[1]
    region = BoundingBox(x0=318, y0=230, x1=547, y1=364)
    overlapping = [f for f in page.figures if f.bbox.overlap_fraction(region) > 0.2 or region.overlap_fraction(f.bbox) > 0.2]
    assert len(overlapping) == 1
    f = overlapping[0]
    assert f.source == "vector+raster" and f.kind == "image" and len(f.image_element_ids) == 1


def test_raster_chart_is_a_chart_but_no_chart_type_is_invented(docs):
    f = _figure_at(docs["raster"], 1, 210, 230)
    assert (f.kind, f.source) == ("chart", "raster")
    assert f.chart_type is None  # bars inside pixels are not measured: the type is not claimed
    assert f.evidence["raster_axes"] is True
    photo = _figure_at(docs["raster"], 1, 180, 460)
    assert (photo.kind, photo.evidence["raster_axes"]) == ("image", False)


def test_figure_ids_are_contiguous_in_reading_order_and_element_ids_unchanged(docs):
    for ex in docs.values():
        for page in ex.pages:
            ids = [f.figure_id for f in page.figures]
            assert all(FIGURE_ID_RE.match(i) for i in ids)
            assert ids == [f"{ex.document_id}_P{page.page_number:03d}_F{n:03d}" for n in range(1, len(ids) + 1)]
            assert [e.element_id for e in page.elements] == [
                f"{ex.document_id}_P{page.page_number:03d}_E{n:03d}" for n in range(1, len(page.elements) + 1)]


def test_figure_entities_never_change_elements(monkeypatch, tmp_path):
    """Elements are identical whether or not the figure entities are built (entities only reference them)."""
    path = build_dataset(tmp_path, ["figures.pdf"])[0][0]
    normal = _analyze(path, "D")
    import src.parsing.page_parser as page_parser

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(page_parser, "build_figures", boom)
    failed = _analyze(path, "D")
    assert all(not p.figures and any(w.startswith("figure_entities_failed") for w in p.warnings) for p in failed.pages)
    key = lambda e: (e.element_id, e.element_type, e.content, e.coordinates)  # noqa: E731
    assert [key(e) for e in normal.elements] == [key(e) for e in failed.elements]


# ---------------- false positives ----------------

def test_numeric_column_next_to_a_chart_stays_paragraph(docs):
    ex = docs["figures"]
    for text in ("1,204", "1,377", "1,512"):
        e = _find(ex, text, 1)
        assert e.element_type == ElementType.PARAGRAPH
        assert not e.attributes.get("figure_text"), text
        assert "figure_id" not in e.attributes
        assert e.attributes.get("semantic_label") == "PARAGRAPH"


def _framed_pdf(path: Path, with_text: bool) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 80), "Report body", fontsize=11)
    page.insert_textbox(pymupdf.Rect(50, 100, 545, 160), "Body text of the page. " * 12, fontsize=10)
    page.draw_rect(pymupdf.Rect(120, 660, 430, 735), color=(0, 0, 0), width=1)
    for k in range(10):  # dotted border: small circles along the top and bottom edges
        for y in (668, 727):
            page.draw_circle((135 + 30 * k, y), 4, color=(0.2, 0.2, 0.6), fill=(0.2, 0.2, 0.6))
    if with_text:
        page.insert_text((150, 702), "Large Bold Statement", fontsize=17, fontname="hebo")
    doc.save(path)
    doc.close()
    return path


def test_vector_frame_around_ordinary_text_is_not_a_figure(tmp_path):
    ex = _analyze(_framed_pdf(tmp_path / "framed.pdf", with_text=True), "D")
    heading = _find(ex, "Large Bold Statement")
    assert heading.element_type == ElementType.HEADING
    assert ex.figures == []


def test_vector_drawing_without_text_stays_an_untyped_figure(tmp_path):
    ex = _analyze(_framed_pdf(tmp_path / "drawing.pdf", with_text=False), "D")
    assert len(ex.figures) == 1
    f = ex.figures[0]
    assert (f.kind, f.chart_type, f.source) == ("figure", None, "vector")
    assert any("type not settled" in r for r in f.reasons)


def _fig(source="vector", **evidence) -> Figure:
    return Figure(figure_id="D_P001_F001", page_number=1, bbox=BoundingBox(x0=50, y0=100, x1=300, y1=300),
                  source=source, evidence=evidence)


def test_kind_needs_evidence():
    # axes alone (no bars, no data series, no ticks with numbers) do not make a chart
    assert _kind(_fig(axes=True, bars=0, series_lines=0, tick_marks=0, boxes=[], arrowheads=0), [])[0] == "figure"
    # boxes without a connector are not a diagram
    assert _kind(_fig(axes=False, boxes=[[0, 0, 40, 20], [60, 0, 100, 20]], arrowheads=0), [])[0] == "figure"
    # raster axes without readable numeric labels: detected, but not claimed as a chart
    f = _fig(source="raster", raster_axes=True)
    f.image_element_ids = ["D_P001_E001"]
    assert _kind(f, [])[:2] == ("figure", None)


# ---------------- text roles ----------------

def _roles(ex, f: Figure) -> dict[str, str]:
    by_id = {e.element_id: e for e in ex.elements}
    return {by_id[i].content.strip(): r for i, r in f.text_roles.items()}


def test_chart_text_roles(docs):
    ex = docs["figures"]
    line = _roles(ex, _figure_at(ex, 1, 180, 230))
    assert line["Rules"] == "legend" and line["Hybrid"] == "legend"
    assert line["Accuracy (%)"] == "axis_title"
    for tick in ("0", "20", "40", "60"):
        assert line[tick] == "tick_label", tick
    bar = _roles(ex, _figure_at(ex, 1, 425, 245))
    assert bar["Requests"] == "legend"
    assert {bar[t] for t in ("100", "200", "300")} == {"tick_label"}
    assert any(r == "category_label" for t, r in bar.items() if "Q1" in t)


def test_chart_and_diagram_text_is_figure_text_not_paragraphs(docs):
    ex = docs["figures"]
    diagram = _figure_at(ex, 2, 250, 125)
    for text in ("Upload", "Review", "Approve"):
        e = _find(ex, text, 2)
        assert e.attributes.get("figure_text") and e.attributes.get("figure_id") == diagram.figure_id
        assert e.attributes.get("semantic_label") == "FIGURE_TEXT"
        assert diagram.text_roles[e.element_id] == "box_label"
        assert RuleBasedClassifier(0.75).classify(e).category.value == "UNSTRUCTURED"


def test_chart_region_includes_its_labels(docs):
    ex = docs["figures"]
    f = _figure_at(ex, 1, 180, 230)
    by_id = {e.element_id: e for e in ex.elements}
    for i in f.text_element_ids:
        c = by_id[i].coordinates
        assert f.bbox.x0 <= c.x0 and c.x1 <= f.bbox.x1 and f.bbox.y0 <= c.y0 and c.y1 <= f.bbox.y1


# ---------------- captions ----------------

def test_captions_above_and_below_figures(docs):
    ex = docs["figures"]
    by_id = {e.element_id: e for e in ex.elements}
    expected = {(1, 180, 230): ("Figure 1: Accuracy over three years.", "below"),
                (1, 425, 245): ("Figure 2: Calls per document.", "above"),
                (2, 250, 125): ("Figure 3: Approval workflow.", "below"),
                (2, 150, 300): ("Figure 4: Inspection photo of line A.", "above"),
                (2, 430, 300): ("Figure 5: Annotated photo of line B.", "below")}
    for (page, x, y), (text, where) in expected.items():
        f = _figure_at(ex, page, x, y)
        assert f.caption_element_id, text
        cap = by_id[f.caption_element_id]
        assert cap.content.strip() == text and f.caption_position == where
        assert cap.attributes["caption_for"] == f.figure_id and cap.attributes["caption_position"] == where


def test_table_caption_links_to_the_table(docs):
    ex = docs["figures"]
    table = next(e for e in ex.elements if e.element_type == ElementType.TABLE)
    cap = {e.element_id: e for e in ex.elements}[table.attributes["caption_element_id"]]
    assert cap.content.strip() == "Table 1: Calls by class."
    assert table.attributes["caption_position"] == "above" and cap.attributes["caption_for"] == table.element_id


def test_raster_figure_captions(docs):
    ex = docs["raster"]
    by_id = {e.element_id: e for e in ex.elements}
    chart, photo = _figure_at(ex, 1, 210, 230), _figure_at(ex, 1, 180, 460)
    assert by_id[chart.caption_element_id].content.strip() == "Figure 1: Output per line, raster chart."
    assert by_id[photo.caption_element_id].content.strip() == "Figure 2: Plant photo."


def _el(eid: str, text: str, bbox: tuple, etype=ElementType.PARAGRAPH) -> Element:
    return Element(element_id=eid, document_id="D", page_number=1, element_type=etype, content=text,
                   source=ExtractionSource.PYMUPDF, coordinates=BoundingBox.from_tuple(bbox))


def test_captions_pair_one_to_one_closest_first():
    top = Figure(figure_id="D_P001_F001", page_number=1, bbox=BoundingBox(x0=50, y0=100, x1=300, y1=200), source="vector")
    low = Figure(figure_id="D_P001_F002", page_number=1, bbox=BoundingBox(x0=50, y0=240, x1=300, y1=340), source="vector")
    cap = _el("D_P001_E001", "Figure 1: Shared caption.", (50, 208, 300, 220))  # 8 pt below top, 20 pt above low
    far = _el("D_P001_E002", "Figure 9: Too far away.", (50, 420, 300, 432))
    side = _el("D_P001_E003", "Figure 8: Beside, no overlap.", (400, 345, 560, 357))
    page = PageExtraction(document_id="D", page_number=1, page_type=PageType.DIGITAL, width=595, height=842,
                          elements=[cap, far, side], figures=[top, low])
    _caption_links(page, page.figures)
    assert (top.caption_element_id, top.caption_position) == ("D_P001_E001", "below")
    assert low.caption_element_id is None  # the caption is used once, by the closer figure
    assert "caption_for" not in far.attributes and "caption_for" not in side.attributes


def test_table_caption_prefix_never_links_to_a_figure():
    fig = Figure(figure_id="D_P001_F001", page_number=1, bbox=BoundingBox(x0=50, y0=100, x1=300, y1=200), source="vector")
    cap = _el("D_P001_E001", "Table 3: Not a figure caption.", (50, 205, 300, 217))
    page = PageExtraction(document_id="D", page_number=1, page_type=PageType.DIGITAL, width=595, height=842,
                          elements=[cap], figures=[fig])
    _caption_links(page, page.figures)
    assert fig.caption_element_id is None


# ---------------- outputs ----------------

def _results(ex):
    rules = RuleBasedClassifier(0.75)
    return {e.element_id: rules.classify(e) for e in ex.elements}


def test_structured_output_carries_figures_and_table_captions(docs):
    ex = docs["figures"]
    out = extract_structured(ex.document_id, ex.elements, _results(ex), figures=ex.figures)
    assert [r.figure_id for r in out.figures] == [f.figure_id for f in ex.figures]
    line = next(r for r in out.figures if r.chart_type == "line")
    assert line.caption == "Figure 1: Accuracy over three years." and line.caption_position == "below"
    assert {"role": "legend", "text": "Rules"}.items() <= next(t for t in line.text if t["text"] == "Rules").items()
    assert [t.caption for t in out.tables] == ["Table 1: Calls by class."]
    again = StructuredOutput.model_validate_json(out.model_dump_json())
    assert again.figures == out.figures


def test_unstructured_markdown_and_text_group_figure_text(docs):
    ex = docs["figures"]
    u = extract_unstructured(ex.document_id, ex.elements, _results(ex), title=None, figures=ex.figures)
    assert len(u.figures) == len(ex.figures)
    md, txt = to_markdown(u), to_text(u)
    assert "## Figures" in md and "FIGURES" in txt
    assert "chart (line): Figure 1: Accuracy over three years." in md
    labels = _find(ex, "Upload", 2)  # the three box labels are one text element
    assert md.count(f"<!-- p.2 {labels.element_id} -->") == 1  # under its figure, not repeated in "Figure text"
    assert "Upload Review Approve · box label" in md
    # figures on one row are listed left to right (Figure 4 before Figure 5)
    assert md.index("Figure 4: Inspection photo") < md.index("Figure 5: Annotated photo")


def test_outputs_without_figures_are_unchanged(docs):
    ex = docs["figures"]
    res = _results(ex)
    u = extract_unstructured(ex.document_id, ex.elements, res, title=None)
    assert u.figures == [] and "## Figures" not in to_markdown(u) and "FIGURES" not in to_text(u)
    assert extract_structured(ex.document_id, ex.elements, res).figures == []


# ---------------- backward compatibility ----------------

def test_older_json_without_figures_still_loads():
    page = PageExtraction.model_validate({"document_id": "D", "page_number": 1, "page_type": "DIGITAL",
                                          "width": 595, "height": 842, "elements": []})
    assert page.figures == []
    assert StructuredOutput.model_validate({"document_id": "D"}).figures == []
    assert UnstructuredOutput.model_validate({"document_id": "D"}).figures == []
    t = TableRecord.model_validate({"provenance": {"document_id": "D", "page_number": 1, "element_id": "D_P001_E001",
                                                   "source": "pdfplumber"},
                                    "table_index": 1, "header": ["a"], "rows": [["1"]]})
    assert t.caption is None and t.caption_element_id is None


# ---------------- ground truth (sem-gt-v2) ----------------

@pytest.fixture(scope="module")
def gt_result(tmp_path_factory):
    folder = tmp_path_factory.mktemp("s3gt")
    return evaluate(_settings(), build_dataset(folder, ["paper.pdf", "slides.pdf", "figures.pdf", "raster.pdf"]))


def test_gt_figure_detection(gt_result):
    f = gt_result["figures"]
    assert f["false_positives"] == 0 and f["false_negatives"] == 0
    assert f["precision"] == 1.0 and f["recall"] == 1.0 and f["kind_accuracy"] == 1.0
    assert f["mean_iou"] >= 0.6


def test_gt_captions_and_roles(gt_result):
    f = gt_result["figures"]
    assert f["caption_accuracy"] == 1.0 and f["role_accuracy"] == 1.0


def test_gt_no_classification_errors_on_the_figure_documents(gt_result):
    errors = [e for e in gt_result["errors"] if e["document"] in ("figures", "raster", "slides")]
    assert errors == []
