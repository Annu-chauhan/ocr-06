"""S6: opt-in upright layout for rotated scans (PDFI_OCR_UPRIGHT_LAYOUT).

When OCR orientation correction (opt-in PDFI_OCR_ORIENTATION) rotates a page, the words are recognised upright but
reading order, header/footer zones and OCR table grids were computed in the rotated page frame. With the opt-in
setting they use the upright frame; coordinates stay in page space. Disabled (default), nothing changes."""

from __future__ import annotations

import numpy as np
import pymupdf
import pytest

from src.config.settings import Settings
from src.detection import PageDetector
from src.evaluation import synthetic
from src.evaluation.ocr_benchmark import _degrade, cer, normalize
from src.layout import LayoutAnalyzer
from src.layout.analyzer import zone_frame
from src.layout.structure import METHOD_GEOMETRIC, assign_reading_order, reading_sequence
from src.models.elements import BoundingBox, Element, ElementType, ExtractionSource, PageExtraction
from src.parsing import DocumentParser
from src.parsing.ocr import orient_cells
from src.parsing.page_parser import applied_page_rotation, reading_order, upright_box
from tests.conftest import requires_tesseract

W, H = 612.0, 792.0


def _s(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


def _el(i: int, box: tuple[float, float, float, float], applied: int = 90, content: str | None = None,
        source: ExtractionSource = ExtractionSource.TESSERACT, etype: ElementType = ElementType.TEXT_BLOCK) -> Element:
    attrs = {"ocr_orientation": {"status": "applied", "detected": 0, "confidence": 9.0, "applied": applied}} \
        if source == ExtractionSource.TESSERACT else {}
    return Element(element_id=f"D_P001_E{i:03d}", document_id="D", page_number=1, element_type=etype,
                   content=content or f"block {i} with some words", source=source,
                   coordinates=BoundingBox(x0=box[0], y0=box[1], x1=box[2], y1=box[3]), attributes=attrs)


# ---------------- geometry ----------------

def test_setting_is_off_by_default():
    assert _s().ocr_upright_layout is False


@pytest.mark.parametrize("rot", [90, 180, 270])
def test_orient_cells_matches_image_rotation(rot):
    rows = [["a", "b", "c"], ["d", None, "f"]]
    expected = np.rot90(np.array(rows, dtype=object), -rot // 90).tolist()
    assert orient_cells(rows, rot) == expected
    assert orient_cells(orient_cells(rows, rot), 360 - rot) == rows
    assert orient_cells(rows, 0) == rows


def test_upright_box_keeps_size_and_maps_corners():
    c = BoundingBox(x0=10, y0=20, x1=110, y1=50)
    assert upright_box(c, W, H, 0) == c
    u90 = upright_box(c, W, H, 90)  # page rotated 90 cw to be upright: upright (x, y) = (H - y, x)
    assert (u90.x0, u90.y0, u90.x1, u90.y1) == (H - 50, 10, H - 20, 110)
    u180 = upright_box(c, W, H, 180)
    assert (u180.x0, u180.y0, u180.x1, u180.y1) == (W - 110, H - 50, W - 10, H - 20)
    u270 = upright_box(c, W, H, 270)
    assert (u270.x0, u270.y0, u270.x1, u270.y1) == (20, W - 110, 50, W - 10)


def test_applied_rotation_only_for_whole_page_ocr_with_one_rotation():
    a, b = _el(1, (10, 10, 50, 300)), _el(2, (60, 10, 100, 300))
    img = _el(3, (0, 0, W, H), source=ExtractionSource.PYMUPDF, etype=ElementType.IMAGE)
    assert applied_page_rotation([a, b, img]) == 90
    assert applied_page_rotation([a, _el(2, (60, 10, 100, 300), applied=180)]) == 0  # mixed rotations
    assert applied_page_rotation([a, _el(4, (60, 10, 100, 300), source=ExtractionSource.PYMUPDF)]) == 0  # mixed page
    assert applied_page_rotation([_el(1, (10, 10, 50, 300), applied=0)]) == 0
    plain = _el(5, (10, 10, 50, 300))
    plain.attributes.pop("ocr_orientation")
    assert applied_page_rotation([plain]) == 0  # orientation detection disabled
    assert applied_page_rotation([img]) == 0


def test_reading_order_upright_vs_legacy():
    # A page scanned 90 degrees counter-clockwise (corrected by rotating 90 cw): upright lines run down the page,
    # the first upright line is the left-most column of text in page space.
    first, second, third = _el(1, (40, 100, 60, 500)), _el(2, (80, 300, 100, 700)), _el(3, (120, 100, 140, 400))
    els = [third, second, first]
    assert reading_order(els, (W, H), 90) == [first, second, third]
    legacy = reading_order(els)
    assert legacy == reading_order(els, (W, H), 0) == sorted(els, key=lambda e: (round(e.coordinates.y0), e.coordinates.x0))


# ---------------- layout passes ----------------

def test_header_zone_uses_upright_frame_only_when_marked():
    page = PageExtraction(document_id="D", page_number=1, page_type="SCANNED", width=W, height=H, elements=[])
    header = _el(1, (12, 300, 26, 480), content="Quarterly Report")  # upright top margin of a 90-cw page
    box, height = zone_frame(header, page)
    assert box == header.coordinates and height == H  # not marked: page space
    header.attributes["reading_order_frame"] = "upright_90cw"
    box, height = zone_frame(header, page)
    assert height == W and box.y1 <= W * 0.08
    analyzer = LayoutAnalyzer()
    etype, reason, _ = analyzer.classify_block(header, height, {}, set(), zone_box=box)
    assert etype == ElementType.HEADER and "top margin" in reason
    etype, _, _ = analyzer.classify_block(header, H, {}, set())  # legacy call: mid-page in page space
    assert etype != ElementType.HEADER


def test_structure_keeps_upright_order_on_marked_pages():
    els = [_el(i, (40 + 60 * i, 100, 90 + 60 * i, 700), content="word " * 60) for i in range(1, 5)]
    for e in els:
        e.attributes["reading_order_frame"] = "upright_90cw"
    page = PageExtraction(document_id="D", page_number=1, page_type="SCANNED", width=W, height=H, elements=els)
    assert assign_reading_order(page) == METHOD_GEOMETRIC
    assert reading_sequence(els) == els


# ---------------- pipeline (synthetic rotated scans) ----------------

def _rotated_scan(tmp_path, make, angle: float):
    digital = tmp_path / "digital.pdf"
    gt = make(digital)
    out = pymupdf.open()
    with pymupdf.open(digital) as src:
        for page in src:
            _degrade(page, out, (200, 0.0, 0.0, 95, angle), np.random.default_rng(0))
    path = tmp_path / "scan.pdf"
    out.save(path)
    out.close()
    return path, gt


def _run(path, **kw):
    s = _s(**kw)
    with pymupdf.open(path) as doc:
        det = PageDetector(s).detect(doc, "ROT")
    return LayoutAnalyzer().analyze(DocumentParser(s).parse(path, det))


@requires_tesseract
@pytest.mark.parametrize("angle", [-90.0, -180.0, -270.0])
def test_rotated_text_page_reads_in_order(tmp_path, angle):
    path, gt = _rotated_scan(tmp_path, synthetic.make_question_paper, angle)
    ref = gt.page_texts[0]

    def text(ex):
        return "\n".join(e.content for e in reading_sequence(ex.pages[0].elements)
                         if e.element_type not in (ElementType.IMAGE, ElementType.HEADER, ElementType.FOOTER))

    legacy = _run(path, ocr_orientation=True)
    upright = _run(path, ocr_orientation=True, ocr_upright_layout=True)
    assert all("reading_order_frame" not in e.attributes for e in legacy.pages[0].elements)
    assert all(e.attributes.get("reading_order_frame") for e in upright.pages[0].elements
               if e.element_type != ElementType.IMAGE)
    assert cer(text(upright), ref) < 0.05 < cer(text(legacy), ref)
    # Same elements, text and page-space coordinates: only the order (and so the IDs) differ.
    key = lambda e: (e.content, e.coordinates.x0, e.coordinates.y0)  # noqa: E731
    assert sorted(map(key, legacy.pages[0].elements)) == sorted(map(key, upright.pages[0].elements))


@requires_tesseract
def test_rotated_ruled_table_keeps_rows_and_columns(tmp_path):
    path, _ = _rotated_scan(tmp_path, synthetic.make_digital_table, -90.0)
    tables = [e for e in _run(path, ocr_orientation=True, ocr_upright_layout=True).pages[0].elements
              if e.element_type == ElementType.TABLE]
    assert tables, "ruled grid not found"
    rows = tables[0].attributes["rows"]
    assert normalize(rows[0][0] or "") == "Item" and tables[0].attributes["n_cols"] == len(rows[0]) == 4


@requires_tesseract
def test_upright_scan_unchanged_by_the_setting(tmp_path):
    path, _ = _rotated_scan(tmp_path, synthetic.make_question_paper, 0.0)
    a = _run(path, ocr_orientation=True)
    b = _run(path, ocr_orientation=True, ocr_upright_layout=True)
    dump = lambda ex: [(e.element_id, e.element_type, e.content, e.coordinates, e.attributes)  # noqa: E731
                       for p in ex.pages for e in p.elements]
    assert dump(a) == dump(b)
