"""Fix #1: table-rule detection, grid quality gate, text fallback (no document-specific data)."""

from __future__ import annotations

import numpy as np
import pymupdf

from src.config.settings import Settings
from src.models.elements import BoundingBox, Element, ElementType, ExtractionSource
from src.parsing.ocr import OCRParser, preprocess, render_page
from src.parsing.page_parser import dedupe_ocr, merge_regions
from src.parsing.ruling import detect_and_remove_lines, detect_grids, find_grids
from tests.conftest import requires_tesseract

DPI = 300


def _ruled(img: np.ndarray, ys, xs, x0, x1, y0, y1, t=2) -> None:
    for y in ys:
        img[y:y + t, x0:x1] = 0
    for x in xs:
        img[y0:y1, x:x + t] = 0


# ---------------- line / grid detection (numpy, no OCR) ----------------

def test_filled_box_is_not_a_table_and_is_not_whitened():
    img = np.full((500, 700), 255, dtype=np.uint8)
    img[100:400, 100:600] = 30
    cleaned, grids = detect_grids(img, DPI)
    assert grids == []
    assert np.array_equal(cleaned, img)  # nothing whitened


def test_dark_navigation_bar_with_light_text_is_not_a_table():
    img = np.full((500, 1200), 255, dtype=np.uint8)
    img[60:180, :] = 25                       # dark band across the full width
    for x in range(80, 1100, 140):            # light "menu items" inside the band
        img[100:140, x:x + 90] = 240
    img[180:182, :] = 0                       # a separator rule under the bar
    cleaned, grids = detect_grids(img, DPI)
    assert grids == []
    assert np.array_equal(cleaned, img)


def test_thick_bars_are_not_rules():
    img = np.full((500, 700), 255, dtype=np.uint8)
    _ruled(img, (50, 150, 250), (40, 300, 600), 40, 602, 50, 252, t=20)  # 20 px "lines" = fills
    assert detect_grids(img, DPI)[1] == []


def test_letter_strokes_do_not_create_columns():
    img = np.full((500, 700), 255, dtype=np.uint8)
    _ruled(img, (50, 150, 250), (40, 300, 600), 40, 602, 50, 252)
    for x in range(330, 560, 12):  # tall glyph-like strokes inside one row only
        img[60:140, x:x + 4] = 0
    cleaned, grids = detect_grids(img, DPI)
    assert len(grids) == 1 and len(grids[0].col_edges) == 3 and len(grids[0].row_edges) == 3
    assert (cleaned[60:140, 330:560] < 128).any()  # strokes are not whitened


def test_columns_narrower_than_minimum_cell_are_merged():
    img = np.full((500, 900), 255, dtype=np.uint8)
    xs = (40, 55, 70, 300, 315, 600)  # rules 15 px apart (< 10 pt at 300 DPI)
    _ruled(img, (50, 150, 250), xs, 40, 602, 50, 252)
    _, h, v = detect_and_remove_lines(img, DPI)
    grids = find_grids(h, v, min_cell_w=42, min_cell_h=33)
    assert len(grids) == 1 and grids[0].col_edges == [40, 300, 600]


def test_only_confirmed_grid_lines_are_whitened():
    img = np.full((600, 900), 255, dtype=np.uint8)
    _ruled(img, (50, 150, 250), (40, 300, 600), 40, 602, 50, 252)
    img[400:560, 100:800] = 40  # filled card elsewhere on the page
    cleaned, grids = detect_grids(img, DPI)
    assert len(grids) == 1
    assert (cleaned[40:260, 30:610] < 128).sum() == 0     # grid rules removed
    assert np.array_equal(cleaned[400:560, 100:800], img[400:560, 100:800])  # card untouched


# ---------------- grid quality gate (fake OCR data, real rendering) ----------------

ROWS_Y = (100, 160, 220, 280)   # pt
COLS_X = (60, 200, 340, 480)    # pt


def _grid_page() -> tuple[pymupdf.Document, pymupdf.Page]:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=400)
    for y in ROWS_Y:
        page.draw_line((COLS_X[0], y), (COLS_X[-1], y), width=0.8)
    for x in COLS_X:
        page.draw_line((x, ROWS_Y[0]), (x, ROWS_Y[-1]), width=0.8)
    return doc, page


def _fake_ocr(words: list[tuple[str, int, int, float]]):
    """words: (text, row, col, conf) placed in the centre of that grid cell (pixel coords)."""
    px = DPI / 72
    data = {k: [] for k in ("text", "conf", "left", "top", "width", "height", "block_num", "par_num", "line_num")}
    for i, (text, r, c, conf) in enumerate(words):
        cx = (COLS_X[c] + COLS_X[c + 1]) / 2 * px
        cy = (ROWS_Y[r] + ROWS_Y[r + 1]) / 2 * px
        for k, v in (("text", text), ("conf", conf), ("left", int(cx - 40)), ("top", int(cy - 10)),
                     ("width", 80), ("height", 20), ("block_num", 1), ("par_num", 1), ("line_num", i + 1)):
            data[k].append(v)
    return lambda _img: data


def _parse_with(words, monkeypatch, settings: Settings):
    parser = OCRParser(settings)
    parser.available = True
    monkeypatch.setattr(parser, "_run_tesseract", _fake_ocr(words))
    doc, page = _grid_page()
    diag: list[str] = []
    els = parser.parse_region(page, "DOC_T", diagnostics=diag)
    doc.close()
    return els, diag


def test_full_confident_grid_is_a_table(monkeypatch, settings):
    words = [(f"v{r}{c}", r, c, 92.0) for r in range(3) for c in range(3)]
    els, diag = _parse_with(words, monkeypatch, settings)
    tables = [e for e in els if e.element_type == ElementType.TABLE]
    assert len(tables) == 1 and tables[0].attributes["n_rows"] == 3 and tables[0].attributes["n_cols"] == 3
    assert diag == []


def test_sparse_grid_falls_back_to_text(monkeypatch, settings):
    els, diag = _parse_with([("Alpha", 0, 0, 95.0), ("Beta", 2, 2, 95.0)], monkeypatch, settings)
    assert not any(e.element_type == ElementType.TABLE for e in els)
    text = " ".join(e.content for e in els)
    assert "Alpha" in text and "Beta" in text  # content preserved, not dropped
    assert diag and "occupancy" in diag[0]


def test_low_confidence_grid_falls_back_to_text(monkeypatch, settings):
    words = [(f"w{r}{c}", r, c, 30.0) for r in range(3) for c in range(3)]
    els, diag = _parse_with(words, monkeypatch, settings)
    assert not any(e.element_type == ElementType.TABLE for e in els)
    assert all(f"w{r}{c}" in " ".join(e.content for e in els) for r in range(3) for c in range(3))
    assert "OCR confidence 30 < 60" in diag[0]


def test_single_filled_row_grid_keeps_its_words(monkeypatch, settings):
    # previously such a grid was skipped and its words were lost
    els, _ = _parse_with([("Only", 0, 0, 95.0), ("Row", 0, 1, 95.0), ("Here", 0, 2, 95.0)], monkeypatch, settings)
    assert not any(e.element_type == ElementType.TABLE for e in els)
    assert all(w in " ".join(e.content for e in els) for w in ("Only", "Row", "Here"))


# ---------------- real Tesseract: coloured cards / nav bars ----------------

def _card_page() -> tuple[pymupdf.Document, pymupdf.Page]:
    doc = pymupdf.open()
    page = doc.new_page(width=960, height=540)
    page.draw_rect(pymupdf.Rect(80, 120, 420, 420), color=None, fill=(0.85, 0.30, 0.10), radius=0.1)
    for i, line in enumerate(("Procurement of", "Goods and Services", "not available")):
        page.insert_text((105, 200 + i * 40), line, fontsize=24, color=(1, 1, 1))
    page.draw_rect(pymupdf.Rect(0, 460, 960, 520), color=None, fill=(0.05, 0.12, 0.25))  # dark nav bar
    for i, item in enumerate(("Products", "Services", "Contracts", "Login")):
        page.insert_text((60 + i * 210, 497), item, fontsize=20, color=(1, 1, 1))
    return doc, page


@requires_tesseract
def test_white_text_on_coloured_card_and_nav_bar_stays_readable(settings):
    doc, page = _card_page()
    gray = np.asarray(preprocess(render_page(page, DPI)))
    cleaned, grids = detect_grids(gray, DPI)
    assert grids == [] and np.array_equal(cleaned, gray)  # fills are never whitened
    els = OCRParser(settings).parse_region(page, "DOC_T")
    doc.close()
    assert not any(e.element_type == ElementType.TABLE for e in els)
    text = " ".join(e.content for e in els).lower()
    # Note: Tesseract's own page segmentation (--psm 3) may skip an isolated last nav item
    # ("Login") in full-page OCR; that is independent of line removal (0 pixels changed above).
    for word in ("procurement", "goods", "services", "available", "products", "contracts"):
        assert word in text, (word, text)


# ---------------- region merging / OCR de-duplication (pure) ----------------

def _el(content, box, etype=ElementType.TEXT_BLOCK, source=ExtractionSource.TESSERACT, **attrs):
    return Element(element_id="", document_id="D", page_number=1, element_type=etype, content=content,
                   source=source, coordinates=BoundingBox.from_tuple(box), attributes=attrs)


def test_merge_regions_unions_overlaps_only():
    rects = [pymupdf.Rect(0, 0, 100, 100), pymupdf.Rect(50, 50, 200, 150), pymupdf.Rect(300, 300, 400, 400)]
    merged = merge_regions(rects)
    assert sorted(tuple(r) for r in merged) == [(0, 0, 200, 150), (300, 300, 400, 400)]


def test_dedupe_ocr_against_digital_and_ocr():
    digital = [_el("Ask the help desk 24 x 7 assistant", (100, 100, 400, 130), source=ExtractionSource.PYMUPDF)]
    ocr = [
        _el("Ask the help desk 24 x 7 assistant", (98, 95, 420, 160)),     # repeats digital text (words)
        _el("Order Value Last FY", (100, 300, 300, 330)),          # genuine screenshot text
        _el("Order Value Last FY", (101, 301, 301, 331)),          # same block OCR'd twice
        _el("Seller OEM", (500, 300, 600, 330)),
    ]
    kept = dedupe_ocr(ocr, digital)
    assert [k.content for k in kept] == ["Order Value Last FY", "Seller OEM"]


def test_dedupe_keeps_one_of_overlapping_tables():
    full = _el("a|b", (0, 0, 300, 100), ElementType.TABLE, rows=[["a", "b"], ["c", "d"]])
    sparse = _el("a|", (5, 5, 295, 95), ElementType.TABLE, rows=[["a", None], [None, None]])
    other = _el("x|y", (0, 300, 300, 400), ElementType.TABLE, rows=[["x", "y"], ["z", "w"]])
    kept = dedupe_ocr([sparse, full, other], [])
    assert full in kept and other in kept and sparse not in kept
