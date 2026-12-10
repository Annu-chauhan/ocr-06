"""Side-by-side review API: coordinate mapping (verified by rendering), page-number accuracy, navigation, search,
missing-coordinate handling and access control. Synthetic PDFs only; LLM and Redis are faked (make_pipeline)."""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pdfplumber
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import SecretStr

from src.api.app import create_app
from src.api.review import MAX_RENDER_SIDE_PX, THUMB_WIDTH_PX, display_box
from src.config.settings import Settings
from src.evaluation import synthetic
from src.parsing.digital import extract_tables, extract_text_blocks
from tests.conftest import requires_tesseract
from tests.test_pipeline import make_pipeline

ZOOM = 2.0
DARK = 128
TOL = 2.0  # points of tolerance around a box (glyph antialiasing, grid line width)


# ---------------- helpers ----------------

def _ink(page: pymupdf.Page, box: list[float] | None) -> tuple[int, int]:
    """(dark pixels inside box±TOL, dark pixels outside it) on the page rendered as displayed (rotation, crop)."""
    pix = page.get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM), colorspace=pymupdf.csGRAY, alpha=False)
    dark = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[:, : pix.width] < DARK
    mask = np.zeros_like(dark)
    if box is not None:
        x0, y0 = max(0, int((box[0] - TOL) * ZOOM)), max(0, int((box[1] - TOL) * ZOOM))
        x1, y1 = int((box[2] + TOL) * ZOOM) + 1, int((box[3] + TOL) * ZOOM) + 1
        mask[y0:y1, x0:x1] = True
    return int((dark & mask).sum()), int((dark & ~mask).sum())


def _text_page(tmp_path: Path, rotation: int = 0, crop: tuple | None = None, size: float = 14) -> pymupdf.Page:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((150, 240), "Invoice Number INV-2041", fontsize=size)
    if crop:
        page.set_cropbox(pymupdf.Rect(*crop))
    if rotation:
        page.set_rotation(rotation)
    path = tmp_path / f"p_{rotation}_{bool(crop)}_{size}.pdf"
    doc.save(path)
    doc.close()
    return pymupdf.open(path)[0]


def _coords(el) -> dict[str, float]:
    return el.coordinates.model_dump()


# ---------------- coordinate mapping: PyMuPDF text (verified for rotation and crop) ----------------

@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("crop", [None, (60, 120, 520, 700)], ids=["full", "cropped"])
def test_pymupdf_text_box_covers_rendered_ink(tmp_path, rotation, crop):
    page = _text_page(tmp_path, rotation, crop)
    blocks = extract_text_blocks(page, "DOC_test")
    assert len(blocks) == 1
    box, why = display_box(_coords(blocks[0]), "pymupdf", page)
    assert why is None and box is not None
    inside, outside = _ink(page, box)
    assert inside > 50, "the text must be inside the highlight box"
    assert outside == 0, "no ink of the (only) text block may fall outside its highlight box"


@pytest.mark.parametrize("rotation", [90, 270])
def test_raw_coordinates_would_be_wrong_on_rotated_pages(tmp_path, rotation):
    """Guards the mapping itself: drawing the stored coordinates directly misses the text on rotated pages."""
    page = _text_page(tmp_path, rotation)
    c = _coords(extract_text_blocks(page, "DOC_test")[0])
    raw = [c["x0"], c["y0"], c["x1"], c["y1"]]
    inside, _ = _ink(page, raw)
    assert inside == 0


# ---------------- coordinate mapping: pdfplumber tables ----------------

def _table_page(tmp_path: Path, rotation: int = 0, crop: tuple | None = None) -> tuple[pymupdf.Page, Path]:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    synthetic._draw_table(page, 200, [["Item", "Qty", "Price"], ["Bolt", "4", "1.20"], ["Nut", "8", "0.40"]])
    if crop:
        page.set_cropbox(pymupdf.Rect(*crop))
    if rotation:
        page.set_rotation(rotation)
    path = tmp_path / f"t_{rotation}_{bool(crop)}.pdf"
    doc.save(path)
    doc.close()
    return pymupdf.open(path)[0], path


def test_pdfplumber_table_box_covers_rendered_table(tmp_path):
    page, path = _table_page(tmp_path)
    with pdfplumber.open(path) as pdf:
        tables = extract_tables(pdf.pages[0], "DOC_test", 1)
    assert len(tables) == 1
    box, why = display_box(_coords(tables[0]), "pdfplumber", page)
    assert why is None
    inside, outside = _ink(page, box)
    assert inside > 100 and outside == 0


@pytest.mark.parametrize("rotation,crop", [(90, None), (0, (30, 100, 560, 800))], ids=["rotated", "cropped"])
def test_pdfplumber_box_suppressed_where_unverified(tmp_path, rotation, crop):
    page, _ = _table_page(tmp_path, rotation, crop)
    box, why = display_box({"x0": 72, "y0": 200, "x1": 400, "y1": 280}, "pdfplumber", page)
    assert box is None and "not verified" in why


# ---------------- coordinate mapping: OCR ----------------

def test_ocr_box_suppressed_on_rotated_page(tmp_path):
    page = _text_page(tmp_path, rotation=90)
    box, why = display_box({"x0": 10, "y0": 10, "x1": 50, "y1": 30}, "tesseract", page)
    assert box is None and "rotated" in why


@requires_tesseract
@pytest.mark.parametrize("crop", [None, (60, 120, 520, 700)], ids=["full", "cropped"])
def test_ocr_boxes_cover_rendered_ink(tmp_path, settings, crop):
    from src.parsing.ocr import OCRParser

    page = _text_page(tmp_path, crop=crop, size=28)
    elements = [e for e in OCRParser(settings).parse_region(page, "DOC_test") if e.coordinates]
    assert elements, "OCR found no text"
    boxes = []
    for e in elements:
        box, why = display_box(_coords(e), "tesseract", page)
        assert why is None
        boxes.append(box)
    union = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    inside, outside = _ink(page, union)
    assert inside > 100 and outside == 0


# ---------------- missing / invalid coordinates ----------------

def test_missing_coordinates_are_not_fabricated(tmp_path):
    page = _text_page(tmp_path)
    assert display_box(None, "pymupdf", page) == (None, "no coordinates recorded for this element")


def test_coordinates_outside_page_are_not_drawn(tmp_path):
    page = _text_page(tmp_path)
    box, why = display_box({"x0": 900, "y0": 900, "x1": 950, "y1": 950}, "pymupdf", page)
    assert box is None and "outside" in why


def test_unknown_source_is_not_drawn(tmp_path):
    page = _text_page(tmp_path)
    box, why = display_box({"x0": 10, "y0": 10, "x1": 50, "y1": 30}, "camelot", page)
    assert box is None and "not verified" in why


def test_box_is_clipped_to_visible_page(tmp_path):
    page = _text_page(tmp_path)
    box, _ = display_box({"x0": -20, "y0": 10, "x1": 50, "y1": 30}, "pymupdf", page)
    assert box[0] == 0


# ---------------- API ----------------

@pytest.fixture()
def client(settings: Settings):
    app = create_app(settings, pipeline_factory=lambda reprocess: make_pipeline(settings, overwrite=reprocess))
    with TestClient(app) as c:
        yield c


def _process(client: TestClient, path: Path) -> str:
    with path.open("rb") as fh:
        r = client.post("/api/documents", files={"file": (path.name, fh, "application/pdf")})
    assert r.status_code == 202, r.text
    job_id, deadline = r.json()["job_id"], time.time() + 180
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            assert job["status"] == "completed", job
            return r.json()["document_id"]
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def test_viewer_navigation_and_page_images(client, multipage_pdf):
    path, gt = multipage_pdf
    doc_id = _process(client, path)
    info = client.get(f"/api/documents/{doc_id}/viewer").json()
    assert info["page_count"] == len(gt.page_types)
    assert [p["page_number"] for p in info["pages"]] == list(range(1, info["page_count"] + 1))
    first = info["pages"][0]

    r = client.get(f"/api/documents/{doc_id}/pages/1/image?zoom=1")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert r.headers["cache-control"] == "no-store"
    img = Image.open(io.BytesIO(r.content))
    assert abs(img.width - first["width"]) <= 1 and abs(img.height - first["height"]) <= 1

    huge = Image.open(io.BytesIO(client.get(f"/api/documents/{doc_id}/pages/1/image?zoom=1000").content))
    assert max(huge.size) <= MAX_RENDER_SIDE_PX
    thumb = Image.open(io.BytesIO(client.get(f"/api/documents/{doc_id}/pages/{info['page_count']}/thumbnail").content))
    assert abs(thumb.width - THUMB_WIDTH_PX) <= 1

    for bad in (0, info["page_count"] + 1):
        r = client.get(f"/api/documents/{doc_id}/pages/{bad}/image")
        assert r.status_code == 404 and f"1-{info['page_count']}" in r.json()["detail"]


def test_elements_page_numbers_match_the_pdf(client, multipage_pdf):
    path, gt = multipage_pdf
    doc_id = _process(client, path)
    data = client.get(f"/api/documents/{doc_id}/elements").json()
    assert data["count"] == len(data["elements"]) > 0
    checked = 0
    with pymupdf.open(path) as pdf:
        page_text = [_norm(p.get_text()) for p in pdf]
    for e in data["elements"]:
        assert 1 <= e["page_number"] <= len(page_text)
        assert e["review_status"] in ("ok", "needs_review")
        assert e["element_id"] and e["extraction_source"]
        first_line = _norm(e["text"].splitlines()[0]) if e["text"] else ""
        if e["extraction_source"] == "pymupdf" and len(first_line) >= 8:
            assert first_line in page_text[e["page_number"] - 1], (e["element_id"], first_line)
            others = [i + 1 for i, t in enumerate(page_text) if first_line in t]
            if len(others) == 1:  # unique text: must be on exactly that page
                assert others == [e["page_number"]]
            checked += 1
        if e["extraction_source"] == "pymupdf" and e["coordinates"]:
            assert e["box"] is not None and e["box_reason"] is None
    assert checked >= len(page_text)

    only2 = client.get(f"/api/documents/{doc_id}/elements?page=2").json()
    assert only2["count"] > 0 and {e["page_number"] for e in only2["elements"]} == {2}
    assert client.get(f"/api/documents/{doc_id}/elements?page=0").status_code == 422


def test_elements_join_classification_and_review(client, table_pdf, settings):
    path, _ = table_pdf
    doc_id = _process(client, path)
    elements = client.get(f"/api/documents/{doc_id}/elements").json()["elements"]
    cls = json.loads((settings.metadata_dir / f"{doc_id}_classification.json").read_text(encoding="utf-8"))
    by_id = {c["element_id"]: c for c in cls["elements"]}
    for e in elements:
        c = by_id.get(e["element_id"])
        if c:
            assert e["category"] == c["category"] and e["classification_method"] == c["method"]
    tables = [e for e in elements if e["element_type"] == "TABLE"]
    assert tables and tables[0]["table_rows"]


def test_missing_coordinates_reported_through_api(client, table_pdf, settings):
    path, _ = table_pdf
    doc_id = _process(client, path)
    norm_path = settings.metadata_dir / f"{doc_id}_normalized.json"
    norm = json.loads(norm_path.read_text(encoding="utf-8"))
    target = norm["pages"][0]["elements"][0]
    target["coordinates"] = None  # synthetic test output in tmp_path, not a real document
    norm_path.write_text(json.dumps(norm), encoding="utf-8")
    e = next(x for x in client.get(f"/api/documents/{doc_id}/elements").json()["elements"]
             if x["element_id"] == target["element_id"])
    assert e["box"] is None and e["box_reason"] == "no coordinates recorded for this element"


def test_search_finds_text_on_correct_page_and_does_not_log_query(client, multipage_pdf, settings):
    path, _ = multipage_pdf
    doc_id = _process(client, path)
    with pymupdf.open(path) as pdf:
        word = next(w[4] for w in pdf[2].get_text("words") if len(w[4]) >= 6 and w[4].isalpha())
        expected = {p.number + 1 for p in pdf if p.search_for(word)}
    r = client.get(f"/api/documents/{doc_id}/search", params={"q": word}).json()
    assert {h["page_number"] for h in r["hits"]} == expected and 3 in expected
    assert all(len(h["box"]) == 4 for h in r["hits"]) and not r["truncated"]
    assert client.get(f"/api/documents/{doc_id}/search", params={"q": "zzqqxx-not-there"}).json()["hits"] == []
    assert client.get(f"/api/documents/{doc_id}/search", params={"q": ""}).status_code == 422
    assert client.get(f"/api/documents/{doc_id}/search", params={"q": "x" * 101}).status_code == 422
    audit = (settings.logs_dir / "audit.log").read_text(encoding="utf-8")
    assert '"search"' in audit and word not in audit


def test_unknown_and_invalid_documents_404(client):
    for doc_id in ("DOC_000000000000", "..%2F..%2Fsecret", "not-an-id"):
        for suffix in ("viewer", "elements", "pages/1/image", "pages/1/thumbnail", "search?q=a"):
            r = client.get(f"/api/documents/{doc_id}/{suffix}")
            assert r.status_code == 404, (doc_id, suffix, r.status_code)


def test_review_endpoints_require_token_when_configured(settings, table_pdf):
    token = "test-token-not-a-secret"
    s = settings.model_copy(update={"api_auth_token": SecretStr(token)})
    app = create_app(s, pipeline_factory=lambda reprocess: make_pipeline(s, overwrite=reprocess))
    with TestClient(app) as c:
        c.headers["Authorization"] = f"Bearer {token}"
        doc_id = _process(c, table_pdf[0])
        del c.headers["Authorization"]
        urls = [f"/api/documents/{doc_id}/{x}" for x in ("viewer", "elements", "pages/1/image", "pages/1/thumbnail",
                                                          "search?q=Item")]
        for u in urls:
            r = c.get(u)
            assert r.status_code == 401 and token not in r.text, u
        for u in urls:
            assert c.get(u, headers={"Authorization": "Bearer wrong"}).status_code == 401
            assert c.get(u, headers={"Authorization": f"Bearer {token}"}).status_code == 200, u


# ---------------- page details for the Pages-table -> viewer feature ----------------

def _mixed_types_pdf(path: Path) -> None:
    """p1 digital · p2 blank (UNKNOWN, no elements) · p3 rotated 90° · p4 cropped."""
    doc = pymupdf.open()
    for i in range(4):
        page = doc.new_page(width=595, height=842)
        if i != 1:
            page.insert_text((150, 240), f"Section {i + 1} heading text for page {i + 1}", fontsize=14)
            page.insert_text((150, 280), "Reference REF-7781 applies to this paragraph of body text.", fontsize=11)
    doc[2].set_rotation(90)
    doc[3].set_cropbox(pymupdf.Rect(60, 120, 520, 700))
    doc.save(path)
    doc.close()


def test_viewer_returns_page_details_for_every_page_type(client, tmp_path):
    path = tmp_path / "types.pdf"
    _mixed_types_pdf(path)
    doc_id = _process(client, path)
    info = client.get(f"/api/documents/{doc_id}/viewer").json()
    pages = {p["page_number"]: p for p in info["pages"]}
    assert info["page_count"] == 4
    assert pages[1]["detection"]["page_type"] == "DIGITAL" and pages[1]["element_count"] > 0
    assert pages[2]["detection"]["page_type"] == "UNKNOWN" and pages[2]["element_count"] == 0
    assert pages[2]["detection"]["reasons"] and pages[2]["detection"]["visible_text_chars"] == 0
    assert pages[3]["rotation"] == 90 and pages[3]["width"] > pages[3]["height"]  # displayed (rotated) size
    assert pages[4]["cropped"] and (pages[4]["width"], pages[4]["height"]) == (460, 580)
    for p in pages.values():
        assert p["ocr_quality"] is None  # digital pages: no OCR, never a made-up confidence
    els = client.get(f"/api/documents/{doc_id}/elements").json()["elements"]
    assert {e["page_number"] for e in els} == {1, 3, 4}
    for e in els:  # rotated and cropped pages: PyMuPDF boxes are mapped (verified above), inside the page
        x0, y0, x1, y1 = e["box"]
        pg = pages[e["page_number"]]
        assert 0 <= x0 < x1 <= pg["width"] and 0 <= y0 < y1 <= pg["height"]


@requires_tesseract
def test_viewer_page_details_include_ocr_confidence_for_scanned_pages(client, scanned_pdf):
    doc_id = _process(client, scanned_pdf[0])
    p = client.get(f"/api/documents/{doc_id}/viewer").json()["pages"][0]
    assert p["detection"]["page_type"] == "SCANNED"
    q = p["ocr_quality"]
    assert q and 0 < q["mean_word_confidence"] <= 100 and q["words"] > 0


def test_viewer_works_without_extraction_outputs(client, table_pdf, settings):
    doc_id = _process(client, table_pdf[0])
    for f in settings.metadata_dir.glob(f"{doc_id}_*.json"):  # synthetic tmp outputs only
        f.unlink()
    info = client.get(f"/api/documents/{doc_id}/viewer").json()
    assert info["page_count"] >= 1 and all(p["detection"] is None and p["element_count"] is None for p in info["pages"])
    assert client.get(f"/api/documents/{doc_id}/pages/1/image").status_code == 200
    assert client.get(f"/api/documents/{doc_id}/elements").status_code == 404
