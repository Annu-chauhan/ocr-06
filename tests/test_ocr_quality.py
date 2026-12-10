"""P1 (unreliable OCR handling) and P2 (OCR configurability). Mocked or synthetic only: no real
documents, no Redis, no Ollama, no network."""

from __future__ import annotations

import json

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from src.classification.service import ClassificationService
from src.config.settings import Settings
from src.extraction.structured import extract_structured
from src.extraction.unstructured import extract_unstructured, to_markdown, to_text
from src.extraction.writers import report_to_text
from src.layout.analyzer import LayoutAnalyzer
from src.models.classification import Category, ClassificationMethod
from src.models.detection import DocumentDetection
from src.models.document import ProcessingStatus
from src.models.elements import (
    OCR_UNRELIABLE_PAGE,
    BoundingBox,
    DocumentExtraction,
    Element,
    ElementType,
    ExtractionSource,
    PageExtraction,
)
from src.models.detection import PageType
from src.parsing import ocr as ocr_mod
from src.parsing.page_parser import ocr_page_quality
from src.parsing.preprocessing import (
    apply_optional_steps,
    choose_dpi,
    estimate_skew,
    native_image_dpi,
    rotate,
    sauvola,
    tesseract_config,
    unrotate_box,
)
from src.parsing.ruling import remove_all_rule_lines
from src.pipeline import Pipeline
from src.validation.review import build_review_items
from src.validation.text import check_preservation, validate_extraction
from tests.conftest import requires_tesseract
from tests.test_llm_cache import GOOD, FakeBackend

AMBIG_TEXT = "Batch 7 QC 14/03 ok"  # rules -> AMBIGUOUS
CLEAR_TEXT = "Payment must be completed within 30 days of the invoice date. Late payments may incur interest."


def _s(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


def ocr_el(content: str, conf: float, eid: str = "D_P001_E001", etype=ElementType.TEXT_BLOCK, y0: float = 300,
           font_size: float = 11.0, words: int | None = None, unreliable_below: float = 0.5) -> Element:
    lines = content.splitlines() or [content]
    return Element(
        element_id=eid, document_id="D", page_number=1, element_type=etype, content=content,
        source=ExtractionSource.TESSERACT, coordinates=BoundingBox(x0=60, y0=y0, x1=400, y1=y0 + 20),
        confidence=conf,
        attributes={"font_size": font_size, "is_bold": None, "line_count": len(lines), "lines": lines,
                    "low_confidence": conf < 0.6, "ocr_mean_confidence": conf * 100,
                    "ocr_word_count": words if words is not None else len(content.split()),
                    "ocr_unreliable": conf < unreliable_below, "ocr_dpi": 300},
    )


# ---------------- P2: configuration ----------------

def test_default_tesseract_config_is_the_original():
    assert tesseract_config(_s()) == "--psm 3"


def test_tesseract_config_from_settings():
    s = _s(ocr_psm=6, ocr_oem=1, ocr_extra_config=" -c preserve_interword_spaces=1 ")
    assert tesseract_config(s) == "--psm 6 --oem 1 -c preserve_interword_spaces=1"


def test_ocr_call_uses_configured_tesseract_options(monkeypatch):
    seen = {}

    def fake_image_to_data(img, lang, config, output_type):
        seen.update(lang=lang, config=config)
        return {"text": []}

    monkeypatch.setattr(ocr_mod.pytesseract, "image_to_data", fake_image_to_data)
    p = ocr_mod.OCRParser(_s(ocr_psm=4, ocr_lang="eng"))
    p.available = True
    p._run_tesseract(Image.new("L", (10, 10), 255))
    assert seen == {"lang": "eng", "config": "--psm 4"}


def test_settings_environment_override_and_validation(monkeypatch):
    monkeypatch.setenv("PDFI_OCR_PSM", "11")
    monkeypatch.setenv("PDFI_OCR_OEM", "")
    monkeypatch.setenv("PDFI_OCR_DESKEW", "true")
    s = Settings(_env_file=None)
    assert (s.ocr_psm, s.ocr_oem, s.ocr_deskew) == (11, None, True)
    with pytest.raises(ValidationError):
        _s(ocr_threshold_window=40)  # must be odd
    with pytest.raises(ValidationError):
        _s(ocr_denoise_kernel=4)
    with pytest.raises(ValidationError):
        _s(ocr_min_dpi=400, ocr_max_dpi=200)
    with pytest.raises(ValidationError):
        _s(ocr_psm=14)


def test_optional_steps_are_off_by_default_and_leave_the_image_unchanged():
    gray = (np.random.default_rng(1).random((80, 120)) * 255).astype(np.uint8)
    out = apply_optional_steps(gray, _s(), 300)
    assert out.steps == [] and out.skew_angle == 0.0 and out.image is gray


def _scanned_pdf(tmp_path, img_px=(1240, 1754), rect=None):
    """One A4 page carrying a white PNG of `img_px` pixels placed in `rect` (default: the full page)."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    pix = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, *img_px), False)
    pix.set_rect(pix.irect, (255,))
    page.insert_image(rect or page.rect, pixmap=pix)
    path = tmp_path / "scan.pdf"
    doc.save(path)
    return path


def test_adaptive_dpi_uses_native_resolution_clamped(tmp_path):
    path = _scanned_pdf(tmp_path, img_px=(1240, 1754))  # 1240 px over 595 pt = 150 dpi
    with pymupdf.open(path) as doc:
        page = doc[0]
        assert native_image_dpi(page, page.rect) == pytest.approx(150, abs=1)
        assert choose_dpi(_s(), page, page.rect) == 300  # default: adaptive off => ocr_dpi
        assert choose_dpi(_s(ocr_adaptive_dpi=True), page, page.rect) == 150
        assert choose_dpi(_s(ocr_adaptive_dpi=True, ocr_min_dpi=200), page, page.rect) == 200
        assert choose_dpi(_s(ocr_adaptive_dpi=True, ocr_dpi=250), page, pymupdf.Rect(0, 0, 10, 10)) in (150, 250)


def test_adaptive_dpi_without_images_falls_back_to_ocr_dpi():
    doc = pymupdf.open()
    page = doc.new_page()
    assert choose_dpi(_s(ocr_adaptive_dpi=True, ocr_dpi=280), page, page.rect) == 280


def test_unrotate_box_maps_back_to_original_coordinates():
    img = np.full((400, 600), 255, np.uint8)
    img[100:110, 450:460] = 0  # a dark square at x 450-460, y 100-110
    rotated = rotate(img, 7.0)
    ys, xs = np.nonzero(rotated < 128)
    box = (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
    x, y, w, h = unrotate_box(*box, 7.0, (600, 400))
    cx, cy = x + w / 2, y + h / 2
    assert abs(cx - 455) <= 3 and abs(cy - 105) <= 3


def _text_lines_image() -> np.ndarray:
    img = Image.new("L", (900, 700), 255)
    d = ImageDraw.Draw(img)
    for i in range(14):
        y = 40 + i * 45
        for j in range(0, 760, 38):
            d.rectangle([60 + j, y, 60 + j + 26, y + 14], fill=0)  # word-like dark blobs on a line
    return np.asarray(img)


def test_estimate_skew_recovers_rotation():
    tilted = rotate(_text_lines_image(), 2.0)
    est = estimate_skew(tilted, max_angle=5.0, step=0.25)
    assert abs(est + 2.0) <= 0.5  # rotating by `est` undoes the +2 degree tilt


def test_deskew_step_records_angle_when_enabled():
    out = apply_optional_steps(rotate(_text_lines_image(), 2.0), _s(ocr_deskew=True), 300)
    assert out.skew_angle != 0.0 and out.steps[0].startswith("deskew_")


def test_remove_all_rule_lines_whitens_thin_rules_but_not_bars():
    img = np.full((300, 600), 255, np.uint8)
    for y in (50, 100, 150):
        img[y:y + 2, 20:580] = 0  # thin notebook rules
    img[220:260, 20:580] = 0  # a thick filled bar (not a rule)
    out = remove_all_rule_lines(img, 300)
    assert (out[50:52, 20:580] == 255).all() and (out[100:102, 20:580] == 255).all()
    assert (out[220:260, 20:580] == 0).all()


def test_sauvola_is_binary():
    gray = (np.random.default_rng(3).random((60, 60)) * 255).astype(np.uint8)
    out = sauvola(gray, 15, 0.2)
    assert set(np.unique(out)) <= {0, 255} and out.shape == gray.shape


# ---------------- P1: OCR element + page flags ----------------

def test_parse_region_flags_unreliable_elements(monkeypatch):
    data = {k: [] for k in ("text", "conf", "left", "top", "width", "height", "block_num", "par_num", "line_num")}

    def word(text, conf, block, x, y):
        for k, v in zip(data, (text, conf, x, y, 60, 30, block, 1, 1), strict=True):
            data[k].append(v)

    word("Clean", 95, 1, 100, 100); word("printed", 92, 1, 200, 100)
    word("h@", 12, 2, 100, 600); word("w", 30, 2, 200, 600)
    p = ocr_mod.OCRParser(_s())
    p.available = True
    monkeypatch.setattr(p, "_run_tesseract", lambda img: data)
    page = pymupdf.open().new_page()
    els = p.parse_region(page, "D")
    good, bad = sorted(els, key=lambda e: e.coordinates.y0)
    assert good.attributes["ocr_unreliable"] is False and good.attributes["ocr_mean_confidence"] == 93.5
    assert bad.attributes["ocr_unreliable"] is True and bad.attributes["ocr_word_count"] == 2
    assert bad.confidence == 0.21 and bad.coordinates is not None  # provenance kept
    assert "ocr_preprocessing" not in good.attributes  # default: no optional steps


def test_page_quality_is_word_weighted():
    els = [ocr_el("a b c d e f g h", 0.9, words=8), ocr_el("x y", 0.1, eid="D_P001_E002", words=2)]
    q = ocr_page_quality(els, 50)
    assert q["mean_word_confidence"] == pytest.approx(74.0) and not q["unreliable_page"]
    assert q["unreliable_elements"] == 1 and q["ocr_elements"] == 2
    assert ocr_page_quality(els, 80)["unreliable_page"] is True
    assert ocr_page_quality([], 50) is None


# ---------------- P1: layout ----------------

def _page(elements, height=842.0) -> DocumentExtraction:
    return DocumentExtraction(document_id="D", pages=[PageExtraction(
        document_id="D", page_number=1, page_type=PageType.SCANNED, width=595, height=height, elements=elements)])


def test_unreliable_short_line_is_never_a_heading():
    body = [ocr_el(f"normal body line number {i} with words", 0.9, eid=f"D_P001_E{i:03d}", y0=200 + i * 30)
            for i in range(1, 6)]
    garbled = ocr_el("09) 9 tr _", 0.3, eid="D_P001_E010", y0=500, font_size=30)
    clean = ocr_el("Section Two", 0.9, eid="D_P001_E011", y0=550, font_size=30)
    LayoutAnalyzer().analyze(_page(body + [garbled, clean]))
    assert garbled.element_type == ElementType.PARAGRAPH
    assert garbled.attributes["heading_suppressed"] == "unreliable OCR"
    assert clean.element_type == ElementType.HEADING and "heading_suppressed" not in clean.attributes


# ---------------- P1: classification ----------------

def test_unreliable_ambiguous_element_skips_llm_and_goes_to_review():
    backend = FakeBackend(GOOD)
    svc = ClassificationService(_s(llm_model="fake"), backend=backend)
    bad = ocr_el(AMBIG_TEXT, 0.3, etype=ElementType.PARAGRAPH)
    ok = ocr_el("Ref 2231 rev B", 0.9, eid="D_P001_E002", etype=ElementType.PARAGRAPH)
    results, m = svc.classify([bad, ok])
    assert backend.calls == 1  # only the reliable ambiguous element
    r = results[0]
    assert r.method == ClassificationMethod.FALLBACK and r.category == Category.AMBIGUOUS and r.needs_review
    assert "unreliable OCR (confidence 0.30 < 0.50): LLM skipped" in r.reason
    assert (m.ocr_unreliable, m.llm_skipped_unreliable_ocr, m.llm_calls, m.sent_to_review) == (1, 1, 1, 1)


def test_unreliable_rule_classified_element_is_still_reviewed():
    svc = ClassificationService(_s(), backend=None)
    results, m = svc.classify([ocr_el(CLEAR_TEXT, 0.4, etype=ElementType.PARAGRAPH)])
    r = results[0]
    assert r.method == ClassificationMethod.RULE and r.category == Category.UNSTRUCTURED
    assert r.needs_review and "unreliable OCR" in r.reason and "LLM skipped" not in r.reason
    assert m.llm_skipped_unreliable_ocr == 0 and m.sent_to_review == 1


def test_skip_llm_can_be_disabled_but_review_is_kept():
    backend = FakeBackend(GOOD)
    svc = ClassificationService(_s(llm_model="fake", ocr_unreliable_skip_llm=False), backend=backend)
    results, m = svc.classify([ocr_el(AMBIG_TEXT, 0.3, etype=ElementType.PARAGRAPH)])
    assert backend.calls == 1 and results[0].method == ClassificationMethod.LLM
    assert results[0].needs_review and m.llm_skipped_unreliable_ocr == 0


def test_reliable_elements_are_unchanged():
    backend = FakeBackend(GOOD)
    results, m = ClassificationService(_s(llm_model="fake"), backend=backend).classify(
        [ocr_el(AMBIG_TEXT, 0.95, etype=ElementType.PARAGRAPH)])
    assert backend.calls == 1 and not results[0].needs_review and m.ocr_unreliable == 0


# ---------------- P1: extraction, outputs, validation, review ----------------

def _classified(elements):
    results, _ = ClassificationService(_s(), backend=None).classify(elements)
    return {r.element_id: r for r in results}


def test_unreliable_content_is_kept_separately_in_all_outputs():
    els = [ocr_el(CLEAR_TEXT, 0.92, eid="D_P001_E001", etype=ElementType.PARAGRAPH),
           ocr_el("# 09) 9 tr _\nInvoice Number: X1", 0.2, eid="D_P001_E002", etype=ElementType.PARAGRAPH),
           ocr_el("Total: 12", 0.3, eid="D_P001_E003", etype=ElementType.KEY_VALUE)]
    results = _classified(els)
    u = extract_unstructured("D", els, results, title="T")
    s = extract_structured("D", els, results)
    assert [x["element_id"] for x in u.unreliable_ocr] == ["D_P001_E002", "D_P001_E003"]
    assert all(x["needs_review"] and x["coordinates"] for x in u.unreliable_ocr)
    assert [p["element_id"] for sec in u.sections for p in sec.paragraphs] == ["D_P001_E001"]
    assert not s.key_values and not s.raw_records and not s.tables  # unreliable never parsed as data
    md, txt = to_markdown(u), to_text(u)
    assert "## Unreliable OCR (needs review)" in md and "```text\n# 09) 9 tr _" in md
    assert "\n## 09)" not in md  # garbled text can never render as a heading
    assert "UNRELIABLE OCR (NEEDS REVIEW)" in txt and "  | # 09) 9 tr _" in txt
    assert "OCR confidence 0.20" in md and "D_P001_E002" in txt
    assert check_preservation(_page(els), s, u, set()) == []  # nothing lost


def test_markdown_fence_cannot_be_closed_by_ocr_text():
    els = [ocr_el("x ``` y\n# not a heading", 0.2, etype=ElementType.PARAGRAPH)]
    md = to_markdown(extract_unstructured("D", els, _classified(els), title="T"))
    assert "````text\nx ``` y\n# not a heading\n````" in md


def test_unreliable_page_warning_becomes_review_item():
    els = [ocr_el("h@ w", 0.2, etype=ElementType.PARAGRAPH)]
    ex = _page(els)
    ex.pages[0].warnings.append(f"{OCR_UNRELIABLE_PAGE}: mean OCR word confidence 20 < 50 over 2 words; possible "
                                "handwriting or illegible scan; 1/1 OCR element(s) marked unreliable")
    det = DocumentDetection(document_id="D", pages=[])
    issues = validate_extraction(ex, det, {}, 60)
    page_issue = next(i for i in issues if i.code == OCR_UNRELIABLE_PAGE)
    assert page_issue.severity.value == "WARNING" and "possible handwriting" in page_issue.message
    items = build_review_items(ex, _classified(els), issues)
    assert any(i.get("issue", {}).get("code") == OCR_UNRELIABLE_PAGE for i in items)
    assert any(i["reason"] == "classification_needs_review" for i in items)


def test_report_text_shows_ocr_quality_and_unreliable_section():
    report = {"document_id": "D", "filename": "x.pdf", "status": "completed_with_review", "stages": [],
              "ocr_quality": [{"page_number": 2, "mean_word_confidence": 34.2, "words": 106, "ocr_elements": 8,
                               "unreliable_elements": 7, "unreliable_page": True,
                               "warnings": ["ocr_unreliable_page: mean OCR word confidence 34 < 50"]}],
              "unstructured": {"title": None, "sections": [], "unreliable_ocr": [
                  {"element_id": "D_P002_E003", "page_number": 2, "text": "09) 9 tr _", "ocr_confidence": 0.36}]}}
    txt = report_to_text(report)
    assert "OCR quality" in txt and "possible handwriting / illegible scan" in txt
    assert "UNRELIABLE OCR (NEEDS REVIEW)" in txt and "| 09) 9 tr _" in txt and "D_P002_E003" in txt


# ---------------- end-to-end on a synthetic scan (real Tesseract, no LLM, no Redis) ----------------

@requires_tesseract
def test_clean_synthetic_scan_is_not_flagged(settings, scanned_pdf):
    r = Pipeline(settings).process_file(scanned_pdf[0], keep_artifacts=True)
    assert r.status in (ProcessingStatus.COMPLETED, ProcessingStatus.COMPLETED_WITH_REVIEW), r.error
    ex = r.artifacts["extraction"]
    assert all(p.ocr_quality and not p.ocr_quality["unreliable_page"] for p in ex.pages)
    assert not any(e.attributes.get("ocr_unreliable") for e in ex.elements)
    assert not r.artifacts["unstructured"].unreliable_ocr


@requires_tesseract
def test_forced_unreliable_scan_end_to_end(settings, scanned_pdf):
    s = settings.model_copy(update={"ocr_unreliable_element_confidence": 1.0, "ocr_unreliable_page_confidence": 100})
    r = Pipeline(s).process_file(scanned_pdf[0], keep_artifacts=True)
    assert r.status == ProcessingStatus.COMPLETED_WITH_REVIEW, r.error
    ex, u = r.artifacts["extraction"], r.artifacts["unstructured"]
    ocr_ids = [e.element_id for e in ex.elements if e.source == ExtractionSource.TESSERACT]
    assert ocr_ids and sorted(x["element_id"] for x in u.unreliable_ocr) == sorted(ocr_ids)
    assert not any(e.element_type == ElementType.HEADING for e in ex.elements)
    assert all(any(w.startswith(OCR_UNRELIABLE_PAGE) for w in p.warnings) for p in ex.pages)
    md = (s.unstructured_dir / f"{r.document_id}.md").read_text(encoding="utf-8")
    assert "## Unreliable OCR (needs review)" in md
    report = json.loads((s.reports_dir / f"{r.document_id}_report.json").read_text(encoding="utf-8"))
    assert report["ocr_quality"] and all(q["unreliable_page"] for q in report["ocr_quality"])
    validation = json.loads((s.metadata_dir / f"{r.document_id}_validation.json").read_text(encoding="utf-8"))
    assert not [i for i in validation["issues"] if i["code"] == "element_not_preserved"]
    assert report["metrics"]["classification"]["ocr_unreliable"] == len(ocr_ids)
