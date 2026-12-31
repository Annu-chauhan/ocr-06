"""Stage 3/4 OCR preprocessing: orientation, NLM denoise, OpenCV thresholds, threshold fallback, box mapping,
diagnostics and backward compatibility. Synthetic images/pages only: no real documents, no Redis, no LLM."""

from __future__ import annotations

import sys

import numpy as np
import pymupdf
import pytest
from PIL import Image

from src.config.settings import Settings
from src.detection import PageDetector
from src.models.elements import ElementType, ExtractionSource
from src.parsing import image_ops
from src.parsing import ocr as ocr_mod
from src.parsing.page_parser import DocumentParser, ocr_page_quality
from src.parsing.preprocessing import Preprocessed, apply_optional_steps, map_box_to_original, rotate, sauvola
from tests.conftest import requires_tesseract
from tests.test_ocr_quality import ocr_el

LINE = "Line {i}: quarterly revenue grew in every region this year."


def _s(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


def text_image(dpi: int = 200, lines: int = 24, fontsize: float = 12) -> np.ndarray:
    """A synthetic page of printed text rendered to a uint8 grayscale array."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    for i in range(lines):
        page.insert_text((50, 60 + i * 30), LINE.format(i=i), fontsize=fontsize)
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()


def noisy(gray: np.ndarray, sigma: float = 25, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(gray.astype(np.float64) + rng.normal(0, sigma, gray.shape), 0, 255).astype(np.uint8)


# ---------------- defaults / settings ----------------

def test_new_features_are_off_by_default_and_image_unchanged():
    s = _s()
    assert not (s.ocr_orientation or s.ocr_denoise or s.ocr_adaptive_threshold or s.ocr_threshold_fallback)
    assert s.ocr_denoise_method == "median" and s.ocr_threshold_method == "sauvola"
    gray = text_image(dpi=72)
    out = apply_optional_steps(gray, s, 300)
    assert out.image is gray and out.steps == [] and out.timings_ms == {}
    assert out.orientation == 0 and out.orientation_info is None and out.threshold_fallback is None
    assert image_ops.opencv_settings_enabled(s) == []


def test_default_import_does_not_load_opencv():
    import subprocess
    code = "import sys, src.parsing.ocr, src.parsing.page_parser; print('cv2' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_selected_but_disabled_methods_change_nothing():
    """Choosing a method without switching its feature on must not alter the image."""
    gray = text_image(dpi=72)
    s = _s(ocr_denoise_method="nlm", ocr_threshold_method="otsu", ocr_threshold_fallback=True)
    out = apply_optional_steps(gray, s, 300)
    assert out.image is gray and out.steps == []
    assert image_ops.opencv_settings_enabled(s) == []  # nothing enabled -> OpenCV not required


def test_missing_opencv_fails_at_startup_only_when_needed(monkeypatch):
    def no_cv2():
        raise image_ops.OpenCVUnavailableError("opencv-python-headless is required")
    monkeypatch.setattr(image_ops, "_cv2", no_cv2)
    ocr_mod.OCRParser(_s())  # defaults: fine without OpenCV
    ocr_mod.OCRParser(_s(ocr_denoise=True))  # median: fine without OpenCV
    ocr_mod.OCRParser(_s(ocr_adaptive_threshold=True))  # sauvola: fine without OpenCV
    with pytest.raises(image_ops.OpenCVUnavailableError, match="PDFI_OCR_DENOISE_METHOD=nlm"):
        ocr_mod.OCRParser(_s(ocr_denoise=True, ocr_denoise_method="nlm"))
    with pytest.raises(image_ops.OpenCVUnavailableError, match="PDFI_OCR_THRESHOLD_METHOD=otsu"):
        ocr_mod.OCRParser(_s(ocr_adaptive_threshold=True, ocr_threshold_method="otsu"))


def test_invalid_window_settings_rejected():
    from pydantic import ValidationError
    for kw in ({"ocr_nlm_search_window": 10}, {"ocr_nlm_template_window": 4}, {"ocr_threshold_method": "x"},
               {"ocr_denoise_method": "gaussian"}, {"ocr_orientation_max_side": 100}):
        with pytest.raises(ValidationError):
            _s(**kw)


# ---------------- grayscale ----------------

@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA", "1"])
def test_preprocess_converts_any_mode_to_grayscale(mode):
    img = Image.fromarray(text_image(dpi=72)).convert(mode)
    out = ocr_mod.preprocess(img)
    assert out.mode == "L" and out.size == img.size
    assert np.asarray(out).min() < 100 and np.asarray(out).max() > 200  # text and background survive


def test_render_page_is_grayscale_at_requested_dpi():
    page = pymupdf.open().new_page(width=595, height=842)
    for dpi in (150, 300):
        img = ocr_mod.render_page(page, dpi)
        assert img.mode == "L"
        assert abs(img.width - 595 * dpi / 72) <= 1 and abs(img.height - 842 * dpi / 72) <= 1  # PyMuPDF rounding


# ---------------- noise removal ----------------

def test_nlm_reduces_noise_and_keeps_thin_strokes():
    clean = np.full((200, 300), 230, np.uint8)
    clean[100, 20:280] = 20  # a 1-px horizontal stroke
    clean[20:180, 150] = 20  # a 1-px vertical stroke
    dirty = noisy(clean, 10)  # h should match the noise level: h=10 for sigma~10 (sigma~20 needs h~15-20)
    out = image_ops.nlm_denoise(dirty, h=10, template_window=7, search_window=11)
    assert out.shape == dirty.shape and out.dtype == np.uint8
    bg = (slice(150, 190), slice(20, 120))
    assert out[bg].std() < dirty[bg].std() / 2  # background noise reduced
    assert out[100, 30:270].mean() < 120 and out[30:170, 150].mean() < 120  # thin strokes still dark


def test_median_denoise_is_unchanged_and_selectable():
    from src.parsing.preprocessing import median_denoise
    gray = noisy(text_image(dpi=72))
    out = apply_optional_steps(gray, _s(ocr_denoise=True), 300)
    assert out.steps == ["median_denoise_3"] and np.array_equal(out.image, median_denoise(gray, 3))
    nlm = apply_optional_steps(gray, _s(ocr_denoise=True, ocr_denoise_method="nlm"), 300)
    assert nlm.steps == ["nlm_denoise_h10_t7_s11"] and "denoise" in nlm.timings_ms


# ---------------- deskew + orientation ----------------

def test_deskew_still_recovers_small_rotation():
    gray = text_image(dpi=100)
    skewed = rotate(gray, 3.0)
    out = apply_optional_steps(skewed, _s(ocr_deskew=True), 100)
    assert out.skew_angle == pytest.approx(-3.0, abs=0.5) and out.steps[0].startswith("deskew_")


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_orient_is_lossless_and_inverts(rot):
    gray = text_image(dpi=72)
    turned = image_ops.orient(gray, (360 - rot) % 360)  # page scanned rotated by `rot` clockwise ... undo it
    back = image_ops.orient(turned, rot)
    assert np.array_equal(back, gray)
    if rot in (90, 270):
        assert turned.shape == gray.shape[::-1]


@pytest.mark.parametrize("rot", [90, 180, 270])
def test_unorient_box_maps_back_exactly(rot):
    img = np.zeros((60, 100), np.uint8)
    img[10:25, 30:70] = 255  # box: left 30, top 10, width 40, height 15
    turned = image_ops.orient(img, rot)
    ys, xs = np.nonzero(turned)
    box = (xs.min(), ys.min(), xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min())
    mapped = image_ops.unorient_box(*box, rot, (turned.shape[1], turned.shape[0]))
    assert mapped == pytest.approx((30, 10, 40, 15))


def test_map_box_to_original_undoes_deskew_then_orientation():
    prep = Preprocessed(image=np.zeros((100, 60), np.uint8), orientation=90, oriented_size=(60, 100))
    assert map_box_to_original(5, 30, 20, 10, prep) == pytest.approx(image_ops.unorient_box(5, 30, 20, 10, 90, (60, 100)))
    plain = Preprocessed(image=np.zeros((10, 10), np.uint8))
    assert map_box_to_original(1, 2, 3, 4, plain) == (1, 2, 3, 4)


@requires_tesseract
@pytest.mark.parametrize("rot", [90, 180, 270])
def test_orientation_detected_and_corrected(rot):
    ocr_mod.OCRParser(_s())  # sets the Tesseract binary path
    upright = text_image(dpi=200)
    scanned = image_ops.orient(upright, 360 - rot)  # the page as a scanner might deliver it
    o = image_ops.detect_orientation(scanned, min_confidence=3.0, max_side=2000)
    assert o.status == "applied" and o.rotate == rot and o.confidence >= 3.0
    assert np.array_equal(image_ops.orient(scanned, o.rotate), upright)


@requires_tesseract
def test_upright_page_is_not_transformed():
    ocr_mod.OCRParser(_s())
    gray = text_image(dpi=200)
    out = apply_optional_steps(gray, _s(ocr_orientation=True), 200)
    assert out.orientation == 0 and out.image is gray
    assert out.orientation_info["status"] == "upright" and out.steps == ["orientation_upright"]


@requires_tesseract
def test_orientation_on_blank_and_low_confidence_pages_leaves_image():
    ocr_mod.OCRParser(_s())
    blank = np.full((800, 600), 255, np.uint8)
    o = image_ops.detect_orientation(blank, 3.0, 2000)
    assert o.rotate == 0 and o.status in ("too_little_text", "osd_error")
    turned = image_ops.orient(text_image(dpi=200), 270)
    strict = image_ops.detect_orientation(turned, min_confidence=1000, max_side=2000)
    assert strict.rotate == 0 and strict.status == "low_confidence" and strict.detected == 90
    assert image_ops.detect_orientation(np.zeros((0, 0), np.uint8), 3.0, 2000).status == "too_little_text"


# ---------------- thresholding + fallback ----------------

@pytest.mark.parametrize("method", ["adaptive_gaussian", "adaptive_mean", "otsu"])
def test_opencv_thresholds_are_binary_and_keep_text(method):
    gray = noisy(text_image(dpi=150), 10)
    out = image_ops.cv_threshold(gray, method, window=41, c=10)
    assert out.shape == gray.shape and set(np.unique(out)) <= {0, 255}
    dark_in_gray = gray < 100
    assert (out[dark_in_gray] == 0).mean() > 0.9  # text pixels stay black
    assert (out == 0).mean() < 0.2  # background stays white


def test_sauvola_path_is_unchanged_when_fallback_is_off():
    gray = text_image(dpi=72)
    out = apply_optional_steps(gray, _s(ocr_adaptive_threshold=True), 300)
    assert out.steps == ["sauvola_w41_k0.2"] and np.array_equal(out.image, sauvola(gray, 41, 0.2))
    assert out.threshold_fallback is None


def test_threshold_damage_detects_flood_erasure_and_accepts_good_result():
    gray = text_image(dpi=150)
    good = image_ops.cv_threshold(gray, "otsu", 41, 10)
    assert image_ops.threshold_damage(gray, good) is None
    assert "flooded" in image_ops.threshold_damage(gray, np.zeros_like(gray))
    assert "erased" in image_ops.threshold_damage(gray, np.full_like(gray, 255))
    speckled = good.copy()
    rng = np.random.default_rng(3)
    ys, xs = rng.integers(0, gray.shape[0], 3000), rng.integers(0, gray.shape[1], 3000)
    speckled[ys, xs] = 0
    assert "speckle" in image_ops.threshold_damage(gray, speckled)


def test_fallback_keeps_grayscale_when_threshold_damages_the_page():
    gray = text_image(dpi=150)
    # adaptive mean with a large negative constant turns most of the background black
    bad = _s(ocr_adaptive_threshold=True, ocr_threshold_method="adaptive_mean", ocr_threshold_c=-40,
             ocr_threshold_fallback=True)
    out = apply_optional_steps(gray, bad, 150)
    assert out.image is gray and out.threshold_fallback and out.steps[-1] == "threshold_fallback_grayscale"
    without = apply_optional_steps(gray, bad.model_copy(update={"ocr_threshold_fallback": False}), 150)
    assert without.threshold_fallback is None and (without.image == 0).mean() > 0.5  # damage kept when off


def test_fallback_keeps_a_good_threshold():
    gray = text_image(dpi=150)
    s = _s(ocr_adaptive_threshold=True, ocr_threshold_method="otsu", ocr_threshold_fallback=True)
    out = apply_optional_steps(gray, s, 150)
    assert out.threshold_fallback is None and out.steps == ["otsu"] and set(np.unique(out.image)) <= {0, 255}


# ---------------- empty / invalid / resolutions ----------------

def test_empty_and_tiny_images_do_not_crash():
    empty = np.zeros((0, 0), np.uint8)
    assert image_ops.ink_stats(empty.astype(bool)) == image_ops.InkStats(0.0, 0, 0)
    assert image_ops.threshold_damage(empty, empty) is None
    assert image_ops.threshold_damage(np.zeros((5, 5), np.uint8), np.zeros((4, 4), np.uint8)) is None
    tiny = np.full((1, 1), 200, np.uint8)
    assert image_ops.cv_threshold(tiny, "otsu", 3, 0).shape == (1, 1)
    flat = np.full((50, 50), 255, np.uint8)  # all white: no reference ink, nothing to judge
    assert image_ops.threshold_damage(flat, flat) is None
    with pytest.raises(ValueError):
        image_ops.cv_threshold(tiny, "bogus", 3, 0)
    with pytest.raises(ValueError):
        image_ops.unorient_box(0, 0, 1, 1, 45, (10, 10))


@pytest.mark.parametrize("dpi", [150, 300, 400])
def test_all_steps_work_at_different_resolutions(dpi):
    clip = pymupdf.Rect(40, 40, 300, 200)  # a region keeps the test fast at 400 DPI
    page = pymupdf.open().new_page(width=595, height=842)
    for i in range(4):
        page.insert_text((50, 60 + i * 30), LINE.format(i=i), fontsize=12)
    gray = np.asarray(ocr_mod.preprocess(ocr_mod.render_page(page, dpi, clip)))
    s = _s(ocr_denoise=True, ocr_denoise_method="nlm", ocr_deskew=True, ocr_adaptive_threshold=True,
           ocr_threshold_method="adaptive_gaussian", ocr_threshold_fallback=True)
    out = apply_optional_steps(gray, s, dpi)
    assert out.image.shape == gray.shape and out.image.dtype == np.uint8
    assert [k for k in out.timings_ms] == ["denoise", "deskew", "threshold", "threshold_check"]


# ---------------- confidence ----------------

def _tess_data(words):
    data = {k: [] for k in ("text", "conf", "left", "top", "width", "height", "block_num", "par_num", "line_num")}
    for text, conf, x in words:
        for k, v in zip(data, (text, conf, x, 100, 60, 30, 1, 1, 1), strict=True):
            data[k].append(v)
    return data


def test_word_confidence_ignores_minus_one_and_empty_words(monkeypatch):
    data = _tess_data([("Revenue", 90, 100), ("", -1, 0), ("grew", 80, 200), ("  ", 95, 300), ("x", -1, 400)])
    p = ocr_mod.OCRParser(_s())
    p.available = True
    monkeypatch.setattr(p, "_run_tesseract", lambda img: data)
    stats: list[dict] = []
    els = p.parse_region(pymupdf.open().new_page(), "D", stats=stats)
    assert len(els) == 1 and els[0].content == "Revenue grew"
    assert els[0].attributes["ocr_mean_confidence"] == 85.0 and els[0].attributes["ocr_word_count"] == 2
    assert els[0].confidence == 0.85
    assert stats[0]["words"] == 2 and stats[0]["psm"] == 3 and stats[0]["preprocessing"] == []
    for key in ("ocr_orientation", "ocr_threshold_fallback", "ocr_preprocessing"):  # defaults: no new attributes
        assert key not in els[0].attributes


def test_page_confidence_is_word_weighted_and_diagnostics_are_additive():
    els = [ocr_el("a " * 10, 0.9, words=10), ocr_el("b " * 30, 0.5, eid="D_P001_E002", words=30)]
    base = ocr_page_quality(els, 50)
    assert base["mean_word_confidence"] == pytest.approx(60.0) and base["words"] == 40
    assert set(base) == {"mean_word_confidence", "words", "ocr_elements", "unreliable_elements", "unreliable_page"}
    regions = [{"psm": 3, "dpi": 300, "preprocessing": ["otsu"], "preprocess_ms": 20.0, "ocr_ms": 1500.0, "words": 40}]
    q = ocr_page_quality(els, 50, regions)
    assert {k: q[k] for k in base} == base  # existing keys keep their values
    assert q["psm"] == [3] and q["dpi"] == [300] and q["preprocessing"] == ["otsu"]
    assert q["ocr_seconds"] == 1.5 and q["preprocess_seconds"] == 0.02 and q["ocr_passes"] == 1


# ---------------- pipeline integration ----------------

ALL_ON = dict(ocr_orientation=True, ocr_denoise=True, ocr_denoise_method="nlm", ocr_deskew=True,
              ocr_adaptive_threshold=True, ocr_threshold_method="otsu", ocr_threshold_fallback=True)


def test_digital_pages_bypass_ocr_preprocessing(digital_pdf, monkeypatch):
    calls = []
    monkeypatch.setattr(ocr_mod.OCRParser, "parse_region", lambda *a, **k: calls.append(1) or [])
    monkeypatch.setattr("src.parsing.preprocessing.apply_optional_steps", lambda *a, **k: calls.append(2))
    s = _s(**ALL_ON)
    path = digital_pdf[0]
    with pymupdf.open(path) as doc:
        detection = PageDetector(s).detect(doc, "D")
    assert {p.page_type.value for p in detection.pages} == {"DIGITAL"}
    extraction = DocumentParser(s).parse(path, detection)
    assert calls == [] and extraction.pages[0].ocr_quality is None
    assert all(e.source != ExtractionSource.TESSERACT for p in extraction.pages for e in p.elements)


@requires_tesseract
def test_scanned_page_defaults_match_explicit_defaults_and_report_diagnostics(scanned_pdf):
    """Backward compatibility: default output equals output with every new option merely selected but disabled."""
    path = scanned_pdf[0]

    def run(s):
        with pymupdf.open(path) as doc:
            detection = PageDetector(s).detect(doc, "D")
        return DocumentParser(s).parse(path, detection)

    default = run(_s())
    selected = run(_s(ocr_denoise_method="nlm", ocr_threshold_method="otsu", ocr_threshold_fallback=True,
                      ocr_nlm_h=20, ocr_orientation_min_confidence=9))

    def sig(ex):
        return [(e.element_type, e.content, e.confidence, e.coordinates, sorted(e.attributes))
                for p in ex.pages for e in p.elements]
    assert sig(default) == sig(selected)
    q = default.pages[0].ocr_quality
    assert q["psm"] == [3] and q["dpi"] == [300] and q["preprocessing"] == [] and q["ocr_seconds"] > 0
    assert all("ocr_orientation" not in e.attributes for p in default.pages for e in p.elements)


@requires_tesseract
def test_rotated_scanned_page_is_read_upright_with_boxes_in_page_space(tmp_path):
    """A page whose scan is rotated 90 degrees: with orientation on, text is read and boxes stay on the page."""
    upright = text_image(dpi=200, lines=12)
    img = image_ops.orient(upright, 270)  # scanner delivered it turned 90 degrees counter-clockwise
    import io
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=842, height=595)  # landscape page carrying the sideways scan
    page.insert_image(page.rect, stream=buf.getvalue())
    path = tmp_path / "rotated.pdf"
    doc.save(path)

    def text_of(s):
        with pymupdf.open(path) as d:
            detection = PageDetector(s).detect(d, "D")
        ex = DocumentParser(s).parse(path, detection)
        return ex, " ".join(e.content for e in ex.pages[0].elements if e.element_type != ElementType.IMAGE)

    _, before = text_of(_s())
    after_ex, after = text_of(_s(ocr_orientation=True))
    assert "quarterly revenue" in after and after.count("Line") >= 10
    assert after.count("quarterly") > before.count("quarterly")
    els = [e for e in after_ex.pages[0].elements if e.source == ExtractionSource.TESSERACT]
    # The upright text occupies x 50..~420, y 40..~400 (pt) of a portrait page; turned 90 degrees
    # counter-clockwise onto the landscape page it sits at X = y (40..400) and Y = 595 - x (~175..545).
    # Unmapped boxes (upright frame) would start near Y = 40, so this checks the mapping back to page space.
    assert els
    assert min(e.coordinates.y0 for e in els) > 150 and max(e.coordinates.y1 for e in els) < 560
    assert min(e.coordinates.x0 for e in els) > 20 and max(e.coordinates.x1 for e in els) < 420
    q = after_ex.pages[0].ocr_quality
    assert q["orientation"][0]["status"] == "applied" and q["orientation"][0]["applied"] == 90
    assert els[0].attributes["ocr_orientation"]["applied"] == 90
