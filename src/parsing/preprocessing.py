"""Optional OCR image preprocessing (every step is off by default).

Order, when enabled (see Settings): ruled-line removal -> orientation (90/180/270) -> denoise (median or
Non-Local Means) -> deskew -> threshold (Sauvola, adaptive Gaussian/Mean or Otsu) -> optional fallback to
the grayscale image when the threshold looks damaging. Median, deskew and Sauvola use numpy + Pillow; the
OpenCV methods live in src/parsing/image_ops.py and are loaded only when enabled.
Orientation and deskew rotate the image; `map_box_to_original` maps OCR word boxes back to the original
image so element coordinates keep their meaning (PDF page space).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

from src.config.settings import Settings
from src.parsing import image_ops
from src.parsing.ruling import DARK, remove_all_rule_lines

DESKEW_ANALYSIS_WIDTH = 1000  # px: skew is estimated on a downscaled copy (angle is scale-invariant)


@dataclass
class Preprocessed:
    image: np.ndarray
    steps: list[str] = field(default_factory=list)
    skew_angle: float = 0.0  # degrees the image was rotated (counter-clockwise); 0 = not rotated
    orientation: int = 0  # degrees CLOCKWISE applied to make text upright (0/90/180/270); 0 = not rotated
    oriented_size: tuple[int, int] | None = None  # (width, height) after orientation, for box mapping
    orientation_info: dict | None = None  # OSD result when orientation detection ran (applied or not)
    threshold_fallback: str | None = None  # why the threshold was rejected (grayscale kept); None otherwise
    timings_ms: dict[str, float] = field(default_factory=dict)  # per enabled step


def tesseract_config(settings: Settings) -> str:
    """Tesseract CLI config. With default settings this is exactly '--psm 3' (the original behaviour)."""
    parts = [f"--psm {settings.ocr_psm}"]
    if settings.ocr_oem is not None:
        parts.append(f"--oem {settings.ocr_oem}")
    if settings.ocr_extra_config.strip():
        parts.append(settings.ocr_extra_config.strip())
    return " ".join(parts)


def native_image_dpi(page: pymupdf.Page, region: pymupdf.Rect) -> float | None:
    """Effective resolution of the embedded image that covers most of `region` (None if no image)."""
    best: tuple[float, float] | None = None  # (covered area, dpi)
    for img in page.get_images(full=True):
        xref, width_px, height_px = img[0], img[2], img[3]
        for rect in page.get_image_rects(xref):
            covered = (rect & region).get_area() if rect.intersects(region) else 0.0
            if covered <= 0 or rect.width <= 0 or rect.height <= 0:
                continue
            dpi = min(width_px / (rect.width / 72), height_px / (rect.height / 72))
            if best is None or covered > best[0]:
                best = (covered, dpi)
    return best[1] if best else None


def choose_dpi(settings: Settings, page: pymupdf.Page, region: pymupdf.Rect) -> int:
    """`ocr_dpi`, or (adaptive) the native image resolution clamped to [ocr_min_dpi, ocr_max_dpi]."""
    if not settings.ocr_adaptive_dpi:
        return settings.ocr_dpi
    native = native_image_dpi(page, region)
    if native is None:
        return settings.ocr_dpi
    return int(round(min(settings.ocr_max_dpi, max(settings.ocr_min_dpi, native))))


def median_denoise(gray: np.ndarray, kernel: int) -> np.ndarray:
    return np.asarray(Image.fromarray(gray).filter(ImageFilter.MedianFilter(kernel)))


def sauvola(gray: np.ndarray, window: int, k: float) -> np.ndarray:
    """Sauvola adaptive binarisation (dynamic range 128) using integral images."""
    a = gray.astype(np.float64)
    pad = window // 2
    p = np.pad(a, pad, mode="reflect")
    ii = np.pad(p, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    ii2 = np.pad(p * p, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    h, w = a.shape

    def box(t: np.ndarray) -> np.ndarray:
        return t[window:window + h, window:window + w] - t[:h, window:window + w] - t[window:window + h, :w] + t[:h, :w]

    n = window * window
    mean = box(ii) / n
    std = np.sqrt(np.maximum(box(ii2) / n - mean * mean, 0))
    return np.where(a > mean * (1 + k * (std / 128 - 1)), 255, 0).astype(np.uint8)


def estimate_skew(gray: np.ndarray, max_angle: float, step: float) -> float:
    """Angle (degrees, counter-clockwise) that makes text lines most horizontal (projection profile)."""
    img = Image.fromarray(gray)
    if img.width > DESKEW_ANALYSIS_WIDTH:
        img = img.resize((DESKEW_ANALYSIS_WIDTH, max(1, round(img.height * DESKEW_ANALYSIS_WIDTH / img.width))))
    ink = Image.fromarray(np.where(np.asarray(img) < DARK, 255, 0).astype(np.uint8))
    best_angle, best_score = 0.0, -1.0
    n = int(round(max_angle / step))
    for i in range(-n, n + 1):
        angle = i * step
        rows = np.asarray(ink.rotate(angle, resample=Image.NEAREST, fillcolor=0)).sum(axis=1, dtype=np.float64)
        score = float(np.sum(np.diff(rows) ** 2))
        if score > best_score:
            best_angle, best_score = angle, score
    return best_angle


def rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    """Rotate counter-clockwise about the image centre, same size, white fill."""
    return np.asarray(Image.fromarray(gray).rotate(angle, resample=Image.BICUBIC, fillcolor=255))


def unrotate_box(left: float, top: float, width: float, height: float, angle: float,
                 size: tuple[int, int]) -> tuple[float, float, float, float]:
    """Map a box found in an image rotated by `angle` (counter-clockwise, about the centre) back to the
    original image: the axis-aligned box around the 4 mapped corners, as (left, top, width, height)."""
    w, h = size
    cx, cy = w / 2, h / 2
    t = math.radians(angle)
    cos_t, sin_t = math.cos(t), math.sin(t)
    xs, ys = [], []
    for x, y in ((left, top), (left + width, top), (left, top + height), (left + width, top + height)):
        dx, dy = x - cx, y - cy
        xs.append(cx + dx * cos_t - dy * sin_t)
        ys.append(cy + dx * sin_t + dy * cos_t)
    x0, y0 = max(0.0, min(xs)), max(0.0, min(ys))
    x1, y1 = min(float(w), max(xs)), min(float(h), max(ys))
    return x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)


def map_box_to_original(left: float, top: float, width: float, height: float,
                        prep: Preprocessed) -> tuple[float, float, float, float]:
    """Box in the final preprocessed image -> box in the image before orientation/deskew (undo in reverse)."""
    if prep.skew_angle:
        size = (prep.image.shape[1], prep.image.shape[0])
        left, top, width, height = unrotate_box(left, top, width, height, prep.skew_angle, size)
    if prep.orientation and prep.oriented_size:
        left, top, width, height = image_ops.unorient_box(left, top, width, height, prep.orientation,
                                                          prep.oriented_size)
    return left, top, width, height


def apply_optional_steps(gray: np.ndarray, settings: Settings, dpi: int) -> Preprocessed:
    """Run the enabled optional steps. With default settings the image is returned unchanged."""
    out = Preprocessed(image=gray)

    def timed(name: str, t0: float) -> None:
        out.timings_ms[name] = round((time.perf_counter() - t0) * 1000, 1)

    if settings.ocr_remove_rule_lines:
        t0 = time.perf_counter()
        out.image = remove_all_rule_lines(out.image, dpi)
        out.steps.append("remove_rule_lines")
        timed("remove_rule_lines", t0)
    if settings.ocr_orientation:
        t0 = time.perf_counter()
        o = image_ops.detect_orientation(out.image, settings.ocr_orientation_min_confidence,
                                         settings.ocr_orientation_max_side)
        out.orientation_info = {"status": o.status, "detected": o.detected, "confidence": o.confidence,
                                "applied": o.rotate}
        if o.rotate:
            out.image = image_ops.orient(out.image, o.rotate)
            out.orientation = o.rotate
            out.oriented_size = (out.image.shape[1], out.image.shape[0])
        out.steps.append(f"orientation_{o.rotate}cw" if o.rotate else f"orientation_{o.status}")
        timed("orientation", t0)
    if settings.ocr_denoise:
        t0 = time.perf_counter()
        if settings.ocr_denoise_method == "nlm":
            out.image = image_ops.nlm_denoise(out.image, settings.ocr_nlm_h, settings.ocr_nlm_template_window,
                                              settings.ocr_nlm_search_window)
            out.steps.append(f"nlm_denoise_h{settings.ocr_nlm_h:g}_t{settings.ocr_nlm_template_window}"
                             f"_s{settings.ocr_nlm_search_window}")
        else:
            out.image = median_denoise(out.image, settings.ocr_denoise_kernel)
            out.steps.append(f"median_denoise_{settings.ocr_denoise_kernel}")
        timed("denoise", t0)
    if settings.ocr_deskew:
        t0 = time.perf_counter()
        angle = estimate_skew(out.image, settings.ocr_deskew_max_angle, settings.ocr_deskew_step)
        if abs(angle) >= settings.ocr_deskew_step / 2:
            out.image = rotate(out.image, angle)
            out.skew_angle = angle
        out.steps.append(f"deskew_{angle:+.2f}deg")
        timed("deskew", t0)
    if settings.ocr_adaptive_threshold:
        t0 = time.perf_counter()
        before = out.image
        method = settings.ocr_threshold_method
        if method == "sauvola":
            out.image = sauvola(out.image, settings.ocr_threshold_window, settings.ocr_threshold_k)
            out.steps.append(f"sauvola_w{settings.ocr_threshold_window}_k{settings.ocr_threshold_k}")
        else:
            out.image = image_ops.cv_threshold(out.image, method, settings.ocr_threshold_window,
                                               settings.ocr_threshold_c)
            out.steps.append("otsu" if method == "otsu"
                             else f"{method}_w{settings.ocr_threshold_window}_c{settings.ocr_threshold_c:g}")
        timed("threshold", t0)
        if settings.ocr_threshold_fallback:
            t0 = time.perf_counter()
            reason = image_ops.threshold_damage(before, out.image)
            if reason:
                out.image = before
                out.threshold_fallback = reason
                out.steps.append("threshold_fallback_grayscale")
            timed("threshold_check", t0)
    return out
