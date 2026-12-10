"""Optional OCR image preprocessing (numpy + Pillow only; every step is off by default).

Order, when enabled (see Settings): ruled-line removal -> median denoise -> deskew -> adaptive threshold.
Deskewing rotates the image; `unrotate_box` maps OCR word boxes back to the un-rotated image so
element coordinates keep their meaning (PDF page space).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

from src.config.settings import Settings
from src.parsing.ruling import DARK, remove_all_rule_lines

DESKEW_ANALYSIS_WIDTH = 1000  # px: skew is estimated on a downscaled copy (angle is scale-invariant)


@dataclass
class Preprocessed:
    image: np.ndarray
    steps: list[str] = field(default_factory=list)
    skew_angle: float = 0.0  # degrees the image was rotated (counter-clockwise); 0 = not rotated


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


def apply_optional_steps(gray: np.ndarray, settings: Settings, dpi: int) -> Preprocessed:
    """Run the enabled optional steps. With default settings the image is returned unchanged."""
    out = Preprocessed(image=gray)
    if settings.ocr_remove_rule_lines:
        out.image = remove_all_rule_lines(out.image, dpi)
        out.steps.append("remove_rule_lines")
    if settings.ocr_denoise:
        out.image = median_denoise(out.image, settings.ocr_denoise_kernel)
        out.steps.append(f"median_denoise_{settings.ocr_denoise_kernel}")
    if settings.ocr_deskew:
        angle = estimate_skew(out.image, settings.ocr_deskew_max_angle, settings.ocr_deskew_step)
        if abs(angle) >= settings.ocr_deskew_step / 2:
            out.image = rotate(out.image, angle)
            out.skew_angle = angle
        out.steps.append(f"deskew_{angle:+.2f}deg")
    if settings.ocr_adaptive_threshold:
        out.image = sauvola(out.image, settings.ocr_threshold_window, settings.ocr_threshold_k)
        out.steps.append(f"sauvola_w{settings.ocr_threshold_window}_k{settings.ocr_threshold_k}")
    return out
