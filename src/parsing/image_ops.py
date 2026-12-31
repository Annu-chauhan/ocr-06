"""Optional OCR image operations: OpenCV denoise/threshold, threshold-damage check, page orientation.

Everything here is used only when the matching setting is enabled (all off by default). OpenCV
(opencv-python-headless, CPU-only) is imported lazily, so the default pipeline never loads it.
Orientation uses Tesseract's OSD ('osd' traineddata) and numpy rotation, not OpenCV.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytesseract
from PIL import Image

from src.config.settings import Settings

logger = logging.getLogger(__name__)

OPENCV_THRESHOLDS = ("adaptive_gaussian", "adaptive_mean", "otsu")

# Threshold-damage rules (binarised image vs. the grayscale it came from; no OCR involved).
FLOOD_INK_RATIO = 0.5  # more than half the page dark: the background was turned black
ERASED_INK_SHARE = 0.3  # less than 30% of the grayscale's ink survived: strokes were erased
FRAGMENT_FACTOR = 3.0  # >3x as many dark blobs larger than speckles: characters broke apart
SPECKLE_FACTOR = 5.0  # >5x as many 1-4 px blobs (and at least SPECKLE_MIN): noise became "ink"
SPECKLE_MIN = 50
SPECKLE_MAX_AREA = 4  # px
MIN_REFERENCE_COMPONENTS = 20  # fragmentation is only judged on pages with some text


class OpenCVUnavailableError(RuntimeError):
    pass


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - exercised via requires_opencv()/check_opencv()
        raise OpenCVUnavailableError(
            "opencv-python-headless is required for the enabled OCR preprocessing "
            "(pip install -r requirements.txt)") from exc
    return cv2


def opencv_settings_enabled(settings: Settings) -> list[str]:
    """Names of enabled settings that need OpenCV (empty with default settings)."""
    needed = []
    if settings.ocr_denoise and settings.ocr_denoise_method == "nlm":
        needed.append("PDFI_OCR_DENOISE_METHOD=nlm")
    if settings.ocr_adaptive_threshold and settings.ocr_threshold_method in OPENCV_THRESHOLDS:
        needed.append(f"PDFI_OCR_THRESHOLD_METHOD={settings.ocr_threshold_method}")
    if settings.ocr_adaptive_threshold and settings.ocr_threshold_fallback:
        needed.append("PDFI_OCR_THRESHOLD_FALLBACK=true")
    return needed


def check_opencv(settings: Settings) -> None:
    """Fail at startup (not mid-document) when an enabled setting needs OpenCV and it is missing."""
    needed = opencv_settings_enabled(settings)
    if needed:
        try:
            _cv2()
        except OpenCVUnavailableError as exc:
            raise OpenCVUnavailableError(f"{exc}; enabled: {', '.join(needed)}") from exc


# ---------------- denoise / threshold ----------------

def nlm_denoise(gray: np.ndarray, h: float, template_window: int, search_window: int) -> np.ndarray:
    """OpenCV fast Non-Local Means on a uint8 grayscale image (same shape)."""
    return _cv2().fastNlMeansDenoising(np.ascontiguousarray(gray, dtype=np.uint8), None, h=float(h),
                                       templateWindowSize=int(template_window), searchWindowSize=int(search_window))


def cv_threshold(gray: np.ndarray, method: str, window: int, c: float) -> np.ndarray:
    """Binarise (0/255 uint8) with an OpenCV method: adaptive_gaussian, adaptive_mean or otsu."""
    cv2 = _cv2()
    g = np.ascontiguousarray(gray, dtype=np.uint8)
    if method == "otsu":
        return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if method in ("adaptive_gaussian", "adaptive_mean"):
        kind = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method == "adaptive_gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C
        return cv2.adaptiveThreshold(g, 255, kind, cv2.THRESH_BINARY, int(window), float(c))
    raise ValueError(f"unknown OpenCV threshold method: {method}")


# ---------------- threshold damage check ----------------

@dataclass(frozen=True)
class InkStats:
    ink_ratio: float  # share of dark pixels
    components: int  # 8-connected dark blobs
    speckles: int  # blobs of 1..SPECKLE_MAX_AREA px


def ink_stats(dark: np.ndarray) -> InkStats:
    """Statistics of a boolean 'dark pixel' mask."""
    if dark.size == 0:
        return InkStats(0.0, 0, 0)
    cv2 = _cv2()
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    return InkStats(float(dark.mean()), int(n - 1), int(np.count_nonzero(areas <= SPECKLE_MAX_AREA)))


def threshold_damage(gray: np.ndarray, binary: np.ndarray) -> str | None:
    """Why the binarised image looks damaged compared with its grayscale source, or None if it looks fine.

    The grayscale reference ink is the pixels darker than the grayscale's own Otsu threshold. Judged from the
    images only; OCR confidence is never used."""
    if gray.size == 0 or binary.size == 0 or gray.shape != binary.shape:
        return None
    cv2 = _cv2()
    g = np.ascontiguousarray(gray, dtype=np.uint8)
    otsu_level, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ref = ink_stats(g <= otsu_level) if g.max() != g.min() else InkStats(0.0, 0, 0)
    out = ink_stats(binary < 128)
    if out.ink_ratio > FLOOD_INK_RATIO:
        return f"background flooded ({out.ink_ratio:.0%} of pixels dark)"
    if ref.ink_ratio > 0 and out.ink_ratio < ERASED_INK_SHARE * ref.ink_ratio:
        return f"strokes erased ({out.ink_ratio:.2%} ink vs {ref.ink_ratio:.2%} in grayscale)"
    ref_blobs, out_blobs = ref.components - ref.speckles, out.components - out.speckles  # speckles judged below
    if ref_blobs >= MIN_REFERENCE_COMPONENTS and out_blobs > FRAGMENT_FACTOR * ref_blobs:
        return f"characters fragmented ({out_blobs} vs {ref_blobs} blobs)"
    if out.speckles >= SPECKLE_MIN and out.speckles > SPECKLE_FACTOR * max(1, ref.speckles):
        return f"speckle noise ({out.speckles} vs {ref.speckles} tiny blobs)"
    return None


# ---------------- orientation (90/180/270) ----------------

@dataclass(frozen=True)
class Orientation:
    rotate: int  # degrees CLOCKWISE applied to make the text upright (0 = left as is)
    detected: int | None  # Tesseract OSD's answer, even when not applied
    confidence: float | None
    status: str  # applied | upright | low_confidence | too_little_text | osd_error


def detect_orientation(gray: np.ndarray, min_confidence: float, max_side: int) -> Orientation:
    """Tesseract OSD on a copy scaled to <= max_side px. Tesseract's 'rotate' is the clockwise rotation that
    makes the text upright (verified for 0/90/180/270). Rotates only above `min_confidence`; on any failure the
    page is left as it is."""
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return Orientation(0, None, None, "too_little_text")
    img = Image.fromarray(np.ascontiguousarray(gray, dtype=np.uint8))
    f = min(1.0, max_side / max(h, w))
    if f < 1.0:
        img = img.resize((max(1, round(w * f)), max(1, round(h * f))), Image.BILINEAR)
    try:
        osd = pytesseract.image_to_osd(img, config="--psm 0", output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractError as exc:
        status = "too_little_text" if "too few characters" in str(exc).lower() else "osd_error"
        if status == "osd_error":
            logger.warning("orientation detection failed: %s", str(exc).strip().splitlines()[-1][:200])
        return Orientation(0, None, None, status)
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        logger.warning("orientation detection failed: %s", exc)
        return Orientation(0, None, None, "osd_error")
    detected = int(osd.get("rotate", 0)) % 360
    conf = float(osd.get("orientation_conf", 0.0))
    if detected not in (0, 90, 180, 270):
        return Orientation(0, detected, conf, "osd_error")
    if detected == 0:
        return Orientation(0, 0, conf, "upright")
    if conf < min_confidence:
        return Orientation(0, detected, conf, "low_confidence")
    return Orientation(detected, detected, conf, "applied")


def orient(gray: np.ndarray, rotate: int) -> np.ndarray:
    """Rotate by a multiple of 90 degrees CLOCKWISE (lossless; canvas swaps for 90/270)."""
    if rotate % 360 == 0:
        return gray
    return np.ascontiguousarray(np.rot90(gray, -(rotate % 360) // 90))


def unorient_box(left: float, top: float, width: float, height: float, rotate: int,
                 oriented_size: tuple[int, int]) -> tuple[float, float, float, float]:
    """Map a box found in the image rotated `rotate` degrees clockwise back to the original image.
    `oriented_size` is (width, height) of the rotated image."""
    ow, oh = oriented_size
    r = rotate % 360
    if r == 0:
        return left, top, width, height
    if r == 90:  # original x = oriented y, original y = W' - oriented x
        return top, ow - (left + width), height, width
    if r == 180:
        return ow - (left + width), oh - (top + height), width, height
    if r == 270:  # original x = H' - oriented y, original y = oriented x
        return oh - (top + height), left, height, width
    raise ValueError(f"rotation must be a multiple of 90 degrees, got {rotate}")
