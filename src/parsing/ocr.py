"""Scanned page parser: rasterise with PyMuPDF (decision D1), preprocess with Pillow, OCR with Tesseract.

Tesseract yields words with boxes and confidences; we group them into paragraph blocks.
It does NOT provide table/form structure like AWS Textract.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections import defaultdict
from typing import Any

import numpy as np
import pymupdf
import pytesseract
from PIL import Image, ImageOps

from src.config.settings import Settings
from src.models.elements import BoundingBox, Element, ElementType, ExtractionSource
from src.parsing.image_ops import check_opencv
from src.parsing.preprocessing import apply_optional_steps, choose_dpi, map_box_to_original, tesseract_config
from src.parsing.ruling import detect_grids

logger = logging.getLogger(__name__)


class OCRError(RuntimeError):
    pass


class OCRUnavailableError(OCRError):
    pass


def render_page(page: pymupdf.Page, dpi: int, clip: pymupdf.Rect | None = None) -> Image.Image:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, clip=clip, alpha=False)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


def preprocess(img: Image.Image) -> Image.Image:
    """Always-on, safe preprocessing: grayscale + autocontrast. Optional steps (ruled-line removal,
    denoise, deskew, adaptive threshold) live in src/parsing/preprocessing.py and are off by default."""
    return ImageOps.autocontrast(img.convert("L"), cutoff=1)


def orient_cells(rows: list[list[str | None]], rotate: int) -> list[list[str | None]]:
    """Rotate a table's cell matrix clockwise by `rotate` degrees, as the page image was to become upright."""
    for _ in range((rotate % 360) // 90):
        rows = [list(r) for r in zip(*rows[::-1])]
    return rows


class OCRParser:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        cmd = settings.resolve_tesseract_cmd()
        self.available = cmd is not None
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd
        check_opencv(settings)  # enabled OpenCV preprocessing without OpenCV: fail now, not mid-document

    def _run_tesseract(self, img: Image.Image) -> dict[str, list[Any]]:
        if not self.available:
            raise OCRUnavailableError("Tesseract binary not found (set PDFI_TESSERACT_CMD)")
        last_exc: Exception | None = None
        for attempt in range(self.settings.ocr_max_retries + 1):
            try:
                return pytesseract.image_to_data(
                    img, lang=self.settings.ocr_lang, config=tesseract_config(self.settings),
                    output_type=pytesseract.Output.DICT,
                )
            except (pytesseract.TesseractError, RuntimeError, OSError) as exc:
                last_exc = exc
                logger.warning("OCR attempt %d failed: %s", attempt + 1, exc)
                time.sleep(self.settings.ocr_retry_backoff_seconds * (attempt + 1))
        raise OCRError(f"OCR failed after {self.settings.ocr_max_retries + 1} attempts: {last_exc}")

    def _grid_rejection(self, rows: list[list[str | None]], confs: list[float]) -> list[str]:
        """Why an OCR grid is not a real table (empty list = accept)."""
        n_cells = sum(len(r) for r in rows) or 1
        filled = sum(1 for r in rows for c in r if c)
        filled_cols = sum(1 for ci in range(len(rows[0]) if rows else 0) if any(r[ci] for r in rows))
        filled_rows = sum(1 for r in rows if any(r))
        mean_conf = statistics.fmean(confs) if confs else 0.0
        reasons = []
        if filled / n_cells < self.settings.ocr_grid_min_occupancy:
            reasons.append(f"occupancy {filled}/{n_cells} cells < {self.settings.ocr_grid_min_occupancy:.0%}")
        if filled_cols < 2 or filled_rows < 2:
            reasons.append(f"only {filled_rows} filled rows / {filled_cols} filled columns")
        if mean_conf < self.settings.ocr_min_confidence:
            reasons.append(f"OCR confidence {mean_conf:.0f} < {self.settings.ocr_min_confidence:.0f}")
        return reasons

    def parse_region(
        self, page: pymupdf.Page, document_id: str, clip: pymupdf.Rect | None = None,
        diagnostics: list[str] | None = None, stats: list[dict[str, Any]] | None = None,
    ) -> list[Element]:
        """OCR a page or region. `diagnostics` (optional) receives one line per rejected grid; `stats`
        (optional) receives one dict per call: PSM, DPI, preprocessing steps and timings, word count."""
        region = clip or page.rect
        dpi = choose_dpi(self.settings, page, region)
        gray = np.asarray(preprocess(render_page(page, dpi, clip)))
        cleaned, grids = detect_grids(gray, dpi)  # table grids are found before any optional step
        prep = apply_optional_steps(cleaned, self.settings, dpi)
        t_ocr = time.perf_counter()
        data = self._run_tesseract(Image.fromarray(prep.image))
        ocr_ms = round((time.perf_counter() - t_ocr) * 1000, 1)
        # Reading frame = coordinates in the image Tesseract read (upright after orientation/deskew): used to order
        # words in a line and measure line heights. `data` is then mapped back to the original image for positions.
        frame = {k: list(data[k]) for k in ("left", "top", "height")}
        if prep.skew_angle or prep.orientation:  # word boxes back to the original image => same coordinate meaning
            for i in range(len(data["text"])):
                x, y, w, h = map_box_to_original(data["left"][i], data["top"][i], data["width"][i],
                                                 data["height"][i], prep)
                data["left"][i], data["top"][i], data["width"][i], data["height"][i] = x, y, w, h
        if stats is not None:
            stats.append({
                "psm": self.settings.ocr_psm, "dpi": dpi, "preprocessing": list(prep.steps),
                "preprocess_ms": round(sum(prep.timings_ms.values()), 1), "ocr_ms": ocr_ms,
                "words": sum(1 for i, t in enumerate(data["text"]) if t and t.strip() and float(data["conf"][i]) >= 0),
                **({"orientation": prep.orientation_info} if prep.orientation_info else {}),
                **({"threshold_fallback": prep.threshold_fallback} if prep.threshold_fallback else {}),
            })
        scale = 72.0 / dpi
        unreliable_below = self.settings.ocr_unreliable_element_confidence * 100
        ocr_info: dict[str, Any] = {"ocr_dpi": dpi}
        if prep.steps:
            ocr_info["ocr_preprocessing"] = prep.steps
        if prep.orientation_info:  # only when orientation detection is enabled
            ocr_info["ocr_orientation"] = prep.orientation_info
        if prep.threshold_fallback:  # only when the fallback rejected the threshold
            ocr_info["ocr_threshold_fallback"] = prep.threshold_fallback

        def to_bbox(x0: float, y0: float, x1: float, y1: float) -> BoundingBox:
            return BoundingBox(
                x0=region.x0 + x0 * scale, y0=region.y0 + y0 * scale,
                x1=region.x0 + x1 * scale, y1=region.y0 + y1 * scale,
            )

        # Words inside a detected ruled grid -> table cells
        grid_cells: list[dict[tuple[int, int], list[int]]] = [defaultdict(list) for _ in grids]
        grid_confs: list[list[float]] = [[] for _ in grids]
        grid_words: list[list[int]] = [[] for _ in grids]
        paras: dict[tuple[int, int], dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))

        def to_paragraph(i: int) -> None:  # group words -> lines -> paragraphs
            paras[(data["block_num"][i], data["par_num"][i])][data["line_num"][i]].append(i)

        for i, word in enumerate(data["text"]):
            if not (word and word.strip() and float(data["conf"][i]) >= 0):
                continue
            cx = data["left"][i] + data["width"][i] / 2
            cy = data["top"][i] + data["height"][i] / 2
            for g_idx, grid in enumerate(grids):
                cell = grid.cell_of(cx, cy)
                if cell is not None:
                    grid_cells[g_idx][cell].append(i)
                    grid_confs[g_idx].append(float(data["conf"][i]))
                    grid_words[g_idx].append(i)
                    break
            else:
                to_paragraph(i)

        elements: list[Element] = []
        for g_idx, grid in enumerate(grids):
            n_rows, n_cols = len(grid.row_edges) - 1, len(grid.col_edges) - 1
            rows: list[list[str | None]] = []
            for r in range(n_rows):
                row: list[str | None] = []
                for c in range(n_cols):
                    idx = sorted(grid_cells[g_idx].get((r, c), []), key=lambda j: (frame["top"][j] // 10, frame["left"][j]))
                    row.append(" ".join(data["text"][j].strip() for j in idx) or None)
                rows.append(row)
            if prep.orientation and self.settings.ocr_upright_layout:
                rows = orient_cells(rows, prep.orientation)  # S6: grids are found before orientation correction
                n_cols = len(rows[0]) if rows else 0
            rejected = self._grid_rejection(rows, grid_confs[g_idx])
            if rejected:  # not a table: its words go through normal text extraction (never dropped)
                for i in grid_words[g_idx]:
                    to_paragraph(i)
                msg = f"ocr_grid_rejected: {n_rows}x{n_cols} grid ({'; '.join(rejected)}); text kept as paragraphs"
                logger.info("%s page %d: %s", document_id, page.number + 1, msg)
                if diagnostics is not None:
                    diagnostics.append(msg)
                continue
            rows = [r for r in rows if any(r)]
            mean_conf = statistics.fmean(grid_confs[g_idx]) if grid_confs[g_idx] else 0.0
            elements.append(
                Element(
                    element_id="", document_id=document_id, page_number=page.number + 1,
                    element_type=ElementType.TABLE,
                    content="\n".join(" | ".join(c or "" for c in r) for r in rows),
                    source=ExtractionSource.TESSERACT,
                    coordinates=to_bbox(*grid.bbox),
                    confidence=round(mean_conf / 100, 4),
                    attributes={
                        "rows": rows, "n_rows": len(rows), "n_cols": n_cols, "table_index": g_idx,
                        "table_method": "ruled_grid_ocr",
                        "low_confidence": mean_conf < self.settings.ocr_min_confidence,
                        "ocr_mean_confidence": round(mean_conf, 2),
                        "ocr_word_count": len(grid_confs[g_idx]),
                        "ocr_unreliable": mean_conf < unreliable_below,
                        **ocr_info,
                    },
                )
            )

        for key in sorted(paras):
            lines_idx = paras[key]
            lines: list[str] = []
            confs: list[float] = []
            line_heights: list[float] = []
            xs0, ys0, xs1, ys1 = [], [], [], []
            for ln in sorted(lines_idx):
                idx = sorted(lines_idx[ln], key=lambda j: frame["left"][j])
                lines.append(" ".join(data["text"][j].strip() for j in idx))
                confs.extend(float(data["conf"][j]) for j in idx)
                line_heights.append((max(frame["top"][j] + frame["height"][j] for j in idx)
                                     - min(frame["top"][j] for j in idx)) * scale)
                xs0.append(min(data["left"][j] for j in idx))
                xs1.append(max(data["left"][j] + data["width"][j] for j in idx))
                ys0.append(min(data["top"][j] for j in idx))
                ys1.append(max(data["top"][j] + data["height"][j] for j in idx))
            mean_conf = statistics.fmean(confs) if confs else 0.0
            elements.append(
                Element(
                    element_id="",
                    document_id=document_id,
                    page_number=page.number + 1,
                    element_type=ElementType.TEXT_BLOCK,
                    content="\n".join(lines),
                    source=ExtractionSource.TESSERACT,
                    coordinates=to_bbox(min(xs0), min(ys0), max(xs1), max(ys1)),
                    confidence=round(mean_conf / 100, 4),
                    attributes={
                        # Tesseract gives no font info: line height (pt) is used as a relative size proxy
                        "font_size": round(statistics.median(line_heights), 2) if line_heights else None,
                        "is_bold": None,
                        "line_count": len(lines),
                        "lines": lines,
                        "low_confidence": mean_conf < self.settings.ocr_min_confidence,
                        "ocr_mean_confidence": round(mean_conf, 2),
                        "ocr_word_count": len(confs),
                        # Below PDFI_OCR_UNRELIABLE_ELEMENT_CONFIDENCE: kept, but never a heading, never sent
                        # to the LLM (default), always reviewed and shown separately in the outputs.
                        "ocr_unreliable": mean_conf < unreliable_below,
                        **ocr_info,
                    },
                )
            )
        return elements
