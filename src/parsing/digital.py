"""Digital page parser: PyMuPDF text blocks (+ font info, coordinates) and pdfplumber tables."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

import pdfplumber
import pymupdf

from src.models.elements import BoundingBox, Element, ElementType, ExtractionSource

logger = logging.getLogger(__name__)

BOLD_FLAG = 16
TABLE_OVERLAP_DROP = 0.6  # text block mostly inside a table is represented by the table element


def _cell(v: Any) -> str | None:
    if v is None:
        return None
    s = " ".join(str(v).split())
    return s or None


def _block_to_element(block: dict[str, Any], document_id: str, page_number: int) -> Element | None:
    lines: list[str] = []
    sizes: Counter[float] = Counter()
    bold_chars = total_chars = 0
    for line in block.get("lines", []):
        text = "".join(span["text"] for span in line["spans"]).strip()
        if not text:
            continue
        lines.append(text)
        for span in line["spans"]:
            n = len(span["text"].strip())
            total_chars += n
            sizes[round(span["size"], 1)] += n
            if span["flags"] & BOLD_FLAG or "bold" in span["font"].lower():
                bold_chars += n
    if not lines:
        return None
    return Element(
        element_id="",
        document_id=document_id,
        page_number=page_number,
        element_type=ElementType.TEXT_BLOCK,
        content="\n".join(lines),
        source=ExtractionSource.PYMUPDF,
        coordinates=BoundingBox.from_tuple(block["bbox"]),
        attributes={
            "font_size": sizes.most_common(1)[0][0] if sizes else None,
            "is_bold": total_chars > 0 and bold_chars / total_chars > 0.6,
            "line_count": len(lines),
            "lines": lines,
        },
    )


def extract_text_blocks(page: pymupdf.Page, document_id: str) -> list[Element]:
    data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    out = []
    for block in data["blocks"]:
        if block.get("type") == 0:
            el = _block_to_element(block, document_id, page.number + 1)
            if el:
                out.append(el)
    return out


def extract_images(page: pymupdf.Page, document_id: str, min_area_ratio: float = 0.01) -> list[Element]:
    page_area = page.rect.get_area() or 1.0
    out = []
    for info in page.get_image_info(xrefs=True):
        rect = pymupdf.Rect(info["bbox"]) & page.rect
        if rect.is_empty or rect.get_area() / page_area < min_area_ratio:
            continue
        out.append(
            Element(
                element_id="",
                document_id=document_id,
                page_number=page.number + 1,
                element_type=ElementType.IMAGE,
                content="[image]",
                source=ExtractionSource.PYMUPDF,
                coordinates=BoundingBox.from_tuple(tuple(rect)),
                attributes={"xref": info.get("xref"), "width_px": info.get("width"), "height_px": info.get("height")},
            )
        )
    return out


def extract_tables(plumber_page: pdfplumber.page.Page, document_id: str, page_number: int) -> list[Element]:
    out = []
    for idx, table in enumerate(plumber_page.find_tables()):
        rows = [[_cell(c) for c in row] for row in table.extract()]
        rows = [r for r in rows if any(c for c in r)]
        if len(rows) < 2 or max(len(r) for r in rows) < 2:
            continue  # degenerate: leave content to the text blocks
        out.append(
            Element(
                element_id="",
                document_id=document_id,
                page_number=page_number,
                element_type=ElementType.TABLE,
                content="\n".join(" | ".join(c or "" for c in r) for r in rows),
                source=ExtractionSource.PDFPLUMBER,
                coordinates=BoundingBox.from_tuple(table.bbox),
                attributes={"rows": rows, "n_rows": len(rows), "n_cols": max(len(r) for r in rows), "table_index": idx},
            )
        )
    return out


class DigitalParser:
    def parse_page(
        self, page: pymupdf.Page, plumber_page: pdfplumber.page.Page | None, document_id: str
    ) -> tuple[list[Element], list[str]]:
        warnings: list[str] = []
        page_number = page.number + 1
        text_blocks = extract_text_blocks(page, document_id)
        tables: list[Element] = []
        if plumber_page is not None:
            try:
                tables = extract_tables(plumber_page, document_id, page_number)
            except Exception as exc:
                warnings.append(f"pdfplumber table extraction failed: {exc}")
                logger.warning("Page %d table extraction failed: %s", page_number, exc)

        kept: list[Element] = []
        for blk in text_blocks:
            covering = next(
                (t for t in tables if blk.coordinates and t.coordinates
                 and blk.coordinates.overlap_fraction(t.coordinates) >= TABLE_OVERLAP_DROP),
                None,
            )
            if covering is None:
                kept.append(blk)
            else:  # content lives in the table element; record provenance instead of losing it
                covering.attributes.setdefault("merged_text_blocks", []).append(blk.content)
        return kept + tables + extract_images(page, document_id), warnings
