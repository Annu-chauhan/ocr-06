"""Normalized extraction contract shared by all parsers and downstream stages."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from src.models.detection import PageType


OCR_UNRELIABLE_PAGE = "ocr_unreliable_page"  # page-warning / validation-issue code for low-confidence OCR pages


class ElementType(StrEnum):
    TEXT_BLOCK = "TEXT_BLOCK"  # raw parser output, refined by layout analysis
    HEADING = "HEADING"
    PARAGRAPH = "PARAGRAPH"
    LIST = "LIST"
    KEY_VALUE = "KEY_VALUE"
    TABLE = "TABLE"
    HEADER = "HEADER"
    FOOTER = "FOOTER"
    IMAGE = "IMAGE"


class ExtractionSource(StrEnum):
    PYMUPDF = "pymupdf"
    PDFPLUMBER = "pdfplumber"
    TESSERACT = "tesseract"


class BoundingBox(BaseModel):
    """PDF coordinate space (points, origin top-left as in PyMuPDF)."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)

    def intersection_area(self, other: BoundingBox) -> float:
        w = min(self.x1, other.x1) - max(self.x0, other.x0)
        h = min(self.y1, other.y1) - max(self.y0, other.y0)
        return w * h if w > 0 and h > 0 else 0.0

    def overlap_fraction(self, other: BoundingBox) -> float:
        """Fraction of *self* covered by *other*."""
        return self.intersection_area(other) / self.area if self.area else 0.0

    @classmethod
    def from_tuple(cls, t: tuple[float, float, float, float] | list[float]) -> BoundingBox:
        return cls(x0=float(t[0]), y0=float(t[1]), x1=float(t[2]), y1=float(t[3]))


class Element(BaseModel):
    element_id: str
    document_id: str
    page_number: int = Field(ge=1)
    element_type: ElementType
    content: str
    source: ExtractionSource
    coordinates: BoundingBox | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)  # extraction confidence (e.g. OCR)
    # Parser/layout attributes: font_size, is_bold, line_count, lines, rows, pairs, ...
    attributes: dict[str, Any] = Field(default_factory=dict)


class Figure(BaseModel):
    """A figure region on a page (S3): an additive, page-level entity with its own ID ({document}_P{page}_F{n}).
    Elements are never renumbered, moved or merged into it; it only references them by element_id.

    kind: "chart" (confidently identified: axes plus tick labels, bars or data lines), "diagram" (boxes joined by
    connectors), "image" (raster picture without chart evidence) or "figure" (a detected figure whose type the evidence
    does not settle). chart_type ("bar" / "line") only when that geometry was seen, otherwise None.
    source: "vector" (drawn paths), "raster" (embedded image) or "vector+raster" (one region, both)."""

    figure_id: str
    page_number: int = Field(ge=1)
    bbox: BoundingBox
    source: str
    kind: str = "figure"
    chart_type: str | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)  # counts / flags the kind was decided from
    reasons: list[str] = Field(default_factory=list)
    image_element_ids: list[str] = Field(default_factory=list)  # IMAGE elements that are this figure
    text_element_ids: list[str] = Field(default_factory=list)  # figure text (labels, ticks, legend) of this figure
    text_roles: dict[str, str] = Field(default_factory=dict)  # element_id -> tick_label / legend / axis_title / ...
    caption_element_id: str | None = None
    caption_position: str | None = None  # "above" | "below"


class PageExtraction(BaseModel):
    document_id: str
    page_number: int = Field(ge=1)
    page_type: PageType
    width: float
    height: float
    elements: list[Element] = Field(default_factory=list)
    sources_used: list[ExtractionSource] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    # OCR pages only: {mean_word_confidence (0-100), words, ocr_elements, unreliable_elements, unreliable_page}
    ocr_quality: dict[str, Any] | None = None
    # Figure regions (S3). Absent in older outputs: they load with an empty list.
    figures: list[Figure] = Field(default_factory=list)


class DocumentExtraction(BaseModel):
    document_id: str
    pages: list[PageExtraction]

    @property
    def elements(self) -> list[Element]:
        return [e for p in self.pages for e in p.elements]

    @property
    def figures(self) -> list[Figure]:
        return [f for p in self.pages for f in p.figures]
