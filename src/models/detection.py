"""Page-level detection contracts."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class PageType(StrEnum):
    DIGITAL = "DIGITAL"
    SCANNED = "SCANNED"
    MIXED = "MIXED"
    UNKNOWN = "UNKNOWN"


class PageSignals(BaseModel):
    """Raw measurements used by the detection heuristics (kept for auditability)."""

    visible_text_chars: int = 0
    invisible_text_chars: int = 0
    text_area_ratio: float = 0.0
    # Content images only: confirmed decorative full-page backgrounds are excluded (see below)
    image_count: int = 0
    image_area_ratio: float = 0.0
    largest_image_ratio: float = 0.0
    drawing_count: int = 0
    width: float = 0.0
    height: float = 0.0
    # Decorative full-page background(s) (e.g. a slide template), excluded from image coverage
    background_image_count: int = 0
    background_image_ratio: float = 0.0
    background_image_xrefs: list[int] = Field(default_factory=list)
    background_reason: str | None = None


class PageDetection(BaseModel):
    page_number: int = Field(ge=1)
    page_type: PageType
    confidence: float = Field(ge=0, le=1)
    reasons: list[str] = Field(default_factory=list)
    signals: PageSignals
    needs_additional_analysis: bool = False


class DocumentDetection(BaseModel):
    document_id: str
    pages: list[PageDetection]

    def summary(self) -> dict[str, int]:
        out: dict[str, int] = {t.value: 0 for t in PageType}
        for p in self.pages:
            out[p.page_type.value] += 1
        return out
