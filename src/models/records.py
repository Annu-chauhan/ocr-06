"""Extracted output records and validation contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from src.models.elements import BoundingBox, ExtractionSource


class Provenance(BaseModel):
    document_id: str
    page_number: int = Field(ge=1)
    element_id: str
    source: ExtractionSource
    coordinates: BoundingBox | None = None


class TableRecord(BaseModel):
    provenance: Provenance
    table_index: int
    header: list[str]
    rows: list[list[str | None]]
    header_inferred: bool = True

    @field_validator("header")
    @classmethod
    def _header_non_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("table header must contain at least one column")
        return v


class KeyValueRecord(BaseModel):
    provenance: Provenance
    key: str = Field(min_length=1)
    value: str | None
    original_text: str


class RawStructuredRecord(BaseModel):
    """Structured-classified content that could not be parsed into rows/pairs (kept, never dropped)."""

    provenance: Provenance
    text: str


class Section(BaseModel):
    heading: str | None
    heading_element_id: str | None = None
    page_start: int
    page_end: int
    paragraphs: list[dict[str, Any]] = Field(default_factory=list)  # {text, page_number, element_id, element_type}


class StructuredOutput(BaseModel):
    document_id: str
    tables: list[TableRecord] = Field(default_factory=list)
    key_values: list[KeyValueRecord] = Field(default_factory=list)
    raw_records: list[RawStructuredRecord] = Field(default_factory=list)


class UnstructuredOutput(BaseModel):
    document_id: str
    title: str | None = None
    sections: list[Section] = Field(default_factory=list)
    page_furniture: list[dict[str, Any]] = Field(default_factory=list)  # headers/footers/images
    # Unreliable OCR elements (any category): kept verbatim with provenance, shown separately, always reviewed.
    unreliable_ocr: list[dict[str, Any]] = Field(default_factory=list)


class Severity(StrEnum):
    ERROR = "ERROR"
    WARNING = "WARNING"


class ValidationIssue(BaseModel):
    severity: Severity
    code: str
    message: str
    element_id: str | None = None
    page_number: int | None = None
    field: str | None = None
    value: Any = None


class ValidationReport(BaseModel):
    document_id: str
    issues: list[ValidationIssue] = Field(default_factory=list)
    records_checked: int = 0

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == Severity.ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == Severity.WARNING]
