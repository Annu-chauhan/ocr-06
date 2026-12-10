"""Unstructured / extraction-level validation: empty text, encoding, page refs, completeness, preservation."""

from __future__ import annotations

import re

from src.models.detection import DocumentDetection, PageType
from src.models.elements import OCR_UNRELIABLE_PAGE, DocumentExtraction, ExtractionSource
from src.models.records import Severity, StructuredOutput, UnstructuredOutput, ValidationIssue

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
COMPLETENESS_MIN_RATIO = 0.9


def _alnum(text: str) -> int:
    return sum(c.isalnum() for c in text)


def validate_unstructured(out: UnstructuredOutput, page_count: int) -> tuple[list[ValidationIssue], int]:
    issues: list[ValidationIssue] = []
    checked = 0
    for s in out.sections:
        for p in s.paragraphs:
            checked += 1
            text, eid, page = p["text"], p["element_id"], p["page_number"]
            if not text.strip():
                issues.append(ValidationIssue(severity=Severity.ERROR, code="empty_text", message="paragraph is empty",
                                              element_id=eid, page_number=page))
            bad = text.count("�")
            if bad:
                sev = Severity.ERROR if bad / max(len(text), 1) > 0.01 else Severity.WARNING
                issues.append(ValidationIssue(severity=sev, code="encoding_replacement_chars",
                                              message=f"{bad} undecodable characters (U+FFFD)", element_id=eid, page_number=page))
            if _CONTROL.search(text):
                issues.append(ValidationIssue(severity=Severity.WARNING, code="control_characters",
                                              message="text contains control characters", element_id=eid, page_number=page))
            if not 1 <= page <= page_count:
                issues.append(ValidationIssue(severity=Severity.ERROR, code="invalid_page_reference",
                                              message=f"page {page} outside 1..{page_count}", element_id=eid, page_number=page))
    return issues, checked


def validate_extraction(
    extraction: DocumentExtraction, detection: DocumentDetection, raw_text_by_page: dict[int, str], ocr_min_conf: float
) -> list[ValidationIssue]:
    """Page-level checks: OCR failures, empty pages, low OCR confidence, digital completeness."""
    issues: list[ValidationIssue] = []
    det_by_page = {d.page_number: d for d in detection.pages}
    for page in extraction.pages:
        for w in page.warnings:
            if w.startswith("ocr_failed"):
                issues.append(ValidationIssue(severity=Severity.ERROR, code="ocr_failed", message=w, page_number=page.page_number))
            elif w.startswith(OCR_UNRELIABLE_PAGE):
                issues.append(ValidationIssue(severity=Severity.WARNING, code=OCR_UNRELIABLE_PAGE,
                                              message=w.split(": ", 1)[-1], page_number=page.page_number))
            elif w == "no_text_extracted":
                det = det_by_page.get(page.page_number)
                blank = det is not None and det.page_type == PageType.UNKNOWN and det.signals.image_count == 0
                issues.append(ValidationIssue(
                    severity=Severity.WARNING if blank else Severity.ERROR, code="no_text_extracted",
                    message="no text extracted from page" + (" (blank page?)" if blank else ""), page_number=page.page_number))
        for e in page.elements:
            if e.source == ExtractionSource.TESSERACT and e.confidence is not None and e.confidence * 100 < ocr_min_conf:
                issues.append(ValidationIssue(severity=Severity.WARNING, code="low_ocr_confidence",
                                              message=f"OCR confidence {e.confidence:.2f}", element_id=e.element_id,
                                              page_number=page.page_number))
        raw = raw_text_by_page.get(page.page_number)
        if raw and page.page_type in (PageType.DIGITAL, PageType.MIXED):
            expected = _alnum(raw)
            got = sum(_alnum(e.content) for e in page.elements
                      if e.source in (ExtractionSource.PYMUPDF, ExtractionSource.PDFPLUMBER))
            if expected and got / expected < COMPLETENESS_MIN_RATIO:
                issues.append(ValidationIssue(severity=Severity.WARNING, code="incomplete_extraction",
                                              message=f"extracted {got}/{expected} alphanumeric chars of the text layer",
                                              page_number=page.page_number))
    return issues


def check_preservation(
    extraction: DocumentExtraction, structured: StructuredOutput, unstructured: UnstructuredOutput, review_ids: set[str]
) -> list[ValidationIssue]:
    """Every extracted element must land in structured output, unstructured output, or review."""
    placed: set[str] = set(review_ids)
    placed |= {t.provenance.element_id for t in structured.tables}
    placed |= {kv.provenance.element_id for kv in structured.key_values}
    placed |= {r.provenance.element_id for r in structured.raw_records}
    placed |= {p["element_id"] for s in unstructured.sections for p in s.paragraphs}
    placed |= {s.heading_element_id for s in unstructured.sections if s.heading_element_id}
    placed |= {f["element_id"] for f in unstructured.page_furniture}
    placed |= {u["element_id"] for u in unstructured.unreliable_ocr}
    return [
        ValidationIssue(severity=Severity.ERROR, code="element_not_preserved",
                        message=f"{e.element_type.value} element missing from all outputs",
                        element_id=e.element_id, page_number=e.page_number, value=e.content[:200])
        for e in extraction.elements
        if e.element_id not in placed
    ]
