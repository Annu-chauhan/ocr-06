"""Manual-review routing: collects everything a human should look at for a document."""

from __future__ import annotations

from typing import Any

from src.models.classification import ClassificationResult
from src.models.elements import OCR_UNRELIABLE_PAGE, DocumentExtraction
from src.models.records import Severity, ValidationIssue


def build_review_items(
    extraction: DocumentExtraction,
    results: dict[str, ClassificationResult],
    issues: list[ValidationIssue],
) -> list[dict[str, Any]]:
    elements = {e.element_id: e for e in extraction.elements}
    items: list[dict[str, Any]] = []

    for eid, r in results.items():
        if r.needs_review:
            e = elements[eid]
            items.append({
                "reason": "classification_needs_review",
                "element_id": eid,
                "page_number": e.page_number,
                "element_type": e.element_type.value,
                "content": e.content,
                "classification": r.model_dump(mode="json"),
                "source": e.source.value,
                "coordinates": e.coordinates.model_dump() if e.coordinates else None,
            })
    for i in issues:
        if i.severity == Severity.ERROR or i.code in ("low_ocr_confidence", OCR_UNRELIABLE_PAGE):
            e = elements.get(i.element_id or "")
            items.append({
                "reason": f"validation_{i.severity.value.lower()}",
                "issue": i.model_dump(mode="json"),
                "element_id": i.element_id,
                "page_number": i.page_number,
                "content": e.content if e else None,
            })
    return items


def review_element_ids(items: list[dict[str, Any]]) -> set[str]:
    return {i["element_id"] for i in items if i.get("element_id") and i["reason"] == "classification_needs_review"}
