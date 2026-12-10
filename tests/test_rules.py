from __future__ import annotations

import pytest

from src.classification.rules import RuleBasedClassifier
from src.models.classification import Category
from src.models.elements import Element, ElementType, ExtractionSource


def el(etype: ElementType, content: str, **attrs) -> Element:
    return Element(
        element_id="E1", document_id="D", page_number=1, element_type=etype,
        content=content, source=ExtractionSource.PYMUPDF, attributes=attrs,
    )


@pytest.mark.parametrize(
    ("element", "expected"),
    [
        (el(ElementType.TABLE, "a | b\n1 | 2", n_rows=2, n_cols=2), Category.STRUCTURED),
        (el(ElementType.KEY_VALUE, "Invoice: 1", pairs=[{"key": "Invoice", "value": "1"}], unparsed_lines=[]), Category.STRUCTURED),
        (el(ElementType.PARAGRAPH, "Payment must be completed within 30 days of the invoice date. Late payments may incur interest."), Category.UNSTRUCTURED),
        (el(ElementType.HEADING, "1. Payment Terms"), Category.UNSTRUCTURED),
        (el(ElementType.FOOTER, "Page 1 of 2"), Category.UNSTRUCTURED),
        (el(ElementType.LIST, "- Text extraction\n- Table extraction"), Category.UNSTRUCTURED),
        (el(ElementType.PARAGRAPH, "Item    Qty    Price\nPens    10    2.50\nInk    3    9.99"), Category.STRUCTURED),
        (el(ElementType.PARAGRAPH, "Batch 7 QC 14/03 ok"), Category.AMBIGUOUS),
        (el(ElementType.PARAGRAPH, "Ref 2231 rev B"), Category.AMBIGUOUS),
        (el(ElementType.LIST, "1. 120 2.50\n2. 40 9.99"), Category.AMBIGUOUS),
    ],
)
def test_rule_categories(element, expected):
    assert RuleBasedClassifier(0.75).classify(element).category == expected


def test_threshold_controls_ambiguity():
    e = el(ElementType.PARAGRAPH, "Batch 7 QC 14/03 ok")
    assert RuleBasedClassifier(0.4).classify(e).category == Category.UNSTRUCTURED
    assert RuleBasedClassifier(0.75).classify(e).category == Category.AMBIGUOUS
