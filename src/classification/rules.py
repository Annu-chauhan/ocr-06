"""Deterministic rule-based classification: STRUCTURED / UNSTRUCTURED / AMBIGUOUS.

Rules return a confidence; anything below the configured threshold becomes AMBIGUOUS
so that only genuinely unclear elements reach the LLM.
"""

from __future__ import annotations

import re
import time

from src.layout.analyzer import HEADING_SUPPRESSED_IMAGE
from src.models.classification import Category, ClassificationMethod, ClassificationResult
from src.models.elements import Element, ElementType

NUMERIC_TOKEN = re.compile(r"^[\d.,/:%$€£₹+-]+$")
SENTENCE_END = re.compile(r"[.!?](\s|$)")
MULTI_SPACE_COLS = re.compile(r"\S\s{2,}\S.*\S\s{2,}\S")


def text_features(text: str) -> dict[str, float]:
    tokens = text.split()
    n = len(tokens) or 1
    chars = [c for c in text if not c.isspace()] or [" "]
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return {
        "words": len(tokens),
        "lines": len(lines),
        "numeric_token_ratio": sum(bool(NUMERIC_TOKEN.match(t)) for t in tokens) / n,
        "digit_ratio": sum(c.isdigit() for c in chars) / len(chars),
        "alpha_ratio": sum(c.isalpha() for c in chars) / len(chars),
        "sentence_ends": len(SENTENCE_END.findall(text)),
        "column_lines": sum(bool(MULTI_SPACE_COLS.search(ln)) for ln in lines),
    }


class RuleBasedClassifier:
    # Compatibility default only: production passes settings.rule_confidence_threshold (PDFI_RULE_CONFIDENCE_THRESHOLD). Keep in sync with src/config/settings.py.
    def __init__(self, confidence_threshold: float = 0.75) -> None:
        self.threshold = confidence_threshold

    def _decide(self, e: Element) -> tuple[Category, float, str]:
        t = e.element_type
        if t == ElementType.TABLE:
            rows, cols = e.attributes.get("n_rows", 0), e.attributes.get("n_cols", 0)
            if rows >= 2 and cols >= 2:
                return Category.STRUCTURED, 0.95, f"table {rows}x{cols}"
            return Category.STRUCTURED, 0.6, "degenerate table"
        if t == ElementType.KEY_VALUE:
            pairs = len(e.attributes.get("pairs", []))
            unparsed = len(e.attributes.get("unparsed_lines", []))
            conf = 0.92 if unparsed == 0 else 0.8
            return Category.STRUCTURED, conf, f"{pairs} key-value pairs, {unparsed} unparsed lines"
        if t == ElementType.HEADING:
            return Category.UNSTRUCTURED, 0.9, "heading text"
        if t in (ElementType.HEADER, ElementType.FOOTER):
            return Category.UNSTRUCTURED, 0.85, "page header/footer"
        if t == ElementType.IMAGE:
            return Category.UNSTRUCTURED, 0.8, "image region placeholder"
        if e.attributes.get("toc_entries"):
            # Navigation text (title + leader + page reference): one consistent category, no LLM call.
            return Category.UNSTRUCTURED, 0.9, "table-of-contents entry"
        if e.attributes.get("heading_suppressed") == HEADING_SUPPRESSED_IMAGE:
            # Heading-shaped label OCR'd inside a figure: same category it had as a heading, no LLM call.
            return Category.UNSTRUCTURED, 0.8, "heading-like label inside an image region"

        f = text_features(e.content)
        if f["lines"] >= 3 and f["column_lines"] / f["lines"] >= 0.6:
            return Category.STRUCTURED, 0.8, "column-aligned multi-line text (tabular)"
        if t == ElementType.LIST:
            if f["numeric_token_ratio"] >= 0.35:
                return Category.STRUCTURED, 0.55, "list with numeric-heavy items (possible records)"
            return Category.UNSTRUCTURED, 0.82, "descriptive bullet list"
        # PARAGRAPH / anything else
        if f["words"] >= 12 and f["sentence_ends"] >= 1 and f["digit_ratio"] < 0.25:
            return Category.UNSTRUCTURED, 0.92, "narrative sentences"
        if f["words"] >= 6 and f["sentence_ends"] >= 1 and f["alpha_ratio"] > 0.6:
            return Category.UNSTRUCTURED, 0.8, "short narrative sentence"
        if f["numeric_token_ratio"] >= 0.5 and f["lines"] >= 2:
            return Category.STRUCTURED, 0.65, "numeric-heavy multi-line text"
        return Category.UNSTRUCTURED, 0.5, (
            f"short fragment ({int(f['words'])} words, digits {f['digit_ratio']:.0%}, no sentence punctuation)"
        )

    def classify(self, e: Element) -> ClassificationResult:
        start = time.perf_counter()
        category, conf, reason = self._decide(e)
        if conf < self.threshold:
            reason = f"rule suggestion {category.value} ({conf:.2f}) below threshold: {reason}"
            category = Category.AMBIGUOUS
        return ClassificationResult(
            element_id=e.element_id,
            category=category,
            confidence=conf,
            method=ClassificationMethod.RULE,
            reason=reason,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
