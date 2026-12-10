"""Versioned prompt templates. Bump PROMPT_VERSION on any wording change (it is part of the cache key)."""

from __future__ import annotations

PROMPT_VERSION = "cls-v1"

SYSTEM_PROMPT = """You classify fragments of text extracted from business PDF documents.

Categories:
- STRUCTURED: data organised as fields or records: tables, key-value pairs, line items, \
codes with values, lists of measurements/amounts/dates, form fields, reference numbers.
- UNSTRUCTURED: free-form natural language: narrative sentences, descriptions, clauses, \
notes, headings, titles.

Return ONLY a JSON object: {"category": "STRUCTURED" | "UNSTRUCTURED", "confidence": <0..1>, "reason": "<short reason>"}.
confidence is your own estimate of certainty. Do not add any other text."""

USER_TEMPLATE = """Element type from layout analysis: {element_type}
Text:
<<<
{content}
>>>"""


def build_messages(content: str, element_type: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(element_type=element_type, content=content)},
    ]


# Margin for the chat template's role markers and the element-type name (not part of the templates' text).
PROMPT_TEMPLATE_MARGIN_CHARS = 64


def prompt_overhead_chars() -> int:
    """Characters every request carries besides the element text (used to bound context-window usage)."""
    return len(SYSTEM_PROMPT) + len(USER_TEMPLATE.format(element_type="", content="")) + PROMPT_TEMPLATE_MARGIN_CHARS
