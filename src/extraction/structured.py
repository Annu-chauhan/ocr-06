"""Structured extraction: tables, key-value pairs and record-like text -> typed records with provenance."""

from __future__ import annotations

import re

from src.layout.analyzer import parse_key_values
from src.models.classification import Category, ClassificationResult
from src.models.elements import Element, ElementType
from src.models.records import KeyValueRecord, Provenance, RawStructuredRecord, StructuredOutput, TableRecord

NUMERIC_CELL = re.compile(r"^[\s$€£₹(]*[-+]?[\d.,]+%?\)?\s*$")
COLUMN_SPLIT = re.compile(r"\s{2,}|\t+")


def provenance(e: Element) -> Provenance:
    return Provenance(
        document_id=e.document_id, page_number=e.page_number, element_id=e.element_id,
        source=e.source, coordinates=e.coordinates,
    )


def _dedupe_header(cells: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for i, c in enumerate(cells):
        name = (c or "").strip() or f"column_{i + 1}"
        seen[name] = seen.get(name, 0) + 1
        out.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return out


def split_header(rows: list[list[str | None]]) -> tuple[list[str], list[list[str | None]], bool]:
    """Use the first row as header if it looks like labels (all filled, mostly non-numeric)."""
    width = max(len(r) for r in rows)
    first = rows[0]
    filled = [c for c in first if c]
    looks_like_header = (
        len(filled) == len(first) == width
        and sum(bool(NUMERIC_CELL.match(c)) for c in filled) <= len(filled) // 3
    )
    if looks_like_header and len(rows) > 1:
        return _dedupe_header([c or "" for c in first]), rows[1:], True
    return [f"column_{i + 1}" for i in range(width)], rows, False


def _table(e: Element, rows: list[list[str | None]], index: int) -> TableRecord:
    header, body, inferred = split_header(rows)
    return TableRecord(provenance=provenance(e), table_index=index, header=header, rows=body, header_inferred=inferred)


def extract_structured(
    document_id: str, elements: list[Element], results: dict[str, ClassificationResult]
) -> StructuredOutput:
    out = StructuredOutput(document_id=document_id)
    for e in elements:
        r = results.get(e.element_id)
        if r is None or r.category != Category.STRUCTURED:
            continue
        if e.attributes.get("ocr_unreliable"):  # kept in UnstructuredOutput.unreliable_ocr (+ review), not parsed
            continue
        if e.element_type == ElementType.TABLE and e.attributes.get("rows"):
            out.tables.append(_table(e, e.attributes["rows"], len(out.tables) + 1))
            continue

        lines = e.attributes.get("lines") or [ln for ln in e.content.splitlines() if ln.strip()]
        if e.element_type == ElementType.KEY_VALUE and "pairs" in e.attributes:
            pairs, unparsed = e.attributes["pairs"], e.attributes.get("unparsed_lines", [])
        else:
            pairs, unparsed = parse_key_values(lines)
        for p in pairs:
            out.key_values.append(
                KeyValueRecord(provenance=provenance(e), key=p["key"], value=p["value"] or None, original_text=p["line"])
            )
        if pairs:
            if unparsed:
                out.raw_records.append(RawStructuredRecord(provenance=provenance(e), text="\n".join(unparsed)))
            continue

        split_rows = [[c.strip() or None for c in COLUMN_SPLIT.split(ln.strip())] for ln in lines]
        if len(split_rows) >= 2 and sum(len(r) >= 2 for r in split_rows) / len(split_rows) >= 0.6:
            out.tables.append(_table(e, split_rows, len(out.tables) + 1))
        else:  # keep it: never silently discard structured content we could not parse
            out.raw_records.append(RawStructuredRecord(provenance=provenance(e), text=e.content))
    return out
