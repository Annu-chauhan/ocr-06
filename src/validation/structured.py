"""Structured data validation: required fields, types, numeric/date formats, missing values, duplicates."""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime

from src.models.records import Severity, StructuredOutput, TableRecord, ValidationIssue

DATE_FORMATS = (
    "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d.%m.%Y", "%d-%m-%Y", "%Y/%m/%d",
    "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y", "%d/%m/%y", "%m/%d/%y",
)
DATE_HINT = re.compile(r"\bdate\b|\bdated\b|\bdue\b|\bdob\b", re.I)
NUMERIC_HINT = re.compile(r"amount|total|price|qty|quantity|cost|rate|balance|sum|subtotal|tax|vat", re.I)
DATE_LIKE = re.compile(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}$|^[A-Za-z]{3,9} \d{1,2}, \d{4}$|^\d{1,2} [A-Za-z]{3,9} \d{4}$")


def parse_number(value: str) -> float | None:
    s = value.strip()
    negative = s.startswith("(") and s.endswith(")")
    s = re.sub(r"[\s$€£₹()%]", "", s).replace(",", "")
    if s.endswith("-"):
        negative, s = True, s[:-1]
    try:
        n = float(s)
    except ValueError:
        return None
    return -n if negative else n


def parse_date(value: str) -> datetime | None:
    v = " ".join(value.split())
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(v, fmt)
        except ValueError:
            continue
    return None


def _issue(sev: Severity, code: str, msg: str, prov, field: str | None = None, value=None) -> ValidationIssue:
    return ValidationIssue(severity=sev, code=code, message=msg, element_id=prov.element_id,
                           page_number=prov.page_number, field=field, value=value)


def _column_kind(header: str, values: list[str]) -> str | None:
    if not values:
        return None
    if DATE_HINT.search(header) or sum(bool(DATE_LIKE.match(v)) for v in values) / len(values) >= 0.6:
        return "date"
    numeric = sum(parse_number(v) is not None for v in values) / len(values)
    if NUMERIC_HINT.search(header) or numeric >= 0.6:
        return "numeric"
    return None


def validate_table(t: TableRecord) -> list[ValidationIssue]:
    p = t.provenance
    issues: list[ValidationIssue] = []
    if not t.rows:
        return [_issue(Severity.ERROR, "empty_table", "table has a header but no data rows", p)]
    width = len(t.header)
    for i, r in enumerate(t.rows):
        if len(r) != width:
            issues.append(_issue(Severity.WARNING, "ragged_row", f"row {i} has {len(r)} cells, header has {width}", p, value=r))
    dupes = [row for row, n in Counter(tuple(r) for r in t.rows).items() if n > 1]
    for d in dupes:
        issues.append(_issue(Severity.WARNING, "duplicate_row", "identical row appears more than once", p, value=list(d)))

    for ci, col in enumerate(t.header):
        values = [r[ci] for r in t.rows if ci < len(r)]
        present = [v for v in values if v not in (None, "")]
        missing = len(values) - len(present)
        if missing:
            sev = Severity.ERROR if missing == len(values) else Severity.WARNING
            issues.append(_issue(sev, "missing_values", f"{missing}/{len(values)} empty cells in column", p, field=col))
        kind = _column_kind(col, present)
        for v in present:
            if kind == "numeric" and parse_number(v) is None:
                issues.append(_issue(Severity.ERROR, "invalid_number", f"non-numeric value in numeric column '{col}'", p, col, v))
            elif kind == "date" and parse_date(v) is None:
                issues.append(_issue(Severity.ERROR, "invalid_date", f"unparseable date in column '{col}'", p, col, v))
    return issues


def validate_structured(out: StructuredOutput) -> tuple[list[ValidationIssue], int]:
    """Return (issues, records_checked)."""
    issues: list[ValidationIssue] = []
    checked = 0
    for t in out.tables:
        checked += len(t.rows)
        issues += validate_table(t)

    values_by_key: dict[str, set[str]] = {}
    for kv in out.key_values:
        checked += 1
        p = kv.provenance
        if kv.value in (None, ""):
            issues.append(_issue(Severity.ERROR, "missing_value", f"key '{kv.key}' has no value", p, kv.key))
            continue
        if DATE_HINT.search(kv.key) and parse_date(kv.value) is None:
            issues.append(_issue(Severity.ERROR, "invalid_date", f"'{kv.key}' is not a recognised date", p, kv.key, kv.value))
        elif NUMERIC_HINT.search(kv.key) and parse_number(kv.value) is None:
            issues.append(_issue(Severity.ERROR, "invalid_number", f"'{kv.key}' is not numeric", p, kv.key, kv.value))
        values_by_key.setdefault(kv.key.lower(), set()).add(kv.value)
    for key, vals in values_by_key.items():
        if len(vals) > 1:
            issues.append(ValidationIssue(severity=Severity.WARNING, code="conflicting_values",
                                          message=f"key '{key}' has different values in the document", field=key,
                                          value=sorted(vals)))
    for raw in out.raw_records:
        checked += 1
        issues.append(_issue(Severity.WARNING, "unparsed_structured",
                             "structured content kept as raw text (could not parse rows/fields)", raw.provenance))
    return issues, checked
