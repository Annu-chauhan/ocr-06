"""Tables without a full grid (S5): horizontal-rule tables and borderless (aligned-column) tables on digital pages.

pdfplumber finds tables drawn as a grid of lines. Two more layouts are built here from the page's words, as TABLE
elements of the same shape (attributes rows / n_rows / n_cols / table_index), so captions, structured output and the
rule classifier treat them like any other table:

  horizontal_rules - >= RULE_TABLE_MIN_RULES thin horizontal rules with the same extent (parsing.digital._rule_groups)
                     and words between the first and last rule forming >= 2 rows of >= 2 cells;
  aligned_columns  - no rules: >= BORDERLESS_MIN_ROWS consecutive lines that each split into >= 2 cells (word gaps
                     > CELL_GAP x word height) on shared columns. Accepted only with >= 3 columns, or 2 columns where a
                     text header sits over a mostly numeric last column; cells must be short (a two-column page of
                     running text is not a table), and key-value blocks, contents lines (dot leaders), bullet lists and
                     text inside figures or images are rejected.

Columns come from whitespace: the x-intervals covered by data cells are merged across rows and every gap between
them is a column boundary (left-, right- and centre-aligned columns alike). Cells keep their words verbatim; a header
cell spanning two columns is kept in the first. Uncertain regions are left as text: recall is never bought with
guesses. Text blocks mostly inside a new table are merged into it like pdfplumber tables (attributes.merged_text_blocks).
"""

from __future__ import annotations

import re
import statistics
from typing import Any

from src.models.elements import BoundingBox, Element, ElementType, ExtractionSource

Box = tuple[float, float, float, float]
Word = tuple  # PyMuPDF word: (x0, y0, x1, y1, text, block, line, word)

CELL_GAP = 0.6  # x word height; normal word spacing is ~0.25-0.3
COLUMN_JOIN_PT = 2.0  # data-cell intervals closer than this are one column
MIN_FILL = 0.6  # share of non-empty cells
BORDERLESS_MIN_ROWS = 3  # including the header row
BORDERLESS_ROW_GAP = 2.2  # x line height between consecutive rows of one table
BORDERLESS_MAX_MEDIAN_WORDS = 4
BORDERLESS_MAX_CELL_CHARS = 40
BORDERLESS_NUMERIC_SHARE = 0.6
NUMERIC_RE = re.compile(r"^[\s(+\-−–]*[$€£₹]?\d[\d.,]*\s*[%)kKmMbB]?\s*$")
LEADER_RE = re.compile(r"(?:\.\s?){4,}|…{2,}|_{4,}")
BULLET_RE = re.compile(r"^[•·▪◦‣\-–—*●○■□►]$|^\(?\d{1,2}[.)]$|^\(?[a-z][.)]$")


def _height(w: Word) -> float:
    return max(w[3] - w[1], 1.0)


def word_lines(words: list[Word]) -> list[list[Word]]:
    """Words grouped into visual lines (centre y within half a word height), each sorted left to right."""
    lines: list[list[Word]] = []
    for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        cy = (w[1] + w[3]) / 2
        if lines and abs(cy - statistics.fmean((v[1] + v[3]) / 2 for v in lines[-1])) <= 0.5 * _height(w):
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(ln, key=lambda w: w[0]) for ln in lines]


def line_cells(line: list[Word]) -> list[tuple[float, float, str]]:
    """(x0, x1, text) per cell: words further apart than CELL_GAP x word height start a new cell."""
    cells: list[list[Word]] = [[line[0]]]
    for a, b in zip(line, line[1:]):
        if b[0] - a[2] > CELL_GAP * max(_height(a), _height(b)):
            cells.append([b])
        else:
            cells[-1].append(b)
    return [(c[0][0], c[-1][2], " ".join(w[4] for w in c)) for c in cells]


def columns(rows: list[list[tuple[float, float, str]]]) -> list[list[float]]:
    """Column intervals from data rows (the first row is a header when there are >= 3 rows)."""
    data = rows[1:] if len(rows) >= 3 else rows
    merged: list[list[float]] = []
    for a, b in sorted((c[0], c[1]) for row in data for c in row):
        if merged and a <= merged[-1][1] + COLUMN_JOIN_PT:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def grid(rows: list[list[tuple[float, float, str]]], cols: list[list[float]]) -> list[list[str | None]]:
    out = []
    for row in rows:
        cells: list[list[str]] = [[] for _ in cols]
        for x0, x1, text in row:
            overlaps = [max(0.0, min(x1, c[1]) - max(x0, c[0])) for c in cols]
            if max(overlaps) > 0:
                k = overlaps.index(max(overlaps)) if sum(o > 0 for o in overlaps) == 1 else \
                    next(i for i, o in enumerate(overlaps) if o > 0)  # spanning header cell: first column
            else:
                cx = (x0 + x1) / 2
                k = min(range(len(cols)), key=lambda i: abs((cols[i][0] + cols[i][1]) / 2 - cx))
            cells[k].append(text)
        out.append([" ".join(c) or None for c in cells])
    return out


def _fill(table: list[list[str | None]]) -> float:
    cells = [c for row in table for c in row]
    return sum(1 for c in cells if c) / len(cells) if cells else 0.0


def _element(document_id: str, page_number: int, box: Box, table: list[list[str | None]], method: str,
             evidence: dict[str, Any], index: int) -> Element:
    return Element(
        element_id="", document_id=document_id, page_number=page_number, element_type=ElementType.TABLE,
        content="\n".join(" | ".join(c or "" for c in r) for r in table), source=ExtractionSource.PYMUPDF,
        coordinates=BoundingBox.from_tuple(box),
        attributes={"rows": table, "n_rows": len(table), "n_cols": max(len(r) for r in table), "table_index": index,
                    "table_method": method, "table_evidence": evidence})


def _overlaps(box: Box, others: list[BoundingBox], share: float = 0.3) -> bool:
    b = BoundingBox.from_tuple(box)
    return any(b.overlap_fraction(o) >= share or o.overlap_fraction(b) >= share for o in others)


def rule_tables(words: list[Word], rule_groups: list[list[Box]], exclude: list[BoundingBox], document_id: str,
                page_number: int, first_index: int) -> list[Element]:
    """TABLE elements for horizontal-rule tables (rule_groups: parsing.digital._rule_groups)."""
    out = []
    for g in rule_groups:
        box = (min(r[0] for r in g), g[0][1], max(r[2] for r in g), g[-1][3])
        if box[3] - box[1] <= 0 or _overlaps(box, exclude):
            continue
        inside = [w for w in words if box[0] - 2 <= (w[0] + w[2]) / 2 <= box[2] + 2 and box[1] < (w[1] + w[3]) / 2 < box[3]]
        if not inside:
            continue
        rows = [line_cells(ln) for ln in word_lines(inside)]
        multi = [r for r in rows if len(r) >= 2]
        cols = columns(rows)
        if len(multi) < 2 or len(multi) < 0.5 * len(rows) or len(cols) < 2:
            continue
        table = grid(rows, cols)
        if _fill(table) < MIN_FILL:
            continue
        evidence = {"rules": len(g), "rows": len(table), "columns": len(cols)}
        out.append(_element(document_id, page_number, box, table, "horizontal_rules", evidence,
                            first_index + len(out)))
    return out


def _numeric(text: str | None) -> bool:
    return bool(text) and bool(NUMERIC_RE.match(text))


def _borderless_ok(rows: list[list[tuple[float, float, str]]], table: list[list[str | None]],
                   n_cols: int) -> str | None:
    """Why the run is a table, or None."""
    if len(table) < BORDERLESS_MIN_ROWS or n_cols < 2 or _fill(table) < MIN_FILL:
        return None
    texts = [c[2] for row in rows for c in row]
    if any(LEADER_RE.search(t) for t in texts):
        return None  # table of contents / form lines
    if sum(1 for row in rows if row[0][2].rstrip().endswith(":")) >= 0.5 * len(rows):
        return None  # key: value block
    if all(BULLET_RE.match(row[0][2].strip()) for row in rows[1:]):
        return None  # list items
    if statistics.median(len(t.split()) for t in texts) > BORDERLESS_MAX_MEDIAN_WORDS or \
            max(len(t) for t in texts) > BORDERLESS_MAX_CELL_CHARS:
        return None  # running text in columns
    if n_cols >= 3:
        return f"{n_cols} aligned columns, {len(table)} rows"
    header, data = table[0], table[1:]
    numeric = sum(1 for r in data if _numeric(r[-1]))
    if header[-1] and not _numeric(header[-1]) and len(data) >= 3 and numeric >= BORDERLESS_NUMERIC_SHARE * len(data):
        return f"2 aligned columns, text header over a numeric column ({numeric}/{len(data)} rows)"
    return None


def aligned_tables(words: list[Word], exclude: list[BoundingBox], document_id: str, page_number: int,
                   first_index: int) -> list[Element]:
    """TABLE elements for borderless tables (see the module docstring)."""
    free = [w for w in words if not any(o.x0 - 1 <= (w[0] + w[2]) / 2 <= o.x1 + 1 and o.y0 - 1 <= (w[1] + w[3]) / 2
                                        <= o.y1 + 1 for o in exclude)]
    lines = word_lines(free)
    runs: list[list[list[Word]]] = []
    for ln in lines:
        multi = len(line_cells(ln)) >= 2
        h = statistics.fmean(_height(w) for w in ln)
        prev = runs[-1][-1] if runs else None
        joins = (prev is not None and multi and len(line_cells(prev)) >= 2
                 and ln[0][1] - max(w[3] for w in prev) <= BORDERLESS_ROW_GAP * h
                 and min(ln[-1][2], prev[-1][2]) > max(ln[0][0], prev[0][0]))
        if joins:
            runs[-1].append(ln)
        elif multi:
            runs.append([ln])
        else:
            runs.append([ln])  # a single-cell line ends any run
    out = []
    for run in runs:
        rows = [line_cells(ln) for ln in run]
        if len(rows) < BORDERLESS_MIN_ROWS or any(len(r) < 2 for r in rows):
            continue
        cols = columns(rows)
        table = grid(rows, cols)
        why = _borderless_ok(rows, table, len(cols))
        if why is None:
            continue
        box = (min(ln[0][0] for ln in run), min(w[1] for w in run[0]), max(ln[-1][2] for ln in run),
               max(w[3] for w in run[-1]))
        out.append(_element(document_id, page_number, box, table, "aligned_columns",
                            {"rows": len(table), "columns": len(cols), "reason": why}, first_index + len(out)))
    return out
