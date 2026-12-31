"""Figure entities, layout stage (S3): text membership, kind, text roles and caption links.

Runs after layout typing and before the semantic pass, on the page-level figures built by the parser
(src/parsing/figures.py). It never changes element IDs, coordinates, content or element_type. It writes:
  - Figure: kind, chart_type, bbox (the region widened by its own labels), text_element_ids, text_roles,
    caption_element_id / caption_position, reasons;
  - element attributes (additive): figure_id on figure text; figure_text / figure_text_reason on short PARAGRAPH text
    inside a chart or diagram that E2 did not catch (OCR'd chart labels in a raster chart, labels beyond the margin);
    caption_for / caption_position on captions; caption_element_id / caption_position on TABLE elements.

Kind (evidence only; never guessed):
  chart   - vector: axes and (>= 2 bars, a data series, or >= 2 tick marks with >= 2 numeric labels);
            raster: axis lines in the pixels and >= RASTER_CHART_MIN_NUMERIC numeric OCR lines inside the image.
            chart_type "bar" / "line" only when bars / data series were seen (both or neither: None).
  diagram - vector, no axes, >= 2 framed boxes and an arrowhead.
  image   - raster picture without chart evidence (also a picture with vector marks drawn on it).
  figure  - a detected figure the evidence does not type (e.g. raster axes but no readable numbers).
A vector "figure" that only frames ordinary text (a callout box, a dotted border round a heading) is dropped as a
text frame; the remaining figures keep contiguous F IDs in (y0, x0) order.
Captions: CAPTION_RE text ("Figure 3:", "Fig. 2.", "Table 1 -" ...) directly above or below a target on the same page
(gap <= CAPTION_MAX_GAP_PT, horizontal overlap >= CAPTION_MIN_X_OVERLAP of the narrower box). Figure-type prefixes link
to figures, "Table" to TABLE elements. Pairs are assigned one-to-one, closest first.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from src.layout.semantic import CAPTION_RE
from src.models.elements import BoundingBox, DocumentExtraction, Element, ElementType, Figure, PageExtraction

FIGURE_REASON_ENTITY = "text inside a chart or diagram (figure entity)"
MEMBER_INSIDE = 0.6  # share of a text element's box inside the figure region
OUTSIDE_LABEL_GAP_PT = 40.0  # axis titles / tick labels of a chart or diagram may sit this far outside its region
LEGEND_GAP_PT = 14.0  # legend text starts within this distance right of a legend swatch
RASTER_CHART_MIN_NUMERIC = 2
CAPTION_MAX_GAP_PT = 36.0
CAPTION_MIN_X_OVERLAP = 0.5
NUMERIC_LINE_RE = re.compile(r"^[\s+\-−–]*[$€£₹]?\d[\d.,]*\s*[%kKmMbB]?\s*$")
FIGURE_CAPTION_RE = re.compile(r"^\s*(?:figure|fig\.|chart|exhibit|plate)", re.I)
TABLE_CAPTION_RE = re.compile(r"^\s*(?:table|tab\.)", re.I)
TEXT_TYPES = (ElementType.PARAGRAPH, ElementType.TEXT_BLOCK, ElementType.LIST, ElementType.KEY_VALUE)


def _lines(e: Element) -> list[str]:
    return [ln for ln in e.content.splitlines() if ln.strip()]


def _numeric(e: Element) -> bool:
    lines = _lines(e)
    return bool(lines) and all(NUMERIC_LINE_RE.match(ln) for ln in lines)


def _box(b: list[float] | tuple) -> BoundingBox:
    return BoundingBox.from_tuple(tuple(b))


def _x_overlap(a: BoundingBox, b: BoundingBox) -> float:
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))


def _y_overlap(a: BoundingBox, b: BoundingBox) -> float:
    return max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))


def _contains_centre(outer: BoundingBox, inner: BoundingBox) -> bool:
    cx, cy = (inner.x0 + inner.x1) / 2, (inner.y0 + inner.y1) / 2
    return outer.x0 <= cx <= outer.x1 and outer.y0 <= cy <= outer.y1


def _near_outside(c: BoundingBox, f: BoundingBox) -> bool:
    """Beside the figure (vertical overlap, horizontal gap <= OUTSIDE_LABEL_GAP_PT) or below / above it."""
    side = _y_overlap(c, f) > 0 and max(f.x0 - c.x1, c.x0 - f.x1) <= OUTSIDE_LABEL_GAP_PT
    under = _x_overlap(c, f) > 0 and max(f.y0 - c.y1, c.y0 - f.y1) <= OUTSIDE_LABEL_GAP_PT
    return side or under


def _members(page: PageExtraction, figures: list[Figure]) -> dict[str, list[Element]]:
    """figure_id -> text elements of the figure (each element in at most one figure)."""
    out: dict[str, list[Element]] = {f.figure_id: [] for f in figures}
    for e in page.elements:
        c = e.coordinates
        if (not c or e.element_type not in TEXT_TYPES or CAPTION_RE.match(e.content)
                or e.attributes.get("toc_entries")):
            continue
        best: tuple[float, Figure] | None = None
        for f in figures:
            inside = c.overlap_fraction(f.bbox)
            hint = e.attributes.get("figure_region")
            # the parser's hint names this figure's region (the hint box is the region widened by a margin)
            hinted = bool(hint) and _contains_centre(_box(hint), f.bbox)
            ocr = bool(e.attributes.get("ocr_region")) and bool(f.image_element_ids) and inside >= MEMBER_INSIDE
            # axis titles / labels beyond the margin: only for charts with axes
            outside = bool(e.attributes.get("figure_text")) and bool(f.evidence.get("axes")) and _near_outside(c, f.bbox)
            score = inside + (1.0 if hinted else 0.0) + (1.0 if ocr else 0.0)
            if inside >= MEMBER_INSIDE or hinted or ocr or outside:
                if best is None or score > best[0]:
                    best = (score, f)
        if best is not None:
            out[best[1].figure_id].append(e)
    return out


def _kind(f: Figure, members: list[Element]) -> tuple[str, str | None, list[str]]:
    ev = f.evidence
    numeric = [e for e in members if _numeric(e)]
    numeric_lines = sum(len(_lines(e)) for e in numeric)
    if "vector" in f.source and ev.get("axes"):
        bars, series, ticks = ev.get("bars", 0), ev.get("series_lines", 0), ev.get("tick_marks", 0)
        if bars >= 2 or series >= 1 or (ticks >= 2 and numeric_lines >= 2):
            chart_type = "bar" if bars >= 2 and not series else "line" if series and bars < 2 else None
            why = [f"axes with {bars} bars, {series} data series, {ticks} tick marks, {numeric_lines} numeric labels"]
            return "chart", chart_type, why
    if f.source == "vector" and not ev.get("axes") and len(ev.get("boxes", [])) >= 2 and ev.get("arrowheads", 0) >= 1:
        return "diagram", None, [f"{len(ev['boxes'])} framed boxes, {ev['arrowheads']} arrowheads, no axes"]
    if f.image_element_ids:
        ocr_numeric = sum(len(_lines(e)) for e in numeric if e.attributes.get("ocr_region"))
        if ev.get("raster_axes") and ocr_numeric >= RASTER_CHART_MIN_NUMERIC:
            return "chart", None, [f"axis lines in the image and {ocr_numeric} numeric OCR labels"]
        if ev.get("raster_axes"):
            return "figure", None, ["axis-like lines in the image but no readable numeric labels: type not settled"]
        return "image", None, ["embedded picture without chart evidence"]
    return "figure", None, ["vector figure without chart or diagram evidence: type not settled"]


def _text_frame(page: PageExtraction, f: Figure, members: list[Element]) -> bool:
    """A vector frame around ordinary text (callout box, bordered or dotted heading) is not a figure.

    Only for the untyped vector kind "figure": no figure text inside, but the region frames at least one element
    that layout kept as ordinary text (heading, paragraph, list ...). A vector drawing without text stays a figure.
    """
    if f.kind != "figure" or f.source != "vector" or any(e.attributes.get("figure_text") for e in members):
        return False
    return any(e.coordinates and e.element_type not in (ElementType.IMAGE, ElementType.TABLE)
               and not e.attributes.get("figure_text") and _contains_centre(f.bbox, e.coordinates)
               for e in page.elements)


def _role(e: Element, f: Figure) -> str:
    c, ev = e.coordinates, f.evidence
    if e.attributes.get("rotated_text"):
        return "axis_title"
    for s in ev.get("legend_swatches", []):
        sw = _box(s)
        if 0 <= c.x0 - sw.x1 <= LEGEND_GAP_PT and _y_overlap(c, sw) > 0:
            return "legend"
    axis = ev.get("axis")
    if f.kind == "chart" and axis:
        cx, cy = (c.x0 + c.x1) / 2, (c.y0 + c.y1) / 2
        outside = cx < axis["x"] or cy > axis["y"]
        if _numeric(e):
            return "tick_label" if outside else "data_label"
        if cy > axis["y"]:
            return "category_label"
    if f.kind == "chart" and _numeric(e):
        return "tick_label"
    if f.kind == "diagram" and any(_box(b).intersection_area(c) > 0 for b in ev.get("boxes", [])):
        return "box_label"
    return "label"


def _caption_links(page: PageExtraction, figures: list[Figure]) -> None:
    tables = [e for e in page.elements if e.element_type == ElementType.TABLE and e.coordinates]
    captions = [e for e in page.elements if e.coordinates and CAPTION_RE.match(e.content)
                and e.element_type not in (ElementType.HEADER, ElementType.FOOTER)]
    pairs: list[tuple[float, int, str, Element, Any]] = []
    for k, cap in enumerate(captions):
        targets = (figures if FIGURE_CAPTION_RE.match(cap.content) else
                   tables if TABLE_CAPTION_RE.match(cap.content) else [])
        for t in targets:
            box = t.bbox if isinstance(t, Figure) else t.coordinates
            c = cap.coordinates
            if _x_overlap(c, box) < CAPTION_MIN_X_OVERLAP * min(c.x1 - c.x0, box.x1 - box.x0):
                continue
            below, above = c.y0 - box.y1, box.y0 - c.y1
            for gap, where in ((below, "below"), (above, "above")):
                if -4.0 <= gap <= CAPTION_MAX_GAP_PT:
                    pairs.append((max(gap, 0.0), k, where, cap, t))
    used_caps: set[int] = set()
    used_targets: set[int] = set()
    for gap, k, where, cap, t in sorted(pairs, key=lambda p: (p[0], p[1])):
        if k in used_caps or id(t) in used_targets:
            continue
        used_caps.add(k)
        used_targets.add(id(t))
        if isinstance(t, Figure):
            t.caption_element_id, t.caption_position = cap.element_id, where
            cap.attributes["caption_for"] = t.figure_id
        else:
            t.attributes["caption_element_id"] = cap.element_id
            t.attributes["caption_position"] = where
            cap.attributes["caption_for"] = t.element_id
        cap.attributes["caption_position"] = where


def assign_figures(extraction: DocumentExtraction) -> Counter:
    """Fill the parser's figure entities (see the module docstring). Returns counts per kind."""
    from src.layout.analyzer import FIGURE_TEXT_MAX_CHARS, FIGURE_TEXT_MAX_LINES  # local: analyzer imports this module
    counts: Counter = Counter()
    for page in extraction.pages:
        figures = page.figures
        if not figures:
            _caption_links(page, [])  # table captions on pages without figures (S5)
            continue
        members = _members(page, figures)
        typed: list[tuple[Figure, list[Element]]] = []
        for f in figures:
            mine = members[f.figure_id]
            f.kind, f.chart_type, why = _kind(f, mine)
            f.reasons = [r for r in f.reasons if not r.startswith("kind: ")] + [f"kind: {r}" for r in why]
            if _text_frame(page, f, mine):
                counts["text_frame_dropped"] += 1
                continue
            typed.append((f, mine))
        if len(typed) != len(figures):  # keep F IDs contiguous; no element refers to a figure yet
            for n, (f, _) in enumerate(typed, 1):
                f.figure_id = f"{f.figure_id.rsplit('_F', 1)[0]}_F{n:03d}"
            page.figures = figures = [f for f, _ in typed]
        for f, mine in typed:
            keep = []
            for e in mine:
                if not e.attributes.get("figure_text") and f.kind in ("chart", "diagram"):
                    lines = e.attributes.get("line_info") or _lines(e)
                    if (e.element_type == ElementType.PARAGRAPH and len(e.content.strip()) <= FIGURE_TEXT_MAX_CHARS
                            and len(lines) <= FIGURE_TEXT_MAX_LINES):
                        e.attributes["figure_text"] = True
                        e.attributes["figure_text_reason"] = FIGURE_REASON_ENTITY
                if e.attributes.get("figure_text"):
                    keep.append(e)
            f.text_element_ids = [e.element_id for e in keep]
            f.text_roles = {e.element_id: _role(e, f) for e in keep}
            for e in keep:
                e.attributes["figure_id"] = f.figure_id
            if keep and f.kind in ("chart", "diagram"):  # the region includes its own labels
                b = f.bbox
                f.bbox = BoundingBox(x0=min([b.x0] + [e.coordinates.x0 for e in keep]),
                                     y0=min([b.y0] + [e.coordinates.y0 for e in keep]),
                                     x1=max([b.x1] + [e.coordinates.x1 for e in keep]),
                                     y1=max([b.y1] + [e.coordinates.y1 for e in keep]))
            counts[f.kind] += 1
        _caption_links(page, figures)
    return counts
