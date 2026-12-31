"""Signature blocks and stamps on digital pages (S4): evidence from vector paths, text colour and images.

Writes attributes only (no element is added, removed, moved or retyped):
  - text of a signature block: attributes.signature = {line, ink, label, region, reasons}
      line   - the signature line (a thin isolated horizontal rule, or a run of underscores in a text label);
      ink    - "vector strokes" (curved / free-hand paths just above the line), "image" (an embedded picture just above
               the line; that IMAGE element gets attributes.signature_ink = True) or None;
      label  - the text of a "Signature" / "Signed" / "Authorised signatory" label next to the line, or None.
    A block is a signature block only with a line AND (ink OR a label). This is the presence of a signature region,
    not recognition or verification of a handwritten signature.
  - text of a stamp: attributes.stamp = {evidence, region, colour}. Evidence: coloured ink (not grey / black),
    rotated text, a frame (rectangle or ellipse) in the same colour around it, stamp wording or a date.
    A stamp needs coloured text and at least STAMP_MIN_EVIDENCE of the four, so coloured headings, links and
    callout boxes are not stamps; logos and other images are never stamps here (text only).
Scanned pages have no colour or path information: nothing is marked there (OCR text keeps its layout labels).
"""

from __future__ import annotations

import re
from typing import Any

from src.models.elements import Element, ElementType

Box = tuple[float, float, float, float]

SIG_LINE_MIN_PT, SIG_LINE_MAX_PT = 60.0, 320.0  # signature line length
SIG_LINE_MAX_THICKNESS = 2.0
SIG_LINE_STACK_GAP_PT = 30.0  # another rule of similar extent this close above / below: a table or form grid, not a line
SIG_INK_ABOVE_PT = 70.0  # ink sits within this distance above the line ...
SIG_INK_BELOW_TOL_PT = 4.0  # ... and may cross it by this much
SIG_INK_MIN_HEIGHT_PT = 6.0
SIG_INK_MAX_IMAGE_AREA_RATIO = 0.05
SIG_TEXT_BELOW_PT = 24.0  # the signer's name / title starts within this distance below the line
SIG_LABEL_GAP_PT = 30.0  # a "Signature:" label left of the line (same baseline) or right above / below it
SIG_TEXT_MAX_WORDS = 12
SIG_TEXT_MAX_LINES = 3
SIG_LABEL_RE = re.compile(r"^\s*(?:signature|signed|sign\s+here|signatory|authori[sz]ed\s+(?:signatory|signature)|"
                          r"authori[sz]ed\s+by|signed\s+by)\b", re.I)
UNDERSCORE_RE = re.compile(r"_{8,}")

STAMP_MIN_SATURATION = 0.3  # max - min of the RGB channels (0-1): grey and black text are not "coloured"
STAMP_MIN_EVIDENCE = 3  # of: coloured, rotated, same-colour frame, stamp wording / date (coloured is required)
STAMP_FRAME_COLOUR_TOL = 0.35  # RGB distance between the frame stroke and the text colour
STAMP_FRAME_MIN_PT, STAMP_FRAME_MAX_PT = 30.0, 260.0
STAMP_MAX_WORDS = 8
STAMP_WORDS_RE = re.compile(
    r"\b(?:approved|paid|received|rejected|void|cancell?ed|confidential|certified|verified|copy|original|draft|urgent|"
    r"filed|entered|posted|accepted|declined|checked|inspected|passed|completed|scanned|processed|reviewed)\b", re.I)
DATE_RE = re.compile(
    r"\b(?:\d{1,2}[\s.-]+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?[\s.-]+\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}|"
    r"\d{4}-\d{2}-\d{2}|\d{1,2}[/.]\d{1,2}[/.]\d{2,4})\b", re.I)


def _box(e: Element) -> Box:
    c = e.coordinates
    return c.x0, c.y0, c.x1, c.y1


def _path_box(p: dict[str, Any]) -> Box:
    x0, y0, x1, y1 = (float(v) for v in p["rect"])
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _x_overlap(a: Box, b: Box) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0]))


def _rgb(value: Any) -> tuple[float, float, float] | None:
    if value is None:
        return None
    if isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        return tuple(int(value[k:k + 2], 16) / 255 for k in (1, 3, 5))  # type: ignore[return-value]
    if isinstance(value, (tuple, list)) and len(value) == 3:
        return tuple(float(v) for v in value)  # type: ignore[return-value]
    return None


def _coloured(rgb: tuple[float, float, float] | None) -> bool:
    return rgb is not None and max(rgb) - min(rgb) >= STAMP_MIN_SATURATION


def _words(e: Element) -> int:
    return len(e.content.split())


# ---------------- signatures ----------------

def signature_lines(paths: list[dict[str, Any]]) -> list[Box]:
    """Thin isolated horizontal rules of signature-line length (not part of a stack of rules or a grid)."""
    rules: list[Box] = []
    verticals: list[Box] = []
    for p in paths:
        if (p.get("width") or 1.0) > SIG_LINE_MAX_THICKNESS * 2:
            continue
        for item in p.get("items", []):
            if item[0] == "l":
                (ax, ay), (bx, by) = (float(v) for v in item[1]), (float(v) for v in item[2])
                if abs(ay - by) <= 0.5:
                    rules.append((min(ax, bx), (ay + by) / 2, max(ax, bx), (ay + by) / 2))
                elif abs(ax - bx) <= 0.5:
                    verticals.append(((ax + bx) / 2, min(ay, by), (ax + bx) / 2, max(ay, by)))
            elif item[0] == "re":
                x0, y0, x1, y1 = (float(v) for v in item[1])
                if y1 - y0 <= SIG_LINE_MAX_THICKNESS and x1 - x0 > 10 * max(y1 - y0, 0.1):
                    rules.append((x0, (y0 + y1) / 2, x1, (y0 + y1) / 2))
                elif x1 - x0 > SIG_LINE_MAX_THICKNESS:  # a box's edges count as verticals (grids, frames)
                    verticals += [(x0, y0, x0, y1), (x1, y0, x1, y1)]
    out: list[Box] = []
    for r in rules:
        length = r[2] - r[0]
        if not SIG_LINE_MIN_PT <= length <= SIG_LINE_MAX_PT:
            continue
        stacked = any(o is not r and abs(o[1] - r[1]) <= SIG_LINE_STACK_GAP_PT and abs(o[1] - r[1]) > 0.5
                      and _x_overlap(o, r) >= 0.5 * length for o in rules)
        touched = any(r[0] - 1 <= v[0] <= r[2] + 1 and v[1] - 1 <= r[1] <= v[3] + 1 for v in verticals)
        if not stacked and not touched:
            out.append(r)
    return out


def _stroke_box(p: dict[str, Any]) -> Box:
    """Extent of the drawn stroke: Bezier curves sampled (a path's rect spans the control points)."""
    pts: list[tuple[float, float]] = []
    for it in p.get("items", []):
        if it[0] == "c":
            (x0, y0), (x1, y1), (x2, y2), (x3, y3) = ((float(q[0]), float(q[1])) for q in it[1:5])
            for k in range(11):
                t = k / 10
                a, b, c, d = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3
                pts.append((a * x0 + b * x1 + c * x2 + d * x3, a * y0 + b * y1 + c * y2 + d * y3))
        elif it[0] == "l":
            pts += [(float(it[1][0]), float(it[1][1])), (float(it[2][0]), float(it[2][1]))]
    if not pts:
        return _path_box(p)
    return min(x for x, _ in pts), min(y for _, y in pts), max(x for x, _ in pts), max(y for _, y in pts)


def _ink_paths(paths: list[dict[str, Any]], line: Box) -> list[Box]:
    """Free-hand strokes above a line: paths with curves or several slanted segments, not rectangles."""
    out = []
    for p in paths:
        items = p.get("items", [])
        curves = sum(1 for it in items if it[0] == "c")
        slanted = sum(1 for it in items if it[0] == "l" and abs(float(it[1][0]) - float(it[2][0])) > 0.5
                      and abs(float(it[1][1]) - float(it[2][1])) > 0.5)
        if not curves and slanted < 3:
            continue
        b = _stroke_box(p)
        h = b[3] - b[1]
        if h < SIG_INK_MIN_HEIGHT_PT:
            continue
        # handwriting may dip below the line by a third of its height
        if (line[1] - SIG_INK_ABOVE_PT <= b[1] and b[3] <= line[1] + max(SIG_INK_BELOW_TOL_PT, h / 3)
                and _x_overlap(b, line) > 0):
            out.append(b)
    return out


def _ink_image(images: list[Element], line: Box, page_area: float) -> Element | None:
    for img in images:
        if not img.coordinates or img.coordinates.area / page_area > SIG_INK_MAX_IMAGE_AREA_RATIO:
            continue
        b = _box(img)
        if (line[1] - SIG_INK_ABOVE_PT <= b[1] and b[3] <= line[1] + SIG_INK_BELOW_TOL_PT * 2
                and _x_overlap(b, line) >= 0.5 * (b[2] - b[0])):
            return img
    return None


def _label_near(blocks: list[Element], line: Box) -> Element | None:
    for b in blocks:
        if not b.coordinates or not SIG_LABEL_RE.match(b.content):
            continue
        x0, y0, x1, y1 = _box(b)
        left = 0 <= line[0] - x1 <= SIG_LABEL_GAP_PT and y0 - 4 <= line[1] <= y1 + 4
        above_below = _x_overlap((x0, y0, x1, y1), line) > 0 and (
            0 <= line[1] - y1 <= SIG_LABEL_GAP_PT or 0 <= y0 - line[1] <= SIG_LABEL_GAP_PT)
        if left or above_below:
            return b
    return None


def _underscore_lines(blocks: list[Element]) -> list[tuple[Box, Element]]:
    """'Signature: ____________' typed as text: the underscores are the line, the block is its label."""
    out = []
    for b in blocks:
        if b.coordinates and SIG_LABEL_RE.match(b.content) and UNDERSCORE_RE.search(b.content):
            x0, y0, x1, y1 = _box(b)
            out.append(((x0, y1, x1, y1), b))
    return out


def mark_signatures(blocks: list[Element], images: list[Element], paths: list[dict[str, Any]],
                    page_area: float) -> int:
    """Mark signature-block text (see the module docstring). Returns the number of signature regions."""
    lines: list[tuple[Box, Element | None]] = [(ln, None) for ln in signature_lines(paths)]
    lines += _underscore_lines(blocks)
    found = 0
    for line, typed_label in lines:
        ink_boxes = _ink_paths(paths, line)
        ink_img = None if ink_boxes else _ink_image(images, line, page_area)
        label = typed_label or _label_near(blocks, line)
        ink = "vector strokes" if ink_boxes else "image" if ink_img is not None else None
        if ink is None and label is None:
            continue  # a rule alone (under a heading, before a footnote) is not a signature line
        # names / titles under the line (side-by-side blocks on one baseline may be one text element: overlap is
        # measured against the shorter of the two)
        text = [b for b in blocks if b.coordinates and b is not label
                and 0 <= b.coordinates.y0 - line[1] + 2 <= SIG_TEXT_BELOW_PT
                and _x_overlap(_box(b), line) >= 0.5 * min(b.coordinates.x1 - b.coordinates.x0, line[2] - line[0])
                and _words(b) <= SIG_TEXT_MAX_WORDS and len(b.attributes.get("lines") or [1]) <= SIG_TEXT_MAX_LINES]
        members = text + ([label] if label is not None else [])
        if not members:
            continue
        parts = [line] + ink_boxes + ([_box(ink_img)] if ink_img is not None else []) + [_box(b) for b in members]
        region = [round(v, 1) for v in (min(p[0] for p in parts), min(p[1] for p in parts),
                                         max(p[2] for p in parts), max(p[3] for p in parts))]
        reasons = [f"signature line {line[2] - line[0]:.0f} pt"]
        if ink:
            reasons.append(f"ink above the line ({ink})")
        if label is not None:
            reasons.append("signature label")
        info = {"line": [round(v, 1) for v in line], "ink": ink, "label": label.content.strip() if label else None,
                "region": region, "reasons": reasons}
        for b in members:
            old = b.attributes.get("signature")
            if old:  # one element under two signature lines: one block with the evidence of both
                r0, r1 = old["region"], info["region"]
                b.attributes["signature"] = {
                    "line": old["line"], "ink": old["ink"] or info["ink"], "label": old["label"] or info["label"],
                    "region": [min(r0[0], r1[0]), min(r0[1], r1[1]), max(r0[2], r1[2]), max(r0[3], r1[3])],
                    "reasons": old["reasons"] + [r for r in info["reasons"] if r not in old["reasons"]]}
            else:
                b.attributes["signature"] = info
        if ink_img is not None:
            ink_img.attributes["signature_ink"] = True
        found += 1
    return found


# ---------------- stamps ----------------

def _frames(paths: list[dict[str, Any]]) -> list[tuple[Box, tuple[float, float, float]]]:
    """Coloured outlines (a rectangle or a closed curve) of stamp size."""
    out = []
    for p in paths:
        colour = _rgb(p.get("color"))
        if not _coloured(colour):
            continue
        items = p.get("items", [])
        if not any(it[0] in ("re", "qu") for it in items) and sum(1 for it in items if it[0] == "c") < 4:
            continue
        b = _path_box(p)
        w, h = b[2] - b[0], b[3] - b[1]
        if STAMP_FRAME_MIN_PT <= w <= STAMP_FRAME_MAX_PT and STAMP_FRAME_MIN_PT / 2 <= h <= STAMP_FRAME_MAX_PT:
            out.append((b, colour))
    return out


def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def mark_stamps(blocks: list[Element], paths: list[dict[str, Any]]) -> int:
    """Mark stamp text (see the module docstring). Returns the number of stamp elements."""
    frames = _frames(paths)
    found = 0
    for b in blocks:
        colour = _rgb(b.attributes.get("text_color"))
        if not b.coordinates or not _coloured(colour) or _words(b) > STAMP_MAX_WORDS:
            continue
        cx, cy = (b.coordinates.x0 + b.coordinates.x1) / 2, (b.coordinates.y0 + b.coordinates.y1) / 2
        frame = next((f for f, fc in frames if f[0] <= cx <= f[2] and f[1] <= cy <= f[3]
                      and _dist(fc, colour) <= STAMP_FRAME_COLOUR_TOL), None)
        evidence = ["coloured text"]
        if b.attributes.get("rotated_text"):
            evidence.append("rotated")
        if frame is not None:
            evidence.append("same-colour frame")
        if STAMP_WORDS_RE.search(b.content) or DATE_RE.search(b.content):
            evidence.append("stamp wording or date")
        if len(evidence) < STAMP_MIN_EVIDENCE:
            continue
        region = frame or _box(b)
        b.attributes["stamp"] = {"evidence": evidence, "region": [round(v, 1) for v in region],
                                 "colour": b.attributes.get("text_color")}
        found += 1
    return found


def mark_signatures_and_stamps(blocks: list[Element], images: list[Element], paths: list[dict[str, Any]],
                               page_area: float) -> tuple[int, int]:
    text = [b for b in blocks if b.element_type != ElementType.IMAGE]
    return mark_signatures(text, images, paths, page_area or 1.0), mark_stamps(text, paths)


__all__ = ["mark_signatures_and_stamps", "mark_signatures", "mark_stamps", "signature_lines"]
