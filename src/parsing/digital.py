"""Digital page parser: PyMuPDF text blocks (+ font info, coordinates) and pdfplumber tables."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Any

import pdfplumber
import pymupdf

from src.models.elements import BoundingBox, Element, ElementType, ExtractionSource

logger = logging.getLogger(__name__)

BOLD_FLAG = 16
TABLE_OVERLAP_DROP = 0.6  # text block mostly inside a table is represented by the table element

# Math fonts (TeX Computer Modern math/symbol/extension, AMS symbols, Symbol, OpenType math fonts). The subset
# prefix ("ABCDEF+") is stripped first. Used only as a layout feature (attributes.math_font_share).
MATH_FONT_RE = re.compile(r"^(?:cmmi|cmsy|cmex|cmbsy|cmmib|msam|msbm|eufm|eusm|rsfs|stmary|wasy|symbol|mt ?extra)"
                          r"|math", re.I)
# A block's main text direction differing from the page's main direction by more than this is "rotated text"
# (axis titles, margin stamps). Relative to the page, so pages with /Rotate set are handled the same way.
ROTATED_TEXT_MIN_DEGREES = 10.0

# Figure areas from vector drawings: paths closer than FIGURE_GAP_PT are grouped. A group is a figure area only if it
# has >= FIGURE_MIN_PATHS paths, >= FIGURE_MIN_NON_RULE_PATHS of them are not thin horizontal rules (so tables drawn
# with horizontal rules only are never figures), covers FIGURE_MIN/MAX_AREA_RATIO of the page and is not mostly a
# detected table. Paths covering >= FIGURE_LARGE_PATH_RATIO of the page (backgrounds, page frames) and long thin
# rules spanning >= FIGURE_LONG_RULE_RATIO of the page (column separators) are ignored, so they never join groups.
# Embedded images below FIGURE_MAX_AREA_RATIO of the page are figure areas too.
FIGURE_GAP_PT = 8.0
FIGURE_MIN_PATHS = 8
FIGURE_MIN_NON_RULE_PATHS = 3
FIGURE_MIN_AREA_RATIO = 0.01
FIGURE_MAX_AREA_RATIO = 0.9
FIGURE_LARGE_PATH_RATIO = 0.5
FIGURE_LONG_RULE_RATIO = 0.5
FIGURE_RULE_MAX_THICKNESS = 2.0
FIGURE_TABLE_OVERLAP = 0.5
FIGURE_MAX_DRAWINGS = 20000  # above this, figure detection is skipped for the page (warning recorded)
FIGURE_TEXT_MIN_INSIDE = 0.6  # share of a text block's area inside a figure area to record figure_region
# Axis tick labels and axis titles sit just outside the drawn paths (left of the y axis, below the x axis): drawing
# areas are widened by this margin when testing text containment. Image areas are used as they are.
FIGURE_LABEL_MARGIN_PT = 16.0
# Axis tick labels further out than that margin (long numbers, wide gaps): a one-line numeric block (FIGURE_AXIS_*)
# beside a drawing area - left / right of it with its vertical centre within the area's height, or below it with its
# horizontal centre within the area's width - at most FIGURE_AXIS_LABEL_GAP_PT away. Marked only when >=
# FIGURE_AXIS_MIN_LABELS such blocks on the same side are aligned (same left or right edge, or same baseline, within
# FIGURE_AXIS_ALIGN_PT): a tick-label column or row. A single number (page number, reference) is never marked.
# With tick evidence from the paths (S3; always passed by parse_page), each label must also line up with a tick mark
# or gridline of that axis within FIGURE_AXIS_TICK_TOL_PT (label centre vs tick), so a numeric column printed beside
# a chart is not mistaken for its tick labels. Areas without tick evidence (no axis found, or callers without paths)
# keep the S2 rule.
FIGURE_AXIS_LABEL_GAP_PT = 40.0
FIGURE_AXIS_MAX_CHARS = 12
FIGURE_AXIS_MIN_LABELS = 2
FIGURE_AXIS_ALIGN_PT = 3.0
FIGURE_AXIS_TICK_TOL_PT = 4.0
FIGURE_AXIS_NUMERIC_RE = re.compile(r"^[+\-−–]?[$€£₹]?\d[\d.,]*\s*[%kKmMbB]?$")

# S9 math_text: in a block with maths evidence (a math font, a relation / operator / Greek letter in its text, or a
# block of at most SCRIPT_SHORT_BLOCK_WORDS words such as a fraction's numerator "T_{text}"), a
# span at most SCRIPT_MAX_SIZE_RATIO of its line's largest size whose baseline is shifted by >= SCRIPT_MIN_SHIFT of
# that size is a subscript (below) or superscript (above). attributes.math_text = the content with scripts marked as
# _{...} / ^{...} (T_{img}, mc^{2}); content and lines are unchanged. Not written when there is no script.
SCRIPT_MAX_SIZE_RATIO = 0.85
SCRIPT_MIN_SHIFT = 0.12
SCRIPT_SHORT_BLOCK_WORDS = 3
MATH_EVIDENCE_CHARS = set("=≈≃≅≡≠<>≤≥≪≫∈∉⊂⊆⊃⊇∼∝→↦⇒⇔+±×÷√∑∏∫∞∂∇|αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΥΦΨΩϵϑϕ")


def script_markup(spans: list[dict[str, Any]]) -> tuple[str, bool]:
    """(line text with sub/superscripts marked, whether any script was found) for one PyMuPDF line."""
    sized = [s for s in spans if s["text"].strip()]
    base = max((s["size"] for s in sized), default=0.0)
    ref = sorted(s["origin"][1] for s in sized if s["size"] >= base - 0.01)
    if not ref or base <= 0:
        return "".join(s["text"] for s in spans), False
    baseline = ref[len(ref) // 2]
    out, scripted = [], False
    for s in spans:
        t = s["text"]
        core = t.strip()
        dy = s["origin"][1] - baseline
        if core and s["size"] <= SCRIPT_MAX_SIZE_RATIO * base and abs(dy) >= SCRIPT_MIN_SHIFT * base:
            lead, trail = t[:len(t) - len(t.lstrip())], t[len(t.rstrip()):]
            out.append(f"{lead}{'_' if dy > 0 else '^'}{{{core}}}{trail}")
            scripted = True
        else:
            out.append(t)
    return "".join(out), scripted


# Visual lines (E3): PyMuPDF can split one printed line into several "lines" (font changes, wide gaps, table cells).
# Consecutive fragments whose baselines differ by <= VISUAL_LINE_BASELINE_TOL x font size and that do not overlap
# horizontally are one visual line. attributes.line_info has one entry per visual line; content and lines unchanged.
VISUAL_LINE_BASELINE_TOL = 0.3

# Rule-only tables (detection only): >= RULE_TABLE_MIN_RULES thin horizontal rules with the same horizontal extent
# (within RULE_TABLE_X_TOL) and >= RULE_TABLE_MIN_WIDTH_RATIO of the page width, with words between the first and
# last rule forming >= RULE_TABLE_MIN_ROWS rows of >= 2 cells aligned on >= 2 column starts. Words further apart than
# RULE_TABLE_CELL_GAP x word height are separate cells. Text blocks mostly inside (>= RULE_TABLE_MEMBER_INSIDE) get
# attributes.rule_table_candidate; no element is created, removed or changed otherwise.
RULE_TABLE_MIN_RULES = 3
RULE_TABLE_MIN_WIDTH_RATIO = 0.2
RULE_TABLE_X_TOL = 6.0
RULE_TABLE_MIN_ROWS = 2
RULE_TABLE_CELL_GAP = 0.6  # normal word spacing is ~0.25-0.3 x word height
RULE_TABLE_COLUMN_TOL = 6.0
RULE_TABLE_MEMBER_INSIDE = 0.6


def _font_family(name: str) -> str:
    return name.split("+", 1)[-1] if "+" in name[:8] else name


def _direction(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dy, dx)) % 360


def _cell(v: Any) -> str | None:
    if v is None:
        return None
    s = " ".join(str(v).split())
    return s or None


def _is_bold(span: dict[str, Any]) -> bool:
    return bool(span["flags"] & BOLD_FLAG) or "bold" in span["font"].lower()


def _fragment(line: dict[str, Any], index: int) -> dict[str, Any]:
    spans = [s for s in line["spans"] if s["text"]]
    sizes: Counter[float] = Counter()
    for s in spans:
        sizes[round(s["size"], 1)] += len(s["text"].strip())
    origins = [s["origin"][1] for s in spans if s["text"].strip() and "origin" in s]
    x0, y0, x1, y1 = (float(v) for v in line["bbox"])
    size = sizes.most_common(1)[0][0] if sizes else 0.0
    return {"i": index, "bbox": [x0, y0, x1, y1], "size": size,
            "baseline": sum(origins) / len(origins) if origins else y1, "spans": spans}


def _lead_bold(spans: list[dict[str, Any]]) -> str | None:
    """Text of the bold spans that start a visual line, if non-bold text follows on the same line."""
    lead: list[str] = []
    for s in spans:
        if not s["text"].strip():
            if lead:
                lead.append(s["text"])
            continue
        if not _is_bold(s):
            text = "".join(lead).strip()
            return text or None
        lead.append(s["text"])
    return None


def visual_lines(fragments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge consecutive same-baseline fragments into visual lines (see VISUAL_LINE_BASELINE_TOL)."""
    groups: list[list[dict[str, Any]]] = []
    for f in fragments:
        g = groups[-1] if groups else None
        if g is not None:
            last = g[-1]
            tol = VISUAL_LINE_BASELINE_TOL * max(f["size"], last["size"], 1.0)
            gx0, gx1 = min(x["bbox"][0] for x in g), max(x["bbox"][2] for x in g)
            apart = f["bbox"][0] >= gx1 - 1.0 or f["bbox"][2] <= gx0 + 1.0
            if abs(f["baseline"] - last["baseline"]) <= tol and apart:
                g.append(f)
                continue
        groups.append([f])
    out = []
    for g in groups:
        g = sorted(g, key=lambda x: x["bbox"][0])
        spans = [s for x in g for s in x["spans"]]
        chars = sum(len(s["text"].strip()) for s in spans) or 1
        size: Counter[float] = Counter()
        for s in spans:
            size[round(s["size"], 1)] += len(s["text"].strip())
        info: dict[str, Any] = {
            "i": min(x["i"] for x in g), "n": len(g),
            "bbox": [round(min(x["bbox"][0] for x in g), 1), round(min(x["bbox"][1] for x in g), 1),
                     round(max(x["bbox"][2] for x in g), 1), round(max(x["bbox"][3] for x in g), 1)],
            "size": size.most_common(1)[0][0] if size else None,
            "bold": sum(len(s["text"].strip()) for s in spans if _is_bold(s)) / chars > 0.6,
        }
        lead = _lead_bold(spans)
        if lead:
            info["lead_bold"] = lead
        out.append(info)
    return out


def _block_to_element(block: dict[str, Any], document_id: str, page_number: int) -> Element | None:
    lines: list[str] = []
    fragments: list[dict[str, Any]] = []
    sizes: Counter[float] = Counter()
    fonts: Counter[str] = Counter()
    directions: Counter[float] = Counter()
    colours: Counter[int] = Counter()
    bold_chars = total_chars = math_chars = 0
    marked: list[str] = []
    scripted = False
    for line in block.get("lines", []):
        text = "".join(span["text"] for span in line["spans"]).strip()
        if not text:
            continue
        lines.append(text)
        m, s = script_markup(line["spans"])
        marked.append(m.strip())
        scripted = scripted or s
        fragments.append(_fragment(line, len(lines) - 1))
        dx, dy = line.get("dir", (1.0, 0.0))
        for span in line["spans"]:
            n = len(span["text"].strip())
            total_chars += n
            sizes[round(span["size"], 1)] += n
            if _is_bold(span):
                bold_chars += n
            family = _font_family(span.get("font", ""))
            fonts[family] += n
            if MATH_FONT_RE.search(family):
                math_chars += n
            directions[round(_direction(dx, dy), 1)] += n
            colours[int(span.get("color") or 0)] += n
    if not lines:
        return None
    content = "\n".join(lines)
    evidence = (math_chars or any(c in MATH_EVIDENCE_CHARS for c in content)
                or len(content.split()) <= SCRIPT_SHORT_BLOCK_WORDS)
    math_text = "\n".join(marked) if scripted and evidence else None
    return Element(
        element_id="",
        document_id=document_id,
        page_number=page_number,
        element_type=ElementType.TEXT_BLOCK,
        content="\n".join(lines),
        source=ExtractionSource.PYMUPDF,
        coordinates=BoundingBox.from_tuple(block["bbox"]),
        attributes={
            "font_size": sizes.most_common(1)[0][0] if sizes else None,
            "is_bold": total_chars > 0 and bold_chars / total_chars > 0.6,
            "line_count": len(lines),
            "lines": lines,
            # Layout features (additive; older outputs don't have them)
            "font_name": fonts.most_common(1)[0][0] if fonts else None,
            "max_font_size": max(sizes) if sizes else None,
            "math_font_share": round(math_chars / total_chars, 3) if total_chars else 0.0,
            "text_direction": directions.most_common(1)[0][0] if directions else 0.0,
            # S4: dominant text colour (sRGB hex, by characters); stamps are told apart by coloured ink
            "text_color": f"#{colours.most_common(1)[0][0] & 0xFFFFFF:06x}" if colours else None,
            # Visual lines (E3): {i: first index in lines, n: fragments merged, bbox, size, bold, lead_bold?}
            "line_info": visual_lines(fragments),
            # S9: sub/superscripts marked (only blocks with maths evidence and at least one script)
            **({"math_text": math_text} if math_text else {}),
        },
    )


def _angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360
    return min(d, 360 - d)


def mark_rotated_text(blocks: list[Element]) -> None:
    """rotated_text = True where a block's main direction differs from the page's main direction (by characters)."""
    weights: Counter[float] = Counter()
    for b in blocks:
        weights[b.attributes.get("text_direction", 0.0)] += len(b.content)
    if not weights:
        return
    page_dir = weights.most_common(1)[0][0]
    for b in blocks:
        if _angle_diff(b.attributes.get("text_direction", 0.0), page_dir) > ROTATED_TEXT_MIN_DEGREES:
            b.attributes["rotated_text"] = True


Box = tuple[float, float, float, float]  # x0, y0, x1, y1 (plain floats: PyMuPDF treats a line's zero-height
                                         # rect as empty, so Rect.intersects / | would silently drop rules)


def _is_rule(r: Box) -> bool:
    """Thin horizontal line or bar (table rules, underlines)."""
    w, h = r[2] - r[0], r[3] - r[1]
    return h <= FIGURE_RULE_MAX_THICKNESS and w > 3 * max(h, 0.1)


def _near(a: Box, b: Box, gap: float) -> bool:
    return a[0] - gap <= b[2] and b[0] - gap <= a[2] and a[1] - gap <= b[3] and b[1] - gap <= a[3]


def _union(a: Box, b: Box) -> Box:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _cluster_paths(boxes: list[Box]) -> list[list[Any]]:
    """Group boxes closer than FIGURE_GAP_PT: [[bbox, paths, non-rule paths], ...]."""
    clusters: list[list[Any]] = []
    for r in boxes:
        merged = [r, 1, 0 if _is_rule(r) else 1]
        rest = []
        for c in clusters:
            if _near(c[0], merged[0], FIGURE_GAP_PT):
                merged = [_union(merged[0], c[0]), merged[1] + c[1], merged[2] + c[2]]
            else:
                rest.append(c)
        clusters = rest + [merged]
    changed = True  # a grown cluster can now touch another one: merge until stable (few clusters, cheap)
    while changed:
        changed = False
        out: list[list[Any]] = []
        for c in clusters:
            target = next((o for o in out if _near(o[0], c[0], FIGURE_GAP_PT)), None)
            if target is None:
                out.append(c)
            else:
                target[0], target[1], target[2] = _union(target[0], c[0]), target[1] + c[1], target[2] + c[2]
                changed = True
        clusters = out
    return clusters


def page_drawings(page: pymupdf.Page, warnings: list[str]) -> list[dict[str, Any]]:
    """The page's vector paths for layout hints ([] when unavailable or too many; a warning is recorded)."""
    try:
        paths = page.get_cdrawings()
    except Exception as exc:  # layout hints only: never fail parsing because of them
        warnings.append(f"figure_detection_failed: {exc}")
        return []
    if len(paths) > FIGURE_MAX_DRAWINGS:
        warnings.append(f"figure_detection_skipped: {len(paths)} drawings > {FIGURE_MAX_DRAWINGS}")
        return []
    return paths


def _path_box(p: dict[str, Any]) -> Box:
    x0, y0, x1, y1 = (float(v) for v in p["rect"])
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def drawing_figure_areas(page: pymupdf.Page, tables: list[Element], warnings: list[str],
                         paths: list[dict[str, Any]] | None = None) -> list[Box]:
    """Figure areas from vector drawings (see the FIGURE_* constants). paths: from page_drawings (fetched if None)."""
    pw, ph = page.rect.width, page.rect.height
    page_area = (pw * ph) or 1.0
    if paths is None:
        paths = page_drawings(page, warnings)
    boxes: list[Box] = []
    for p in paths:
        r = _path_box(p)
        w, h = r[2] - r[0], r[3] - r[1]
        if w * h >= FIGURE_LARGE_PATH_RATIO * page_area:
            continue  # page background / frame
        if min(w, h) <= FIGURE_RULE_MAX_THICKNESS and (w >= FIGURE_LONG_RULE_RATIO * pw or h >= FIGURE_LONG_RULE_RATIO * ph):
            continue  # long separator rule
        boxes.append(r)
    table_boxes = [t.coordinates for t in tables if t.coordinates]
    areas: list[Box] = []
    for rect, n_paths, non_rule in _cluster_paths(boxes):
        ratio = (rect[2] - rect[0]) * (rect[3] - rect[1]) / page_area
        if n_paths < FIGURE_MIN_PATHS or non_rule < FIGURE_MIN_NON_RULE_PATHS:
            continue
        if not FIGURE_MIN_AREA_RATIO <= ratio <= FIGURE_MAX_AREA_RATIO:
            continue
        box = BoundingBox.from_tuple(rect)
        if any(box.overlap_fraction(t) >= FIGURE_TABLE_OVERLAP for t in table_boxes):
            continue
        areas.append(rect)
    return areas


def mark_figure_regions(blocks: list[Element], drawing_areas: list[Box], images: list[Element],
                        page_area: float, area_ticks: list[dict[str, list[float]] | None] | None = None) -> None:
    """figure_region (+ kind "drawing" / "image") on text blocks mostly inside a figure area. Layout decides later
    whether the block is figure text; nothing is removed or reordered here."""
    m = FIGURE_LABEL_MARGIN_PT
    regions = [(BoundingBox.from_tuple((r[0] - m, r[1] - m, r[2] + m, r[3] + m)), "drawing") for r in drawing_areas]
    regions += [(i.coordinates, "image") for i in images
                if i.coordinates and i.coordinates.area / (page_area or 1.0) < FIGURE_MAX_AREA_RATIO]
    for b in blocks:
        if not b.coordinates:
            continue
        best = max(((b.coordinates.overlap_fraction(box), box, kind) for box, kind in regions),
                   key=lambda t: t[0], default=None)
        if best and best[0] >= FIGURE_TEXT_MIN_INSIDE:
            box, kind = best[1], best[2]
            b.attributes["figure_region"] = [round(v, 1) for v in (box.x0, box.y0, box.x1, box.y1)]
            b.attributes["figure_region_kind"] = kind
    for k, (area, box) in enumerate(zip(drawing_areas, (r for r, _ in regions))):
        ticks = area_ticks[k] if area_ticks is not None and k < len(area_ticks) else None
        for b in _axis_label_blocks(blocks, area, ticks):
            if "figure_region" not in b.attributes:
                b.attributes["figure_region"] = [round(v, 1) for v in (box.x0, box.y0, box.x1, box.y1)]
                b.attributes["figure_region_kind"] = "drawing"
                b.attributes["figure_region_match"] = "axis tick labels"


def _axis_label_blocks(blocks: list[Element], area: Box, ticks: dict[str, list[float]] | None = None) -> list[Element]:
    """Aligned numeric tick labels just outside a drawing area (see FIGURE_AXIS_*). ticks: {"y": [...], "x": [...]}
    tick / gridline positions of the area's axes (None: no path evidence available, alignment check skipped)."""
    ax0, ay0, ax1, ay1 = area
    m, gap = FIGURE_LABEL_MARGIN_PT, FIGURE_AXIS_LABEL_GAP_PT
    sides: dict[str, list[Element]] = {"left": [], "right": [], "below": []}
    for b in blocks:
        c = b.coordinates
        text = b.content.strip()
        if (not c or len(text) > FIGURE_AXIS_MAX_CHARS or "\n" in text
                or not FIGURE_AXIS_NUMERIC_RE.match(text)):
            continue
        cx, cy = (c.x0 + c.x1) / 2, (c.y0 + c.y1) / 2
        if ticks is not None:
            on_y = any(abs(cy - t) <= FIGURE_AXIS_TICK_TOL_PT for t in ticks.get("y", []))
            on_x = any(abs(cx - t) <= FIGURE_AXIS_TICK_TOL_PT for t in ticks.get("x", []))
            if not (on_y or on_x):
                continue
        if ay0 - m <= cy <= ay1 + m and cx < ax0 and ax0 - c.x1 <= gap:
            sides["left"].append(b)
        elif ay0 - m <= cy <= ay1 + m and cx > ax1 and c.x0 - ax1 <= gap:
            sides["right"].append(b)
        elif ax0 - m <= cx <= ax1 + m and cy > ay1 and c.y0 - ay1 <= gap:
            sides["below"].append(b)
    tol = FIGURE_AXIS_ALIGN_PT
    out: list[Element] = []
    for side, found in sides.items():
        for b in found:
            c = b.coordinates
            if side == "below":
                aligned = [o for o in found if abs(o.coordinates.y1 - c.y1) <= tol]
            else:
                aligned = [o for o in found if abs(o.coordinates.x0 - c.x0) <= tol or abs(o.coordinates.x1 - c.x1) <= tol]
            if len(aligned) >= FIGURE_AXIS_MIN_LABELS:
                out.append(b)
    return out


def _rule_groups(paths: list[dict[str, Any]], page_width: float) -> list[list[Box]]:
    """Thin horizontal rules grouped by horizontal extent; groups with >= RULE_TABLE_MIN_RULES distinct rows."""
    rules = sorted((r for r in map(_path_box, paths)
                    if r[3] - r[1] <= FIGURE_RULE_MAX_THICKNESS and r[2] - r[0] >= RULE_TABLE_MIN_WIDTH_RATIO * page_width),
                   key=lambda r: r[1])
    groups: list[list[Box]] = []
    for r in rules:
        g = next((g for g in groups if abs(g[0][0] - r[0]) <= RULE_TABLE_X_TOL
                  and abs(g[0][2] - r[2]) <= RULE_TABLE_X_TOL), None)
        if g is None:
            groups.append([r])
        elif r[1] - g[-1][3] > FIGURE_RULE_MAX_THICKNESS:  # same y as the previous rule: one rule (double stroke)
            g.append(r)
    return [g for g in groups if len(g) >= RULE_TABLE_MIN_RULES]


def _word_rows(words: list[tuple], box: Box) -> list[list[tuple]]:
    inside = sorted((w for w in words if box[0] - 2 <= (w[0] + w[2]) / 2 <= box[2] + 2
                     and box[1] < (w[1] + w[3]) / 2 < box[3]), key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    rows: list[list[tuple]] = []
    for w in inside:
        cy, h = (w[1] + w[3]) / 2, w[3] - w[1]
        if rows and abs(cy - (rows[-1][0][1] + rows[-1][0][3]) / 2) <= 0.5 * h:
            rows[-1].append(w)
        else:
            rows.append([w])
    return [sorted(r, key=lambda w: w[0]) for r in rows]


def _cell_starts(row: list[tuple]) -> list[float]:
    starts = [row[0][0]]
    for a, b in zip(row, row[1:]):
        if b[0] - a[2] > RULE_TABLE_CELL_GAP * max(a[3] - a[1], 1.0):
            starts.append(b[0])
    return starts


def rule_table_candidates(page: pymupdf.Page, paths: list[dict[str, Any]], tables: list[Element]) -> list[dict]:
    """Tables drawn with horizontal rules only (no vertical rules), which pdfplumber's line strategy does not find.
    Detection only (see the RULE_TABLE_* constants)."""
    groups = _rule_groups(paths, page.rect.width)
    if not groups:
        return []
    words = page.get_text("words")
    table_boxes = [t.coordinates for t in tables if t.coordinates]
    out = []
    for g in groups:
        box = (min(r[0] for r in g), g[0][1], max(r[2] for r in g), g[-1][3])
        bbox = BoundingBox.from_tuple(box)
        if box[3] - box[1] <= 0 or any(bbox.overlap_fraction(t) >= FIGURE_TABLE_OVERLAP for t in table_boxes):
            continue
        rows = _word_rows(words, box)
        starts = [_cell_starts(r) for r in rows]
        multi = [s for s in starts if len(s) >= 2]
        if len(multi) < RULE_TABLE_MIN_ROWS or len(multi) < 0.5 * len(rows):
            continue
        anchors: list[list[float]] = []  # column starts shared by the multi-cell rows
        for s in multi:
            for x in s:
                a = next((a for a in anchors if abs(a[0] - x) <= RULE_TABLE_COLUMN_TOL), None)
                a.append(x) if a else anchors.append([x])
        columns = [a for a in anchors if len(a) >= 0.5 * len(multi)]
        if len(columns) < 2:
            continue
        out.append({"bbox": [round(v, 1) for v in box], "rules": len(g), "rows": len(rows), "columns": len(columns)})
    return out


def mark_rule_tables(blocks: list[Element], candidates: list[dict]) -> None:
    for k, c in enumerate(candidates, 1):
        box = BoundingBox.from_tuple(tuple(c["bbox"]))
        for b in blocks:
            if b.coordinates and b.coordinates.overlap_fraction(box) >= RULE_TABLE_MEMBER_INSIDE:
                b.attributes["rule_table_candidate"] = {"index": k, **c}


def extract_text_blocks(page: pymupdf.Page, document_id: str) -> list[Element]:
    data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    out = []
    for block in data["blocks"]:
        if block.get("type") == 0:
            el = _block_to_element(block, document_id, page.number + 1)
            if el:
                out.append(el)
    return out


def extract_images(page: pymupdf.Page, document_id: str, min_area_ratio: float = 0.01) -> list[Element]:
    page_area = page.rect.get_area() or 1.0
    out = []
    for info in page.get_image_info(xrefs=True):
        rect = pymupdf.Rect(info["bbox"]) & page.rect
        if rect.is_empty or rect.get_area() / page_area < min_area_ratio:
            continue
        out.append(
            Element(
                element_id="",
                document_id=document_id,
                page_number=page.number + 1,
                element_type=ElementType.IMAGE,
                content="[image]",
                source=ExtractionSource.PYMUPDF,
                coordinates=BoundingBox.from_tuple(tuple(rect)),
                attributes={"xref": info.get("xref"), "width_px": info.get("width"), "height_px": info.get("height")},
            )
        )
    return out


def extract_tables(plumber_page: pdfplumber.page.Page, document_id: str, page_number: int) -> list[Element]:
    out = []
    for idx, table in enumerate(plumber_page.find_tables()):
        rows = [[_cell(c) for c in row] for row in table.extract()]
        rows = [r for r in rows if any(c for c in r)]
        if len(rows) < 2 or max(len(r) for r in rows) < 2:
            continue  # degenerate: leave content to the text blocks
        out.append(
            Element(
                element_id="",
                document_id=document_id,
                page_number=page_number,
                element_type=ElementType.TABLE,
                content="\n".join(" | ".join(c or "" for c in r) for r in rows),
                source=ExtractionSource.PDFPLUMBER,
                coordinates=BoundingBox.from_tuple(table.bbox),
                attributes={"rows": rows, "n_rows": len(rows), "n_cols": max(len(r) for r in rows), "table_index": idx},
            )
        )
    return out


class DigitalParser:
    @staticmethod
    def _text_tables(page: pymupdf.Page, paths: list[dict[str, Any]], tables: list[Element], vector: list[dict],
                     images: list[Element], document_id: str, warnings: list[str]) -> list[Element]:
        """S5: horizontal-rule and borderless tables (src/parsing/text_tables.py), outside grid tables, figure areas
        and pictures. Never fails parsing: on an error the page keeps its text blocks."""
        try:
            from src.parsing.text_tables import aligned_tables, rule_tables
            page_area = page.rect.get_area() or 1.0
            exclude = [t.coordinates for t in tables if t.coordinates]
            exclude += [BoundingBox.from_tuple(c["box"]) for c in vector]
            exclude += [i.coordinates for i in images if i.coordinates and i.coordinates.area / page_area < 0.5]
            words = page.get_text("words")
            new = rule_tables(words, _rule_groups(paths, page.rect.width), exclude, document_id, page.number + 1,
                              len(tables))
            exclude += [t.coordinates for t in new]
            new += aligned_tables(words, exclude, document_id, page.number + 1, len(tables) + len(new))
            return new
        except Exception as exc:
            warnings.append(f"text_table_detection_failed: {exc}")
            logger.warning("Page %d text-table detection failed: %s", page.number + 1, exc)
            return []

    def parse_page(
        self, page: pymupdf.Page, plumber_page: pdfplumber.page.Page | None, document_id: str,
        figure_candidates: list[dict[str, Any]] | None = None,
    ) -> tuple[list[Element], list[str]]:
        """figure_candidates (S3, optional): receives the page's vector figure candidates (parsing.figures); the
        caller builds figure entities from them once element IDs are assigned."""
        warnings: list[str] = []
        page_number = page.number + 1
        text_blocks = extract_text_blocks(page, document_id)
        tables: list[Element] = []
        if plumber_page is not None:
            try:
                tables = extract_tables(plumber_page, document_id, page_number)
            except Exception as exc:
                warnings.append(f"pdfplumber table extraction failed: {exc}")
                logger.warning("Page %d table extraction failed: %s", page_number, exc)

        paths = page_drawings(page, warnings)
        areas = drawing_figure_areas(page, tables, warnings, paths)
        try:
            from src.parsing.figures import vector_candidates  # local import: parsing.figures imports this module
            vector = vector_candidates(paths, page.rect, tables, areas)
        except Exception as exc:  # figure entities are additive: never fail parsing because of them
            warnings.append(f"figure_candidates_failed: {exc}")
            logger.warning("Page %d figure candidates failed: %s", page_number, exc)
            vector = [{"box": a, "evidence": {}} for a in areas]
        images = extract_images(page, document_id)
        tables += self._text_tables(page, paths, tables, vector, images, document_id, warnings)

        kept: list[Element] = []
        for blk in text_blocks:
            covering = next(
                (t for t in tables if blk.coordinates and t.coordinates
                 and blk.coordinates.overlap_fraction(t.coordinates) >= TABLE_OVERLAP_DROP),
                None,
            )
            if covering is None:
                kept.append(blk)
            else:  # content lives in the table element; record provenance instead of losing it
                covering.attributes.setdefault("merged_text_blocks", []).append(blk.content)
        # Layout hints only (attributes): no element is added, removed, moved or reordered.
        mark_rotated_text(kept)
        if figure_candidates is not None:
            figure_candidates.extend(c for c in vector if c.get("source"))
        # Text hints: drawing areas plus small diagrams (boxes and arrows); tick positions refine axis labels.
        hint_areas = [c["box"] for c in vector]
        ticks = [{"y": c["evidence"].get("tick_y", []), "x": c["evidence"].get("tick_x", [])}
                 if c["evidence"].get("tick_y") or c["evidence"].get("tick_x") else None for c in vector]
        mark_figure_regions(kept, hint_areas, images, page.rect.get_area(), ticks)
        try:  # S4: signature blocks and stamps (attributes only)
            from src.parsing.marks import mark_signatures_and_stamps
            mark_signatures_and_stamps(kept, images, paths, page.rect.get_area())
        except Exception as exc:  # detection only: never fail parsing because of it
            warnings.append(f"signature_stamp_detection_failed: {exc}")
            logger.warning("Page %d signature/stamp detection failed: %s", page_number, exc)
        try:
            mark_rule_tables(kept, rule_table_candidates(page, paths, tables))
        except Exception as exc:  # detection only: never fail parsing because of it
            logger.warning("Page %d rule-table detection failed: %s", page_number, exc)
        return kept + tables + images, warnings
