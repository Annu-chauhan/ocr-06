"""Figure regions from page geometry (S3, parser stage): vector-path evidence, raster axes, candidate merging.

Geometry only: which text belongs to a figure, the figure's kind, text roles and captions are decided in
src/layout/figures.py. Nothing here adds, removes, moves or renumbers elements; figures are separate page-level
entities (models.elements.Figure) that reference elements by ID.

Vector candidates
  - every drawing area found by parsing.digital.drawing_figure_areas (unchanged criteria), and
  - small diagrams below that area's path minimum: a cluster with >= DIAGRAM_MIN_BOXES framed boxes and
    >= DIAGRAM_MIN_ARROWS arrowheads (connectors), not overlapping a detected table.
Evidence per candidate (counts only, nothing inferred from colour): axes (a long vertical and a long horizontal line
meeting in a corner), tick marks on the axes, bars standing on the x axis (or starting at the y axis), data series
(polylines spanning the plot), legend swatches, framed boxes, arrowheads.
Raster candidates: embedded IMAGE elements (decorative full-page backgrounds excluded). Evidence: thin dark axis lines
in the image's pixels (raster_axes); OCR'd text is added by the layout pass.
Overlapping vector and raster candidates become one figure (source "vector+raster"), never two.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pymupdf

from src.models.elements import BoundingBox, Element, ElementType, Figure
from src.parsing.digital import (FIGURE_GAP_PT, FIGURE_LARGE_PATH_RATIO, FIGURE_LONG_RULE_RATIO,
                                 FIGURE_MAX_AREA_RATIO, FIGURE_RULE_MAX_THICKNESS, FIGURE_TABLE_OVERLAP, Box,
                                 _cluster_paths, _path_box)

logger = logging.getLogger(__name__)

AXIS_MIN_SHARE = 0.4  # an axis spans >= this share of the candidate's height (y axis) / width (x axis)
AXIS_CORNER_TOL_PT = 4.0  # the y axis' bottom end and the x axis' left end meet within this distance
AXIS_LINE_MAX_THICKNESS = 2.0
TICK_MAX_LEN_PT = 8.0  # a tick mark is a short line perpendicular to an axis, touching it
TICK_TOUCH_TOL_PT = 1.5
BAR_BASE_TOL_PT = 2.0  # a bar's base lies on the axis line within this distance
SWATCH_MIN_PT, SWATCH_MAX_PT = 3.0, 14.0  # legend swatch: small filled square-ish rectangle
SERIES_MIN_SEGMENTS = 2  # a data series is a polyline of >= 2 slanted segments ...
SERIES_MIN_WIDTH_SHARE = 0.3  # ... spanning >= this share of the candidate's width
BOX_MIN_W_PT, BOX_MIN_H_PT = 30.0, 14.0  # framed (stroked) diagram box
ARROWHEAD_MAX_SEGMENT_PT = 12.0  # arrowhead: 2 short slanted segments sharing a vertex
DIAGRAM_MIN_BOXES = 2
DIAGRAM_MIN_ARROWS = 1
DIAGRAM_MIN_AREA_RATIO = 0.005
CANDIDATE_MERGE_IOU = 0.5  # vector and raster candidates overlapping this much (IoU) ...
CANDIDATE_MERGE_INSIDE = 0.8  # ... or the smaller lying this much inside the larger are one figure
FIGURE_ROW_TOL_PT = 8.0  # figure IDs: tops within this distance form one row, numbered left to right
FIGURE_IMAGE_MIN_AREA_RATIO = 0.01  # same floor as parsing.digital.extract_images
# Raster axes: rendered at RASTER_AXES_DPI in grey; a pixel is dark below RASTER_DARK_LEVEL. An axis is a thin (<=
# RASTER_LINE_MAX_PX px) run of columns (rows) with a dark run >= RASTER_AXIS_MIN_SHARE of the image height (width),
# in the left (bottom) RASTER_AXIS_ZONE of the image; the two must meet within RASTER_CORNER_TOL of the image size.
RASTER_AXES_DPI = 100
RASTER_DARK_LEVEL = 140
RASTER_AXIS_MIN_SHARE = 0.5
RASTER_LINE_MAX_PX = 4
RASTER_AXIS_ZONE = 0.4
RASTER_CORNER_TOL = 0.05


def _filtered_paths(paths: list[dict[str, Any]], page_rect: pymupdf.Rect) -> list[dict[str, Any]]:
    """The paths drawing_figure_areas clusters (no page backgrounds / frames, no long separator rules)."""
    pw, ph = page_rect.width, page_rect.height
    out = []
    for p in paths:
        x0, y0, x1, y1 = _path_box(p)
        w, h = x1 - x0, y1 - y0
        if w * h >= FIGURE_LARGE_PATH_RATIO * pw * ph:
            continue
        if min(w, h) <= FIGURE_RULE_MAX_THICKNESS and (w >= FIGURE_LONG_RULE_RATIO * pw or h >= FIGURE_LONG_RULE_RATIO * ph):
            continue
        out.append(p)
    return out


def _inside(inner: Box, outer: Box, tol: float = 0.5) -> bool:
    return (inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol and inner[2] <= outer[2] + tol
            and inner[3] <= outer[3] + tol)


def _pt(v: Any) -> tuple[float, float]:
    return float(v[0]), float(v[1])


def _segments(p: dict[str, Any]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Straight segments of a path: line items, and thin rectangles as their centre line."""
    out = []
    for item in p.get("items", []):
        if item[0] == "l":
            out.append((_pt(item[1]), _pt(item[2])))
        elif item[0] == "re":
            x0, y0, x1, y1 = (float(v) for v in item[1])
            if y1 - y0 <= AXIS_LINE_MAX_THICKNESS and x1 - x0 > y1 - y0:
                out.append(((x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2)))
            elif x1 - x0 <= AXIS_LINE_MAX_THICKNESS and y1 - y0 > x1 - x0:
                out.append((((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1)))
    return out


def _rects(p: dict[str, Any]) -> list[Box]:
    return [tuple(float(v) for v in item[1]) for item in p.get("items", []) if item[0] == "re"]


def vector_evidence(members: list[dict[str, Any]], box: Box) -> dict[str, Any]:
    """Evidence counts for one candidate from its paths (see the module docstring)."""
    w, h = max(box[2] - box[0], 1.0), max(box[3] - box[1], 1.0)
    horiz, vert, slanted_paths = [], [], 0
    for p in members:
        for (ax, ay), (bx, by) in _segments(p):
            if abs(ay - by) <= 0.5:
                horiz.append((min(ax, bx), max(ax, bx), (ay + by) / 2))
            elif abs(ax - bx) <= 0.5:
                vert.append((min(ay, by), max(ay, by), (ax + bx) / 2))
    axis_x = axis_y = None
    for y0, y1, x in sorted(vert, key=lambda v: v[0] - v[1]):  # longest vertical lines first
        if y1 - y0 < AXIS_MIN_SHARE * h:
            break
        corner = [hz for hz in horiz if hz[1] - hz[0] >= AXIS_MIN_SHARE * w
                  and abs(hz[0] - x) <= AXIS_CORNER_TOL_PT and abs(hz[2] - y1) <= AXIS_CORNER_TOL_PT]
        if corner:
            axis_x, axis_y = x, corner[0][2]
            break
    tick_y: list[float] = []
    tick_x: list[float] = []
    if axis_x is not None:
        for x0, x1, y in horiz:  # y-axis ticks (short, touching the axis) and gridlines starting at the axis
            if abs(x1 - axis_x) <= TICK_TOUCH_TOL_PT or abs(x0 - axis_x) <= TICK_TOUCH_TOL_PT:
                tick_y.append(round(y, 1))  # includes the x axis' own level (the lowest tick)
        for y0, y1, x in vert:
            if y1 - y0 <= TICK_MAX_LEN_PT and (abs(y0 - axis_y) <= TICK_TOUCH_TOL_PT or abs(y1 - axis_y) <= TICK_TOUCH_TOL_PT):
                tick_x.append(round(x, 1))
    tick_marks = 0
    if axis_x is not None:
        tick_marks = sum(1 for x0, x1, y in horiz if x1 - x0 <= TICK_MAX_LEN_PT and abs(x1 - axis_x) <= TICK_TOUCH_TOL_PT)
        tick_marks += len(tick_x)
    bars = 0
    swatches: list[list[float]] = []
    boxes: list[list[float]] = []
    arrowheads = 0
    series = 0
    for p in members:
        fill, stroke = p.get("fill"), p.get("color")
        for x0, y0, x1, y1 in _rects(p):
            rw, rh = x1 - x0, y1 - y0
            if fill is not None and SWATCH_MIN_PT <= rw <= SWATCH_MAX_PT and SWATCH_MIN_PT <= rh <= SWATCH_MAX_PT:
                swatches.append([round(v, 1) for v in (x0, y0, x1, y1)])
            elif fill is not None and axis_x is not None and rw > 1 and rh > 1 and (
                    abs(y1 - axis_y) <= BAR_BASE_TOL_PT or abs(x0 - axis_x) <= BAR_BASE_TOL_PT):
                bars += 1
            elif stroke is not None and rw >= BOX_MIN_W_PT and rh >= BOX_MIN_H_PT:
                boxes.append([round(v, 1) for v in (x0, y0, x1, y1)])
        segs = [s for s in _segments(p) if abs(s[0][0] - s[1][0]) > 0.5 and abs(s[0][1] - s[1][1]) > 0.5]
        if len(segs) == 2 and all(math.dist(a, b) <= ARROWHEAD_MAX_SEGMENT_PT for a, b in segs) and min(
                math.dist(segs[0][1], segs[1][0]), math.dist(segs[0][0], segs[1][1])) <= 0.5:
            arrowheads += 1
        elif len(segs) >= SERIES_MIN_SEGMENTS:
            xs = [v for s in segs for v in (s[0][0], s[1][0])]
            if max(xs) - min(xs) >= SERIES_MIN_WIDTH_SHARE * w:
                series += 1
    return {
        "paths": len(members), "axes": axis_x is not None,
        "axis": {"x": round(axis_x, 1), "y": round(axis_y, 1)} if axis_x is not None else None,
        "tick_marks": tick_marks, "tick_y": sorted(set(tick_y)), "tick_x": sorted(set(tick_x)),
        "bars": bars, "series_lines": series, "legend_swatches": swatches, "boxes": boxes, "arrowheads": arrowheads,
    }


def vector_candidates(paths: list[dict[str, Any]], page_rect: pymupdf.Rect, tables: list[Element],
                      areas: list[Box]) -> list[dict[str, Any]]:
    """Vector figure candidates: {box, source: "vector", evidence, trigger}. `areas`: drawing_figure_areas output."""
    filtered = _filtered_paths(paths, page_rect)
    boxes = [_path_box(p) for p in filtered]
    out: list[dict[str, Any]] = []
    assigned: set[int] = set()
    for area in areas:
        members = [k for k, b in enumerate(boxes) if _inside(b, area)]
        assigned.update(members)
        out.append({"box": area, "source": "vector", "trigger": "drawing area",
                    "evidence": vector_evidence([filtered[k] for k in members], area)})
    rest = [k for k in range(len(filtered)) if k not in assigned]
    table_boxes = [t.coordinates for t in tables if t.coordinates]
    page_area = (page_rect.width * page_rect.height) or 1.0
    for rect, _, _ in _cluster_paths([boxes[k] for k in rest]):
        members = [filtered[k] for k in rest if _inside(boxes[k], rect)]
        ev = vector_evidence(members, rect)
        ratio = (rect[2] - rect[0]) * (rect[3] - rect[1]) / page_area
        if len(ev["boxes"]) < DIAGRAM_MIN_BOXES or ev["arrowheads"] < DIAGRAM_MIN_ARROWS:
            continue
        if not DIAGRAM_MIN_AREA_RATIO <= ratio <= FIGURE_MAX_AREA_RATIO:
            continue
        if any(BoundingBox.from_tuple(rect).overlap_fraction(t) >= FIGURE_TABLE_OVERLAP for t in table_boxes):
            continue
        out.append({"box": rect, "source": "vector", "trigger": "boxes and arrows", "evidence": ev})
    return out


def raster_axes(page: pymupdf.Page, rect: BoundingBox) -> bool:
    """Thin dark x and y axis lines meeting in a corner inside an image region (see RASTER_*)."""
    try:
        pix = page.get_pixmap(clip=pymupdf.Rect(rect.x0, rect.y0, rect.x1, rect.y1), dpi=RASTER_AXES_DPI,
                              colorspace=pymupdf.csGRAY, alpha=False)
    except Exception as exc:  # evidence only: never fail parsing because of it
        logger.warning("raster axes check failed: %s", exc)
        return False
    if pix.width < 20 or pix.height < 20:
        return False
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[:, :pix.width]
    dark = a < RASTER_DARK_LEVEL

    def runs(mask: np.ndarray) -> np.ndarray:
        """Longest run of True per row of `mask`."""
        best = np.zeros(mask.shape[0], dtype=int)
        cur = np.zeros(mask.shape[0], dtype=int)
        for col in mask.T:
            cur = np.where(col, cur + 1, 0)
            best = np.maximum(best, cur)
        return best

    def thin_line(lengths: np.ndarray, need: float, zone: range) -> int | None:
        hits = [i for i in zone if lengths[i] >= need]
        groups: list[list[int]] = []
        for i in hits:
            if groups and i == groups[-1][-1] + 1:
                groups[-1].append(i)
            else:
                groups.append([i])
        thin = [g for g in groups if len(g) <= RASTER_LINE_MAX_PX]
        return thin[0][len(thin[0]) // 2] if thin else None

    h, w = dark.shape
    col_runs = runs(dark.T)  # per column: longest vertical dark run
    row_runs = runs(dark)  # per row: longest horizontal dark run
    x = thin_line(col_runs, RASTER_AXIS_MIN_SHARE * h, range(0, int(w * RASTER_AXIS_ZONE)))
    y = thin_line(row_runs, RASTER_AXIS_MIN_SHARE * w, range(int(h * (1 - RASTER_AXIS_ZONE)), h))
    if x is None or y is None:
        return False
    col = dark[:, max(0, x - 1):x + 2].any(axis=1)
    row = dark[max(0, y - 1):y + 2, :].any(axis=0)
    bottom = max((i for i in range(h) if col[i]), default=-1)
    left = min((i for i in range(w) if row[i]), default=w)
    return abs(bottom - y) <= RASTER_CORNER_TOL * h and abs(left - x) <= RASTER_CORNER_TOL * w


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    inter = a.intersection_area(b)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def build_figures(page: pymupdf.Page, elements: list[Element], vector: list[dict[str, Any]], document_id: str,
                  page_number: int) -> list[Figure]:
    """Figure entities for one page (elements already carry their final IDs). IDs: {document}_P{page}_F{n}, in
    reading order (top to bottom, left to right)."""
    page_area = page.rect.get_area() or 1.0
    cands: list[dict[str, Any]] = [
        {"box": BoundingBox.from_tuple(c["box"]), "source": "vector", "evidence": dict(c["evidence"]),
         "reasons": [f"vector {c['trigger']} ({c['evidence']['paths']} paths)"], "images": []} for c in vector]
    for e in elements:
        if (e.element_type != ElementType.IMAGE or not e.coordinates or e.attributes.get("decorative_background")
                or e.attributes.get("signature_ink")  # S4: a signature picture is part of a signature block
                or not FIGURE_IMAGE_MIN_AREA_RATIO <= e.coordinates.area / page_area < FIGURE_MAX_AREA_RATIO):
            continue
        axes = raster_axes(page, e.coordinates)
        raster = {"box": e.coordinates, "source": "raster", "evidence": {"raster_axes": axes},
                  "reasons": ["embedded image" + (" with axis lines" if axes else "")], "images": [e.element_id]}
        target = next((c for c in cands if _iou(c["box"], raster["box"]) >= CANDIDATE_MERGE_IOU
                       or max(c["box"].overlap_fraction(raster["box"]),
                              raster["box"].overlap_fraction(c["box"])) >= CANDIDATE_MERGE_INSIDE), None)
        if target is None:
            cands.append(raster)
            continue
        b, r = target["box"], raster["box"]  # one figure, not two (S3: no duplicate entities)
        target["box"] = BoundingBox(x0=min(b.x0, r.x0), y0=min(b.y0, r.y0), x1=max(b.x1, r.x1), y1=max(b.y1, r.y1))
        target["source"] = "vector+raster" if "vector" in target["source"] else "raster"
        target["evidence"].update(raster["evidence"])
        target["reasons"] += raster["reasons"]
        target["images"] += raster["images"]
    cands.sort(key=lambda c: (c["box"].y0, c["box"].x0))
    rows: list[list[dict[str, Any]]] = []
    for c in cands:  # reading order: rows of figures whose tops are close, each row left to right
        if rows and c["box"].y0 - rows[-1][0]["box"].y0 <= FIGURE_ROW_TOL_PT:
            rows[-1].append(c)
        else:
            rows.append([c])
    cands = [c for row in rows for c in sorted(row, key=lambda c: c["box"].x0)]
    return [Figure(figure_id=f"{document_id}_P{page_number:03d}_F{k:03d}", page_number=page_number, bbox=c["box"],
                   source=c["source"], evidence=c["evidence"], reasons=c["reasons"], image_element_ids=c["images"])
            for k, c in enumerate(cands, start=1)]
