"""Ruled-line detection/removal and grid reconstruction for scanned pages (numpy only).

Tesseract loses text inside ruled tables. We (1) detect long, *thin* horizontal/vertical dark
pixel runs with light pixels on both sides, (2) rebuild table grids from them, and (3) whiten
only the lines of confirmed grids before OCR so words can be assigned to cells.

Filled shapes, dark navigation bars and coloured cards are not table borders: their dark runs
are either thicker than a rule or surrounded by more dark pixels, so they are rejected and
left untouched (whitening them used to destroy white-on-colour text).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DARK = 128
MAX_LINE_THICKNESS_PT = 3.0  # thicker dark runs are fills, not table rules
MIN_CELL_WIDTH_PT = 10.0     # narrower "columns" come from letter strokes / UI separators
MIN_CELL_HEIGHT_PT = 8.0
SURROUND_GAP_PX = 3          # sample this far beyond a line band ...
SURROUND_LIGHT_MIN = 0.6     # ... and require this share of light pixels on BOTH sides


def pt_to_px(pt: float, dpi: int) -> int:
    return max(1, round(pt * dpi / 72))


@dataclass
class Line:
    pos: int  # y for horizontal, x for vertical (pixels): centre of the band
    start: int
    end: int
    lo: int = -1  # band extent across the line (inclusive lo, exclusive hi)
    hi: int = -1

    def __post_init__(self) -> None:
        if self.lo < 0:
            self.lo, self.hi = self.pos, self.pos + 1

    @property
    def thickness(self) -> int:
        return self.hi - self.lo


@dataclass
class Grid:
    row_edges: list[int]  # y pixel positions
    col_edges: list[int]  # x pixel positions
    lines: list[tuple[str, Line]] = field(default_factory=list)  # ("h"|"v", line) used by this grid

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.col_edges[0], self.row_edges[0], self.col_edges[-1], self.row_edges[-1]

    def cell_of(self, x: float, y: float) -> tuple[int, int] | None:
        r = int(np.searchsorted(self.row_edges, y)) - 1
        c = int(np.searchsorted(self.col_edges, x)) - 1
        if 0 <= r < len(self.row_edges) - 1 and 0 <= c < len(self.col_edges) - 1:
            return r, c
        return None


def _runs(mask_1d: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    padded = np.concatenate(([0], mask_1d.astype(np.int8), [0]))
    d = np.diff(padded)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = (ends - starts) >= min_len
    return list(zip(starts[keep].tolist(), ends[keep].tolist(), strict=True))


def _merge(lines: list[Line], tol: int = 4) -> list[Line]:
    """Merge adjacent pixel rows/cols that belong to the same (possibly thick) band: a run joins
    an open band when it is within `tol` pixels of it and overlaps it along the line direction."""
    done: list[Line] = []
    active: list[Line] = []
    for ln in sorted(lines, key=lambda l: (l.pos, l.start)):
        still: list[Line] = []
        for m in active:
            (still if ln.lo - m.hi < tol else done).append(m)
        active = still
        for i, m in enumerate(active):
            overlap = min(m.end, ln.end) - max(m.start, ln.start)
            if overlap > 0.5 * min(m.end - m.start, ln.end - ln.start):
                lo, hi = min(m.lo, ln.lo), max(m.hi, ln.hi)
                active[i] = Line(pos=(lo + hi - 1) // 2, start=min(m.start, ln.start), end=max(m.end, ln.end),
                                 lo=lo, hi=hi)
                break
        else:
            active.append(ln)
    return done + active


def _light_share(gray: np.ndarray, axis_pos: int, start: int, end: int, horizontal: bool) -> float:
    """Share of light pixels along a line parallel to the candidate (outside the image = light)."""
    limit = gray.shape[0] if horizontal else gray.shape[1]
    if axis_pos < 0 or axis_pos >= limit:
        return 1.0
    seg = gray[axis_pos, start:end] if horizontal else gray[start:end, axis_pos]
    return float((seg >= DARK).mean()) if seg.size else 1.0


def _is_rule(gray: np.ndarray, ln: Line, horizontal: bool, max_thickness: int) -> bool:
    """A table rule is thin and has light pixels on both sides (filled shapes and bars do not)."""
    if ln.thickness > max_thickness:
        return False
    before = _light_share(gray, ln.lo - SURROUND_GAP_PX, ln.start, ln.end, horizontal)
    after = _light_share(gray, ln.hi - 1 + SURROUND_GAP_PX, ln.start, ln.end, horizontal)
    return before >= SURROUND_LIGHT_MIN and after >= SURROUND_LIGHT_MIN


def detect_rule_lines(gray: np.ndarray, max_thickness: int) -> tuple[list[Line], list[Line]]:
    """Candidate table rules (thin, light on both sides). Nothing is modified."""
    h, w = gray.shape
    dark = gray < DARK
    min_h = max(int(w * 0.12), 60)
    min_v = max(int(h * 0.025), 50)  # longer than any glyph stroke at OCR resolution
    horiz = [Line(y, s, e) for y in range(h) for s, e in _runs(dark[y], min_h)]
    vert = [Line(x, s, e) for x in range(w) for s, e in _runs(dark[:, x], min_v)]
    return ([ln for ln in _merge(horiz) if _is_rule(gray, ln, True, max_thickness)],
            [ln for ln in _merge(vert) if _is_rule(gray, ln, False, max_thickness)])


def _spaced(edges: list[int], min_gap: int) -> list[int]:
    out: list[int] = []
    for e in sorted(edges):
        if not out or e - out[-1] >= min_gap:
            out.append(e)
    return out


def find_grids(
    horiz: list[Line], vert: list[Line], tol: int = 12, min_cell_w: int = 0, min_cell_h: int = 0
) -> list[Grid]:
    """Group horizontal lines with matching extents and find vertical lines spanning them.
    Edges closer than the minimum cell size are merged; a grid needs >= 2 x 2 cells."""
    groups: list[list[Line]] = []
    for ln in sorted(horiz, key=lambda l: l.pos):
        for g in groups:
            if abs(g[-1].start - ln.start) <= tol and abs(g[-1].end - ln.end) <= tol:
                g.append(ln)
                break
        else:
            groups.append([ln])

    grids: list[Grid] = []
    for g in groups:
        rows = _spaced([l.pos for l in g], max(min_cell_h, 1))
        if len(rows) < 3:
            continue
        top, bottom = g[0].pos, g[-1].pos
        x0, x1 = min(l.start for l in g), max(l.end for l in g)
        spanning = [v for v in vert
                    if x0 - tol <= v.pos <= x1 + tol and v.start <= top + tol and v.end >= bottom - tol]
        cols = _spaced([v.pos for v in spanning], max(tol, min_cell_w))
        if len(cols) < 3:
            continue
        grids.append(Grid(row_edges=rows, col_edges=cols,
                          lines=[("h", l) for l in g] + [("v", v) for v in spanning]))
    return grids


def whiten_grid_lines(gray: np.ndarray, grids: list[Grid]) -> np.ndarray:
    cleaned = gray.copy()
    for grid in grids:
        for kind, ln in grid.lines:
            if kind == "h":
                cleaned[ln.lo:ln.hi, ln.start:ln.end] = 255
            else:
                cleaned[ln.start:ln.end, ln.lo:ln.hi] = 255
    return cleaned


# Compatibility default only: production passes settings.ocr_dpi (PDFI_OCR_DPI). Keep in sync with src/config/settings.py.
def detect_grids(gray: np.ndarray, dpi: int = 300) -> tuple[np.ndarray, list[Grid]]:
    """(image with only confirmed grid lines whitened, confirmed grids)."""
    horiz, vert = detect_rule_lines(gray, pt_to_px(MAX_LINE_THICKNESS_PT, dpi))
    grids = find_grids(horiz, vert, min_cell_w=pt_to_px(MIN_CELL_WIDTH_PT, dpi),
                       min_cell_h=pt_to_px(MIN_CELL_HEIGHT_PT, dpi))
    return whiten_grid_lines(gray, grids), grids


def remove_all_rule_lines(gray: np.ndarray, dpi: int) -> np.ndarray:
    """Whiten EVERY thin ruled line (e.g. notebook paper), not only confirmed table grids.
    Optional OCR preprocessing (PDFI_OCR_REMOVE_RULE_LINES); uses the same thin-rule test, so
    filled bars and shapes are still left untouched."""
    horiz, vert = detect_rule_lines(gray, pt_to_px(MAX_LINE_THICKNESS_PT, dpi))
    cleaned = gray.copy()
    for ln in horiz:
        cleaned[ln.lo:ln.hi, ln.start:ln.end] = 255
    for ln in vert:
        cleaned[ln.start:ln.end, ln.lo:ln.hi] = 255
    return cleaned


# Compatibility default only: production passes settings.ocr_dpi (PDFI_OCR_DPI). Keep in sync with src/config/settings.py.
def detect_and_remove_lines(gray: np.ndarray, dpi: int = 300) -> tuple[np.ndarray, list[Line], list[Line]]:
    """Return (cleaned image, horizontal lines, vertical lines) of confirmed grids only."""
    cleaned, grids = detect_grids(gray, dpi)
    horiz = [ln for g in grids for k, ln in g.lines if k == "h"]
    vert = [ln for g in grids for k, ln in g.lines if k == "v"]
    return cleaned, horiz, vert
