"""Reading structure: a separate pass after layout typing and semantic labels.

E4  column-aware reading order  -> attributes.reading_index (page-local), reading_order_method, reading_column
E5  paragraph continuation      -> attributes.continues_from / continued_by / continuation_reason
E6  run-in headings, breaks     -> attributes.runin_heading / paragraph_breaks

Attributes only: element_type, element IDs, coordinates, content and the order of the element list are never
changed. Exports read reading_index; elements without it keep their stored order.
"""

from __future__ import annotations

import re
from collections import Counter

from src.models.elements import DocumentExtraction, Element, ElementType, PageExtraction

STRUCTURE_KEYS = ("reading_index", "reading_order_method", "reading_column", "continues_from", "continued_by",
                  "continuation_reason", "continuation_evidence", "runin_heading", "paragraph_breaks")

# --- E4: columns -------------------------------------------------------------------------------------------------
# A page is read in columns only with sufficient evidence: the multi-line body paragraphs / lists narrower than
# COLUMN_MAX_WIDTH_RATIO of the page form 2..MAX_COLUMNS horizontal groups separated by gutters >=
# COLUMN_MIN_GUTTER_PT, each column has >= COLUMN_MIN_BLOCKS such blocks with >= COLUMN_MIN_CHARS characters,
# neighbouring columns overlap vertically, and no multi-line body paragraph narrower than COLUMN_MAX_WIDTH_RATIO
# crosses a gutter within the vertical span of the columns. Otherwise the page keeps its geometric order
# (top-to-bottom, then left-to-right: the stored element order).
# S9: front matter (semantic labels in FRONT_MATTER_LABELS: title, authors, affiliations, e-mail, metadata) is never
# column evidence and never vetoes columns: a centred author / affiliation block across the gutter used to turn a
# two-column title page into geometric order. Front matter entirely above the columns is read first (stored order);
# blocks crossing a gutter separate the column bands as before. Two columns are "left" / "right" (unchanged),
# three or more "column_1".."column_n".
COLUMN_MAX_WIDTH_RATIO = 0.6
MAX_COLUMNS = 4
FRONT_MATTER_LABELS = {"TITLE", "PAGE_TITLE", "AUTHOR", "AFFILIATION", "EMAIL", "METADATA"}
COLUMN_MIN_GUTTER_PT = 6.0
COLUMN_MIN_BLOCKS = 2
COLUMN_MIN_CHARS = 150
COLUMN_MIN_LINES = 2
CROSS_TOL_PT = 2.0
COLUMN_EVIDENCE_TYPES = {ElementType.PARAGRAPH, ElementType.LIST}
METHOD_COLUMNS, METHOD_GEOMETRIC = "columns", "geometric"

# --- E5: continuation ----------------------------------------------------------------------------------------------
# Two body paragraphs are linked only when the first does not end a sentence (or ends with a hyphen), the second
# starts with a lowercase letter, both have the same semantic label, font family and size (within
# CONTINUATION_SIZE_TOL), and the break between them is a page break, a left-to-right column break, an interruption by
# non-flow content (figure, table, figure text, header/footer), or a split line (same column, the second directly
# below the first: |vertical gap| <= LINE_SPLIT_MAX_GAP x font size, overlapping horizontally). JSON keeps both
# elements; Markdown / TXT join the text.
# S9: the second block may also start with an acronym or a number when the first ends with a lower-case function word
# that cannot end a sentence ("... highly desirable for" + "LLM efficiency."; an ordinary capitalised word such as
# "of the" + "Experiment results ..." still starts a new sentence); a second block starting with a list
# marker is never a continuation; footnotes and captions interrupt the flow like figures (they no longer end the
# chain); every link records continuation_evidence (the reasons, in words).
CONTINUATION_SIZE_TOL = 0.5
LINE_SPLIT_MAX_GAP = 0.6
CONTINUATION_LABELS = {"PARAGRAPH", "ABSTRACT"}
CONTINUATION_INTERRUPT_LABELS = {"FOOTNOTE", "CAPTION"}
SENTENCE_END_RE = re.compile(r"[.!?:;…][\"'”’)\]]*$")
HYPHEN_END_RE = re.compile(r"\w-$")
FUNCTION_WORD_END_RE = re.compile(
    r"(?<![\w-])(a|an|the|of|for|to|in|on|at|by|with|from|into|onto|and|or|but|nor|as|than|that|which|whose|is|are|"
    r"was|were|be|been|being|has|have|had|its|their|our|this|these|those|such|between|per|via|about|over|under|"
    r"through|without|within)$")
ACRONYM_RE = re.compile(r"^[A-Z][A-Z0-9]+s?(?:[-/][A-Za-z0-9]+)*[.,;:)]?$")  # LLM, GPT-4, PDFs, CPU/GPU
LIST_START_RE = re.compile(r"^\s*(?:[-–•*▪◦·]|\(?\d{1,2}[.)]|\(?[a-zA-Z][.)]|\(?[ivxlc]{1,5}[.)])\s+\S")

# --- E6: run-in headings and paragraph breaks (digital text with line_info) ---------------------------------------
# Run-in heading: a bold lead of <= RUNIN_MAX_WORDS words ending in "." or ":" followed by non-bold text on the same
# line, at the start of the block or after a line that ends a sentence. A paragraph break inside a block: a run-in
# heading on a later line, a first-line indent of INDENT_MIN_EM..INDENT_MAX_EM x font size (the next line back at the
# margin), or a previous line shorter than SHORT_LINE_RATIO of the block width that ends a sentence, followed by a line
# starting with an uppercase letter or digit.
RUNIN_MAX_WORDS = 8
INDENT_MIN_EM = 1.2
INDENT_MAX_EM = 6.0
SHORT_LINE_RATIO = 0.7


def _skippable(e: Element) -> bool:
    """Content outside the reading flow: never breaks a continuation."""
    a = e.attributes
    return (e.element_type in (ElementType.HEADER, ElementType.FOOTER, ElementType.IMAGE, ElementType.TABLE)
            or bool(a.get("figure_text")) or bool(a.get("rotated_text")) or a.get("semantic_label") == "PAGE_NUMBER")


def _crosses(e: Element, gx: float) -> bool:
    c = e.coordinates
    return bool(c) and c.x0 < gx - CROSS_TOL_PT and c.x1 > gx + CROSS_TOL_PT


def _line_count(e: Element) -> int:
    return len([ln for ln in (e.attributes.get("lines") or e.content.splitlines()) if ln.strip()])


def _front(e: Element) -> bool:
    return e.attributes.get("semantic_label") in FRONT_MATTER_LABELS


def _evidence(e: Element, width: float) -> bool:
    c = e.coordinates
    return (e.element_type in COLUMN_EVIDENCE_TYPES and c is not None and not _skippable(e) and not _front(e)
            and (c.x1 - c.x0) <= COLUMN_MAX_WIDTH_RATIO * width and _line_count(e) >= COLUMN_MIN_LINES)


def find_columns(page: PageExtraction) -> tuple[list[float], float] | None:
    """(x of every gutter left to right, top of the column region) of a page with 2..MAX_COLUMNS text columns, or
    None (see the COLUMN_* constants)."""
    ev = [e for e in page.elements if _evidence(e, page.width)]
    if len(ev) < 2 * COLUMN_MIN_BLOCKS:
        return None
    groups: list[list[float]] = []  # merged x intervals [x0, x1]
    for e in sorted(ev, key=lambda e: e.coordinates.x0):
        c = e.coordinates
        if groups and c.x0 <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], c.x1)
        else:
            groups.append([c.x0, c.x1])
    if not 2 <= len(groups) <= MAX_COLUMNS:
        return None
    if any(b[0] - a[1] < COLUMN_MIN_GUTTER_PT for a, b in zip(groups, groups[1:])):
        return None
    gutters = [(a[1] + b[0]) / 2 for a, b in zip(groups, groups[1:])]
    bounds = [float("-inf"), *gutters, float("inf")]
    columns = [[e for e in ev if lo <= e.coordinates.x0 and e.coordinates.x1 <= hi]
               for lo, hi in zip(bounds, bounds[1:])]
    for col in columns:
        if len(col) < COLUMN_MIN_BLOCKS or sum(len(e.content) for e in col) < COLUMN_MIN_CHARS:
            return None
    for a, b in zip(columns, columns[1:]):
        if min(max(e.coordinates.y1 for e in a), max(e.coordinates.y1 for e in b)) <= \
                max(min(e.coordinates.y0 for e in a), min(e.coordinates.y0 for e in b)):
            return None  # not side by side
    top, bottom = min(e.coordinates.y0 for e in ev), max(e.coordinates.y1 for e in ev)
    for gx in gutters:
        narrow_cross = [e for e in page.elements if e.element_type in COLUMN_EVIDENCE_TYPES and not _skippable(e)
                        and not _front(e) and _line_count(e) >= COLUMN_MIN_LINES and _crosses(e, gx)
                        and e.coordinates.x1 - e.coordinates.x0 <= COLUMN_MAX_WIDTH_RATIO * page.width
                        and e.coordinates.y1 > top + CROSS_TOL_PT and e.coordinates.y0 < bottom - CROSS_TOL_PT]
        if narrow_cross:
            return None
    return gutters, top


def find_gutter(page: PageExtraction) -> float | None:
    """x of the gutter of a two-column page, or None (three or more columns: see find_columns)."""
    found = find_columns(page)
    return found[0][0] if found and len(found[0]) == 1 else None


def column_names(n: int) -> list[str]:
    return ["left", "right"] if n == 2 else [f"column_{k + 1}" for k in range(n)]


def column_index(name: str | None) -> int | None:
    if name in ("left", "right"):
        return 0 if name == "left" else 1
    if name and name.startswith("column_") and name[7:].isdigit():
        return int(name[7:]) - 1
    return None


def column_order(page: PageExtraction, gutters: list[float] | float,
                 top: float | None = None) -> tuple[list[Element], dict[str, str]]:
    """Headers; then per band (between separators: elements crossing a gutter, and front matter entirely above the
    column region, top = its top edge): the columns left to right, then the separator; then footers. Separators are
    taken top to bottom (left to right at the same height); within a column the stored (geometric) order is kept.
    Crossing separators are "full"; front matter above the columns gets no column."""
    gutters = [gutters] if isinstance(gutters, (int, float)) else list(gutters)
    names = column_names(len(gutters) + 1)
    header = [e for e in page.elements if e.element_type == ElementType.HEADER]
    footer = [e for e in page.elements if e.element_type == ElementType.FOOTER]
    body = [e for e in page.elements if e.element_type not in (ElementType.HEADER, ElementType.FOOTER)]
    spans = {id(e) for e in body if any(_crosses(e, gx) for gx in gutters)}
    above = [e for e in body if top is not None and id(e) not in spans and _front(e)
             and e.coordinates.y1 <= top + CROSS_TOL_PT]
    above_ids = {id(e) for e in above}
    full = sorted((e for e in body if id(e) in spans or id(e) in above_ids),
                  key=lambda e: (e.coordinates.y0, e.coordinates.x0))
    remaining = [e for e in body if id(e) not in spans and id(e) not in above_ids]
    side = {e.element_id: names[sum((e.coordinates.x0 + e.coordinates.x1) / 2 >= gx for gx in gutters)]
            for e in remaining}
    order: list[Element] = list(header)

    def emit(group: list[Element]) -> None:
        for name in names:
            order.extend(e for e in group if side[e.element_id] == name)

    for f in full:
        band = [e for e in remaining if e.coordinates.y0 < f.coordinates.y0]
        remaining = [e for e in remaining if e.coordinates.y0 >= f.coordinates.y0]
        emit(band)
        order.append(f)
        if id(f) in spans:
            side[f.element_id] = "full"
    emit(remaining)
    order.extend(footer)
    return order, side


def assign_reading_order(page: PageExtraction) -> str:
    els = page.elements
    order, side = None, {}
    # S6: a page ordered in its upright frame (rotated scan) keeps that order; columns are not searched in page space
    upright = any(e.attributes.get("reading_order_frame") for e in els)
    if not upright and all(e.coordinates for e in els) and len({e.element_id for e in els}) == len(els):
        found = find_columns(page)
        if found is not None:
            order, side = column_order(page, *found)
            if sorted(map(id, order)) != sorted(map(id, els)):  # every element exactly once, or no column order
                order = None
    if order is None:
        for i, e in enumerate(els):
            e.attributes["reading_index"] = i
            e.attributes["reading_order_method"] = METHOD_GEOMETRIC
        return METHOD_GEOMETRIC
    for i, e in enumerate(order):
        e.attributes["reading_index"] = i
        e.attributes["reading_order_method"] = METHOD_COLUMNS
        if e.element_id in side:
            e.attributes["reading_column"] = side[e.element_id]
    return METHOD_COLUMNS


def reading_sequence(elements: list[Element]) -> list[Element]:
    """Elements in reading order: pages in stored order, each page by attributes.reading_index. A page where any
    element has no reading_index (older outputs), or input that is not grouped by page, keeps its stored order."""
    pages: dict[int, list[tuple[int, Element]]] = {}
    last = None
    for pos, e in enumerate(elements):
        if e.page_number != last and e.page_number in pages:
            return list(elements)  # not grouped by page
        pages.setdefault(e.page_number, []).append((pos, e))
        last = e.page_number
    out: list[Element] = []
    for items in pages.values():
        if all(isinstance(e.attributes.get("reading_index"), int) for _, e in items):
            items = sorted(items, key=lambda t: (t[1].attributes["reading_index"], t[0]))
        out.extend(e for _, e in items)
    return out


# --- E5 ----------------------------------------------------------------------------------------------------------
def _eligible(e: Element) -> bool:
    a = e.attributes
    return (e.element_type == ElementType.PARAGRAPH and a.get("semantic_label") in CONTINUATION_LABELS
            and not a.get("toc_entries") and not a.get("image_text") and not a.get("ocr_unreliable")
            and not a.get("figure_text") and not a.get("rotated_text"))


def open_end(text: str) -> bool:
    t = text.rstrip()
    return bool(t) and (bool(HYPHEN_END_RE.search(t)) or not SENTENCE_END_RE.search(t))


def lower_start(text: str) -> bool:
    t = text.lstrip()
    return bool(t) and t[0].isalpha() and t[0].islower()


def start_evidence(a_text: str, b_text: str) -> str | None:
    """Why b's first word continues a's last sentence, or None (a must already be open-ended)."""
    if LIST_START_RE.match(b_text):
        return None
    if lower_start(b_text):
        return "starts in lower case"
    t, m = b_text.lstrip(), FUNCTION_WORD_END_RE.search(a_text.rstrip())
    first = t.split(maxsplit=1)[0] if t else ""
    if m and first and (ACRONYM_RE.match(first) or first[0].isdigit()):
        kind = "an acronym" if ACRONYM_RE.match(first) else "a number"
        return f"previous block ends with {m.group(1)!r}, which cannot end a sentence; next starts with {kind}"
    return None


def _interrupts(e: Element) -> bool:
    """Content outside the reading flow for continuation: never breaks a link, only interrupts it."""
    return _skippable(e) or e.attributes.get("semantic_label") in CONTINUATION_INTERRUPT_LABELS


def _same_font(a: Element, b: Element) -> bool:
    fa, fb = a.attributes.get("font_size"), b.attributes.get("font_size")
    if (fa is None) != (fb is None):
        return False
    if fa is not None and abs(float(fa) - float(fb)) > CONTINUATION_SIZE_TOL:
        return False
    na, nb = a.attributes.get("font_name"), b.attributes.get("font_name")
    return na is None or nb is None or na == nb


def _break_reason(a: Element, b: Element, interrupted: bool) -> str | None:
    if b.page_number != a.page_number:
        return "page_break"
    ca, cb = a.attributes.get("reading_column"), b.attributes.get("reading_column")
    ia, ib = column_index(ca), column_index(cb)
    if ia is not None and ib is not None and ib == ia + 1:  # next column to the right (S9: any column count)
        return "column_break"
    if ca != cb:
        return None
    if interrupted:
        return "interrupted"
    pa, pb = a.coordinates, b.coordinates
    size = float(a.attributes.get("font_size") or 0)
    # Line boxes of consecutive lines can overlap slightly (ascenders / descenders): |gap| is used, b must be below a.
    if (pa and pb and size and pb.y0 > pa.y0 and abs(pb.y0 - pa.y1) <= LINE_SPLIT_MAX_GAP * size
            and min(pa.x1, pb.x1) > max(pa.x0, pb.x0)):
        return "line_split"
    return None


def _break_evidence(a: Element, b: Element, reason: str, between: list[str]) -> str:
    if reason == "page_break":
        return f"page break: last reading-flow block of page {a.page_number}, first of page {b.page_number}"
    if reason == "column_break":
        return (f"column break: last block of the {a.attributes.get('reading_column')} column, first block of the "
                f"{b.attributes.get('reading_column')} column")
    if reason == "interrupted":
        return f"same column, interrupted by {', '.join(sorted(set(between)))}"
    return "split line: directly below, overlapping horizontally"


def link_continuations(sequence: list[Element]) -> int:
    links = 0
    prev: Element | None = None
    interrupted = False
    between: list[str] = []
    for e in sequence:
        if _interrupts(e):
            if prev is not None and e.page_number == prev.page_number:
                interrupted = True
                between.append(e.attributes.get("semantic_label") or e.element_type.value)
            continue
        label = e.attributes.get("semantic_label")
        if (prev is not None and _eligible(prev) and _eligible(e) and _same_font(prev, e)
                and prev.attributes.get("semantic_label") == label and open_end(prev.content)):
            start = start_evidence(prev.content, e.content)
            reason = _break_reason(prev, e, interrupted) if start else None
            if reason:
                prev.attributes["continued_by"] = e.element_id
                e.attributes["continues_from"] = prev.element_id
                e.attributes["continuation_reason"] = reason
                end = "ends with a hyphen" if HYPHEN_END_RE.search(prev.content.rstrip()) else \
                    "no sentence-final punctuation"
                font = e.attributes.get("font_size")
                e.attributes["continuation_evidence"] = [
                    end, start, f"same label {label}" + (f", same font ({font} pt)" if font else ""),
                    _break_evidence(prev, e, reason, between)]
                links += 1
        prev, interrupted, between = e, False, []
    return links


# --- E6 ----------------------------------------------------------------------------------------------------------
def _ends_sentence(text: str) -> bool:
    return not open_end(text)


def paragraph_structure(e: Element) -> tuple[list[int], list[dict]]:
    """(paragraph_breaks, runin_heading): breaks are indices into the element's content lines where a new paragraph
    starts; run-in headings are {line, text}. Empty when the element has no visual-line information."""
    info = e.attributes.get("line_info") or []
    lines = e.content.split("\n")
    if (e.element_type != ElementType.PARAGRAPH or not info or e.attributes.get("lines") != lines
            or e.attributes.get("toc_entries") or e.attributes.get("figure_text") or e.attributes.get("rotated_text")):
        return [], []
    texts = [" ".join(lines[v["i"]:v["i"] + v.get("n", 1)]) for v in info]
    margin = min(v["bbox"][0] for v in info)
    width = max(v["bbox"][2] for v in info) - margin
    breaks: list[int] = []
    runins: list[dict] = []
    for k, v in enumerate(info):
        size = float(v.get("size") or e.attributes.get("font_size") or 0) or 10.0
        prev_ends = k > 0 and _ends_sentence(texts[k - 1])
        lead = v.get("lead_bold")
        if (lead and len(lead.split()) <= RUNIN_MAX_WORDS and lead.endswith((".", ":"))
                and texts[k].startswith(lead) and (k == 0 or prev_ends)):
            runins.append({"line": v["i"], "text": lead})
            if k > 0:
                breaks.append(v["i"])
            continue
        if k == 0 or HYPHEN_END_RE.search(texts[k - 1].rstrip()):
            continue
        indent = v["bbox"][0] - margin
        nxt_at_margin = k + 1 < len(info) and info[k + 1]["bbox"][0] - margin <= 0.5 * size
        if INDENT_MIN_EM * size <= indent <= INDENT_MAX_EM * size and nxt_at_margin:
            breaks.append(v["i"])
            continue
        prev = info[k - 1]
        first = texts[k].lstrip()[:1]
        if (width > 0 and prev["bbox"][2] - margin < SHORT_LINE_RATIO * width and prev_ends
                and (first.isupper() or first.isdigit())):
            breaks.append(v["i"])
    return sorted(set(breaks)), runins


def assign_structure(extraction: DocumentExtraction) -> Counter:
    """Run E4-E6 over the document (idempotent: earlier structure attributes are replaced). Returns counts."""
    counts: Counter = Counter()
    for page in extraction.pages:
        for e in page.elements:
            for k in STRUCTURE_KEYS:
                e.attributes.pop(k, None)
        counts[f"pages_{assign_reading_order(page)}"] += 1
    counts["continuations"] = link_continuations(reading_sequence(extraction.elements))
    for e in extraction.elements:
        breaks, runins = paragraph_structure(e)
        if breaks:
            e.attributes["paragraph_breaks"] = breaks
            counts["paragraph_breaks"] += len(breaks)
        if runins:
            e.attributes["runin_heading"] = runins
            counts["runin_headings"] += len(runins)
    return counts
