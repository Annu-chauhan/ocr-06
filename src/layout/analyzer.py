"""Layout analysis: refine raw TEXT_BLOCKs into HEADING / PARAGRAPH / LIST / KEY_VALUE / HEADER / FOOTER.

Uses coordinates, relative font size (per extraction source), boldness, line patterns and
cross-page repetition. Parser provenance and coordinates are preserved untouched.
"""

from __future__ import annotations

import logging
import re
import statistics
from collections import defaultdict

from src.layout.figures import assign_figures
from src.layout.semantic import CAPTION_RE, assign_semantic_labels
from src.layout.structure import assign_structure
from src.models.elements import BoundingBox, DocumentExtraction, Element, ElementType, ExtractionSource, PageExtraction
from src.parsing.page_parser import element_upright_rotation, upright_box

logger = logging.getLogger(__name__)

# Figure text (text drawn inside a chart/diagram, or rotated labels): never a heading, header/footer or key-value
# pair. Decided from the parser's layout hints (figure_region, figure_region_kind, rotated_text), font size and font:
# - inside a vector-drawing figure area: short and (not heading-sized, a different font family than the body text,
#   or numbers/symbols only), so a large title in body font placed near shapes is not caught;
# - inside an embedded image: short and smaller than FIGURE_SMALL_FONT_RATIO x body size (slide titles over
#   pictures keep the normal rules);
# - rotated relative to the page's main text direction: short.
# Captions ("Figure 1: ...") are never figure text. Older outputs without these hints are unaffected.
FIGURE_TEXT_MAX_CHARS = 120
FIGURE_TEXT_MAX_LINES = 3
FIGURE_SMALL_FONT_RATIO = 0.85
FIGURE_NUMERIC_RE = re.compile(r"^[\s\d.,%+\-−–:/()×xX^eE$€£₹]*\d[\s\d.,%+\-−–:/()×xX^eE$€£₹]*$")
FIGURE_REASON_DRAWING = "text inside a figure (drawing area)"
FIGURE_REASON_IMAGE = "text inside a figure (image area)"
FIGURE_REASON_ROTATED = "rotated text"
_STYLE_SUFFIX = re.compile(r"(bold|italic|oblique|regular|regu|medium|semibold|light|black|heavy|ps|mt)+$")


def font_family_key(name: str | None) -> str | None:
    """Font family without subset prefix and style suffix ("ABCDEF+Helvetica-Bold" -> "helvetica")."""
    if not name:
        return None
    base = name.split("+", 1)[-1] if "+" in name[:8] else name
    base = re.split(r"[-,]", base, maxsplit=1)[0].lower().replace(" ", "")
    return _STYLE_SUFFIX.sub("", base) or base


def figure_text_reason(e: Element, body_fs: float | None, body_family: str | None) -> str | None:
    text = e.content.strip()
    if not text or CAPTION_RE.match(text):
        return None
    # Visual lines (E3) when known: diagram labels drawn side by side on one baseline ("Parse  Layout  Classify")
    # are several PyMuPDF lines but one printed line.
    lines = e.attributes.get("line_info") or e.attributes.get("lines") or e.content.splitlines()
    if len(lines) > FIGURE_TEXT_MAX_LINES or len(text) > FIGURE_TEXT_MAX_CHARS:
        return None
    fs = e.attributes.get("font_size")
    ratio = float(fs) / body_fs if fs and body_fs else None
    kind = e.attributes.get("figure_region_kind")
    if kind == "drawing":
        family = font_family_key(e.attributes.get("font_name"))
        other_font = bool(family and body_family and family != body_family)
        if ratio is None or ratio < HEADING_RATIO.get(e.source, 1.15) or other_font or FIGURE_NUMERIC_RE.match(text):
            return FIGURE_REASON_DRAWING
    elif kind == "image" and ratio is not None and ratio <= FIGURE_SMALL_FONT_RATIO:
        return FIGURE_REASON_IMAGE
    if e.attributes.get("rotated_text"):
        return FIGURE_REASON_ROTATED
    return None

HEADER_ZONE = 0.08
FOOTER_ZONE = 0.92
REPEAT_ZONE = 0.12
FURNITURE_MAX_CHARS = 120

LIST_RE = re.compile(r"^\s*(?:[-–•*▪◦·]|\(?\d{1,2}[.)]|\(?[a-zA-Z][.)])\s+\S")
KV_RE = re.compile(r"^\s*(?P<key>[A-Za-z][A-Za-z0-9 .#/&()'_-]{0,40}?)\s*:\s*(?P<value>\S.*?)\s*$")
PAGE_NO_RE = re.compile(r"^\s*(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\s*$", re.I)
HEADING_RATIO = {ExtractionSource.PYMUPDF: 1.15, ExtractionSource.TESSERACT: 1.12}
KV_MAX_VALUE_CHARS = 80
KV_MAX_KEY_WORDS = 5
# An all-caps line is a heading only if letters are at least this share of its non-space characters and it has
# at least 2 words. Python's isupper() ignores digits and punctuation, so without this "4.1 CUDA....96" or
# "(C). 9000" counted as all-caps headings.
CAPS_HEADING_MIN_LETTER_SHARE = 0.5
CAPS_HEADING_MIN_WORDS = 2
# Colon titles ("Layout Signals: A Study of ..."): a heading-shaped line may contain ":" only if its font is
# heading-sized (bold or caps alone is not enough, so "Invoice No: 4471" in bold stays a key-value pair) and the text
# after the first colon reads like a subtitle: >= COLON_TITLE_MIN_TAIL_WORDS words, mostly letters ("Total: 1,250.00
# EUR" and "Name: John Smith" stay key-value pairs).
COLON_TITLE_MIN_TAIL_WORDS = 3
COLON_TITLE_MIN_TAIL_LETTERS = 0.6
# Reasons recorded in attributes["heading_suppressed"] when a heading-shaped line is kept as a paragraph.
HEADING_SUPPRESSED_UNRELIABLE = "unreliable OCR"
HEADING_SUPPRESSED_IMAGE = "text inside an image region"

# Table-of-contents entries: "<title> <leader> <page>", e.g. "4.1 CUDA ........ 96", "Chapter 1 …… 12",
# "Preface . . . . xi". A leader is 3+ dots (optionally spaced), an ellipsis run, 3+ middle dots, 3+ underscores
# or 4+ dashes. Page references are 1-4 digits (no separators/decimals, so amounts like 1,250.00 never match)
# or a roman numeral. A line holding only a section label ("4.1", "Chapter 2") may precede the entry line.
TOC_LEADER = r"(?:\.\s?){3,}|…+|(?:·\s?){3,}|_{3,}|-{4,}"
TOC_LINE_RE = re.compile(rf"^\s*(?P<title>\S.*?)\s*(?:{TOC_LEADER})\s*(?P<page>\d{{1,4}}|[ivxlcdm]{{1,7}})\s*$", re.I)
TOC_LABEL = r"(?:(?:chapter|part|section|appendix|annex|unit|module)\s+)?(?:\d+(?:\.\d+)*\.?|[ivxlcdm]{1,7}\.|[A-Z]\.)"
TOC_LABEL_ONLY_RE = re.compile(rf"^\s*{TOC_LABEL}\s*$", re.I)
TOC_LABEL_PREFIX_RE = re.compile(rf"^\s*(?P<label>{TOC_LABEL}|(?:chapter|part|section|appendix|annex|unit|module)\s+\w+)"
                                 r"\s*[:.\-–—]?\s+(?P<title>\S.*)$", re.I)
TOC_MIN_LINE_SHARE = 0.6  # share of an element's lines that must be entry or label-only lines
TOC_MIN_ENTRIES_PER_PAGE = 3  # page-level evidence: a lone leader line on a page is not a TOC
TOC_PAGE_REF_MARGIN = 50  # page references may exceed the PDF page count by this much (front-matter offsets)


# S9: "f : X → Y", "g: x ↦ x + 1" are maths (a function and its mapping), not a key and a value: a key of one or two
# characters whose value contains a maths relation or arrow is not a key-value pair ("x: 5", "Temperature: ≤ 25 °C"
# and "Visual tokens: 256" stay pairs).
KV_MATH_VALUE_CHARS = set("→↦⟶⟼⇒⇔←↔=≈≡≠∈∉⊂⊆×")


def _maths_line(key: str, value: str) -> bool:
    return len(key.strip()) <= 2 and any(c in KV_MATH_VALUE_CHARS for c in value)


def parse_key_values(lines: list[str]) -> tuple[list[dict[str, str]], list[str]]:
    pairs, unparsed = [], []
    for line in lines:
        m = KV_RE.match(line)
        if m and _maths_line(m["key"], m["value"]):
            m = None
        if m and len(m["value"]) <= KV_MAX_VALUE_CHARS and len(m["key"].split()) <= KV_MAX_KEY_WORDS:
            pairs.append({"key": m["key"].strip(), "value": m["value"].strip(), "line": line})
        else:
            unparsed.append(line)
    return pairs, unparsed


def _roman_value(s: str) -> int:
    values = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
    s = s.lower()
    total = 0
    for i, ch in enumerate(s):
        v = values[ch]
        total += -v if i + 1 < len(s) and values[s[i + 1]] > v else v
    return total


def parse_toc_entries(lines: list[str], page_count: int) -> list[dict] | None:
    """Table-of-contents entries in one element's lines, or None if the element is not TOC-shaped.
    Every non-entry line must be a bare section label, or entry lines must be >= TOC_MIN_LINE_SHARE of all
    lines. Page references must be plausible (<= page_count + TOC_PAGE_REF_MARGIN) and, with 3+ entries,
    never decrease. Page-level evidence (TOC_MIN_ENTRIES_PER_PAGE) is checked by the caller."""
    lines = [ln for ln in lines if ln.strip()]
    entries: list[dict] = []
    pending_label: str | None = None
    other = 0
    for ln in lines:
        m = TOC_LINE_RE.match(ln)
        if m:
            ref = m["page"]
            number = int(ref) if ref.isdigit() else _roman_value(ref)
            if number <= page_count + TOC_PAGE_REF_MARGIN:
                title, label = m["title"].strip(), pending_label
                pm = TOC_LABEL_PREFIX_RE.match(title)
                if label is None and pm:
                    label, title = pm["label"].strip(), pm["title"].strip()
                entries.append({"label": label, "title": title, "page_ref": ref, "page_value": number,
                                "line": ln if pending_label is None else f"{pending_label}\n{ln}"})
                pending_label = None
                continue
        if TOC_LABEL_ONLY_RE.match(ln):
            pending_label = ln.strip()
            continue
        other += 1
    if not entries or (other and len(entries) / len(lines) < TOC_MIN_LINE_SHARE):
        return None
    values = [e["page_value"] for e in entries]
    if len(values) >= 3 and any(b < a for a, b in zip(values, values[1:])):
        return None
    return entries


def is_caps_heading(text: str) -> bool:
    """All-caps short line that is mostly letters (see CAPS_HEADING_MIN_LETTER_SHARE)."""
    chars = [c for c in text if not c.isspace()]
    if not chars or not text.isupper() or len(text.split()) < CAPS_HEADING_MIN_WORDS:
        return False
    return sum(c.isalpha() for c in chars) / len(chars) >= CAPS_HEADING_MIN_LETTER_SHARE


def is_colon_title(text: str) -> bool:
    """Text shaped like "<title>: <subtitle>" (see COLON_TITLE_*). Captions ("Figure 1: ...") never qualify."""
    if CAPTION_RE.match(text) or text.rstrip().endswith(":"):
        return False
    _, sep, tail = text.partition(":")
    chars = [c for c in tail if not c.isspace()]
    return (bool(sep) and len(tail.split()) >= COLON_TITLE_MIN_TAIL_WORDS
            and sum(c.isalpha() for c in chars) / len(chars) >= COLON_TITLE_MIN_TAIL_LETTERS)


def zone_frame(e: Element, page: PageExtraction) -> tuple[BoundingBox | None, float]:
    """Box and page height for the header/footer zones: page space, or the upright frame on a rotated scan whose
    reading order was taken upright (S6, opt-in PDFI_OCR_UPRIGHT_LAYOUT)."""
    rotation = element_upright_rotation(e)
    if not rotation or not e.coordinates:
        return e.coordinates, page.height
    return (upright_box(e.coordinates, page.width, page.height, rotation),
            page.width if rotation in (90, 270) else page.height)


def _signature(text: str) -> str:
    """Text with digits masked, to detect repeated headers/footers like 'Page 3 of 9'."""
    return re.sub(r"\d+", "#", " ".join(text.lower().split()))


class LayoutAnalyzer:
    def _body_sizes(self, elements: list[Element]) -> dict[ExtractionSource, float]:
        weighted: dict[ExtractionSource, list[float]] = defaultdict(list)
        for e in elements:
            fs = e.attributes.get("font_size")
            if e.element_type == ElementType.TEXT_BLOCK and fs:
                weighted[e.source].extend([float(fs)] * max(1, len(e.content) // 20))
        return {src: statistics.median(v) for src, v in weighted.items() if v}

    def _repeated_furniture(self, extraction: DocumentExtraction) -> set[str]:
        if len(extraction.pages) < 2:
            return set()
        seen: dict[str, set[int]] = defaultdict(set)
        for page in extraction.pages:
            for e in page.elements:
                c, height = zone_frame(e, page)
                if e.element_type != ElementType.TEXT_BLOCK or not c or len(e.content) > FURNITURE_MAX_CHARS:
                    continue
                if c.y1 <= height * REPEAT_ZONE or c.y0 >= height * (1 - REPEAT_ZONE):
                    seen[_signature(e.content)].add(page.page_number)
        return {sig for sig, pages in seen.items() if len(pages) >= 2}

    def classify_block(
        self, e: Element, page_height: float, body: dict[ExtractionSource, float], repeated: set[str],
        toc_entries: list[dict] | None = None, figure_reason: str | None = None,
        zone_box: BoundingBox | None = None,
    ) -> tuple[ElementType, str, dict]:
        lines: list[str] = e.attributes.get("lines") or e.content.splitlines()
        text = e.content.strip()
        c = zone_box or e.coordinates  # zone_box: upright frame of a rotated scan (S6); else page space

        # Table of contents first: never a heading, header/footer or key-value pair (e.g. "Appendix A: ... 241").
        if toc_entries:
            etype = ElementType.LIST if len(toc_entries) > 1 else ElementType.PARAGRAPH
            return etype, "table-of-contents entry", {"toc_entries": toc_entries}
        # Figure text (E2): kept as a paragraph, marked, never a heading, header/footer or key-value pair.
        if figure_reason:
            return ElementType.PARAGRAPH, figure_reason, {"figure_text": True, "figure_text_reason": figure_reason}
        short = len(text) <= FURNITURE_MAX_CHARS and len(lines) <= 2
        fs = e.attributes.get("font_size")
        body_fs = body.get(e.source)
        ratio = (float(fs) / body_fs) if fs and body_fs else 1.0
        heading_ratio = HEADING_RATIO.get(e.source, 1.15)

        if c and short:
            in_top, in_bottom = c.y1 <= page_height * HEADER_ZONE, c.y0 >= page_height * FOOTER_ZONE
            # Repeated text counts only inside the zones the repeated set is built from (E1): chart numbers or
            # labels mid-page never match a masked page-number signature such as "#".
            in_repeat_zone = c.y1 <= page_height * REPEAT_ZONE or c.y0 >= page_height * (1 - REPEAT_ZONE)
            if in_repeat_zone and _signature(text) in repeated:
                return (ElementType.HEADER if c.y0 < page_height / 2 else ElementType.FOOTER), "repeated across pages", {}
            # Heading-sized text in the top margin that is not repeated on other pages is a title or heading placed
            # high on the page (F8), not a running header: it falls through to the heading rules below.
            if in_top and ratio < heading_ratio:
                return ElementType.HEADER, "short text in top margin", {}
            if in_bottom or (PAGE_NO_RE.match(text) and c.y0 >= page_height * 0.85):
                return ElementType.FOOTER, "short text in bottom margin", {}

        is_bold = bool(e.attributes.get("is_bold"))
        words = len(text.split())
        # Text OCR'd from an image region on a MIXED page (figure labels, screenshots, slide images) is tagged
        # image_text and never promoted to a heading: its OCR line height is relative to other OCR text, not to the
        # document body. Known limitation: a genuine heading drawn inside an image stays a paragraph (text kept).
        # Fully scanned pages (no ocr_region) and digital text keep the normal heading rules.
        image_text = bool(e.attributes.get("ocr_region"))
        if image_text:
            e.attributes["image_text"] = True
        # Unreliable OCR (e.g. handwriting) is never promoted to a heading: its line height says nothing
        # about emphasis and a garbled heading would restructure the whole output.
        # ":" is allowed only for heading-sized colon titles (F1, see COLON_TITLE_*); captions never qualify.
        colon = ":" in text
        colon_title = colon and ratio >= heading_ratio and is_colon_title(text)
        heading_shape = (len(lines) <= 2 and words <= 15 and not text.endswith((".", ";", ","))
                         and (not colon or colon_title))
        if heading_shape and e.attributes.get("ocr_unreliable"):
            e.attributes["heading_suppressed"] = HEADING_SUPPRESSED_UNRELIABLE
        elif heading_shape:
            heading: tuple[str, int] | None = None
            if ratio >= heading_ratio:
                heading = (f"font {ratio:.2f}x body size" + (" (colon title)" if colon else ""),
                           1 if ratio >= 1.5 else 2)
            elif is_bold:
                heading = "bold short line", 2
            elif is_caps_heading(text):
                heading = "all-caps short line", 2
            if heading and image_text:  # would have been a heading: kept as a paragraph, reason recorded
                e.attributes["heading_suppressed"] = HEADING_SUPPRESSED_IMAGE
                e.attributes["heading_suppressed_rule"] = heading[0]
            elif heading:
                return ElementType.HEADING, heading[0], {"heading_level": heading[1]}

        # Captions ("Figure 1: ...", "Table 2: ...") are text, never key-value pairs (F2).
        if CAPTION_RE.match(text):
            return ElementType.PARAGRAPH, "caption pattern", {}

        pairs, unparsed = parse_key_values(lines)
        if pairs and len(pairs) / len(lines) >= 0.6:
            return ElementType.KEY_VALUE, f"{len(pairs)}/{len(lines)} lines are key: value", {
                "pairs": pairs, "unparsed_lines": unparsed,
            }

        if len(lines) >= 2 and sum(bool(LIST_RE.match(ln)) for ln in lines) / len(lines) >= 0.6:
            return ElementType.LIST, "lines start with bullets/numbering", {"items": lines}

        return ElementType.PARAGRAPH, "default text block", {}

    @staticmethod
    def _toc_candidates(page_elements: list[Element], page_count: int) -> dict[str, list[dict]]:
        """TOC entries per element, kept only with page-level evidence (>= TOC_MIN_ENTRIES_PER_PAGE entries)."""
        found = {}
        for e in page_elements:
            if e.element_type == ElementType.TEXT_BLOCK:
                entries = parse_toc_entries(e.attributes.get("lines") or e.content.splitlines(), page_count)
                if entries:
                    found[e.element_id] = entries
        if sum(len(v) for v in found.values()) < TOC_MIN_ENTRIES_PER_PAGE:
            return {}
        return found

    @staticmethod
    def _body_font_family(elements: list[Element]) -> str | None:
        weights: dict[str, int] = defaultdict(int)
        for e in elements:
            family = font_family_key(e.attributes.get("font_name"))
            if e.element_type == ElementType.TEXT_BLOCK and family:
                weights[family] += len(e.content)
        return max(weights, key=weights.get) if weights else None

    def analyze(self, extraction: DocumentExtraction) -> DocumentExtraction:
        body = self._body_sizes(extraction.elements)
        body_family = self._body_font_family(extraction.elements)
        repeated = self._repeated_furniture(extraction)
        counts: dict[str, int] = defaultdict(int)
        page_count = len(extraction.pages)
        for page in extraction.pages:
            toc = self._toc_candidates(page.elements, page_count)
            for e in page.elements:
                if e.element_type == ElementType.TEXT_BLOCK:
                    toc_entries = toc.get(e.element_id)
                    figure = None if toc_entries else figure_text_reason(e, body.get(e.source), body_family)
                    zone_box, zone_height = zone_frame(e, page)
                    etype, reason, extra = self.classify_block(e, zone_height, body, repeated,
                                                               toc_entries=toc_entries, figure_reason=figure,
                                                               zone_box=zone_box)
                    e.element_type = etype
                    e.attributes.update(extra)
                    e.attributes["layout_reason"] = reason
                counts[e.element_type.value] += 1
        logger.info("%s layout elements: %s", extraction.document_id, dict(counts))
        # Figure entities (S3): kind, text membership / roles, caption links. Attributes and page.figures only; element
        # types, IDs, coordinates and content are unchanged. Before the semantic pass, so new figure text is labelled.
        figures = assign_figures(extraction)
        if figures:
            logger.info("%s figures: %s", extraction.document_id, dict(figures))
        # Separate pass: writes attributes.semantic_label / semantic_reason (/ semantic_lines) only. It never changes
        # element_type, IDs, coordinates or content.
        labels = assign_semantic_labels(extraction, body)
        logger.info("%s semantic labels: %s", extraction.document_id, dict(labels))
        # Reading structure (E4-E6): reading_index, continuation links, run-in headings, paragraph breaks. Attributes
        # only, like the semantic pass.
        structure = assign_structure(extraction)
        logger.info("%s reading structure: %s", extraction.document_id, dict(structure))
        return extraction
