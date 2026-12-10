"""Layout analysis: refine raw TEXT_BLOCKs into HEADING / PARAGRAPH / LIST / KEY_VALUE / HEADER / FOOTER.

Uses coordinates, relative font size (per extraction source), boldness, line patterns and
cross-page repetition. Parser provenance and coordinates are preserved untouched.
"""

from __future__ import annotations

import logging
import re
import statistics
from collections import defaultdict

from src.models.elements import DocumentExtraction, Element, ElementType, ExtractionSource

logger = logging.getLogger(__name__)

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


def parse_key_values(lines: list[str]) -> tuple[list[dict[str, str]], list[str]]:
    pairs, unparsed = [], []
    for line in lines:
        m = KV_RE.match(line)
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
                c = e.coordinates
                if e.element_type != ElementType.TEXT_BLOCK or not c or len(e.content) > FURNITURE_MAX_CHARS:
                    continue
                if c.y1 <= page.height * REPEAT_ZONE or c.y0 >= page.height * (1 - REPEAT_ZONE):
                    seen[_signature(e.content)].add(page.page_number)
        return {sig for sig, pages in seen.items() if len(pages) >= 2}

    def classify_block(
        self, e: Element, page_height: float, body: dict[ExtractionSource, float], repeated: set[str],
        toc_entries: list[dict] | None = None,
    ) -> tuple[ElementType, str, dict]:
        lines: list[str] = e.attributes.get("lines") or e.content.splitlines()
        text = e.content.strip()
        c = e.coordinates

        # Table of contents first: never a heading, header/footer or key-value pair (e.g. "Appendix A: ... 241").
        if toc_entries:
            etype = ElementType.LIST if len(toc_entries) > 1 else ElementType.PARAGRAPH
            return etype, "table-of-contents entry", {"toc_entries": toc_entries}
        short = len(text) <= FURNITURE_MAX_CHARS and len(lines) <= 2

        if c and short:
            in_top, in_bottom = c.y1 <= page_height * HEADER_ZONE, c.y0 >= page_height * FOOTER_ZONE
            if _signature(text) in repeated:
                return (ElementType.HEADER if c.y0 < page_height / 2 else ElementType.FOOTER), "repeated across pages", {}
            if in_top:
                return ElementType.HEADER, "short text in top margin", {}
            if in_bottom or (PAGE_NO_RE.match(text) and c.y0 >= page_height * 0.85):
                return ElementType.FOOTER, "short text in bottom margin", {}

        fs = e.attributes.get("font_size")
        body_fs = body.get(e.source)
        ratio = (float(fs) / body_fs) if fs and body_fs else 1.0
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
        heading_shape = len(lines) <= 2 and words <= 15 and not text.endswith((".", ";", ",")) and ":" not in text
        if heading_shape and e.attributes.get("ocr_unreliable"):
            e.attributes["heading_suppressed"] = HEADING_SUPPRESSED_UNRELIABLE
        elif heading_shape:
            heading: tuple[str, int] | None = None
            if ratio >= HEADING_RATIO.get(e.source, 1.15):
                heading = f"font {ratio:.2f}x body size", 1 if ratio >= 1.5 else 2
            elif is_bold:
                heading = "bold short line", 2
            elif is_caps_heading(text):
                heading = "all-caps short line", 2
            if heading and image_text:  # would have been a heading: kept as a paragraph, reason recorded
                e.attributes["heading_suppressed"] = HEADING_SUPPRESSED_IMAGE
                e.attributes["heading_suppressed_rule"] = heading[0]
            elif heading:
                return ElementType.HEADING, heading[0], {"heading_level": heading[1]}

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

    def analyze(self, extraction: DocumentExtraction) -> DocumentExtraction:
        body = self._body_sizes(extraction.elements)
        repeated = self._repeated_furniture(extraction)
        counts: dict[str, int] = defaultdict(int)
        page_count = len(extraction.pages)
        for page in extraction.pages:
            toc = self._toc_candidates(page.elements, page_count)
            for e in page.elements:
                if e.element_type == ElementType.TEXT_BLOCK:
                    etype, reason, extra = self.classify_block(e, page.height, body, repeated,
                                                               toc_entries=toc.get(e.element_id))
                    e.element_type = etype
                    e.attributes.update(extra)
                    e.attributes["layout_reason"] = reason
                counts[e.element_type.value] += 1
        logger.info("%s layout elements: %s", extraction.document_id, dict(counts))
        return extraction
