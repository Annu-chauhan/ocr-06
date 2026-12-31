"""Semantic labels: a separate pass after layout analysis.

Writes only attributes.semantic_label and attributes.semantic_reason (plus attributes.semantic_lines for front-matter
blocks that mix authors, affiliations and e-mails). It never changes element_type, element IDs, coordinates or
content. The rule classifier reads the label (S2/F4) to decide clear cases without the LLM; the LLM prompt and the
cache key do not use it.

S9 adds attributes.math_spans (inline maths in running text) and attributes.equation_group (equation fragments that
touch each other), and labels short maths fragments next to an equation EQUATION (see assign_equation_groups).

Labels: TITLE, PAGE_TITLE, HEADING_1, HEADING_2, HEADING_3, AUTHOR, AFFILIATION, EMAIL, ABSTRACT, CAPTION, EQUATION,
PAGE_NUMBER, FIGURE_TEXT, (S4) FOOTNOTE, METADATA, SIGNATURE, STAMP, and otherwise the layout type (PARAGRAPH, LIST,
TABLE, KEY_VALUE, HEADER, FOOTER, IMAGE).
S4: SIGNATURE / STAMP come from parser evidence (src/parsing/marks.py: signature line + ink or label; coloured stamp
text with rotation / a same-colour frame / stamp wording). FOOTNOTE: a marker (1, *, †, ...) starting text that is
smaller than the body, in the bottom part of the page and last in its column (not repeated furniture, page numbers or
captions). METADATA (evaluation class DOCUMENT_METADATA): a short line near the top of the title page with a metadata
keyword (version, received, prepared by, document ID ...) and a value (version number, date, ID); the values found are
written to attributes.metadata_fields.
Rules are deterministic and use font size, position, page, numbering and text patterns. At most one TITLE per
document; large or bold text alone never makes a title. heading_level (set by layout) is left unchanged.
TITLE keeps its original meaning (the document title, DOCUMENT_TITLE in the evaluation taxonomy); PAGE_TITLE is the
backward-compatible extension for page- or slide-level titles (TITLE in the evaluation taxonomy).
"""

from __future__ import annotations

import math
import re
from collections import Counter

from src.models.elements import DocumentExtraction, Element, ElementType, PageExtraction
from src.parsing.marks import DATE_RE

SEMANTIC_LABELS = (
    "TITLE", "PAGE_TITLE", "HEADING_1", "HEADING_2", "HEADING_3", "PARAGRAPH", "AUTHOR", "AFFILIATION", "EMAIL", "ABSTRACT",
    "CAPTION", "TABLE", "LIST", "HEADER", "FOOTER", "PAGE_NUMBER", "EQUATION", "FIGURE_TEXT", "KEY_VALUE", "IMAGE",
    "FOOTNOTE", "METADATA", "SIGNATURE", "STAMP",
)

# Captions: "Figure 1:", "Fig. 2.", "Table 3 -", "Algorithm 1|"; the separator must be followed by a space or the
# end, so "Table 1 shows ..." and "Figure 3.2 shows ..." are not captions.
CAPTION_RE = re.compile(r"^\s*(?:figure|fig\.|table|tab\.|algorithm|listing|chart|exhibit|plate)\s*"
                        r"[A-Z]?\d+(?:[.\-]\d+)*[a-z]?\s*[:.|—–-](?:\s|$)", re.I)
PAGE_NUMBER_RE = re.compile(r"^\s*(?:page\s*)?[-–—]?\s*(?:\d{1,4}|[ivxlcdm]{1,7})\s*[-–—]?"
                            r"(?:\s*(?:of|/)\s*(?:\d{1,4}|[ivxlcdm]{1,7}))?\s*$", re.I)

TITLE_PAGE = 1
TITLE_MIN_RATIO = 1.25  # dominant font size >= this x body size (per extraction source)
TITLE_MAX_LINES = 3
TITLE_MAX_WORDS = 25
TITLE_TYPES = {ElementType.PARAGRAPH, ElementType.HEADING, ElementType.HEADER, ElementType.KEY_VALUE,
               ElementType.TEXT_BLOCK}

# Heading hierarchy: numbering first ("1", "1.1", "1.1.1", "I.", "A.", "A.1", "Appendix B"), otherwise the rank of
# the heading's font size among the document's heading sizes (per extraction source), capped at 3.
NUMBERED_RE = re.compile(r"^\s*(?:(?:chapter|section|part)\s+)?(\d{1,3}(?:\.\d{1,3})*)\.?\s+\S", re.I)
ROMAN_RE = re.compile(r"^\s*[IVXLC]{1,6}\.\s+\S")
LETTER_SUB_RE = re.compile(r"^\s*[A-Z]\.(\d{1,3}(?:\.\d{1,3})*)\.?\s+\S")
LETTER_DOT_RE = re.compile(r"^\s*[A-Z]\.\s+\S")
APPENDIX_RE = re.compile(r"^\s*appendix\s+[A-Z0-9]{1,3}\b", re.I)
HEADING_SIZE_STEP = 0.5  # font sizes are compared rounded to this step

# Page-level titles (PAGE_TITLE): on a page other than the document title's, the topmost content element when it is an
# unnumbered layout heading at >= TITLE_MIN_RATIO x body size. Kept only with document-level evidence, so section
# headings that happen to start a page stay headings:
# - slide deck: the page is landscape and >= PAGE_TITLE_LANDSCAPE_SHARE of the document's pages are landscape, or
# - repeated page titles: such a heading at the same font size (HEADING_SIZE_STEP) and position (PAGE_TITLE_Y_TOL_PT)
#   on >= 2 pages that make up >= PAGE_TITLE_MIN_PAGE_SHARE of the candidate pages (pages without the title).
PAGE_TITLE_LANDSCAPE_SHARE = 0.5
PAGE_TITLE_Y_TOL_PT = 24.0
PAGE_TITLE_MIN_PAGE_SHARE = 0.8

ABSTRACT_HEADING_RE = re.compile(r"^\W*abstract\W*$", re.I)
ABSTRACT_INLINE_RE = re.compile(r"^\W*abstract\b\s*[-—–:.]?\s*\S", re.I)
ABSTRACT_INLINE_MIN_WORDS = 8
ABSTRACT_MAX_PAGE = 2
ABSTRACT_SIZE_TOL = 0.5  # later abstract blocks keep the first abstract block's font size (pt), so footnotes stop it

# Front matter (page 1, below the TITLE, above the abstract / first numbered heading / first long body paragraph).
FRONT_MATTER_MAX_SPAN = 0.4  # at most this share of the page height below the title
FRONT_MATTER_TYPES = {ElementType.PARAGRAPH, ElementType.HEADING, ElementType.KEY_VALUE, ElementType.LIST,
                      ElementType.TEXT_BLOCK}
BODY_PARAGRAPH_MIN_WORDS = 30
EMAIL_RE = re.compile(r"(?:\{[^}]+\}|[\w.+-]+)@[\w-]+(?:\.[\w-]+)+")
EMAIL_LABEL_RE = re.compile(r"\b(?:e-?mail|contact|correspondence|corresponding(?:\s+author)?)\b\s*:?", re.I)
AFFILIATION_RE = re.compile(
    r"\b(?:universit(?:y|ies|ät|é|à)|universidad|universidade|institute|institut\w*|college|school|department|dept\."
    r"|faculty|laborator(?:y|ies)|labs?|centre|center|academy|hospital|clinic|inc\.?|ltd\.?|llc|gmbh|corporation"
    r"|corp\.?|company|foundation|ministry|polytechnic|politecnico|[ée]cole)(?=\W|$)", re.I)
NAME_PARTICLES = {"van", "von", "de", "der", "den", "da", "di", "du", "del", "della", "le", "la", "bin", "al", "el",
                  "dos", "das", "ter", "ten"}
AUTHOR_MARKS_RE = re.compile(r"[\d*†‡§¶∗#,;&()\[\]{}^]|(?<!\w)and(?!\w)")
NAME_TOKEN_RE = re.compile(r"^(?:[A-Z][\w'’\-]*\.?|[A-Z]\.)$")

# Equations: math fonts, or a high share of math symbols with a relation and few words (never a sentence).
EQUATION_TYPES = {ElementType.PARAGRAPH, ElementType.TEXT_BLOCK, ElementType.LIST, ElementType.KEY_VALUE}
EQUATION_MIN_MATH_FONT_SHARE = 0.5
EQUATION_MIN_SYMBOL_SHARE = 0.25
EQUATION_MAX_WORDS = 6
MATH_SYMBOLS = set("=+-−×÷*/^_<>≤≥≠≈≡∼∝∑∏∫∮√∞∂∇±∓∈∉∋⊂⊃⊆⊇∪∩∧∨¬→←↔⇒⇐⇔↦∀∃αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΥΦΨΩϵϑϕ‖|·∘′″")
RELATIONS = set("=≤≥≠≈≡∼∝<>∈∉⊂⊆→⇒⇔")
SENTENCE_RE = re.compile(r"[a-z]{2,}[.!?](?:\s|$)")

# S4 footnotes
FOOTNOTE_TYPES = {ElementType.PARAGRAPH, ElementType.TEXT_BLOCK, ElementType.LIST, ElementType.FOOTER}
FOOTNOTE_MIN_Y = 0.7  # top edge in the bottom 30% of the page
FOOTNOTE_MAX_SIZE_RATIO = 0.9  # smaller than the body text
FOOTNOTE_MIN_WORDS = 3
# marker, then the note text: "1 Code ...", "* Yield ...", "† ...", "(2) ...", "¹ ..." (not "1.", "1,204", "2026")
FOOTNOTE_MARKER_RE = re.compile(r"^\s*([*†‡§¶]{1,3}|\d{1,2}(?![\d.,:)/])|[¹²³⁴⁵⁶⁷⁸⁹⁰]{1,2}|\(\d{1,2}\))\s*[A-Z“\"'(]")
BODY_TYPES = {ElementType.PARAGRAPH, ElementType.TEXT_BLOCK, ElementType.LIST, ElementType.TABLE, ElementType.HEADING,
              ElementType.KEY_VALUE}
# S4 document metadata
METADATA_TYPES = {ElementType.PARAGRAPH, ElementType.TEXT_BLOCK}
METADATA_MAX_Y = 0.4  # top edge in the top 40% of the title page
METADATA_MAX_WORDS = 20
METADATA_MAX_LINES = 3
METADATA_KEY_RE = re.compile(
    r"\b(?:version|ver\.|rev(?:ision)?\b|release|received|accepted|revised|published|issued|effective|"
    r"(?:prepared|approved|reviewed|authored|written)\s+by|authors?|dated?|last\s+updated|updated|"
    r"doc(?:ument)?\s*(?:id|no\.?|number|ref(?:erence)?)|ref(?:erence)?\b|isbn|issn|doi)", re.I)
VERSION_RE = re.compile(r"\b(?:version|ver\.?|v|rev(?:ision)?\.?|release)\s*(\d+(?:\.\d+){0,3}[a-z]?)\b", re.I)
DOC_ID_RE = re.compile(r"\b(?:doc(?:ument)?\s*(?:id|no\.?|number|ref(?:erence)?)|ref(?:erence)?\.?(?:\s*no\.?)?|isbn|"
                       r"issn|doi)\s*[:#.]?\s*([A-Za-z0-9][A-Za-z0-9./_-]{3,})", re.I)
DATED_RE = re.compile(r"\b(received|accepted|revised|published|issued|effective|updated|dated?)\b\s*(?:on\s*)?:?\s*$",
                      re.I)
BY_RE = re.compile(r"\b(prepared|approved|reviewed|authored|written)\s+by\s+([^,;|·]+)", re.I)

TYPE_LABELS = {
    ElementType.PARAGRAPH: "PARAGRAPH", ElementType.TEXT_BLOCK: "PARAGRAPH", ElementType.LIST: "LIST",
    ElementType.TABLE: "TABLE", ElementType.KEY_VALUE: "KEY_VALUE", ElementType.HEADER: "HEADER",
    ElementType.FOOTER: "FOOTER", ElementType.IMAGE: "IMAGE", ElementType.HEADING: "HEADING_1",
}


def _lines(e: Element) -> list[str]:
    return [ln for ln in (e.attributes.get("lines") or e.content.splitlines()) if ln.strip()]


def _ratio(e: Element, body: dict) -> float | None:
    fs, b = e.attributes.get("font_size"), body.get(e.source)
    return float(fs) / b if fs and b else None


def _size_key(e: Element) -> float | None:
    fs = e.attributes.get("font_size")
    return round(float(fs) / HEADING_SIZE_STEP) * HEADING_SIZE_STEP if fs else None


def _x_overlap(a: Element, b: Element) -> bool:
    ca, cb = a.coordinates, b.coordinates
    return bool(ca and cb and min(ca.x1, cb.x1) > max(ca.x0, cb.x0))


def _letters_share(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    return sum(c.isalpha() for c in chars) / len(chars) if chars else 0.0


def _is_furniture(e: Element) -> bool:
    return e.element_type in (ElementType.HEADER, ElementType.FOOTER)


def find_title(extraction: DocumentExtraction, body: dict) -> tuple[Element, float] | None:
    page = next((p for p in extraction.pages if p.page_number == TITLE_PAGE), None)
    if page is None:
        return None
    best: tuple[tuple, Element, float] | None = None
    for e in page.elements:
        if e.element_type not in TITLE_TYPES or e.attributes.get("figure_text") or not e.coordinates:
            continue
        if _is_furniture(e) and e.attributes.get("layout_reason") == "repeated across pages":
            continue  # running header repeated on every page
        text = e.content.strip()
        ratio = _ratio(e, body)
        if (ratio is None or ratio < TITLE_MIN_RATIO or len(_lines(e)) > TITLE_MAX_LINES
                or len(text.split()) > TITLE_MAX_WORDS or _letters_share(text) < 0.5 or PAGE_NUMBER_RE.match(text)):
            continue
        key = (_size_key(e) or 0.0, -e.coordinates.y0)  # largest, then highest on the page
        if best is None or key > best[0]:
            best = (key, e, ratio)
    return (best[1], best[2]) if best else None


def _numbered(text: str) -> bool:
    return bool(NUMBERED_RE.match(text) or ROMAN_RE.match(text) or APPENDIX_RE.match(text)
                or LETTER_SUB_RE.match(text) or LETTER_DOT_RE.match(text))


def find_page_titles(extraction: DocumentExtraction, body: dict, title: Element | None) -> dict[str, str]:
    """PAGE_TITLE element ids -> reason (see the PAGE_TITLE_* constants)."""
    candidates: dict[int, Element] = {}
    for page in extraction.pages:
        if title is not None and page.page_number == title.page_number:
            continue
        content = [e for e in page.elements if e.coordinates and not _is_furniture(e)
                   and e.element_type != ElementType.IMAGE and not e.attributes.get("figure_text")]
        if not content:
            continue
        top = min(content, key=lambda e: (e.coordinates.y0, e.coordinates.x0))
        ratio = _ratio(top, body)
        if (top.element_type == ElementType.HEADING and ratio is not None and ratio >= TITLE_MIN_RATIO
                and not _numbered(top.content.strip())):
            candidates[page.page_number] = top
    if not candidates:
        return {}
    pages = {p.page_number: p for p in extraction.pages}
    landscape_doc = sum(p.width > p.height for p in extraction.pages) / len(extraction.pages) \
        >= PAGE_TITLE_LANDSCAPE_SHARE
    eligible = len(extraction.pages) - (1 if title is not None else 0)
    out: dict[str, str] = {}
    for number, e in candidates.items():
        page = pages[number]
        peers = [o for n, o in candidates.items() if n != number and _size_key(o) == _size_key(e)
                 and abs(o.coordinates.y0 - e.coordinates.y0) <= PAGE_TITLE_Y_TOL_PT]
        if landscape_doc and page.width > page.height:
            out[e.element_id] = "topmost large heading on a landscape (slide) page"
        elif peers and (len(peers) + 1) / max(eligible, 1) >= PAGE_TITLE_MIN_PAGE_SHARE:
            out[e.element_id] = f"topmost large heading at the same size and position on {len(peers) + 1} pages"
    return out


def heading_levels(elements: list[Element], exclude: set[str]) -> dict[str, tuple[int, str]]:
    headings = [e for e in elements if e.element_type == ElementType.HEADING and e.element_id not in exclude]
    sizes: dict[object, list[float]] = {}
    for e in headings:
        k = _size_key(e)
        if k is not None:
            sizes.setdefault(e.source, []).append(k)
    ranks = {src: sorted(set(v), reverse=True) for src, v in sizes.items()}
    out: dict[str, tuple[int, str]] = {}
    for e in headings:
        text = e.content.strip()
        if m := NUMBERED_RE.match(text):
            depth = m.group(1).count(".") + 1
            out[e.element_id] = (min(depth, 3), f"numbering {m.group(1)}")
        elif APPENDIX_RE.match(text) or ROMAN_RE.match(text):
            out[e.element_id] = (1, "appendix/roman numbering")
        elif m := LETTER_SUB_RE.match(text):
            out[e.element_id] = (min(m.group(1).count(".") + 2, 3), "letter.number numbering")
        elif LETTER_DOT_RE.match(text):
            out[e.element_id] = (2, "letter numbering")
        elif (k := _size_key(e)) is not None:
            tiers = ranks[e.source]
            rank = tiers.index(k) + 1
            out[e.element_id] = (min(rank, 3), f"font size rank {rank} of {len(tiers)} among headings")
        else:
            out[e.element_id] = (3, "heading without font size")
    return out


def _abstract_ids(extraction: DocumentExtraction) -> tuple[set[str], list[float]]:
    """ABSTRACT elements, and per page 1 the y positions where the abstract starts (front-matter boundary)."""
    ids: set[str] = set()
    starts: list[float] = []
    for page in extraction.pages:
        if page.page_number > ABSTRACT_MAX_PAGE:
            break
        elements = [e for e in page.elements if e.coordinates]
        for e in elements:
            text = e.content.strip()
            if ABSTRACT_INLINE_RE.match(text) and len(text.split()) >= ABSTRACT_INLINE_MIN_WORDS \
                    and not e.attributes.get("figure_text"):
                ids.add(e.element_id)
                if page.page_number == 1:
                    starts.append(e.coordinates.y0)
            elif ABSTRACT_HEADING_RE.match(text):
                if page.page_number == 1:
                    starts.append(e.coordinates.y0)
                ids |= _abstract_body(e, elements)
    return ids, starts


def _abstract_body(heading: Element, elements: list[Element]) -> set[str]:
    """Blocks below an "Abstract" heading, in its column, until the next heading or caption (F3).
    The column is the heading's x-range widened by the first text block below it: a centred "Abstract" heading is
    narrower than the column, so a left-aligned "1 Introduction" heading below it would not overlap the heading
    itself. Later blocks must keep the first block's font size (ABSTRACT_SIZE_TOL), so a footnote never joins."""
    h = heading.coordinates
    below = sorted((o for o in elements if o is not heading and o.coordinates.y0 >= h.y1 - 2
                    and not o.attributes.get("figure_text")), key=lambda o: o.coordinates.y0)
    text_types = (ElementType.PARAGRAPH, ElementType.TEXT_BLOCK, ElementType.LIST)
    first = None
    for o in below:  # first text block under the heading itself (a heading or caption first: no abstract body)
        if not _x_overlap(o, heading):
            continue
        if o.element_type == ElementType.HEADING or CAPTION_RE.match(o.content):
            return set()
        if o.element_type in text_types:
            first = o
            break
    if first is None:
        return set()
    x0, x1 = min(h.x0, first.coordinates.x0), max(h.x1, first.coordinates.x1)
    first_fs = first.attributes.get("font_size")
    ids: set[str] = set()
    for o in below:
        c = o.coordinates
        if min(c.x1, x1) <= max(c.x0, x0):
            continue  # other column
        if o.element_type == ElementType.HEADING or CAPTION_RE.match(o.content):
            break
        if o.element_type not in text_types:
            continue
        fs = o.attributes.get("font_size")
        if o is not first and fs and first_fs and abs(float(fs) - float(first_fs)) > ABSTRACT_SIZE_TOL:
            break
        ids.add(o.element_id)
    return ids


def _is_author_line(line: str) -> bool:
    if ":" in line or EMAIL_RE.search(line) or AFFILIATION_RE.search(line):
        return False
    tokens = AUTHOR_MARKS_RE.sub(" ", line).split()
    if not 2 <= len(tokens) <= 24 or any(len(t) > 20 for t in tokens):
        return False
    names = [t for t in tokens if t.lower() not in NAME_PARTICLES]
    return bool(names) and all(NAME_TOKEN_RE.match(t) for t in names)


def line_label(line: str) -> str | None:
    if EMAIL_RE.search(line):
        return "EMAIL"
    if AFFILIATION_RE.search(line):
        return "AFFILIATION"
    if _is_author_line(line):
        return "AUTHOR"
    return None


def _email_only(text: str) -> bool:
    if not EMAIL_RE.search(text):
        return False
    rest = EMAIL_LABEL_RE.sub(" ", EMAIL_RE.sub(" ", text))
    return len(re.findall(r"\w+", rest)) <= 1


def _front_matter(extraction: DocumentExtraction, title: Element | None,
                  abstract_starts: list[float]) -> dict[str, tuple[str, list[str | None]]]:
    if title is None or not title.coordinates:
        return {}
    page = next(p for p in extraction.pages if p.page_number == title.page_number)
    top = title.coordinates.y1 - 1
    bottom = min([y for y in abstract_starts if y > top] + [top + FRONT_MATTER_MAX_SPAN * page.height])
    for e in page.elements:  # first numbered heading or long body paragraph below the title ends the front matter
        c = e.coordinates
        if not c or c.y0 <= top or c.y0 >= bottom:
            continue
        text = e.content.strip()
        if (e.element_type == ElementType.HEADING and (NUMBERED_RE.match(text) or ROMAN_RE.match(text))) or (
                len(text.split()) >= BODY_PARAGRAPH_MIN_WORDS and SENTENCE_RE.search(text)):
            bottom = c.y0
    out: dict[str, tuple[str, list[str | None]]] = {}
    for e in page.elements:
        c = e.coordinates
        if (not c or e is title or c.y0 <= top or c.y0 >= bottom or e.element_type not in FRONT_MATTER_TYPES
                or e.attributes.get("figure_text")):
            continue
        labels = [line_label(ln) for ln in _lines(e)]
        found = [lb for lb in labels if lb]
        if not found or len(found) < math.ceil(len(labels) / 2):
            continue
        label = "AUTHOR" if "AUTHOR" in found else "AFFILIATION" if "AFFILIATION" in found else "EMAIL"
        out[e.element_id] = (label, labels)
    return out


# S9: two more equation forms. A function mapping ("f : X → Y"). A display equation followed by a short qualifier in
# the same block ("T = k + |q|," / "with k ≪ m possible in practice."): the first line(s) are maths by the symbol rule
# and the rest is <= QUALIFIER_MAX_WORDS words starting with where / with / for / when / if / and / since / so / as.
MAPPING_RE = re.compile(r"^\s*[A-Za-zα-ωΑ-Ω][\w′']{0,2}\s*:\s*[^\s:]+(?:\s*×\s*[^\s:]+)*\s*(?:→|↦|⟶|⟼|->)\s*\S+\s*$")
QUALIFIER_RE = re.compile(r"^\s*(?:where|with|for|when|if|and|since|so|as)\b", re.I)
QUALIFIER_MAX_WORDS = 10
QUALIFIER_MAX_LINES = 2
# A trailing equation number "(3)" is ignored when measuring; a short relation with sub/superscripts (math_text from the
# parser) or with an equation number is an equation even when symbols are a small share of it ("E = mc2 (3)").
EQUATION_NUMBER_RE = re.compile(r"\s*\(\d{1,3}[a-z]?\)\s*$")


def _symbol_maths(text: str) -> bool:
    """A short text without sentences whose characters are mostly maths symbols, with a relation."""
    chars = [c for c in text if not c.isspace()]
    words = re.findall(r"[A-Za-z]{3,}", text)
    if len(chars) < 3 or len(words) > EQUATION_MAX_WORDS or SENTENCE_RE.search(text):
        return False
    return (sum(c in MATH_SYMBOLS for c in chars) / len(chars) >= EQUATION_MIN_SYMBOL_SHARE
            and any(c in RELATIONS for c in chars))


def equation_reason(e: Element) -> str | None:
    if e.element_type not in EQUATION_TYPES:
        return None
    share = e.attributes.get("math_font_share") or 0.0
    if share >= EQUATION_MIN_MATH_FONT_SHARE:
        return f"math font {share:.0%} of characters"
    text = e.content.strip()
    base = EQUATION_NUMBER_RE.sub("", text).strip()
    numbered = base != text
    chars = [c for c in base if not c.isspace()]
    words = re.findall(r"[A-Za-z]{3,}", base)
    if len(chars) >= 3 and len(words) <= EQUATION_MAX_WORDS and not SENTENCE_RE.search(base):
        symbols = sum(c in MATH_SYMBOLS for c in chars) / len(chars)
        relation = any(c in RELATIONS for c in chars)
        if symbols >= EQUATION_MIN_SYMBOL_SHARE and relation:
            return f"math symbols {symbols:.0%} of characters with a relation" + (" and a number" if numbered else "")
        scripts = "_{" in (e.attributes.get("math_text") or "") or "^{" in (e.attributes.get("math_text") or "")
        if relation and scripts:
            return "relation with sub/superscripts"
        if relation and numbered:
            return "relation with an equation number"
    if len(text.splitlines()) == 1 and MAPPING_RE.match(text):
        return "function mapping (name : domain → codomain)"
    lines = [ln.strip() for ln in _lines(e) if ln.strip()]
    for k in range(1, len(lines)):
        rest = " ".join(lines[k:])
        if (len(lines) - k <= QUALIFIER_MAX_LINES and QUALIFIER_RE.match(rest)
                and len(rest.split()) <= QUALIFIER_MAX_WORDS and all(_symbol_maths(ln) for ln in lines[:k])):
            return f"display equation ({k} line(s)) followed by a short qualifier"
    return None


def footnote_reason(e: Element, page: PageExtraction, body: dict) -> str | None:
    """Why e is a footnote, or None (see the module docstring)."""
    c = e.coordinates
    if (not c or e.element_type not in FOOTNOTE_TYPES or c.y0 < FOOTNOTE_MIN_Y * page.height
            or e.attributes.get("layout_reason") == "repeated across pages" or e.attributes.get("figure_text")):
        return None
    lines = _lines(e)
    text = lines[0] if lines else ""
    m = FOOTNOTE_MARKER_RE.match(text)
    if not m or len(e.content.split()) < FOOTNOTE_MIN_WORDS or PAGE_NUMBER_RE.match(text) or CAPTION_RE.match(text):
        return None
    ratio = _ratio(e, body)
    if ratio is None or ratio > FOOTNOTE_MAX_SIZE_RATIO:
        return None
    for o in page.elements:  # body-sized content below it in the same column: not at the foot of the page
        oc = o.coordinates
        if (o is not e and oc and oc.y0 > c.y1 - 1 and o.element_type in BODY_TYPES and _x_overlap(o, e)
                and (_ratio(o, body) or 1.0) > FOOTNOTE_MAX_SIZE_RATIO):
            return None
    return f"footnote marker {m.group(1)!r}, {ratio:.2f}x body size, foot of the page"


def metadata_fields(text: str) -> dict[str, object]:
    """Metadata values in a line: version, document_id, dates (each with its role when stated), people by role."""
    fields: dict[str, object] = {}
    if v := VERSION_RE.search(text):
        fields["version"] = v.group(1)
    for m in DOC_ID_RE.finditer(text):
        if any(ch.isdigit() for ch in m.group(1)):
            fields["document_id"] = m.group(1).rstrip(".")
            break
    dates = []
    for m in DATE_RE.finditer(text):
        role = DATED_RE.search(text[max(0, m.start() - 24):m.start()])
        dates.append({"date": m.group(0), "role": role.group(1).lower() if role else None})
    if dates:
        fields["dates"] = dates
    for m in BY_RE.finditer(text):
        fields[f"{m.group(1).lower()}_by"] = m.group(2).strip()
    return fields


def metadata_reason(e: Element, page: PageExtraction, title: Element | None) -> tuple[str, dict] | None:
    c = e.coordinates
    title_page = title.page_number if title is not None else 1
    if (not c or e.element_type not in METADATA_TYPES or e.page_number != title_page
            or c.y0 > METADATA_MAX_Y * page.height or e.attributes.get("figure_text")):
        return None
    text = " ".join(_lines(e))
    if len(text.split()) > METADATA_MAX_WORDS or len(_lines(e)) > METADATA_MAX_LINES or not METADATA_KEY_RE.search(text):
        return None
    fields = metadata_fields(text)
    if not ({"version", "document_id", "dates"} & set(fields)):
        return None
    return f"metadata keyword with {', '.join(sorted(k for k in fields if k in ('version', 'document_id', 'dates')))}", fields


def assign_semantic_labels(extraction: DocumentExtraction, body: dict) -> Counter:
    """Set attributes.semantic_label / semantic_reason on every element. Returns label counts."""
    found = find_title(extraction, body)
    title, title_ratio = found if found else (None, None)
    page_titles = find_page_titles(extraction, body, title)
    exclude = ({title.element_id} if title else set()) | set(page_titles)
    # S4: stamp and signature text is not a heading (large stamp wording would otherwise take the top heading rank)
    exclude |= {e.element_id for e in extraction.elements if e.attributes.get("stamp") or e.attributes.get("signature")}
    levels = heading_levels(extraction.elements, exclude)
    abstract, abstract_starts = _abstract_ids(extraction)
    front = _front_matter(extraction, title, abstract_starts)
    counts: Counter = Counter()
    pages = {p.page_number: p for p in extraction.pages}
    for e in extraction.elements:
        text = e.content.strip()
        lines: list[str | None] | None = None
        page = pages.get(e.page_number)
        e.attributes.pop("metadata_fields", None)
        e.attributes.pop("math_spans", None)
        if e.attributes.get("stamp"):
            label, reason = "STAMP", "stamp: " + ", ".join(e.attributes["stamp"].get("evidence", []))
        elif e.attributes.get("signature"):
            label, reason = "SIGNATURE", "signature block: " + ", ".join(e.attributes["signature"].get("reasons", []))
        elif e.element_type == ElementType.IMAGE and e.attributes.get("signature_ink"):
            label, reason = "SIGNATURE", "signature image above a signature line"
        elif e.attributes.get("figure_text"):
            label, reason = "FIGURE_TEXT", f"figure text: {e.attributes.get('figure_text_reason', 'layout')}"
        elif e.element_type in (ElementType.TABLE, ElementType.IMAGE):
            label, reason = TYPE_LABELS[e.element_type], "from layout type"
        elif title is not None and e is title:
            label, reason = "TITLE", f"largest text on page {TITLE_PAGE} ({title_ratio:.2f}x body size)"
        elif e.element_id in page_titles:
            label, reason = "PAGE_TITLE", page_titles[e.element_id]
        elif _is_furniture(e) and PAGE_NUMBER_RE.match(text):
            label, reason = "PAGE_NUMBER", "page-number pattern in a header/footer"
        elif page is not None and (reason := footnote_reason(e, page, body)):
            label = "FOOTNOTE"
        elif _is_furniture(e):
            label, reason = TYPE_LABELS[e.element_type], "from layout type"
        elif CAPTION_RE.match(text):
            label, reason = "CAPTION", "caption pattern (Figure/Table N)"
        elif reason := equation_reason(e):
            label = "EQUATION"
        elif e.element_id in front:
            label, lines = front[e.element_id]
            reason = "front matter below the title"
        elif e.element_id in abstract:
            label, reason = "ABSTRACT", "abstract text (Abstract heading or prefix)"
        elif page is not None and (meta := metadata_reason(e, page, title)):
            label, reason = "METADATA", meta[0]
            e.attributes["metadata_fields"] = meta[1]
        elif e.element_id in levels:
            level, why = levels[e.element_id]
            label, reason = f"HEADING_{level}", why
        elif _email_only(text):
            label, reason = "EMAIL", "e-mail address only"
        else:
            label, reason = TYPE_LABELS.get(e.element_type, "PARAGRAPH"), "from layout type"
        e.attributes["semantic_label"] = label
        e.attributes["semantic_reason"] = reason
        if lines is not None:
            e.attributes["semantic_lines"] = lines
        counts[label] += 1
    for page in extraction.pages:  # S9: equation fragments / groups, then inline maths in running text
        found = assign_equation_groups(page)
        counts["PARAGRAPH"] -= found["fragments"]
        counts["EQUATION"] += found["fragments"]
        counts["equation_groups"] += found["groups"]
    for e in extraction.elements:
        if (e.attributes.get("semantic_label") in INLINE_MATH_LABELS
                and e.element_type in (ElementType.PARAGRAPH, ElementType.LIST, ElementType.TEXT_BLOCK)):
            spans = inline_math_spans(e.content)
            if spans:
                e.attributes["math_spans"] = spans
                counts["math_spans"] += len(spans)
    return counts

# --- S9: equation fragments and groups, inline maths ---------------------------------------------------------------
# A stacked fraction or limits are often extracted as separate blocks (numerator, main line, denominator). A short
# block (<= EQ_FRAGMENT_MAX_WORDS words, <= EQ_FRAGMENT_MAX_CHARS characters, no sentence) labelled PARAGRAPH with
# maths evidence (scripts, a math font, a maths symbol, or a single symbol of <= 2 characters) directly above or below
# an equation (vertical gap <= EQ_GROUP_GAP_EM x font size, overlapping horizontally) is labelled EQUATION too.
# Equations touching each other that way get one attributes.equation_group (the element_id of the first one in the
# stored order); single equations get none. Elements are never merged: IDs, content and coordinates are unchanged.
EQ_GROUP_GAP_EM = 1.0
EQ_FRAGMENT_MAX_WORDS = 3
EQ_FRAGMENT_MAX_CHARS = 24
FRAGMENT_MATH_CHARS = RELATIONS | set("+±×÷√∑∏∫∞∂∇|αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΥΦΨΩϵϑϕ≪≫≈")


def _touching(a: Element, b: Element) -> bool:
    ca, cb = a.coordinates, b.coordinates
    if not ca or not cb or min(ca.x1, cb.x1) <= max(ca.x0, cb.x0):
        return False
    size = max(float(a.attributes.get("font_size") or 10), float(b.attributes.get("font_size") or 10))
    gap = max(ca.y0, cb.y0) - min(ca.y1, cb.y1)  # negative when they overlap vertically
    return gap <= EQ_GROUP_GAP_EM * size


def _fragment(e: Element) -> bool:
    a, text = e.attributes, e.content.strip()
    if (a.get("semantic_label") != "PARAGRAPH" or e.element_type not in (ElementType.PARAGRAPH, ElementType.TEXT_BLOCK)
            or not e.coordinates or a.get("figure_text") or len(text) > EQ_FRAGMENT_MAX_CHARS
            or len(text.split()) > EQ_FRAGMENT_MAX_WORDS or SENTENCE_RE.search(text)):
        return False
    return bool(a.get("math_text") or (a.get("math_font_share") or 0) > 0
                or any(c in FRAGMENT_MATH_CHARS for c in text) or len(text.replace(" ", "")) <= 2)


def assign_equation_groups(page: PageExtraction) -> Counter:
    counts: Counter = Counter()
    for e in page.elements:
        e.attributes.pop("equation_group", None)
    eqs = [e for e in page.elements if e.attributes.get("semantic_label") == "EQUATION" and e.coordinates]
    grown = True
    while grown:  # a fragment next to an equation (or next to a fragment already added) belongs to it
        grown = False
        for e in page.elements:
            if e not in eqs and _fragment(e):
                near = next((q for q in eqs if _touching(e, q)), None)
                if near is not None:
                    e.attributes["semantic_label"] = "EQUATION"
                    e.attributes["semantic_reason"] = f"equation fragment next to {near.element_id}"
                    eqs.append(e)
                    counts["fragments"] += 1
                    grown = True
    parent = {id(e): e for e in eqs}

    def root(e: Element) -> Element:
        while parent[id(e)] is not e:
            e = parent[id(e)]
        return e

    for i, a in enumerate(eqs):
        for b in eqs[i + 1:]:
            if _touching(a, b):
                parent[id(root(b))] = root(a)
    position = {id(e): k for k, e in enumerate(page.elements)}
    groups: dict[int, list[Element]] = {}
    for e in eqs:
        groups.setdefault(id(root(e)), []).append(e)
    for members in groups.values():
        if len(members) > 1:
            gid = min(members, key=lambda m: position[id(m)]).element_id
            for m in members:
                m.attributes["equation_group"] = gid
            counts["groups"] += 1
    return counts


# Inline maths in running text: a run of operands (a single Latin / Greek letter, optionally with digits or primes;
# a number; |x|) joined by operators, with a letter operand or a relation; or a lone |x|. Ranges ("2024-2025",
# "10-12"), percentages, section numbers and e-mail addresses are not operands. attributes.math_spans =
# [{start, end, text}] (character offsets in content); the label and the content are unchanged.
INLINE_MATH_LABELS = {"PARAGRAPH", "ABSTRACT", "LIST", "FOOTNOTE", "CAPTION"}
_OPERAND_RE = re.compile(r"^(?:[A-Za-zα-ωΑ-Ωϵϑϕ](?:\d{1,2}|[′']{1,2})?|\d+(?:[.,]\d+)?|\|[^|\s]{1,12}\|)$")
_OPERATORS = set("+−×÷·/*=≈≃≅≡≠<>≤≥≪≫∈∉⊂⊆⊃⊇∼∝±→↦⇒⇔-")
_INLINE_RELATIONS = set("=≈≃≅≡≠<>≤≥≪≫∈∉⊂⊆⊃⊇∼∝→↦⇒⇔")
_LEAD, _TRAIL = "([", ",.;:)]"


def inline_math_spans(text: str) -> list[dict[str, object]]:
    toks = []
    for m in re.finditer(r"\S+", text):
        raw, start, end = m.group(0), m.start(), m.end()
        core = raw.lstrip(_LEAD)
        start += len(raw) - len(core)
        stripped = core.rstrip(_TRAIL)
        end -= len(core) - len(stripped)
        kind = ("op" if len(stripped) == 1 and stripped in _OPERATORS
                else "arg" if stripped and _OPERAND_RE.match(stripped) else None)
        toks.append((kind, start, end, stripped))
    spans: list[dict[str, object]] = []
    i = 0
    while i < len(toks):
        if toks[i][0] != "arg":
            i += 1
            continue
        j = i
        while j + 2 < len(toks) and toks[j + 1][0] == "op" and toks[j + 2][0] == "arg":
            j += 2
        run = toks[i:j + 1]
        ops = [t[3] for t in run if t[0] == "op"]
        args = [t[3] for t in run if t[0] == "arg"]
        letters = any(a[0].isalpha() or a.startswith("|") for a in args)
        hyphen_ok = all(run[k - 1][3][0].isalpha() and run[k + 1][3][0].isalpha()
                        for k in range(1, len(run), 2) if run[k][3] == "-")
        if ops and hyphen_ok and (letters or any(o in _INLINE_RELATIONS for o in ops)):
            spans.append({"start": run[0][1], "end": run[-1][2], "text": text[run[0][1]:run[-1][2]]})
        elif not ops and args[0].startswith("|"):
            spans.append({"start": run[0][1], "end": run[0][2], "text": args[0]})
        i = j + 1
    return spans

