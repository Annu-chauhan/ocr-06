"""Unstructured extraction: text cleaning, section reconstruction, page-referenced paragraphs."""

from __future__ import annotations

import re
import unicodedata

from src.layout.analyzer import TOC_LABEL_ONLY_RE
from src.models.classification import Category, ClassificationResult
from src.models.elements import Element, ElementType
from src.models.records import Section, UnstructuredOutput

_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
FURNITURE = {ElementType.HEADER, ElementType.FOOTER, ElementType.IMAGE}
# Table-of-contents entries are collected under a section with this heading. A document heading that already
# names the contents (e.g. "Table of Contents", "Contents") is reused instead of adding a second one.
TOC_SECTION_TITLE = "Table of Contents"
_TOC_HEADING = re.compile(r"^\W*(?:table\s+of\s+)?contents\W*$", re.I)


def clean_text(text: str, *, keep_lines: bool = False) -> str:
    """NFKC, remove soft hyphens/control chars, re-join hyphenated line breaks, normalise whitespace."""
    t = unicodedata.normalize("NFKC", text).replace("­", "")
    t = _CONTROL.sub("", t)
    t = _HYPHEN_BREAK.sub(lambda m: m.group(1) + m.group(2) if m.group(2).islower() else m.group(0), t)
    lines = [" ".join(ln.split()) for ln in t.splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines) if keep_lines else " ".join(lines)


def extract_unstructured(
    document_id: str,
    elements: list[Element],
    results: dict[str, ClassificationResult],
    title: str | None = None,
) -> UnstructuredOutput:
    out = UnstructuredOutput(document_id=document_id, title=title)
    current: Section | None = None
    toc_section: Section | None = None  # the section currently collecting table-of-contents entries
    for e in elements:
        r = results.get(e.element_id)
        if r is not None and e.attributes.get("ocr_unreliable"):
            out.unreliable_ocr.append({
                "element_id": e.element_id, "page_number": e.page_number, "element_type": e.element_type.value,
                "text": clean_text(e.content, keep_lines=True), "ocr_confidence": e.confidence,
                "category": r.category.value, "source": e.source.value,
                "coordinates": e.coordinates.model_dump() if e.coordinates else None, "needs_review": True,
            })
            continue
        if r is None or r.category != Category.UNSTRUCTURED:
            continue
        if e.element_type in FURNITURE:
            out.page_furniture.append({
                "element_id": e.element_id, "page_number": e.page_number,
                "element_type": e.element_type.value, "text": clean_text(e.content),
            })
            continue
        if e.element_type == ElementType.HEADING:
            heading = clean_text(e.content)
            if out.title is None and e.attributes.get("heading_level") == 1:
                out.title = heading
            current = Section(heading=heading, heading_element_id=e.element_id,
                              page_start=e.page_number, page_end=e.page_number)
            out.sections.append(current)
            toc_section = current if _TOC_HEADING.match(heading) else None
            continue
        if e.attributes.get("toc_entries") and current is not toc_section:
            toc_section = current = Section(heading=TOC_SECTION_TITLE, page_start=e.page_number,
                                            page_end=e.page_number)
            out.sections.append(current)
        if current is None:
            current = Section(heading=None, page_start=e.page_number, page_end=e.page_number)
            out.sections.append(current)
        current.page_end = max(current.page_end, e.page_number)
        para = {
            "text": clean_text(e.content, keep_lines=e.element_type == ElementType.LIST
                               or bool(e.attributes.get("toc_entries"))),
            "page_number": e.page_number,
            "element_id": e.element_id,
            "element_type": e.element_type.value,
            "needs_review": r.needs_review,
        }
        if e.attributes.get("image_text"):
            para["image_text"] = True  # OCR'd from an image region (figure, screenshot)
        if e.attributes.get("toc_entries"):
            para["toc_entries"] = [{k: v for k, v in t.items() if k != "page_value"} for t in e.attributes["toc_entries"]]
        current.paragraphs.append(para)
    return out


def to_markdown(doc: UnstructuredOutput) -> str:
    parts: list[str] = [f"# {doc.title or doc.document_id}", "", f"<!-- document_id: {doc.document_id} -->", ""]
    for s in doc.sections:
        if s.heading and s.heading != doc.title:
            parts += [f"## {s.heading}", "", f"<!-- pages {s.page_start}-{s.page_end}; {s.heading_element_id} -->", ""]
        for p in s.paragraphs:
            text = p["text"]
            if p.get("toc_entries"):
                text = "\n".join(f"- {ln}" for ln in _toc_lines(text))
            elif p["element_type"] == ElementType.LIST.value:
                text = "\n".join(ln if ln.lstrip().startswith(("-", "*")) else f"- {ln}" for ln in text.splitlines())
            origin = " · image text" if p.get("image_text") else ""
            parts += [text, f"<!-- p.{p['page_number']} {p['element_id']}{origin} -->", ""]
    if doc.unreliable_ocr:
        parts += [f"## {UNRELIABLE_TITLE}", "", UNRELIABLE_NOTE, ""]
        for u in doc.unreliable_ocr:
            fence = "`" * max(3, 1 + max((len(m) for m in re.findall(r"`+", u["text"])), default=0))
            parts += [f"<!-- p.{u['page_number']} {u['element_id']} · {_conf(u)} -->", f"{fence}text", u["text"],
                      fence, ""]
    return "\n".join(parts).rstrip() + "\n"


UNRELIABLE_TITLE = "Unreliable OCR (needs review)"
UNRELIABLE_NOTE = ("OCR confidence is too low to trust this text (for example handwriting or an illegible scan). "
                   "It is reproduced verbatim, kept out of the sections above, and listed for manual review.")


def _toc_lines(text: str) -> list[str]:
    """One line per TOC entry: a bare label line ("4.1") is joined to the entry line that follows it.
    Nothing is dropped: a trailing label line is kept as its own line."""
    out: list[str] = []
    label: str | None = None
    for ln in text.splitlines():
        if TOC_LABEL_ONLY_RE.match(ln):
            if label is not None:
                out.append(label)
            label = ln.strip()
            continue
        out.append(f"{label} {ln}" if label is not None else ln)
        label = None
    if label is not None:
        out.append(label)
    return out


def _conf(u: dict) -> str:
    c = u.get("ocr_confidence")
    return f"OCR confidence {c:.2f}" if c is not None else "OCR confidence n/a"


def to_text(doc: UnstructuredOutput) -> str:
    parts: list[str] = [doc.title or doc.document_id, ""]
    for s in doc.sections:
        if s.heading and s.heading != doc.title:
            parts += [s.heading.upper(), ""]
        for p in s.paragraphs:
            parts += [f"{p['text']}  [p.{p['page_number']}]", ""]
    if doc.unreliable_ocr:
        parts += [UNRELIABLE_TITLE.upper(), UNRELIABLE_NOTE, ""]
        for u in doc.unreliable_ocr:
            parts += [f"[p.{u['page_number']} · {u['element_id']} · {_conf(u)}]",
                      *(f"  | {ln}" for ln in u["text"].splitlines()), ""]
    return "\n".join(parts).rstrip() + "\n"
