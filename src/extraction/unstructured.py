"""Unstructured extraction: text cleaning, section reconstruction, page-referenced paragraphs."""

from __future__ import annotations

import re
import unicodedata

from src.layout.analyzer import TOC_LABEL_ONLY_RE
from src.layout.structure import reading_sequence
from src.models.classification import Category, ClassificationResult
from src.models.elements import Element, ElementType, Figure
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
    figures: list[Figure] | None = None,
) -> UnstructuredOutput:
    """figures (S3, optional): page-level figure entities; listed in UnstructuredOutput.figures and, in Markdown /
    TXT, as a Figures section that groups each figure's text (moved there from the Figure text section)."""
    out = UnstructuredOutput(document_id=document_id, title=title)
    roles = {i: (f.figure_id, f.text_roles.get(i, "label")) for f in figures or [] for i in f.text_element_ids}
    if figures:
        from src.extraction.structured import figure_records  # local: keeps the module imports unchanged
        out.figures = [r.model_dump(mode="json") for r in figure_records(figures, elements)]
    current: Section | None = None
    toc_section: Section | None = None  # the section currently collecting table-of-contents entries
    # Reading order (attributes.reading_index; stored order for elements without it). IDs are unchanged.
    for e in reading_sequence(elements):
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
        if e.attributes.get("figure_text"):
            # Figure text (chart labels, tick numbers, rotated labels): kept with its ID and page, out of the reading
            # flow, and listed in its own section of the Markdown / TXT exports.
            entry = {
                "element_id": e.element_id, "page_number": e.page_number,
                "element_type": e.element_type.value, "text": clean_text(e.content), "figure_text": True,
                "figure_text_reason": e.attributes.get("figure_text_reason"),
            }
            if e.element_id in roles:  # S3: the figure this text belongs to, and its role there
                entry["figure_id"], entry["figure_role"] = roles[e.element_id]
            out.page_furniture.append(entry)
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
        for key in ("continues_from", "continued_by", "continuation_reason"):
            if e.attributes.get(key):
                para[key] = e.attributes[key]
        parts = _parts(e, para["text"])
        if parts:
            para["parts"] = parts
        current.paragraphs.append(para)
    out.special_elements = special_elements(elements)
    return out


SPECIAL_LABELS = ("FOOTNOTE", "METADATA", "SIGNATURE", "STAMP")


def special_elements(elements: list[Element]) -> list[dict]:
    """S4: elements labelled FOOTNOTE / METADATA / SIGNATURE / STAMP by the semantic pass, with their evidence."""
    out = []
    for e in reading_sequence(elements):
        label = e.attributes.get("semantic_label")
        if label not in SPECIAL_LABELS:
            continue
        entry = {"element_id": e.element_id, "page_number": e.page_number, "label": label,
                 "text": clean_text(e.content) if e.element_type != ElementType.IMAGE else None,
                 "reason": e.attributes.get("semantic_reason")}
        if label == "METADATA":
            entry["fields"] = e.attributes.get("metadata_fields") or {}
        elif label == "SIGNATURE" and e.attributes.get("signature"):
            sig = e.attributes["signature"]
            entry.update(region=sig.get("region"), ink=sig.get("ink"), signature_label=sig.get("label"))
        elif label == "SIGNATURE":  # the signature picture itself
            entry.update(region=e.coordinates.model_dump() if e.coordinates else None, ink="image")
        elif label == "STAMP":
            entry.update(region=e.attributes["stamp"].get("region"), evidence=e.attributes["stamp"].get("evidence"))
        out.append(entry)
    return out


def _parts(e: Element, text: str) -> list[dict] | None:
    """Paragraphs inside one element (attributes.paragraph_breaks / runin_heading): [{text, runin_heading?}]. None
    when there is nothing to split or the parts would not reproduce the element's text exactly."""
    breaks = e.attributes.get("paragraph_breaks") or []
    runins = {r["line"]: r["text"] for r in e.attributes.get("runin_heading") or []}
    if (not breaks and not runins) or e.element_type != ElementType.PARAGRAPH or e.attributes.get("toc_entries"):
        return None
    lines = e.content.split("\n")
    starts = [0] + sorted({b for b in breaks if 0 < b < len(lines)})
    parts = []
    for a, b in zip(starts, starts[1:] + [len(lines)]):
        t = clean_text("\n".join(lines[a:b]))
        if not t:
            continue
        part: dict = {"text": t}
        r = clean_text(runins[a]) if a in runins else ""
        if r and t.startswith(r) and len(t) > len(r):
            part["runin_heading"] = r
        parts.append(part)
    if " ".join(p["text"] for p in parts) != text:  # never lose, add or reorder text
        return None
    return parts


def _join(a: str, b: str) -> str:
    """Join a paragraph and its continuation, re-joining a hyphenated word break the same way clean_text does."""
    if _HYPHEN_BREAK.search(a[-2:] + "\n" + b[:1]) and b[:1].islower():
        return a[:-1] + b
    return f"{a} {b}"


def _pieces(p: dict, bold: bool) -> list[str]:
    if not p.get("parts"):
        return [p["text"]]
    out = []
    for part in p["parts"]:
        r = part.get("runin_heading")
        out.append(f"**{r}**{part['text'][len(r):]}" if bold and r and "*" not in r else part["text"])
    return out


def _chains(paragraphs: list[dict]) -> list[list[dict]]:
    """Consecutive paragraphs linked by continues_from / continued_by are rendered as one paragraph."""
    chains: list[list[dict]] = []
    for p in paragraphs:
        last = chains[-1][-1] if chains else None
        if (last is not None and last.get("continued_by") == p["element_id"]
                and p.get("continues_from") == last["element_id"]):
            chains[-1].append(p)
        else:
            chains.append([p])
    return chains


def _render_chain(chain: list[dict], bold: bool) -> str:
    pieces = _pieces(chain[0], bold)
    for p in chain[1:]:
        nxt = _pieces(p, bold)
        pieces[-1] = _join(pieces[-1], nxt[0])
        pieces += nxt[1:]
    return "\n\n".join(pieces)


def to_markdown(doc: UnstructuredOutput) -> str:
    parts: list[str] = [f"# {doc.title or doc.document_id}", "", f"<!-- document_id: {doc.document_id} -->", ""]
    for s in doc.sections:
        if s.heading and s.heading != doc.title:
            parts += [f"## {s.heading}", "", f"<!-- pages {s.page_start}-{s.page_end}; {s.heading_element_id} -->", ""]
        for chain in _chains(s.paragraphs):
            p = chain[0]
            if len(chain) > 1 or p.get("parts"):
                where = " → ".join(f"p.{c['page_number']} {c['element_id']}" for c in chain)
                parts += [_render_chain(chain, bold=True), f"<!-- {where} -->", ""]
                continue
            text = p["text"]
            if p.get("toc_entries"):
                text = "\n".join(f"- {ln}" for ln in _toc_lines(text))
            elif p["element_type"] == ElementType.LIST.value:
                text = "\n".join(ln if ln.lstrip().startswith(("-", "*")) else f"- {ln}" for ln in text.splitlines())
            origin = " · image text" if p.get("image_text") else ""
            parts += [text, f"<!-- p.{p['page_number']} {p['element_id']}{origin} -->", ""]
    if doc.figures:
        parts += [f"## {FIGURES_TITLE}", "", FIGURES_NOTE, ""]
        for fig in doc.figures:
            parts += [f"- {_figure_line(fig)} <!-- {fig['figure_id']}"
                      + (f" · caption {fig['caption_element_id']} ({fig['caption_position']})" if fig.get("caption")
                         else "") + " -->"]
            for f in _figure_members(doc, fig["figure_id"]):
                parts += [f"  - {f['text']} · {_role_name(f['figure_role'])} <!-- p.{f['page_number']} "
                          f"{f['element_id']} -->"]
        parts += [""]
    figure = _figure_text(doc)
    if figure:
        parts += [f"## {FIGURE_TEXT_TITLE}", "", FIGURE_TEXT_NOTE, ""]
        for f in figure:
            parts += [f"- {f['text']} <!-- p.{f['page_number']} {f['element_id']} -->"]
        parts += [""]
    if doc.unreliable_ocr:
        parts += [f"## {UNRELIABLE_TITLE}", "", UNRELIABLE_NOTE, ""]
        for u in doc.unreliable_ocr:
            fence = "`" * max(3, 1 + max((len(m) for m in re.findall(r"`+", u["text"])), default=0))
            parts += [f"<!-- p.{u['page_number']} {u['element_id']} · {_conf(u)} -->", f"{fence}text", u["text"],
                      fence, ""]
    return "\n".join(parts).rstrip() + "\n"


FIGURE_TEXT_TITLE = "Figure text"
FIGURE_TEXT_NOTE = ("Text drawn inside charts and diagrams (labels, tick numbers) or rotated labels. It is kept "
                    "out of the reading flow above and listed here with its page and element ID.")


def _figure_text(doc: UnstructuredOutput) -> list[dict]:
    """Figure text not listed under a figure of doc.figures (all of it when there are no figure entities)."""
    listed = {f["figure_id"] for f in doc.figures}
    return [f for f in doc.page_furniture if f.get("figure_text") and f.get("figure_id") not in listed]


FIGURES_TITLE = "Figures"
FIGURES_NOTE = ("Figure regions found on the pages, with their captions and the text drawn inside them (labels, tick "
                "values, legends). Captions also stay in the reading flow above.")


def _figure_members(doc: UnstructuredOutput, figure_id: str) -> list[dict]:
    return [f for f in doc.page_furniture if f.get("figure_text") and f.get("figure_id") == figure_id]


def _role_name(role: str) -> str:
    return role.replace("_", " ")


def _figure_line(fig: dict) -> str:
    kind = fig["kind"] + (f" ({fig['chart_type']})" if fig.get("chart_type") else "")
    caption = f": {clean_text(fig['caption'])}" if fig.get("caption") else " (no caption)"
    return f"p.{fig['page_number']} {kind}{caption}"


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
        for chain in _chains(s.paragraphs):
            pages = sorted({c["page_number"] for c in chain})
            where = f"p.{pages[0]}" if len(pages) == 1 else f"p.{pages[0]}-{pages[-1]}"
            parts += [f"{_render_chain(chain, bold=False)}  [{where}]", ""]
    if doc.figures:
        parts += [FIGURES_TITLE.upper(), FIGURES_NOTE, ""]
        for fig in doc.figures:
            parts += [f"  * {_figure_line(fig)}  [{fig['figure_id']}]"]
            parts += [f"      - {f['text']} ({_role_name(f['figure_role'])})  [p.{f['page_number']} · {f['element_id']}]"
                      for f in _figure_members(doc, fig["figure_id"])]
        parts += [""]
    figure = _figure_text(doc)
    if figure:
        parts += [FIGURE_TEXT_TITLE.upper(), FIGURE_TEXT_NOTE, ""]
        parts += [f"  - {f['text']}  [p.{f['page_number']} · {f['element_id']}]" for f in figure] + [""]
    if doc.unreliable_ocr:
        parts += [UNRELIABLE_TITLE.upper(), UNRELIABLE_NOTE, ""]
        for u in doc.unreliable_ocr:
            parts += [f"[p.{u['page_number']} · {u['element_id']} · {_conf(u)}]",
                      *(f"  | {ln}" for ln in u["text"].splitlines()), ""]
    return "\n".join(parts).rstrip() + "\n"
