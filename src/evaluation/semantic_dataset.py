"""Manually labelled semantic ground truth on synthetic PDFs (testing only).

Every label is written by hand next to the drawing instruction that produces the text or region, so the labels never
come from pipeline output. Text items are matched to extracted elements by token overlap; region items (charts,
images, tables) by box overlap. See src/evaluation/semantic_benchmark.py.

Classes follow the approved taxonomy: DOCUMENT_TITLE (main title of the document), TITLE (page / slide title on
later pages), HEADING (major section), SUBHEADING (nested section) and the element classes below. ABSTRACT and
FIGURE_TEXT are existing semantic labels kept as their own classes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import pymupdf

# v2 (S3) = the v1 documents with identical drawings and labels, plus caption links on region items, roles on figure
# text items, and two figure-focused documents (figures.pdf, raster.pdf). v1 results stay comparable on the v1 items.
# v3 (S4) = v2 unchanged plus special.pdf / special_scanned.pdf: footnotes, metadata lines, signature blocks (vector
# ink, a signature picture, a typed "Signed ____" line), stamps (framed, round + rotated), and look-alikes that must
# keep their class (dates in key-values and body text, a numbered body paragraph at the page foot, a bare rule under a
# heading, a coloured callout box, a coloured link, a coloured heading, a logo).
# v4 (S5) = v3 unchanged plus expected cells on every TABLE region and tables.pdf: a rule-only (booktabs) table, a
# borderless table, a rule-only table with an empty cell, a grid table, and text that must not become a table
# (two-column running text, an aligned key-value block, a bulleted list with aligned values).
# v5 (S9) = v4 unchanged plus reading structure and mathematics: twocol.pdf (two-column paper whose author block
# crosses the gutter; paragraph continuation across a column and a page; a full-width paragraph between column bands;
# look-alikes that must not be joined), threecol.pdf (three author blocks side by side over a three-column body),
# equations.pdf (display equations with sub/superscripts, a stacked fraction drawn as fragments, an equation number,
# a "f : X -> Y" line that must not become KEY_VALUE, inline maths, maths-free paragraphs with digits / % / ranges)
# and mixed.pdf (digital text plus a raster figure whose text needs OCR). New optional labels: the expected reading
# order (documents with ordered=True list their items in reading order), the column count per page, continuation
# links, equation groups, the expected math_text and the expected inline maths of a paragraph.
DATASET_VERSION = "sem-gt-v5"

CLASSES = (
    "DOCUMENT_TITLE", "TITLE", "HEADING", "SUBHEADING", "PARAGRAPH", "ABSTRACT", "FIGURE", "CHART", "IMAGE",
    "CAPTION", "TABLE", "EQUATION", "HEADER", "FOOTER", "LIST", "KEY_VALUE", "DOCUMENT_METADATA", "PAGE_NUMBER",
    "FOOTNOTE", "SIGNATURE", "STAMP", "FIGURE_TEXT",
)
REGION_CLASSES = {"FIGURE", "CHART", "IMAGE", "TABLE"}
STRUCTURED_CLASSES = {"TABLE", "KEY_VALUE"}  # expected STRUCTURED category; every other class is UNSTRUCTURED

A4 = (595.0, 842.0)
SLIDE = (842.0, 595.0)


@dataclass
class GTItem:
    page: int
    cls: str
    text: str | None = None  # text items: the exact text drawn
    bbox: tuple[float, float, float, float] | None = None  # region items
    scenario: str = ""  # what the item tests (shown in error reports)
    caption: str | None = None  # region items (v2): the exact text of the caption that belongs to the region
    role: str | None = None  # FIGURE_TEXT items (v2): tick_label, category_label, legend, axis_title, box_label
    cells: list[list[str | None]] | None = None  # TABLE regions (v4): expected cell text, header row first
    continues: str | None = None  # v5: text of the item this item continues (paragraph split by a column / page)
    group: str | None = None  # v5: equation fragments drawn as one expression share a group name
    math_text: str | None = None  # v5: the text with sub/superscripts marked (T_{img}); compared without whitespace
    math: list[str] | None = None  # v5 paragraphs: expected inline maths ([] = the paragraph has none)


@dataclass
class GTDocument:
    name: str
    source: str  # "digital" | "scanned"
    pages: int
    items: list[GTItem] = field(default_factory=list)
    ordered: bool = False  # v5: items are listed in reading order (reading-order and continuation metrics)
    columns: dict[int, int] = field(default_factory=dict)  # v5: page -> number of text columns

    def to_dict(self) -> dict:
        out = {"name": self.name, "source": self.source, "pages": self.pages,
               "items": [asdict(i) for i in self.items]}
        if self.ordered or self.columns:
            out.update(ordered=self.ordered, columns={str(k): v for k, v in self.columns.items()})
        return out


MATH_FONT = "dsf"  # v5: PyMuPDF's built-in Droid Sans Fallback ("cjk"): Latin, Greek and maths symbols, no system font
_GT_EXTRA = ("continues", "group", "math_text", "math")


class _Builder:
    def __init__(self, name: str, source: str = "digital") -> None:
        self.doc = pymupdf.open()
        self.gt = GTDocument(name=name, source=source, pages=0)
        self._math_pages: set[int] = set()

    def _font(self, page: pymupdf.Page, font: str) -> None:
        if font == MATH_FONT and page.number not in self._math_pages:
            page.insert_font(fontname=MATH_FONT, fontbuffer=pymupdf.Font("cjk").buffer)
            self._math_pages.add(page.number)

    def _extra(self, extra: dict) -> None:
        unknown = set(extra) - set(_GT_EXTRA)
        if unknown:
            raise TypeError(f"unknown ground-truth fields {unknown}")
        for k, v in extra.items():
            setattr(self.gt.items[-1], k, v)

    def page(self, size: tuple[float, float] = A4) -> pymupdf.Page:
        self.gt.pages += 1
        return self.doc.new_page(width=size[0], height=size[1])

    def text(self, page: pymupdf.Page, xy: tuple[float, float], text: str, cls: str, *, size: float = 10,
             font: str = "helv", color: tuple = (0, 0, 0), scenario: str = "", morph=None, rotate: int = 0,
             role: str | None = None, **extra) -> None:
        self._font(page, font)
        page.insert_text(xy, text, fontsize=size, fontname=font, color=color, morph=morph, rotate=rotate)
        self.gt.items.append(GTItem(page.number + 1, cls, text=text, scenario=scenario, role=role))
        self._extra(extra)

    def centered(self, page: pymupdf.Page, y: float, text: str, cls: str, *, size: float, font: str = "hebo",
                 x0: float = 0.0, x1: float | None = None, scenario: str = "") -> None:
        x1 = page.rect.width if x1 is None else x1
        w = pymupdf.get_text_length(text, fontname=font, fontsize=size)
        self.text(page, (x0 + (x1 - x0 - w) / 2, y), text, cls, size=size, font=font, scenario=scenario)

    def box(self, page: pymupdf.Page, rect: tuple, text: str, cls: str, *, size: float = 10, font: str = "helv",
            scenario: str = "", align: int = 0, **extra) -> None:
        self._font(page, font)
        rc = page.insert_textbox(pymupdf.Rect(rect), text, fontsize=size, fontname=font, align=align)
        if rc < 0:
            raise ValueError(f"text does not fit {rect}: {text[:40]!r}")
        self.gt.items.append(GTItem(page.number + 1, cls, text=text, scenario=scenario))
        self._extra(extra)

    def math(self, page: pymupdf.Page, xy: tuple[float, float], parts: list[tuple[str, str]], cls: str = "EQUATION",
             *, size: float = 11, scenario: str = "", number: tuple[float, str] | None = None, **extra) -> None:
        """v5: one expression drawn part by part: kind "" (baseline), "sub" or "sup" (smaller, shifted). The item text
        is the parts as drawn; math_text marks the scripts (T_{img}); number = (x, "(1)") is an equation number."""
        self._font(page, MATH_FONT)
        font = pymupdf.Font("cjk")
        x, y = xy
        text, marked = "", ""
        for t, kind in parts:
            fs = size * 0.7 if kind else size
            dy = 0.25 * size if kind == "sub" else -0.35 * size if kind == "sup" else 0.0
            page.insert_text((x, y + dy), t, fontsize=fs, fontname=MATH_FONT)
            x += font.text_length(t, fs) + (0.5 if kind else 0.0)
            text += t
            marked += f"_{{{t}}}" if kind == "sub" else f"^{{{t}}}" if kind == "sup" else t
        if number:
            page.insert_text((number[0], y), number[1], fontsize=size, fontname="helv")
            text += " " + number[1]
            marked += " " + number[1]
        self.gt.items.append(GTItem(page.number + 1, cls, text=text, scenario=scenario))
        self._extra({"math_text": marked, **extra})

    def region(self, page: pymupdf.Page, rect: tuple, cls: str, scenario: str = "", caption: str | None = None,
               cells: list[list[str | None]] | None = None) -> None:
        self.gt.items.append(GTItem(page.number + 1, cls, bbox=tuple(float(v) for v in rect), scenario=scenario,
                                    caption=caption, cells=cells))

    def save(self, path: Path) -> GTDocument:
        self.doc.save(path)
        self.doc.close()
        return self.gt


def _bar_chart(b: _Builder, page: pymupdf.Page, rect: tuple, labels: list[str], values: list[float],
               ticks: list[str], scenario: str, caption: str | None = None, legend: str | None = None) -> None:
    """Vector bar chart: axes, bars, numeric tick labels (FIGURE_TEXT) and category labels (FIGURE_TEXT); optional
    legend (swatch + label, top right)."""
    x0, y0, x1, y1 = rect
    ax0, ay1 = x0 + 30, y1 - 20
    page.draw_line((ax0, y0), (ax0, ay1))
    page.draw_line((ax0, ay1), (x1, ay1))
    for k, t in enumerate(ticks):
        y = ay1 - k * (ay1 - y0 - 10) / (len(ticks) - 1)
        page.draw_line((ax0 - 4, y), (ax0, y))
        page.draw_line((ax0, y), (x1, y), color=(0.85, 0.85, 0.85), width=0.4)
        b.text(page, (x0 + 4, y + 3), t, "FIGURE_TEXT", size=7, scenario=f"{scenario}: tick label", role="tick_label")
    slot = (x1 - ax0) / len(labels)
    for k, (lab, v) in enumerate(zip(labels, values)):
        bx = ax0 + k * slot + slot * 0.25
        page.draw_rect(pymupdf.Rect(bx, ay1 - v * (ay1 - y0 - 10), bx + slot * 0.5, ay1), fill=(0.25, 0.45, 0.75),
                       color=None)
        b.text(page, (bx, ay1 + 12), lab, "FIGURE_TEXT", size=7, scenario=f"{scenario}: category label",
               role="category_label")
    if legend:
        page.draw_rect(pymupdf.Rect(x1 - 70, y0 + 4, x1 - 62, y0 + 12), fill=(0.25, 0.45, 0.75), color=None)
        b.text(page, (x1 - 58, y0 + 11), legend, "FIGURE_TEXT", size=7, scenario=f"{scenario}: legend",
               role="legend")
    b.region(page, rect, "CHART", scenario, caption=caption)


def _picture(page: pymupdf.Page, rect: tuple) -> None:
    """A raster picture (rendered from a small drawing) inserted as an embedded image."""
    src = pymupdf.open()
    p = src.new_page(width=200, height=120)
    p.draw_rect(p.rect, fill=(0.9, 0.93, 0.97), color=None)
    for k in range(6):
        p.draw_rect(pymupdf.Rect(15 + k * 30, 30 + (k % 3) * 20, 35 + k * 30, 100), fill=(0.3, 0.5 - k * 0.05, 0.4))
    pix = p.get_pixmap(dpi=144)
    src.close()
    page.insert_image(pymupdf.Rect(rect), stream=pix.tobytes("png"))


def make_paper(path: Path) -> GTDocument:
    """Two-column academic paper: colon title, metadata, centred Abstract heading, numbered headings, chart with
    tick labels and a colon caption, equation, ruled table with caption, list, footnote, running header, page
    numbers."""
    b = _Builder("paper")
    b.gt.columns = {1: 2, 2: 1}  # v5 label only (the drawing is unchanged)
    left, right = (50, 287), (308, 545)
    header = "Journal of Synthetic Studies, Vol. 3"
    p = b.page()
    b.text(p, (50, 30), header, "HEADER", size=8, scenario="running header")
    b.centered(p, 80, "Layout Signals: A Study of Element Classification", "DOCUMENT_TITLE", size=18,
               scenario="document title containing a colon")
    b.centered(p, 108, "Maria Rossi1, Kenji Tanaka2", "DOCUMENT_METADATA", size=11, font="helv", scenario="authors")
    b.centered(p, 124, "1 Institute of Document Science, Example University", "DOCUMENT_METADATA", size=9,
               font="helv", scenario="affiliation")
    b.centered(p, 138, "{maria, kenji}@example.org", "DOCUMENT_METADATA", size=9, font="helv", scenario="e-mail")
    b.centered(p, 152, "Received 3 March 2026; accepted 9 May 2026", "DOCUMENT_METADATA", size=8, font="helv",
               scenario="dates")
    b.centered(p, 185, "Abstract", "HEADING", size=11, x0=left[0], x1=left[1], scenario="centred abstract heading")
    b.box(p, (50, 192, 287, 282), "We compare rule based, model based and hybrid classifiers for document elements. "
          "The hybrid approach keeps the speed of rules and uses a model only for ambiguous cases, which improves "
          "accuracy on every class we measured.", "ABSTRACT", scenario="abstract body")
    b.text(p, (50, 300), "1 Introduction", "HEADING", size=11, font="hebo", scenario="numbered section heading")
    b.box(p, (50, 308, 287, 392), "Documents mix titles, headings, figures and tables. A pipeline that only extracts "
          "text cannot tell these elements apart, so downstream consumers receive a flat stream of words without "
          "structure or meaning.", "PARAGRAPH", scenario="body paragraph after a heading (abstract must stop)")
    b.text(p, (50, 407), "1.1 Motivation", "SUBHEADING", size=10, font="hebo", scenario="numbered subheading")
    b.box(p, (50, 414, 287, 492), "Errors in element classes propagate into every export. A caption that becomes a "
          "key value pair or a title that becomes a header changes the meaning of the output.", "PARAGRAPH",
          scenario="body paragraph under a subheading")
    b.text(p, (110, 512), "a + b = g", "EQUATION", size=11, font="symb", scenario="display equation (math font)")
    b.box(p, (50, 524, 287, 600), "where the symbols denote the rule score, the model score and the combined score "
          "used for the final decision on each element.", "PARAGRAPH", scenario="paragraph after an equation")
    p.draw_line((50, 757), (150, 757), width=0.5)
    b.text(p, (50, 768), "1 Code and data are available from the authors on request.", "FOOTNOTE", size=7,
           scenario="footnote below a short rule")
    _bar_chart(b, p, (310, 185, 540, 330), ["Rules", "LLM", "Hybrid"], [0.55, 0.7, 0.85],
               ["0", "25", "50", "75", "100"], "vector bar chart", caption="Figure 1: Macro-F1 of the three classifiers.")
    b.text(p, (310, 348), "Figure 1: Macro-F1 of the three classifiers.", "CAPTION", size=9,
           scenario="figure caption with a colon")
    b.box(p, (308, 356, 545, 432), "Figure 1 summarises the main result. The hybrid classifier is better than both "
          "single methods while calling the model for few elements only.", "PARAGRAPH",
          scenario="paragraph mentioning a figure")
    b.text(p, (308, 447), "2 Method", "HEADING", size=11, font="hebo", scenario="numbered section heading")
    rows = [["Class", "Precision", "Recall"], ["Heading", "0.91", "0.88"], ["Caption", "0.84", "0.80"],
            ["Table", "0.95", "0.93"]]
    tx, ty, cw, rh = 310, 460, 76, 16
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            p.insert_text((tx + 4 + c * cw, ty + 12 + r * rh), cell, fontsize=9, fontname="hebo" if r == 0 else "helv")
    for r in range(len(rows) + 1):
        p.draw_line((tx, ty + r * rh), (tx + 3 * cw, ty + r * rh), width=0.6)
    for c in range(4):
        p.draw_line((tx + c * cw, ty), (tx + c * cw, ty + len(rows) * rh), width=0.6)
    b.region(p, (tx, ty, tx + 3 * cw, ty + len(rows) * rh), "TABLE", "ruled table (full grid)",
             caption="Table 1: Scores per class.", cells=rows)
    b.text(p, (310, 540), "Table 1: Scores per class.", "CAPTION", size=9, scenario="table caption with a colon")
    b.box(p, (308, 550, 545, 620), "The scores in Table 1 come from the synthetic benchmark described in the "
          "next section of this paper.", "PARAGRAPH", scenario="paragraph mentioning a table")
    b.box(p, (308, 630, 545, 690), "- Rules are fast and predictable.\n- Models generalise to new layouts.\n"
          "- Hybrids balance both properties.", "LIST", scenario="dash bullet list")
    b.text(p, (293, 815), "1", "PAGE_NUMBER", size=9, scenario="page number")
    p = b.page()
    b.text(p, (50, 30), header, "HEADER", size=8, scenario="running header (repeated)")
    b.text(p, (50, 80), "3 Results", "HEADING", size=11, font="hebo", scenario="numbered section heading")
    b.box(p, (50, 88, 545, 150), "The hybrid classifier reaches the best macro score. Most remaining errors involve "
          "short fragments without punctuation, which carry little evidence about their role on the page.",
          "PARAGRAPH", scenario="full-width paragraph")
    b.text(p, (50, 168), "3.1 Error analysis", "SUBHEADING", size=10, font="hebo", scenario="numbered subheading")
    b.box(p, (50, 176, 545, 230), "Captions and titles were the most frequent confusions before the fixes. Tables "
          "drawn without vertical rules were often read as separate lines of text.", "PARAGRAPH",
          scenario="full-width paragraph")
    b.text(p, (50, 252), "References", "HEADING", size=11, font="hebo", scenario="unnumbered section heading")
    b.box(p, (50, 260, 545, 320), "[1] A. Author. Reading order in documents. 2020.\n[2] B. Author. Layout "
          "analysis at scale. 2022.\n[3] C. Author. Hybrid classifiers. 2024.", "LIST", scenario="reference list")
    _flow_diagram(b, p, (50, 345, 545, 415), ["Parse", "Layout", "Classify", "Export"], "vector flow diagram",
                  caption="Figure 2: Processing stages of the pipeline.")
    b.text(p, (50, 432), "Figure 2: Processing stages of the pipeline.", "CAPTION", size=9,
           scenario="figure caption with a colon (diagram)")
    b.text(p, (230, 470), "f(x) = a x + b", "EQUATION", size=11, scenario="display equation in a text font")
    b.text(p, (293, 815), "2", "PAGE_NUMBER", size=9, scenario="page number")
    return b.save(path)


def _flow_diagram(b: _Builder, page: pymupdf.Page, rect: tuple, steps: list[str], scenario: str,
                  caption: str | None = None) -> None:
    """Boxes joined by arrows; box labels are FIGURE_TEXT."""
    x0, y0, x1, y1 = rect
    w = (x1 - x0) / len(steps)
    for k, step in enumerate(steps):
        bx = pymupdf.Rect(x0 + k * w + 10, y0 + 10, x0 + (k + 1) * w - 25, y1 - 10)
        page.draw_rect(bx, color=(0.2, 0.2, 0.2), fill=(0.93, 0.95, 0.98), width=0.8)
        b.text(page, (bx.x0 + 8, (bx.y0 + bx.y1) / 2 + 3), step, "FIGURE_TEXT", size=9,
               scenario=f"{scenario}: box label", role="box_label")
        if k < len(steps) - 1:
            ya = (bx.y0 + bx.y1) / 2
            page.draw_line((bx.x1, ya), (bx.x1 + 33, ya), width=0.8)
            page.draw_polyline([(bx.x1 + 28, ya - 3), (bx.x1 + 33, ya), (bx.x1 + 28, ya + 3)], width=0.8)
    b.region(page, rect, "FIGURE", scenario, caption=caption)


def _report(b: _Builder) -> None:
    footer = "Confidential - internal use only"
    p = b.page()
    b.text(p, (50, 45), "Quarterly Operations Report", "DOCUMENT_TITLE", size=20, font="hebo",
           scenario="large title inside the top 8% margin")
    b.text(p, (50, 66), "Version 2.1, 14 March 2026, prepared by the operations team", "DOCUMENT_METADATA", size=9,
           scenario="version / date line")
    b.text(p, (50, 110), "1. Summary", "HEADING", size=14, font="hebo", scenario="numbered heading")
    b.box(p, (50, 118, 545, 175), "Output increased during the first quarter while downtime decreased. This report "
          "summarises production, quality and the outlook for the next quarter.", "PARAGRAPH",
          scenario="body paragraph")
    b.box(p, (50, 185, 320, 232), "Site: Plant 4\nReporting period: Q1 2026\nApproved by: J. Smith", "KEY_VALUE",
          scenario="key-value block")
    b.text(p, (50, 255), "1.1 Highlights", "SUBHEADING", size=12, font="hebo", scenario="numbered subheading")
    b.box(p, (50, 263, 545, 310), "- Output rose by twelve percent.\n- Two new lines were commissioned.\n"
          "- Downtime fell to three percent.", "LIST", scenario="dash bullet list")
    _picture(p, (50, 330, 330, 498))
    b.region(p, (50, 330, 330, 498), "IMAGE", "embedded raster picture",
             caption="Figure 1. Plant floor layout after the upgrade.")
    b.text(p, (50, 512), "Figure 1. Plant floor layout after the upgrade.", "CAPTION", size=9,
           scenario="figure caption with a period")
    b.box(p, (50, 530, 545, 590), "The new layout shortens the distance between the two assembly lines and the "
          "warehouse, which reduces handling time for every order.", "PARAGRAPH", scenario="body paragraph")
    b.text(p, (50, 812), footer, "FOOTER", size=8, scenario="repeated footer")
    b.text(p, (480, 812), "Page 1 of 2", "PAGE_NUMBER", size=8, scenario="page x of y")
    p = b.page()
    b.text(p, (50, 80), "2. Production", "HEADING", size=14, font="hebo", scenario="numbered heading")
    b.box(p, (50, 88, 545, 140), "Production figures per line are shown below. All lines met their targets except "
          "line C, which was stopped for two weeks.", "PARAGRAPH", scenario="body paragraph")
    b.text(p, (50, 162), "Table 2: Output by line.", "CAPTION", size=9, scenario="table caption above the table")
    rows = [["Line", "Units", "Yield"], ["A", "12,400", "97.1"], ["B", "11,950", "96.4"], ["C", "8,200", "95.0"]]
    ty = 172
    p.draw_line((50, ty), (350, ty), width=0.8)
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            p.insert_text((54 + c * 100, ty + 14 + r * 17), cell, fontsize=10, fontname="hebo" if r == 0 else "helv")
        if r == 0:
            p.draw_line((50, ty + 18), (350, ty + 18), width=0.5)
    p.draw_line((50, ty + 4 * 17 + 4), (350, ty + 4 * 17 + 4), width=0.8)
    b.region(p, (50, ty, 350, ty + 4 * 17 + 4), "TABLE", "table drawn with horizontal rules only",
             caption="Table 2: Output by line.", cells=rows)
    b.text(p, (50, 280), "Outlook", "SUBHEADING", size=12, font="hebo", scenario="unnumbered bold subheading")
    b.box(p, (50, 288, 545, 340), "Demand is expected to stay stable. Maintenance is planned for the second month "
          "and will reduce output for one week.", "PARAGRAPH", scenario="body paragraph")
    p.draw_line((50, 770), (150, 770), width=0.5)
    b.text(p, (50, 782), "* Yield excludes scheduled maintenance periods.", "FOOTNOTE", size=7,
           scenario="footnote with an asterisk marker")
    b.text(p, (50, 812), footer, "FOOTER", size=8, scenario="repeated footer")
    b.text(p, (480, 812), "Page 2 of 2", "PAGE_NUMBER", size=8, scenario="page x of y")


def make_report(path: Path) -> GTDocument:
    """Single-column report: title in the top margin, metadata line, key-values, list, embedded picture with a
    caption, rule-only table with a caption above it, unnumbered subheading, footnote, repeated footer."""
    b = _Builder("report")
    _report(b)
    return b.save(path)


def make_report_scanned(path: Path, dpi: int = 200) -> GTDocument:
    """The report rasterised into an image-only PDF (OCR path); identical labels."""
    b = _Builder("report_scanned", source="scanned")
    _report(b)
    out = pymupdf.open()
    for page in b.doc:
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        dst = out.new_page(width=page.rect.width, height=page.rect.height)
        dst.insert_image(dst.rect, stream=pix.tobytes("png"))
    b.doc.close()
    out.save(path)
    out.close()
    return b.gt


def make_slides(path: Path) -> GTDocument:
    """Landscape slide deck: document title slide, then slides with page-level titles, bullets, a chart and
    slide numbers."""
    b = _Builder("slides")
    p = b.page(SLIDE)
    b.centered(p, 250, "Annual Review 2026", "DOCUMENT_TITLE", size=36, scenario="title slide")
    b.centered(p, 290, "Strategy Team, 12 January 2026", "DOCUMENT_METADATA", size=14, font="helv",
               scenario="presenter / date")
    p = b.page(SLIDE)
    b.text(p, (50, 70), "Market Overview", "TITLE", size=28, font="hebo", scenario="slide title (page 2)")
    b.box(p, (50, 110, 420, 260), "- Demand grew in all regions\n- Prices stayed stable\n- Two competitors left "
          "the market", "LIST", size=16, scenario="slide bullets")
    _bar_chart(b, p, (470, 110, 790, 330), ["North", "South", "East"], [0.6, 0.8, 0.45], ["0", "50", "100"],
               "slide chart")
    b.text(p, (800, 570), "2", "PAGE_NUMBER", size=10, scenario="slide number")
    p = b.page(SLIDE)
    b.text(p, (50, 70), "Next Steps", "TITLE", size=28, font="hebo", scenario="slide title (page 3)")
    b.box(p, (50, 110, 600, 260), "- Open the second warehouse\n- Hire four engineers\n- Review pricing in June",
          "LIST", size=16, scenario="slide bullets")
    b.text(p, (800, 570), "3", "PAGE_NUMBER", size=10, scenario="slide number")
    return b.save(path)


def make_form(path: Path) -> GTDocument:
    """One-page approval letter: title, key-value fields, letter body, signature block with a drawn signature, a
    rotated stamp, company footer."""
    b = _Builder("form")
    p = b.page()
    b.text(p, (50, 90), "Purchase Order Approval", "DOCUMENT_TITLE", size=16, font="hebo", scenario="form title")
    b.box(p, (50, 110, 330, 175), "Order number: 4471\nSupplier: Northwind Ltd\nAmount: 12,450.00 EUR\n"
          "Due date: 30 April 2026", "KEY_VALUE", scenario="form fields")
    b.box(p, (50, 200, 545, 260), "Dear Ms Rivera, the order listed above has been reviewed and approved for "
          "payment. Please contact the finance office if you have any questions.", "PARAGRAPH",
          scenario="letter body")
    sig = pymupdf.Point(60, 330)
    p.draw_bezier(sig, sig + (30, -25), sig + (60, 20), sig + (110, -10), width=1.2)  # handwritten-like stroke
    p.draw_line((50, 340), (230, 340), width=0.5)
    b.text(p, (50, 354), "J. Smith, Finance Director", "SIGNATURE", size=10, scenario="signature block")
    stamp = pymupdf.Rect(380, 290, 520, 350)
    p.draw_rect(stamp, color=(0.8, 0.1, 0.1), width=2)
    pivot = pymupdf.Point(stamp.x0 + 15, stamp.y0 + 35)
    rot = (pivot, pymupdf.Matrix(-12))
    b.text(p, (stamp.x0 + 15, stamp.y0 + 35), "APPROVED", "STAMP", size=20, font="hebo", color=(0.8, 0.1, 0.1),
           morph=rot, scenario="rotated red stamp")
    b.text(p, (stamp.x0 + 30, stamp.y0 + 52), "14 MAR 2026", "STAMP", size=9, color=(0.8, 0.1, 0.1),
           morph=rot, scenario="stamp date")
    b.text(p, (50, 812), "Northwind Finance, 1 Example Street, Springfield", "FOOTER", size=8,
           scenario="single-page footer")
    return b.save(path)


def _line_chart(b: _Builder, page: pymupdf.Page, rect: tuple, years: list[str], series: list[list[float]],
                ticks: list[str], legend: list[str], axis_title: str, scenario: str, caption: str) -> None:
    """Vector line chart: axes with tick marks, right-aligned y tick labels, x tick labels (years), one polyline per
    series, a legend (swatch + label per series) and a rotated y-axis title."""
    x0, y0, x1, y1 = rect
    ax0, ay1 = x0 + 40, y1 - 25
    colors = [(0.8, 0.3, 0.2), (0.2, 0.45, 0.8)]
    page.draw_line((ax0, y0), (ax0, ay1))
    page.draw_line((ax0, ay1), (x1, ay1))
    for k, t in enumerate(ticks):
        y = ay1 - k * (ay1 - y0 - 10) / (len(ticks) - 1)
        page.draw_line((ax0 - 4, y), (ax0, y))
        page.draw_line((ax0, y), (x1, y), color=(0.85, 0.85, 0.85), width=0.4)
        w = pymupdf.get_text_length(t, fontname="helv", fontsize=7)
        b.text(page, (ax0 - 6 - w, y + 3), t, "FIGURE_TEXT", size=7, scenario=f"{scenario}: y tick label",
               role="tick_label")
    slot = (x1 - ax0) / len(years)
    xs = [ax0 + (k + 0.5) * slot for k in range(len(years))]
    for x, year in zip(xs, years):
        page.draw_line((x, ay1), (x, ay1 + 4))
        w = pymupdf.get_text_length(year, fontname="helv", fontsize=7)
        b.text(page, (x - w / 2, ay1 + 13), year, "FIGURE_TEXT", size=7, scenario=f"{scenario}: x tick label",
               role="tick_label")
    for values, color in zip(series, colors):
        page.draw_polyline([(x, ay1 - v * (ay1 - y0 - 10)) for x, v in zip(xs, values)], color=color, width=1.5)
    for k, (name, color) in enumerate(zip(legend, colors)):
        ly = y0 + 6 + k * 12
        page.draw_rect(pymupdf.Rect(ax0 + 10, ly, ax0 + 18, ly + 8), fill=color, color=None)
        b.text(page, (ax0 + 22, ly + 7), name, "FIGURE_TEXT", size=7, scenario=f"{scenario}: legend", role="legend")
    w = pymupdf.get_text_length(axis_title, fontname="helv", fontsize=8)
    b.text(page, (x0 + 8, (y0 + ay1) / 2 + w / 2), axis_title, "FIGURE_TEXT", size=8, rotate=90,
           scenario=f"{scenario}: rotated axis title", role="axis_title")
    b.region(page, rect, "CHART", scenario, caption=caption)


def _render(width: float, height: float, draw: Callable[[pymupdf.Page], None], dpi: int) -> bytes:
    src = pymupdf.open()
    p = src.new_page(width=width, height=height)
    draw(p)
    png = p.get_pixmap(dpi=dpi).tobytes("png")
    src.close()
    return png


def _draw_photo(p: pymupdf.Page) -> None:
    """Photo-like raster content: sky, sun, hills, a building; no axes, no text."""
    r = p.rect
    p.draw_rect(r, fill=(0.75, 0.86, 0.95), color=None)
    p.draw_circle((r.width * 0.78, r.height * 0.25), r.height * 0.12, fill=(0.98, 0.85, 0.35), color=None)
    p.draw_oval(pymupdf.Rect(-r.width * 0.2, r.height * 0.55, r.width * 0.7, r.height * 1.3), fill=(0.45, 0.65, 0.35),
                color=None)
    p.draw_oval(pymupdf.Rect(r.width * 0.4, r.height * 0.6, r.width * 1.3, r.height * 1.4), fill=(0.35, 0.55, 0.3),
                color=None)
    p.draw_rect(pymupdf.Rect(r.width * 0.3, r.height * 0.42, r.width * 0.5, r.height * 0.7), fill=(0.7, 0.45, 0.4),
                color=None)


def _draw_raster_chart(p: pymupdf.Page) -> None:
    """A bar chart drawn for rasterising (no text layer survives): axes, ticks, bars, labels in 12 pt."""
    w, h = p.rect.width, p.rect.height
    ax0, ay0, ay1, x1 = 55, 15, h - 35, w - 10
    p.draw_line((ax0, ay0), (ax0, ay1), width=1.2)
    p.draw_line((ax0, ay1), (x1, ay1), width=1.2)
    for k, t in enumerate(["0", "50", "100"]):
        y = ay1 - k * (ay1 - ay0 - 10) / 2
        p.draw_line((ax0 - 5, y), (ax0, y), width=1.2)
        tw = pymupdf.get_text_length(t, fontname="helv", fontsize=12)
        p.insert_text((ax0 - 8 - tw, y + 4), t, fontsize=12, fontname="helv")
    slot = (x1 - ax0) / 3
    for k, (name, v) in enumerate(zip(["North", "South", "East"], [0.55, 0.9, 0.4])):
        bx = ax0 + k * slot + slot * 0.25
        p.draw_rect(pymupdf.Rect(bx, ay1 - v * (ay1 - ay0 - 10), bx + slot * 0.5, ay1), fill=(0.25, 0.45, 0.75),
                    color=None)
        p.insert_text((bx, ay1 + 20), name, fontsize=12, fontname="helv")


def make_figures(path: Path) -> GTDocument:
    """Figure-focused document: two vector charts on one page (line chart with legend, axis title and caption below;
    bar chart with legend and caption above), a numeric side column next to a chart (must not become figure text),
    a flow diagram, a photo with the caption above, a photo with vector callouts drawn on it (one figure, not two)
    and a ruled table with its caption above."""
    b = _Builder("figures")
    p = b.page()
    b.text(p, (50, 50), "Figure Detection Study", "DOCUMENT_TITLE", size=20, font="hebo", scenario="document title")
    b.text(p, (50, 84), "Results overview", "HEADING", size=14, font="hebo", scenario="section heading")
    b.box(p, (50, 92, 545, 132), "The two charts below summarise accuracy and model usage for the evaluated "
          "pipelines over the study period.", "PARAGRAPH", scenario="body paragraph")
    _line_chart(b, p, (60, 140, 300, 320), ["2023", "2024", "2025"], [[0.3, 0.45, 0.5], [0.4, 0.6, 0.8]],
                ["0", "20", "40", "60"], ["Rules", "Hybrid"], "Accuracy (%)", "vector line chart",
                caption="Figure 1: Accuracy over three years.")
    b.text(p, (60, 345), "Figure 1: Accuracy over three years.", "CAPTION", size=9, scenario="figure caption below")
    b.text(p, (330, 160), "Figure 2: Calls per document.", "CAPTION", size=9, scenario="figure caption above")
    _bar_chart(b, p, (330, 170, 520, 320), ["Q1", "Q2", "Q3"], [0.4, 0.7, 0.55], ["100", "200", "300"],
               "vector bar chart with legend", caption="Figure 2: Calls per document.", legend="Requests")
    for value, y in (("1,204", 200), ("1,377", 230), ("1,512", 262)):  # not aligned with the chart's ticks
        b.text(p, (540, y), value, "PARAGRAPH", size=8, scenario="numeric side column near a chart (not figure text)")
    b.box(p, (50, 380, 545, 430), "Accuracy improved every year, while the number of model calls per document "
          "stayed well below the configured budget.", "PARAGRAPH", scenario="body paragraph after charts")
    p = b.page()
    b.text(p, (50, 70), "Process and inspection", "HEADING", size=14, font="hebo", scenario="section heading")
    _flow_diagram(b, p, (50, 90, 450, 160), ["Upload", "Review", "Approve"], "vector flow diagram",
                  caption="Figure 3: Approval workflow.")
    b.text(p, (50, 180), "Figure 3: Approval workflow.", "CAPTION", size=9, scenario="diagram caption below")
    b.text(p, (50, 222), "Figure 4: Inspection photo of line A.", "CAPTION", size=9, scenario="photo caption above")
    p.insert_image(pymupdf.Rect(50, 232, 250, 362), stream=_render(200, 130, _draw_photo, 144))
    b.region(p, (50, 232, 250, 362), "IMAGE", "embedded photo", caption="Figure 4: Inspection photo of line A.")
    p.insert_image(pymupdf.Rect(320, 232, 545, 362), stream=_render(225, 130, _draw_photo, 144))
    p.draw_rect(pymupdf.Rect(318, 230, 547, 364), color=(0.3, 0.3, 0.3), width=0.8)  # frame: vector region on the image
    for k, (cx, cy) in enumerate(((360, 260), (420, 300), (480, 270), (510, 330))):  # callouts drawn on the photo
        p.draw_circle((cx, cy), 8, color=(0.9, 0.1, 0.1), width=1.2)
        p.draw_line((cx + 6, cy + 6), (cx + 16, cy + 14), color=(0.9, 0.1, 0.1), width=1.2)
    b.region(p, (320, 232, 545, 362), "IMAGE", "photo with vector callouts (one figure)",
             caption="Figure 5: Annotated photo of line B.")
    b.text(p, (320, 378), "Figure 5: Annotated photo of line B.", "CAPTION", size=9, scenario="caption below")
    b.text(p, (50, 420), "Table 1: Calls by class.", "CAPTION", size=9, scenario="table caption above")
    rows = [["Class", "Calls", "Share"], ["Title", "12", "0.10"], ["Caption", "30", "0.25"]]
    tx, ty, cw, rh = 50, 430, 90, 18
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            p.insert_text((tx + 4 + c * cw, ty + 13 + r * rh), cell, fontsize=9, fontname="hebo" if r == 0 else "helv")
    for r in range(len(rows) + 1):
        p.draw_line((tx, ty + r * rh), (tx + 3 * cw, ty + r * rh), width=0.6)
    for c in range(4):
        p.draw_line((tx + c * cw, ty), (tx + c * cw, ty + len(rows) * rh), width=0.6)
    b.region(p, (tx, ty, tx + 3 * cw, ty + len(rows) * rh), "TABLE", "ruled table with caption above",
             caption="Table 1: Calls by class.", cells=rows)
    b.box(p, (50, 510, 545, 560), "Reviewers approved most documents in the first pass; the remaining ones needed "
          "a short correction before export.", "PARAGRAPH", scenario="body paragraph")
    return b.save(path)


def make_raster(path: Path) -> GTDocument:
    """Raster figures on a digital page: a bar chart embedded as a picture (its labels exist only as pixels) and a
    photo, both with captions below. Image coverage makes the page MIXED, so the images are OCR'd."""
    b = _Builder("raster")
    p = b.page()
    b.text(p, (50, 45), "Embedded Figure Report", "DOCUMENT_TITLE", size=20, font="hebo", scenario="document title")
    b.text(p, (50, 78), "Embedded figures", "HEADING", size=14, font="hebo", scenario="section heading")
    b.box(p, (50, 86, 545, 126), "This page embeds a chart and a photo as pictures, as happens when slides or "
          "screenshots are pasted into a report.", "PARAGRAPH", scenario="body paragraph")
    p.insert_image(pymupdf.Rect(60, 130, 360, 330), stream=_render(300, 200, _draw_raster_chart, 200))
    b.region(p, (60, 130, 360, 330), "CHART", "raster bar chart (embedded picture)",
             caption="Figure 1: Output per line, raster chart.")
    b.text(p, (60, 348), "Figure 1: Output per line, raster chart.", "CAPTION", size=9, scenario="caption below")
    p.insert_image(pymupdf.Rect(60, 390, 300, 530), stream=_render(240, 140, _draw_photo, 144))
    b.region(p, (60, 390, 300, 530), "IMAGE", "embedded photo", caption="Figure 2: Plant photo.")
    b.text(p, (60, 548), "Figure 2: Plant photo.", "CAPTION", size=9, scenario="caption below")
    b.box(p, (50, 570, 545, 620), "Both pictures keep their captions; only the chart carries numbers that can be "
          "read from its pixels.", "PARAGRAPH", scenario="body paragraph")
    return b.save(path)


def _draw_signature(p: pymupdf.Page) -> None:
    """A handwritten-like signature for rasterising: dark ink strokes on white."""
    r = p.rect
    p.draw_rect(r, fill=(1, 1, 1), color=None)
    ink = (0.1, 0.12, 0.35)
    p.draw_bezier((8, r.height * 0.7), (35, 2), (55, r.height), (80, r.height * 0.35), color=ink, width=1.6)
    p.draw_bezier((80, r.height * 0.35), (100, r.height * 0.9), (115, 4), (140, r.height * 0.6), color=ink, width=1.6)


def _special(b: _Builder, logo: bool) -> None:
    blue, red = (0.1, 0.2, 0.7), (0.8, 0.1, 0.1)
    p = b.page()
    if logo:  # a coloured logo: an image, never a stamp
        png = _render(90, 60, lambda q: (q.draw_rect(q.rect, fill=(1, 1, 1), color=None),
                                         q.draw_circle((30, 30), 24, fill=red, color=None),
                                         q.draw_rect(pymupdf.Rect(50, 10, 85, 50), fill=blue, color=None)), dpi=150)
        p.insert_image(pymupdf.Rect(470, 40, 560, 100), stream=png)
        b.region(p, (470, 40, 560, 100), "IMAGE", scenario="coloured logo (not a stamp)")
    b.text(p, (50, 70), "Quality Audit Report", "DOCUMENT_TITLE", size=20, font="hebo", scenario="report title")
    b.text(p, (50, 96), "Ref. QA-2026-0147 | Revision 3 | Issued 2 February 2026", "DOCUMENT_METADATA", size=9,
           scenario="document ID, revision, issue date")
    b.text(p, (50, 114), "Prepared by the audit office; last updated 9 February 2026", "DOCUMENT_METADATA", size=9,
           scenario="prepared by / updated date")
    b.text(p, (50, 150), "Scope", "HEADING", size=13, font="hebo", scenario="section heading")
    b.box(p, (50, 160, 545, 215), "This report covers the quality audit of Plant 4 carried out in January. Sampling, "
          "inspection and the review of corrective actions followed the agreed audit plan.", "PARAGRAPH",
          scenario="body text")
    b.box(p, (50, 228, 300, 275), "Inspection date: 12 May 2026\nInspector: A. Rivera\nSite: Plant 4", "KEY_VALUE",
          scenario="key-values with a date (not metadata)")
    b.box(p, (50, 285, 545, 330), "The revised procedure was issued to all sites on 3 March 2026 and applies from the "
          "next audit cycle onwards, as agreed with the plant managers and the quality board.", "PARAGRAPH",
          scenario="body text with a date and 'issued' near the top (not metadata)")
    p.draw_rect(pymupdf.Rect(50, 352, 545, 380), color=blue, width=1.2)
    b.text(p, (60, 370), "Results are provisional until the board review in March.", "PARAGRAPH", color=blue,
           scenario="coloured callout box (not a stamp)")
    b.text(p, (50, 410), "Findings", "HEADING", size=13, font="hebo", scenario="section heading")
    b.box(p, (50, 420, 545, 480), "Two lines met every target. One line missed the yield target in two weeks of the "
          "audit period; the cause was a worn tool that has since been replaced.", "PARAGRAPH", scenario="body text")
    b.text(p, (50, 505), "Full results are published at www.example.org/audit", "PARAGRAPH", color=blue,
           scenario="coloured link text (not a stamp)")
    b.text(p, (50, 700), "3 Lines were stopped twice for unplanned maintenance during the audit.", "PARAGRAPH",
           scenario="numbered body-size paragraph at the page foot (not a footnote)")
    p.draw_line((50, 748), (150, 748), width=0.5)
    b.text(p, (50, 762), "1 Sampling followed the plan agreed in the audit charter.", "FOOTNOTE", size=7,
           scenario="numbered footnote below a short rule")
    b.text(p, (50, 778), "(2) Plant 4 was closed for two days during the audit.", "FOOTNOTE", size=7,
           scenario="footnote with a bracketed marker")
    b.text(p, (293, 815), "1", "PAGE_NUMBER", size=9, scenario="page number")

    p = b.page()
    b.text(p, (50, 80), "Approval", "HEADING", size=13, font="hebo", scenario="section heading")
    b.box(p, (50, 92, 545, 130), "The audit findings were accepted by the plant management and the quality office.",
          "PARAGRAPH", scenario="body text")
    p.draw_bezier((70, 240), (95, 212), (125, 255), (180, 228), width=1.2)  # vector signature ink
    p.draw_line((60, 250), (240, 250), width=0.5)
    b.text(p, (60, 264), "A. Rivera, Quality Lead", "SIGNATURE", size=10, scenario="signature block, vector ink")
    p.insert_image(pymupdf.Rect(330, 245, 480, 288), stream=_render(150, 43, _draw_signature, dpi=200))
    b.region(p, (330, 245, 480, 288), "SIGNATURE", scenario="signature picture above a line (not a figure)")
    p.draw_line((320, 290), (520, 290), width=0.5)
    b.text(p, (320, 304), "K. Osei, Plant Manager", "SIGNATURE", size=10, scenario="signature block, signature image")
    b.text(p, (60, 340), "Signed ______________________", "SIGNATURE", size=10, scenario="typed signature line")
    b.text(p, (60, 358), "M. Chen, Witness", "SIGNATURE", size=10, scenario="name under a typed signature line")
    b.text(p, (50, 400), "Distribution", "HEADING", size=13, font="hebo", scenario="heading above a rule")
    p.draw_line((50, 408), (250, 408), width=0.5)
    b.text(p, (50, 424), "Copies go to the plant office and the archive.", "PARAGRAPH",
           scenario="text under a bare rule (not a signature)")
    p.draw_rect(pymupdf.Rect(360, 470, 530, 530), color=blue, width=2)
    b.text(p, (380, 498), "RECEIVED", "STAMP", size=18, font="hebo", color=blue, scenario="framed blue stamp")
    b.text(p, (410, 518), "16 FEB 2026", "STAMP", size=9, color=blue, scenario="stamp date")
    p.draw_circle((150, 500), 42, color=red, width=2)
    b.text(p, (122, 507), "PAID", "STAMP", size=18, font="hebo", color=red,
           morph=(pymupdf.Point(122, 507), pymupdf.Matrix(-15)), scenario="round red rotated stamp")
    b.text(p, (50, 600), "Open actions", "HEADING", size=13, font="hebo", color=red,
           scenario="coloured heading (not a stamp)")
    b.box(p, (50, 610, 545, 650), "The tool change on line 2 is to be verified at the next audit.", "PARAGRAPH",
          scenario="body text")
    b.text(p, (293, 815), "2", "PAGE_NUMBER", size=9, scenario="page number")


def make_special(path: Path) -> GTDocument:
    """Two pages of special elements (v3): metadata lines, footnotes, signature blocks, stamps and look-alikes."""
    b = _Builder("special")
    _special(b, logo=True)
    return b.save(path)


def make_special_scanned(path: Path, dpi: int = 200) -> GTDocument:
    """special.pdf rasterised in greyscale (OCR path; no logo). Stamps lose their colour and signatures their vector
    ink here, so this document measures what the scanned path still misses."""
    b = _Builder("special_scanned", source="scanned")
    _special(b, logo=False)
    out = pymupdf.open()
    for page in b.doc:
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        dst = out.new_page(width=page.rect.width, height=page.rect.height)
        dst.insert_image(dst.rect, stream=pix.tobytes("png"))
    b.doc.close()
    out.save(path)
    out.close()
    return b.gt


def _cell_row(page: pymupdf.Page, y: float, row: list[str | None], xs: list[float], right: list[bool], *,
              bold: bool = False, size: float = 10, widths: list[float] | None = None) -> None:
    """One table row: left-aligned cells start at xs[c]; right-aligned cells end at xs[c] + widths[c]."""
    font = "hebo" if bold else "helv"
    for c, cell in enumerate(row):
        if not cell:
            continue
        x = xs[c]
        if right[c] and widths:
            x = xs[c] + widths[c] - pymupdf.get_text_length(cell, fontname=font, fontsize=size)
        page.insert_text((x, y), cell, fontsize=size, fontname=font)


def make_tables(path: Path) -> GTDocument:
    """Tables without a full grid (v4) and look-alikes that must stay text."""
    b = _Builder("tables")
    p = b.page()
    b.text(p, (50, 60), "Table Detection Study", "DOCUMENT_TITLE", size=20, font="hebo", scenario="report title")
    b.text(p, (50, 95), "Production", "HEADING", size=13, font="hebo", scenario="section heading")
    b.box(p, (50, 105, 545, 140), "Output was recorded per shift during the four weeks of the study. The numbers "
          "below are totals for the whole period.", "PARAGRAPH", scenario="body text")
    b.text(p, (50, 158), "Table 1: Output by shift.", "CAPTION", size=9, scenario="table caption above")
    rows = [["Shift", "Units", "Yield (%)", "Downtime (h)"], ["Early", "4,210", "97.2", "1.5"],
            ["Late", "3,980", "96.8", "2.0"], ["Night", "2,450", "95.1", "3.5"]]
    xs, widths, right = [54, 150, 250, 350], [80, 60, 70, 80], [False, True, True, True]
    ty = 168
    p.draw_line((50, ty), (470, ty), width=0.8)
    for r, row in enumerate(rows):
        _cell_row(p, ty + 14 + r * 17, row, xs, right, bold=r == 0, widths=widths)
    p.draw_line((50, ty + 18), (470, ty + 18), width=0.5)
    p.draw_line((50, ty + 4 * 17 + 4), (470, ty + 4 * 17 + 4), width=0.8)
    b.region(p, (50, ty, 470, ty + 4 * 17 + 4), "TABLE", "rule-only (booktabs) table, right-aligned numbers",
             caption="Table 1: Output by shift.", cells=rows)
    b.box(p, (50, 262, 545, 300), "Lead times differ by region. The supplier list below is sorted by name and "
          "counts the orders placed during the study.", "PARAGRAPH", scenario="body text")
    rows = [["Supplier", "Region", "Lead time (days)", "Orders"], ["Contoso", "East", "21", "85"],
            ["Fabrikam", "South", "9", "240"], ["Litware", "West", "30", "42"], ["Northwind", "North", "14", "120"]]
    xs, widths, right = [54, 160, 250, 380], [90, 70, 100, 50], [False, False, True, True]
    ty = 322
    for r, row in enumerate(rows):
        _cell_row(p, ty + r * 16, row, xs, right, bold=r == 0, widths=widths)
    b.region(p, (54, ty - 10, 430, ty + 4 * 16 + 3), "TABLE", "borderless table (aligned columns, no rules)",
             caption="Table 2: Supplier lead times.", cells=rows)
    b.text(p, (54, ty + 4 * 16 + 22), "Table 2: Supplier lead times.", "CAPTION", size=9,
           scenario="table caption below")
    for k, (key, value) in enumerate([("Prepared for:", "Plant 4"), ("Audit period:", "January 2026"),
                                      ("Contact:", "Quality office")]):
        y = 470 + k * 15
        b.text(p, (54, y), key, "KEY_VALUE", scenario="aligned key-value block (not a table)")
        p.insert_text((170, y), value, fontsize=10, fontname="helv")
    for k, (item, value) in enumerate([("Units checked", "1,240"), ("Units rejected", "37"),
                                       ("Units reworked", "21")]):
        y = 545 + k * 15
        p.insert_text((54, y), "\u2022", fontsize=10, fontname="helv")
        b.text(p, (68, y), item, "LIST", scenario="bulleted list with aligned values (not a table)")
        p.insert_text((250, y), value, fontsize=10, fontname="helv")
    b.text(p, (293, 815), "1", "PAGE_NUMBER", size=9, scenario="page number")

    p = b.page()
    b.text(p, (50, 80), "Comparison", "HEADING", size=13, font="hebo", scenario="section heading")
    b.box(p, (50, 92, 290, 200), "The first site changed its tooling in week two and saw fewer defects from then "
          "on. Inspection intervals stayed the same for the whole period, so the counts are comparable.",
          "PARAGRAPH", scenario="left column of two-column running text (not a table)")
    b.box(p, (305, 92, 545, 200), "The second site kept its tooling but added a manual check at the end of the "
          "line. That check found most defects before shipping, at the cost of a slower line.", "PARAGRAPH",
          scenario="right column of two-column running text (not a table)")
    b.text(p, (50, 228), "Table 3: Defects by line and week.", "CAPTION", size=9, scenario="table caption above")
    rows = [["Line", "Week 1", "Week 2", "Week 3"], ["A", "3", "5", "2"], ["B", "1", None, "4"], ["C", "0", "2", "1"]]
    xs, widths, right = [54, 130, 210, 290], [50, 50, 50, 50], [False, True, True, True]
    ty = 238
    p.draw_line((50, ty), (350, ty), width=0.8)
    for r, row in enumerate(rows):
        _cell_row(p, ty + 14 + r * 17, row, xs, right, bold=r == 0, widths=widths)
    p.draw_line((50, ty + 18), (350, ty + 18), width=0.5)
    p.draw_line((50, ty + 4 * 17 + 4), (350, ty + 4 * 17 + 4), width=0.8)
    b.region(p, (50, ty, 350, ty + 4 * 17 + 4), "TABLE", "rule-only table with an empty cell",
             caption="Table 3: Defects by line and week.", cells=rows)
    b.box(p, (50, 345, 545, 380), "Site details are listed in the grid table below.", "PARAGRAPH",
          scenario="body text")
    b.text(p, (50, 400), "Table 4: Sites.", "CAPTION", size=9, scenario="grid table caption above")
    rows = [["Site", "City", "Lines"], ["Plant 2", "Leeds", "4"], ["Plant 4", "York", "6"]]
    tx, ty, cw, rh = 50, 410, 90, 18
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            p.insert_text((tx + 4 + c * cw, ty + 13 + r * rh), cell, fontsize=9, fontname="hebo" if r == 0 else "helv")
    for r in range(len(rows) + 1):
        p.draw_line((tx, ty + r * rh), (tx + 3 * cw, ty + r * rh), width=0.6)
    for c in range(4):
        p.draw_line((tx + c * cw, ty), (tx + c * cw, ty + len(rows) * rh), width=0.6)
    b.region(p, (tx, ty, tx + 3 * cw, ty + len(rows) * rh), "TABLE", "grid table (one table, not two)",
             caption="Table 4: Sites.", cells=rows)
    b.text(p, (293, 815), "2", "PAGE_NUMBER", size=9, scenario="page number")
    return b.save(path)


# --- v5 (S9): reading structure and mathematics --------------------------------------------------------------------
TWOCOL = {
    "abstract": "Long contexts make language models slow and expensive. We render the context as an image and give "
                "the model visual tokens instead of text tokens, which shortens the input while keeping the "
                "information needed to answer questions.",
    "p1": "Large language models read every token of their input, so the cost of a request grows with the length of "
          "the context. Many applications send the same long documents with every request.",
    "p2": "Rendering text as an image changes this trade-off. A page of text needs far fewer visual tokens than text "
          "tokens, and the image keeps the layout of the page intact.",
    "p3": "Visual tokens are produced by the image encoder of a multimodal model and cost a fixed amount per page. "
          "Because the cost no longer depends on the number of words, the approach is therefore highly desirable for",
    "p4": "improving LLM efficiency. It also avoids the need to retrain the language model, since the encoder is used "
          "as it is.",
    "p5": "Earlier work compresses text by pruning tokens or by summarising the context. Both methods lose "
          "information that a later question may need.",
    "p6": "pdfplumber and PyMuPDF were both used to read the text layer of the test documents before rendering.",
    "p7": "An image encoder splits the page into patches and maps each patch to one visual token. The number of "
          "tokens depends on the resolution of the image.",
    "p8": "In our experiments the compression ratio between text tokens and visual tokens grows steadily with the",
    "p9": "length of the context, which we analyse in the next section of this paper.",
    "p10": "Both settings use the same language model, so differences in accuracy come from the input format alone.",
    "p11": "Table 1 and Figure 1 report the cost and the accuracy of both settings on all four tasks; the image "
           "setting is cheaper on every task with long contexts.",
    "p12": "Each context is rendered on pages of the same size and passed to the encoder in reading order. Pages are "
           "never cropped.",
    "p13": "The encoder was trained for two epochs on the synthetic corpus described in Section 2",
    "p14": "Images were rendered at 300 dpi and stored without compression to avoid artefacts.",
    "p15": "The pipeline has three stages, which are listed below",
}


def make_twocol(path: Path) -> GTDocument:
    """Two-column paper (v5): an author / affiliation block centred across the column gutter, a paragraph continued
    from the foot of the left column to the top of the right column and from the foot of page 1 to the top of
    page 2, a full-width paragraph between two column bands, and look-alikes that must stay separate (a lower-case
    start after a complete sentence, an unpunctuated end followed by a new sentence, a lead-in followed by a list)."""
    t = TWOCOL
    b = _Builder("twocol")
    b.gt.ordered, b.gt.columns = True, {1: 2, 2: 2}
    header = "Proceedings of the Synthetic Layout Workshop 2026"
    p = b.page()
    b.text(p, (50, 30), header, "HEADER", size=8, scenario="running header")
    b.centered(p, 70, "Compressing Long Contexts with Visual Tokens", "DOCUMENT_TITLE", size=17,
               scenario="document title")
    b.box(p, (190, 82, 405, 124), "Ana Lima, Ben Okafor and Chen Wei\nDepartment of Computing, Example University\n"
          "{ana, ben, chen}@example.edu", "DOCUMENT_METADATA", size=9, align=1,
          scenario="author / affiliation block crossing the column gutter")
    b.text(p, (50, 150), "Abstract", "HEADING", size=11, font="hebo", scenario="abstract heading (left column)")
    b.box(p, (50, 156, 287, 250), t["abstract"], "ABSTRACT", scenario="abstract body")
    b.text(p, (50, 272), "1 Introduction", "HEADING", size=11, font="hebo", scenario="numbered section heading")
    b.box(p, (50, 280, 287, 380), t["p1"], "PARAGRAPH", scenario="body paragraph")
    b.box(p, (50, 388, 287, 500), t["p2"], "PARAGRAPH", scenario="body paragraph")
    b.box(p, (50, 508, 287, 640), t["p3"], "PARAGRAPH",
          scenario="paragraph ending mid-sentence at the foot of the left column")
    b.box(p, (308, 142, 545, 220), t["p4"], "PARAGRAPH", continues=t["p3"],
          scenario="continuation at the top of the right column")
    b.text(p, (308, 240), "2 Related Work", "HEADING", size=11, font="hebo", scenario="numbered section heading")
    b.box(p, (308, 248, 545, 340), t["p5"], "PARAGRAPH", scenario="body paragraph")
    b.box(p, (308, 348, 545, 420), t["p6"], "PARAGRAPH",
          scenario="lower-case start after a complete sentence (not a continuation)")
    b.text(p, (308, 440), "2.1 Visual tokens", "SUBHEADING", size=10, font="hebo", scenario="numbered subheading")
    b.box(p, (308, 448, 545, 540), t["p7"], "PARAGRAPH", scenario="body paragraph")
    b.box(p, (308, 548, 545, 640), t["p8"], "PARAGRAPH", scenario="paragraph ending mid-sentence at the foot of page 1")
    b.text(p, (293, 815), "1", "PAGE_NUMBER", size=9, scenario="page number")
    p = b.page()
    b.text(p, (50, 30), header, "HEADER", size=8, scenario="running header (repeated)")
    b.box(p, (50, 60, 287, 130), t["p9"], "PARAGRAPH", continues=t["p8"],
          scenario="continuation at the top of the next page")
    b.box(p, (308, 60, 545, 130), t["p10"], "PARAGRAPH", scenario="right column, upper band")
    b.box(p, (50, 150, 545, 200), t["p11"], "PARAGRAPH", scenario="full-width paragraph between two column bands")
    b.text(p, (50, 225), "3 Method", "HEADING", size=11, font="hebo", scenario="heading in the lower band")
    b.box(p, (50, 233, 287, 330), t["p12"], "PARAGRAPH", scenario="body paragraph")
    b.box(p, (50, 338, 287, 420), t["p13"], "PARAGRAPH",
          scenario="ends without punctuation; the next paragraph starts a new sentence (not a continuation)")
    b.box(p, (308, 216, 545, 300), t["p14"], "PARAGRAPH", scenario="right column, lower band")
    b.box(p, (308, 308, 545, 360), t["p15"], "PARAGRAPH", scenario="lead-in without punctuation before a list")
    b.box(p, (308, 366, 545, 420), "- Render the context as an image.\n- Encode the image into visual tokens.\n"
          "- Answer the query from the visual tokens.", "LIST", scenario="dash bullet list after a lead-in")
    b.text(p, (293, 815), "2", "PAGE_NUMBER", size=9, scenario="page number")
    return b.save(path)


THREECOL = {
    "a1": "Water samples were taken at forty sites along the river every month from January to June.",
    "a2": "Each sample was cooled within one hour and analysed in the regional laboratory for nitrate, phosphate and",
    "a3": "dissolved oxygen, using the same methods at every site.",
    "a4": "Nitrate levels fell at most sites, while phosphate stayed close to the values of the previous survey.",
    "a5": "Sites below the treatment plant showed the largest change after the upgrade of the plant in March.",
    "a6": "The survey will continue next year with ten additional sites in the upper catchment.",
}


def make_threecol(path: Path) -> GTDocument:
    """Three-column title page (v5): three author / affiliation blocks side by side above a three-column body, with
    a paragraph continued from the foot of column 1 to the top of column 2."""
    t = THREECOL
    b = _Builder("threecol")
    b.gt.ordered, b.gt.columns = True, {1: 3}
    p = b.page()
    b.centered(p, 60, "Regional Water Quality Survey 2026", "DOCUMENT_TITLE", size=18, scenario="document title")
    for x0, x1, who in ((40, 205, "Priya Nair\nHydrology Institute\npriya@example.org"),
                        (215, 380, "Tom Berg\nCoastal Research Centre\ntom@example.org"),
                        (390, 555, "Lena Vogel\nEnvironmental Agency\nlena@example.org")):
        b.box(p, (x0, 78, x1, 118), who, "DOCUMENT_METADATA", size=9, align=1,
              scenario="one of three author blocks side by side")
    b.text(p, (40, 150), "1 Sampling", "HEADING", size=11, font="hebo", scenario="heading, column 1")
    b.box(p, (40, 158, 205, 260), t["a1"], "PARAGRAPH", scenario="column 1")
    b.box(p, (40, 268, 205, 400), t["a2"], "PARAGRAPH", scenario="ends mid-sentence at the foot of column 1")
    b.box(p, (215, 141, 380, 220), t["a3"], "PARAGRAPH", continues=t["a2"],
          scenario="continuation at the top of column 2")
    b.text(p, (215, 240), "2 Results", "HEADING", size=11, font="hebo", scenario="heading, column 2")
    b.box(p, (215, 248, 380, 360), t["a4"], "PARAGRAPH", scenario="column 2")
    b.box(p, (390, 141, 555, 240), t["a5"], "PARAGRAPH", scenario="column 3")
    b.text(p, (390, 260), "3 Outlook", "HEADING", size=11, font="hebo", scenario="heading, column 3")
    b.box(p, (390, 268, 555, 380), t["a6"], "PARAGRAPH", scenario="column 3")
    b.text(p, (293, 815), "1", "PAGE_NUMBER", size=9, scenario="page number")
    return b.save(path)


def make_equations(path: Path) -> GTDocument:
    """Mathematics (v5): display equations with sub/superscripts and equation numbers, a stacked fraction drawn as
    three fragments (one group), a display equation followed by a short qualifier, a mapping with a colon that must
    not become KEY_VALUE next to a real key-value block, paragraphs with inline maths and maths-free paragraphs with
    digits, a range, a percentage and an e-mail address."""
    b = _Builder("equations")
    b.gt.ordered, b.gt.columns = True, {1: 1}
    p = b.page()
    b.text(p, (50, 70), "4 Cost Model", "HEADING", size=12, font="hebo", scenario="numbered section heading")
    b.box(p, (50, 80, 545, 120), "Let the context be a sequence of m text tokens and let the query have |q| tokens. "
          "Rendering the context as an image costs k visual tokens, with k ≪ m in practice.", "PARAGRAPH",
          font=MATH_FONT, math=["|q|", "k ≪ m"], scenario="paragraph with inline maths")
    b.math(p, (230, 150), [("T", ""), ("img", "sub"), (" = k + |q|", "")], number=(520, "(1)"),
           scenario="display equation with a subscript and an equation number")
    b.box(p, (50, 165, 545, 195), "The text-only baseline instead reads all m + |q| tokens of the context and the "
          "query.", "PARAGRAPH", font=MATH_FONT, math=["m + |q|"], scenario="paragraph with an inline sum")
    b.math(p, (230, 222), [("T", ""), ("text", "sub"), (" = m + |q|", "")], number=(520, "(2)"),
           scenario="display equation with a subscript and an equation number")
    # stacked fraction: numerator, main line (left and right of the bar), denominator, drawn as separate fragments
    b.math(p, (243, 254), [("T", ""), ("text", "sub")], group="rho", scenario="fraction numerator (fragment)")
    p.draw_line((240, 259), (275, 259), width=0.6)
    b._font(p, MATH_FONT)
    p.insert_text((210, 263), "ρ =", fontsize=11, fontname=MATH_FONT)
    p.insert_text((280, 263), "≈ m / k", fontsize=11, fontname=MATH_FONT)
    b.gt.items.append(GTItem(1, "EQUATION", text="ρ = ≈ m / k", group="rho", math_text="ρ = ≈ m / k",
                             scenario="fraction: main line left and right of the bar (fragment)"))
    b.math(p, (246, 275), [("T", ""), ("img", "sub")], group="rho", scenario="fraction denominator (fragment)")
    b.math(p, (230, 310), [("T", ""), ("img", "sub"), (" = k + |q|,", "")],
           scenario="display equation followed by a short qualifier in the same block")
    p.insert_text((230, 325), "with k ≪ m possible in practice.", fontsize=11, fontname=MATH_FONT)
    item = b.gt.items[-1]
    item.text += "\nwith k ≪ m possible in practice."
    item.math_text += " with k ≪ m possible in practice."
    b.text(p, (250, 360), "f : X → Y", "EQUATION", size=11, font=MATH_FONT, math_text="f : X → Y",
           scenario="mapping with a colon (not KEY_VALUE)")
    b.box(p, (50, 380, 300, 420), "Dataset: Synthetic contexts\nVisual tokens: 256", "KEY_VALUE",
          scenario="real key-value block next to the maths")
    b.math(p, (240, 450), [("E = mc", ""), ("2", "sup")], number=(520, "(3)"),
           scenario="display equation with a superscript")
    b.box(p, (50, 470, 545, 510), "The 2024-2025 budget rose by 5% to 3.2 million euros (see Table 2), and questions "
          "can be sent to info@example.org at any time.", "PARAGRAPH", math=[],
          scenario="digits, a range, a percentage and an e-mail address (no maths)")
    b.box(p, (50, 518, 545, 548), "Section 3.1 compares models A and B on pages 10-12 of the report.", "PARAGRAPH",
          math=[], scenario="section number, single capital letters and a page range (no maths)")
    b.box(p, (50, 556, 545, 596), "With a compression ratio of ρ ≈ m / k the image setting is cheaper whenever "
          "m ≫ |q| holds for the request.", "PARAGRAPH", font=MATH_FONT, math=["ρ ≈ m / k", "m ≫ |q|"],
          scenario="paragraph with Greek and relation symbols inline")
    return b.save(path)


def make_mixed(path: Path) -> GTDocument:
    """MIXED page (v5): digital text plus a raster figure whose text is only in the picture (needs OCR)."""
    b = _Builder("mixed", source="mixed")
    b.gt.ordered, b.gt.columns = True, {1: 1}
    p = b.page()
    b.text(p, (50, 60), "Field Inspection Notes", "DOCUMENT_TITLE", size=18, font="hebo", scenario="document title")
    b.box(p, (50, 75, 545, 115), "The inspection covered the pumps, the control cabinet and the inlet screens. All "
          "findings are listed below with a photograph of the station.", "PARAGRAPH", scenario="digital body text")
    src = pymupdf.open()
    sp = src.new_page(width=300, height=160)
    sp.draw_rect(sp.rect, fill=(0.92, 0.95, 0.97), color=None)
    for k in range(4):
        sp.draw_rect(pymupdf.Rect(20 + k * 65, 80, 70 + k * 65, 145), fill=(0.55, 0.6, 0.7), color=None)
    sp.insert_text((20, 50), "PUMP STATION 4", fontsize=24, fontname="hebo")
    pix = sp.get_pixmap(dpi=200)
    src.close()
    p.insert_image(pymupdf.Rect(50, 130, 350, 290), stream=pix.tobytes("png"))
    b.gt.items.append(GTItem(1, "FIGURE_TEXT", text="PUMP STATION 4", scenario="text inside a raster figure (OCR)"))
    b.region(p, (50, 130, 350, 290), "IMAGE", "raster figure containing text",
             caption="Figure 1: Pump station 4 after the inspection.")
    b.text(p, (50, 305), "Figure 1: Pump station 4 after the inspection.", "CAPTION", size=9,
           scenario="figure caption below a raster figure")
    b.box(p, (50, 318, 545, 360), "Screen 2 was blocked and has been cleaned. The control cabinet needs a new door "
          "seal before the winter.", "PARAGRAPH", scenario="digital body text after the figure")
    return b.save(path)


MAKERS: dict[str, Callable[[Path], GTDocument]] = {
    "paper.pdf": make_paper,
    "report.pdf": make_report,
    "report_scanned.pdf": make_report_scanned,
    "slides.pdf": make_slides,
    "form.pdf": make_form,
    "figures.pdf": make_figures,  # v2
    "raster.pdf": make_raster,  # v2
    "special.pdf": make_special,  # v3
    "special_scanned.pdf": make_special_scanned,  # v3
    "tables.pdf": make_tables,  # v4
    "twocol.pdf": make_twocol,  # v5
    "threecol.pdf": make_threecol,  # v5
    "equations.pdf": make_equations,  # v5
    "mixed.pdf": make_mixed,  # v5
}
V2_DOCUMENTS = ("paper", "report", "report_scanned", "slides", "form", "figures", "raster")
V3_DOCUMENTS = V2_DOCUMENTS + ("special", "special_scanned")
V4_DOCUMENTS = V3_DOCUMENTS + ("tables",)
MULTI_COLUMN_DOCUMENTS = ("paper", "twocol", "threecol")  # v5 report subsets
FORM_REPORT_DOCUMENTS = ("report", "report_scanned", "form")
V1_DOCUMENTS = ("paper", "report", "report_scanned", "slides", "form")


def build_dataset(folder: Path, names: list[str] | None = None) -> list[tuple[Path, GTDocument]]:
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, make in MAKERS.items():
        if names is None or name in names:
            out.append((folder / name, make(folder / name)))
    return out
