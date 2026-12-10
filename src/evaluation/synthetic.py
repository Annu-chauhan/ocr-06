"""Synthetic test PDFs with ground truth (digital, table, scanned, mixed, corrupted).

TESTING ONLY: used by the automated test-suite and the evaluation harness (isolated output dir).
Never part of the user upload workflow.
"""

from __future__ import annotations

import os
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

A4 = pymupdf.paper_rect("a4")  # 595 x 842 pt
MARGIN = 60

PARA_1 = (
    "This Service Agreement is entered into between ACME Corporation and Globex Limited. "
    "The provider agrees to deliver document processing services with reasonable care and skill, "
    "and the customer agrees to provide accurate source documents in a timely manner."
)
PARA_2 = (
    "Payment must be completed within 30 days of the invoice date. Late payments may incur "
    "interest at the statutory rate, and the provider may suspend services after written notice."
)
PARA_3 = (
    "The services include ingestion, extraction and validation of business documents. "
    "Each delivered dataset is reviewed for completeness before it is released to the customer."
)
KV_LINES = [
    "Invoice Number: INV-2024-001",
    "Invoice Date: 2024-03-15",
    "Customer: Globex Ltd",
    "Total Amount: 1,250.00",
]
LIST_LINES = [  # "-" bullets: base-14 Helvetica has no extractable bullet glyph mapping
    "- Document ingestion and validation",
    "- Text and table extraction",
    "- Quality review of extracted data",
]
AMBIGUOUS_LINES = ["Batch 7 QC 14/03 ok", "Ref 2231 rev B"]
TABLE_ROWS = [
    ["Item", "Quantity", "Unit Price", "Date"],
    ["Scanning service", "120", "0.50", "2024-03-01"],
    ["OCR processing", "120", "1.25", "2024-03-02"],
    ["Data validation", "40", "2.00", "2024-03-05"],
    ["Report generation", "1", "150.00", "2024-03-07"],
]
TABLE_PARAGRAPH = "All prices are in USD and exclude applicable taxes. Payment must be completed within 30 days."


@dataclass
class GroundTruth:
    """What a correct pipeline should find in a generated PDF."""

    filename: str
    page_types: list[str]
    page_texts: list[str] = field(default_factory=list)  # visible text per page (reading order)
    tables: list[list[list[str]]] = field(default_factory=list)
    labeled: list[tuple[str, str]] = field(default_factory=list)  # (snippet, STRUCTURED|UNSTRUCTURED)


class _Writer:
    """Minimal top-down text writer on a PyMuPDF page."""

    def __init__(self, page: pymupdf.Page) -> None:
        self.page = page
        self.y = MARGIN + 30.0
        self.lines: list[str] = []

    def text(self, lines: list[str], size: float = 11, bold: bool = False, gap_after: float = 1.6) -> None:
        font = "hebo" if bold else "helv"
        for line in lines:
            self.y += size * 1.25
            self.page.insert_text((MARGIN, self.y), line, fontsize=size, fontname=font)
            self.lines.append(line)
        self.y += size * gap_after

    def paragraph(self, text: str, size: float = 11) -> None:
        self.text(textwrap.wrap(text, width=88), size=size)


def _header_footer(page: pymupdf.Page, page_no: int, total: int) -> None:
    page.insert_text((MARGIN, 32), "ACME Corporation - Confidential", fontsize=8, fontname="helv")
    page.insert_text((A4.width / 2 - 25, A4.height - 28), f"Page {page_no} of {total}", fontsize=8, fontname="helv")


def _draw_table(page: pymupdf.Page, top: float, rows: list[list[str]]) -> float:
    col_w = (A4.width - 2 * MARGIN) / len(rows[0])
    row_h = 22.0
    for r, row in enumerate(rows):
        y0 = top + r * row_h
        for c, cell in enumerate(row):
            x0 = MARGIN + c * col_w
            page.insert_text((x0 + 5, y0 + 15), cell, fontsize=10, fontname="hebo" if r == 0 else "helv")
    bottom = top + len(rows) * row_h
    for r in range(len(rows) + 1):
        page.draw_line((MARGIN, top + r * row_h), (A4.width - MARGIN, top + r * row_h), width=0.8)
    for c in range(len(rows[0]) + 1):
        x = MARGIN + c * col_w
        page.draw_line((x, top), (x, bottom), width=0.8)
    return bottom


def _report_page_1(doc: pymupdf.Document, total: int) -> str:
    page = doc.new_page(width=A4.width, height=A4.height)
    w = _Writer(page)
    w.text(["Service Agreement"], size=20, bold=True)
    w.paragraph(PARA_1)
    w.text(["1. Payment Terms"], size=14, bold=True)
    w.paragraph(PARA_2)
    w.text(KV_LINES)
    _header_footer(page, 1, total)
    return "\n".join(w.lines)


def _report_page_2(doc: pymupdf.Document, page_no: int, total: int) -> str:
    page = doc.new_page(width=A4.width, height=A4.height)
    w = _Writer(page)
    w.text(["2. Scope of Services"], size=14, bold=True)
    w.paragraph(PARA_3)
    w.text(LIST_LINES)
    w.text(AMBIGUOUS_LINES[:1])
    w.text(AMBIGUOUS_LINES[1:])
    _header_footer(page, page_no, total)
    return "\n".join(w.lines)


def _table_page(doc: pymupdf.Document) -> str:
    page = doc.new_page(width=A4.width, height=A4.height)
    w = _Writer(page)
    w.text(["Invoice Line Items"], size=16, bold=True)
    bottom = _draw_table(page, w.y, TABLE_ROWS)
    w.y = bottom + 10
    w.paragraph(TABLE_PARAGRAPH)
    return "\n".join(["Invoice Line Items", *(" ".join(r) for r in TABLE_ROWS), TABLE_PARAGRAPH])


_REPORT_LABELS = [
    ("Service Agreement", "UNSTRUCTURED"),
    ("entered into between ACME", "UNSTRUCTURED"),
    ("Payment must be completed within 30 days of the invoice", "UNSTRUCTURED"),
    ("Invoice Number: INV-2024-001", "STRUCTURED"),
    ("The services include ingestion", "UNSTRUCTURED"),
    ("Document ingestion and validation", "UNSTRUCTURED"),
]


def make_digital_report(path: Path) -> GroundTruth:
    doc = pymupdf.open()
    t1 = _report_page_1(doc, 2)
    t2 = _report_page_2(doc, 2, 2)
    doc.set_metadata({"title": "Service Agreement", "author": "Synthetic Generator"})
    doc.save(path)
    doc.close()
    return GroundTruth(path.name, ["DIGITAL", "DIGITAL"], [t1, t2], labeled=list(_REPORT_LABELS))


def make_digital_table(path: Path) -> GroundTruth:
    doc = pymupdf.open()
    text = _table_page(doc)
    doc.save(path)
    doc.close()
    return GroundTruth(
        path.name, ["DIGITAL"], [text], tables=[TABLE_ROWS],
        labeled=[("Scanning service", "STRUCTURED"), ("All prices are in USD", "UNSTRUCTURED")],
    )


def _rasterise_into(dst: pymupdf.Document, src_page: pymupdf.Page, dpi: int = 200) -> None:
    pix = src_page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    page = dst.new_page(width=src_page.rect.width, height=src_page.rect.height)
    page.insert_image(page.rect, stream=pix.tobytes("png"))


def make_scanned(path: Path, dpi: int = 200) -> GroundTruth:
    """Image-only PDF produced by rasterising the digital report (simulates a scan)."""
    src = pymupdf.open()
    t1 = _report_page_1(src, 2)
    t2 = _report_page_2(src, 2, 2)
    out = pymupdf.open()
    for p in src:
        _rasterise_into(out, p, dpi)
    out.save(path)
    out.close()
    src.close()
    return GroundTruth(path.name, ["SCANNED", "SCANNED"], [t1, t2], labeled=list(_REPORT_LABELS))


def make_mixed(path: Path, dpi: int = 200) -> GroundTruth:
    """Page 1 digital, page 2 scanned (image only), page 3 digital text + embedded scanned region."""
    out = pymupdf.open()
    t1 = _report_page_1(out, 3)

    src = pymupdf.open()
    t2 = _table_page(src)
    _rasterise_into(out, src[0], dpi)
    src.close()

    page3 = out.new_page(width=A4.width, height=A4.height)
    w = _Writer(page3)
    w.text(["3. Signatures"], size=14, bold=True)
    w.paragraph(PARA_3)
    # Embedded "scanned" region: rasterised block of text covering the lower half of the page
    stamp_src = pymupdf.open()
    sp = stamp_src.new_page(width=A4.width - 2 * MARGIN, height=380)
    sw = _Writer(sp)
    sw.y = 10
    sw.text(["Scanned Approval Note"], size=14, bold=True)
    sw.paragraph("Approved by the finance department after review of all supporting documents.")
    pix = sp.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    page3.insert_image(pymupdf.Rect(MARGIN, 400, A4.width - MARGIN, 780), stream=pix.tobytes("png"))
    stamp_src.close()
    t3 = "\n".join(w.lines + sw.lines)

    out.save(path)
    out.close()
    return GroundTruth(
        path.name, ["DIGITAL", "SCANNED", "MIXED"], [t1, t2, t3], tables=[TABLE_ROWS],
        labeled=[("entered into between ACME", "UNSTRUCTURED"), ("Invoice Number: INV-2024-001", "STRUCTURED")],
    )


QUESTION_PAPER = [
    ("Section A - Algorithms (Answer all questions)", 13, True),
    ("Q1. Write an algorithm to find the factorial of a number n.", 11, False),
    ("(a) Using iteration (b) Using recursion (c) Both (d) None of these", 11, False),
    ("Q2. Which data structure is used for breadth first search of a graph?", 11, False),
    ("(a) Stack (b) Queue (c) Heap (d) Binary tree", 11, False),
    ("Q3. Swap two numbers a and b without using a third variable.", 11, False),
    ("Q4. Check whether a given number n is prime and print the result.", 11, False),
    ("Q5. Print the first n terms of the Fibonacci series starting from 0 and 1.", 11, False),
    ("Marks: 5 each. Time allowed: 3 hours. Maximum marks: 25", 10, False),
]
MATH_LINES = [
    ("Worked Examples", 14, True),
    ("1) fact = 1; for i = 1 to n: fact = fact * i", 11, False),
    ("2) a = a + b, b = a - b, a = a - b", 11, False),
    ("3) if n % i == 0 then n is not prime", 11, False),
    ("4) sum = a + b; a = b; b = sum", 11, False),
    ("5) x^2 + y^2 = z^2 and (a + b)^2 = a^2 + 2ab + b^2", 11, False),
    ("6) T(n) = 2T(n/2) + O(n) gives O(n log n)", 11, False),
    ("7) Area = 3.14 * r * r; for r = 2.5 the area is 19.63", 11, False),
]


def _lines_page(path: Path, lines: list[tuple[str, float, bool]]) -> GroundTruth:
    doc = pymupdf.open()
    w = _Writer(doc.new_page(width=A4.width, height=A4.height))
    for text, size, bold in lines:
        w.text([text], size=size, bold=bold, gap_after=0.9)
    doc.save(path)
    doc.close()
    return GroundTruth(path.name, ["DIGITAL"], ["\n".join(w.lines)])


def make_question_paper(path: Path) -> GroundTruth:
    """Printed question paper (numbered questions with options)."""
    return _lines_page(path, QUESTION_PAPER)


def make_math_page(path: Path) -> GroundTruth:
    """Printed algorithm steps and formulas (symbols, operators, exponents)."""
    return _lines_page(path, MATH_LINES)


def make_multipage(path: Path, pages: int = 6) -> GroundTruth:
    doc = pymupdf.open()
    texts = []
    for i in range(pages):
        texts.append(_report_page_1(doc, pages) if i % 2 == 0 else _report_page_2(doc, i + 1, pages))
    doc.save(path)
    doc.close()
    return GroundTruth(path.name, ["DIGITAL"] * pages, texts)


def make_corrupted(path: Path) -> GroundTruth:
    """Has a PDF header but the body is garbage: cannot be opened as a PDF."""
    path.write_bytes(b"%PDF-1.7\n" + os.urandom(2048))
    return GroundTruth(path.name, [])


def make_truncated(path: Path, keep_fraction: float = 0.35) -> GroundTruth:
    tmp = path.with_suffix(".full.tmp")
    make_digital_report(tmp)
    data = tmp.read_bytes()
    tmp.unlink()
    path.write_bytes(data[: int(len(data) * keep_fraction)])
    return GroundTruth(path.name, [])


def make_encrypted(path: Path) -> GroundTruth:
    doc = pymupdf.open()
    _report_page_1(doc, 1)
    doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner")
    doc.close()
    return GroundTruth(path.name, [])
