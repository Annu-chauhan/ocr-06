"""Test documents for stress runs.

* Synthetic documents have *varied* content per file (seeded), so every file has a unique hash
  (no duplicate skipping) and unique text (the classification cache cannot answer later documents
  from earlier ones, which would understate LLM load). Each carries ground truth.
* Large documents are scanned-style pages with mild scanner noise (incompressible), sized below
  the configured upload limit.
* Real PDFs (--source-dir) are copied, never moved or modified; duplicates are refused before
  anything is copied.
"""

from __future__ import annotations

import io
import os
import random
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from PIL import Image

from src.evaluation.synthetic import A4, MARGIN, GroundTruth, _draw_table, _header_footer, _rasterise_into, _Writer
from src.ingestion import compute_sha256
from tests.stress.config import SafetyError

KINDS = ("digital", "scanned", "mixed")

_COMPANIES = ["Northwind Traders", "Contoso Logistics", "Fabrikam Metals", "Tailspin Freight", "Litware Systems",
              "Adatum Health", "Proseware Labs", "Wingtip Supplies", "Coho Energy", "Lucerne Publishing"]
_SERVICES = ["document scanning", "invoice reconciliation", "freight auditing", "records digitisation",
             "contract review", "data validation", "archive indexing", "claims processing"]
_ITEMS = ["Scanning batch", "OCR processing", "Manual review", "Data entry", "Archive retrieval",
          "Quality check", "Courier pickup", "Report export", "Index update", "Storage month"]
_CITIES = ["Pune", "Leeds", "Austin", "Lyon", "Osaka", "Perth", "Quito", "Turin", "Gdansk", "Accra"]


@dataclass
class TestDoc:
    __test__ = False  # not a pytest test class

    path: Path
    kind: str                      # digital | scanned | mixed | large | real | over_limit
    pages: int | None
    size_bytes: int
    sha256: str
    truth: GroundTruth | None = None
    original: str | None = None    # source path of a copied real PDF
    expect_rejection: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["path"] = str(self.path)
        return d


@dataclass
class _Content:
    uid: str
    title: str
    para1: str
    heading: str
    para2: str
    kv: list[str]
    bullets: list[str]
    table: list[list[str]]
    table_note: str
    labels: list[tuple[str, str]] = field(default_factory=list)


def _content(rng: random.Random, uid: str) -> _Content:
    a, b = rng.sample(_COMPANIES, 2)
    svc, svc2 = rng.sample(_SERVICES, 2)
    days, rate = rng.choice([15, 30, 45, 60]), rng.choice([1.5, 2.0, 2.5, 3.0])
    para1 = (f"This agreement between {a} and {b} covers {svc} for the {rng.choice(_CITIES)} office. "
             f"{a} will deliver the work with reasonable care and report progress every {rng.randint(2, 9)} weeks, "
             f"while {b} provides complete source material on time.")
    para2 = (f"Invoices are payable within {days} days. Overdue amounts accrue interest of {rate} percent per month "
             f"and {a} may pause {svc2} after written notice to {b}.")
    amount = f"{rng.randint(1, 98)},{rng.randint(100, 999)}.{rng.randint(10, 99)}"
    kv = [f"Invoice Number: INV-{uid}", f"Invoice Date: 2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
          f"Customer: {b}", f"Total Amount: {amount}"]
    bullets = [f"- {s.capitalize()} for {rng.choice(_CITIES)}" for s in rng.sample(_SERVICES, 3)]
    rows = [["Item", "Quantity", "Unit Price", "Date"]]
    for item in rng.sample(_ITEMS, 4):
        rows.append([item, str(rng.randint(1, 400)), f"{rng.randint(1, 250)}.{rng.randint(0, 99):02d}",
                     f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"])
    c = _Content(uid=uid, title=f"Service Agreement {uid}", para1=para1, heading="1. Payment Terms",
                 para2=para2, kv=kv, bullets=bullets, table=rows,
                 table_note=f"Prices are in USD for order {uid} and exclude applicable taxes.")
    c.labels = [(kv[0], "STRUCTURED"), (kv[3], "STRUCTURED"), (" ".join(para1.split()[:6]), "UNSTRUCTURED"),
                (" ".join(para2.split()[:5]), "UNSTRUCTURED")]
    return c


def _text_page(doc: pymupdf.Document, c: _Content, page_no: int, total: int) -> str:
    page = doc.new_page(width=A4.width, height=A4.height)
    w = _Writer(page)
    w.text([c.title], size=18, bold=True)
    w.paragraph(c.para1)
    w.text([c.heading], size=14, bold=True)
    w.paragraph(c.para2)
    w.text(c.kv)
    w.text(c.bullets)
    _header_footer(page, page_no, total)
    return "\n".join(w.lines)


def _table_page(doc: pymupdf.Document, c: _Content) -> str:
    page = doc.new_page(width=A4.width, height=A4.height)
    w = _Writer(page)
    w.text(["Invoice Line Items"], size=16, bold=True)
    w.y = _draw_table(page, w.y, c.table) + 10
    w.paragraph(c.table_note)
    return "\n".join(["Invoice Line Items", *(" ".join(r) for r in c.table), *w.lines[1:]])


def _stamp(path: Path, uid: str) -> None:
    """Unique metadata so even identical layouts never share a file hash."""
    with pymupdf.open(path) as doc:
        doc.set_metadata({"title": f"Stress test document {uid}", "keywords": uid, "creator": "tests.stress"})
        doc.saveIncr()


def make_varied(path: Path, kind: str, seed: int, dpi: int = 200) -> GroundTruth:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    rng = random.Random(seed)
    uid = f"{seed:05d}{uuid.uuid4().hex[:6].upper()}"
    c = _content(rng, uid)
    if kind == "digital":
        doc = pymupdf.open()
        texts = [_text_page(doc, c, 1, 2), _table_page(doc, c)]
        types = ["DIGITAL", "DIGITAL"]
    elif kind == "scanned":
        src = pymupdf.open()
        texts = [_text_page(src, c, 1, 2), _table_page(src, c)]
        doc = pymupdf.open()
        for p in src:
            _rasterise_into(doc, p, dpi)
        src.close()
        types = ["SCANNED", "SCANNED"]
    else:  # mixed: digital page, scanned table page, digital text + embedded scanned region
        doc = pymupdf.open()
        texts = [_text_page(doc, c, 1, 3)]
        src = pymupdf.open()
        texts.append(_table_page(src, c))
        _rasterise_into(doc, src[0], dpi)
        src.close()
        page3 = doc.new_page(width=A4.width, height=A4.height)
        w = _Writer(page3)
        w.text(["3. Approval"], size=14, bold=True)
        w.paragraph(c.table_note)
        stamp = pymupdf.open()
        sp = stamp.new_page(width=A4.width - 2 * MARGIN, height=380)
        sw = _Writer(sp)
        sw.y = 10
        sw.text(["Scanned Approval Note"], size=14, bold=True)
        sw.paragraph(f"Approved for {c.kv[2].split(': ')[1]} after review of order {uid}.")
        page3.insert_image(pymupdf.Rect(MARGIN, 400, A4.width - MARGIN, 780),
                           stream=sp.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY).tobytes("png"))
        stamp.close()
        texts.append("\n".join(w.lines + sw.lines))
        types = ["DIGITAL", "SCANNED", "MIXED"]
    doc.save(path)
    doc.close()
    _stamp(path, uid)
    return GroundTruth(path.name, types, texts, tables=[c.table], labeled=list(c.labels))


def _doc(path: Path, kind: str, truth: GroundTruth | None = None, **kw: Any) -> TestDoc:
    with pymupdf.open(path) as d:
        pages = d.page_count
    return TestDoc(path=path, kind=kind, pages=pages, size_bytes=path.stat().st_size,
                   sha256=compute_sha256(path), truth=truth, **kw)


def assert_unique(docs: list[TestDoc]) -> None:
    seen: dict[str, Path] = {}
    for d in docs:
        if d.sha256 in seen:
            raise SafetyError(f"duplicate content: {d.path.name} == {seen[d.sha256].name} (would be skipped as duplicate)")
        seen[d.sha256] = d.path


def generate_synthetic(out_dir: Path, count: int, kinds: tuple[str, ...] = KINDS, seed: int = 1) -> list[TestDoc]:
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = []
    for i in range(count):
        kind = kinds[i % len(kinds)]
        path = out_dir / f"stress_{seed + i:05d}_{kind}.pdf"
        if path.exists():
            raise SafetyError(f"refusing to overwrite {path}")
        docs.append(_doc(path, kind, make_varied(path, kind, seed + i)))
    assert_unique(docs)
    return docs


# ---------------- large and over-limit documents ----------------

def _noisy_png(page: pymupdf.Page, dpi: int, rng: np.random.Generator, sigma: float) -> bytes:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).astype(np.int16)
    arr = np.clip(arr + rng.normal(0, sigma, arr.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "L").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _build_large(path: Path, budget: float, *, dpi: int, sigma: float, seed: int, max_pages: int, uid: str) -> list[str]:
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    out, texts, written = pymupdf.open(), [], 0
    while len(texts) < max_pages:
        src = pymupdf.open()
        c = _content(rng, f"{uid}-{len(texts) + 1}")
        text = _text_page(src, c, len(texts) + 1, max_pages) if len(texts) % 2 == 0 else _table_page(src, c)
        png = _noisy_png(src[0], dpi, nrng, sigma)
        remaining = budget - written
        page_dpi = dpi
        while len(png) > remaining:  # fill the remaining budget with a lower-DPI page
            page_dpi = int(page_dpi * min((remaining / len(png)) ** 0.5, 0.95))
            if page_dpi < 72:
                break
            png = _noisy_png(src[0], page_dpi, nrng, sigma)
        src.close()
        if len(png) > remaining:
            break
        page = out.new_page(width=A4.width, height=A4.height)
        page.insert_image(page.rect, stream=png)
        texts.append(text)
        written += len(png)
        if written >= budget * 0.97:
            break
    if not texts:
        out.close()
        raise ValueError(f"budget {budget:.0f} bytes is too small for one page")
    out.set_metadata({"title": f"Large stress document {uid}", "keywords": uid, "creator": "tests.stress"})
    out.save(path)
    out.close()
    return texts


def make_large(path: Path, target_bytes: int, limit_bytes: int, *, dpi: int = 300, sigma: float = 6.0,
               seed: int = 7, max_pages: int = 120) -> TestDoc:
    """Scanned-style document of roughly `target_bytes` (never above it, never above the limit).
    The PDF stores images re-encoded, so the saved size is measured and the build repeated with a
    proportionally smaller budget until it fits."""
    target = min(target_bytes, limit_bytes - 1)
    uid = f"L{seed:04d}{uuid.uuid4().hex[:6].upper()}"
    budget = target * 0.95
    for _ in range(6):
        texts = _build_large(path, budget, dpi=dpi, sigma=sigma, seed=seed, max_pages=max_pages, uid=uid)
        size = path.stat().st_size
        if size <= target:
            return _doc(path, "large", GroundTruth(path.name, ["SCANNED"] * len(texts), texts))
        budget *= target / size * 0.97
        path.unlink()
    raise ValueError(f"could not build a document below {target} bytes")


def make_over_limit(path: Path, limit_bytes: int, extra_bytes: int = 1024 * 1024) -> TestDoc:
    """A valid PDF just above the limit (random embedded file): the server must answer 413."""
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Over-limit stress document", fontsize=12)
    doc.embfile_add("filler.bin", os.urandom(limit_bytes + extra_bytes))
    doc.save(path)
    doc.close()
    return _doc(path, "over_limit", expect_rejection=True)


# ---------------- real PDFs (copied, never modified) ----------------

def copy_sources(source_dir: Path, dest_dir: Path, limit_bytes: int) -> tuple[list[TestDoc], list[dict[str, Any]]]:
    source_dir = source_dir.resolve()
    if not source_dir.is_dir():
        raise SafetyError(f"source directory not found: {source_dir}")
    files = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
    if not files:
        raise SafetyError(f"no .pdf files in {source_dir}")
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in files}
    hashes = {p: compute_sha256(p) for p in files}
    by_hash: dict[str, list[str]] = {}
    for p, h in hashes.items():
        by_hash.setdefault(h, []).append(p.name)
    dups = [names for names in by_hash.values() if len(names) > 1]
    if dups:  # refused before anything is copied
        raise SafetyError(f"duplicate PDFs in {source_dir}: {dups} (remove duplicates; they would be skipped)")

    dest_dir.mkdir(parents=True, exist_ok=False)
    docs, skipped = [], []
    for i, src in enumerate(files, 1):
        size = before[src][0]
        if size > limit_bytes:
            skipped.append({"file": src.name, "size_bytes": size, "reason": "above the configured upload limit"})
            continue
        dest = dest_dir / f"{i:03d}_{src.name}"
        shutil.copy2(src, dest)  # copy, never move
        if compute_sha256(dest) != hashes[src]:
            raise SafetyError(f"copy verification failed for {src.name}")
        try:
            doc = _doc(dest, "real", original=str(src))
        except Exception as exc:  # noqa: BLE001 - unreadable PDFs are still uploaded (expected rejection)
            doc = TestDoc(dest, "real", None, size, hashes[src], original=str(src))
            skipped.append({"file": src.name, "size_bytes": size, "reason": f"not readable locally: {exc}", "uploaded": True})
        docs.append(doc)
    after = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in files}
    if after != before:
        raise SafetyError("a source PDF changed during copying")
    return docs, skipped
