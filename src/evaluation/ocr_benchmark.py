"""OCR configuration benchmark on synthetic and degraded PDFs (testing only; never touches real documents).

Every configuration runs page detection -> parsing -> layout on the SAME pages with the SAME ground
truth. No LLM, no Redis, no network. Results go to a new timestamped directory:
    <evaluation_dir>/ocr_run_<ts>/{corpus/, results.json, summary.json, summary.md}

Metrics per page: CER, WER, mean OCR word confidence, parse latency, layout fragmentation and
reading-order accuracy. Configurations are Settings overrides (defaults below; replace them with
`--configs file.json`, a {"name": {"setting": value}} object).
"""

from __future__ import annotations

import difflib
import io
import json
import statistics
import time
import unicodedata
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pdfplumber
import pymupdf
from PIL import Image, ImageFilter

from src.config.settings import Settings
from src.detection import PageDetector
from src.evaluation import synthetic
from src.layout.analyzer import LayoutAnalyzer
from src.models.document import utc_now
from src.models.elements import DocumentExtraction, ElementType, ExtractionSource
from src.models.detection import PageType
from src.parsing.page_parser import DocumentParser
from src.utils.fileio import atomic_write_text

# Benchmark definition (experiment inputs, not runtime configuration).
DEFAULT_CONFIGS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "psm4": {"ocr_psm": 4},
    "psm6": {"ocr_psm": 6},
    "adaptive_dpi": {"ocr_adaptive_dpi": True},
    "remove_rule_lines": {"ocr_remove_rule_lines": True},
    "denoise": {"ocr_denoise": True},
    "deskew": {"ocr_deskew": True},
    "adaptive_threshold": {"ocr_adaptive_threshold": True},
    "deskew+denoise+adaptive_dpi": {"ocr_deskew": True, "ocr_denoise": True, "ocr_adaptive_dpi": True},
}
# Degradations applied when rasterising digital pages into "scans": (dpi, blur radius, noise sigma,
# JPEG quality, rotation degrees). Seeded => reproducible.
SCAN_VARIANTS: dict[str, tuple[int, float, float, int, float]] = {
    "scan_clean": (200, 0.0, 0.0, 95, 0.0),
    "scan_degraded": (150, 1.0, 18.0, 35, 0.0),
    "scan_skewed": (200, 0.4, 8.0, 70, 2.5),
}
SOURCES: dict[str, Callable[[Path], synthetic.GroundTruth]] = {
    "report": synthetic.make_digital_report,
    "table": synthetic.make_digital_table,
    "question_paper": synthetic.make_question_paper,
    "math": synthetic.make_math_page,
}
NOT_BODY = {ElementType.HEADER, ElementType.FOOTER, ElementType.IMAGE}
LINE_MATCH_MIN = 0.6  # a ground-truth line "is found" when a hypothesis line is at least this similar
SEED = 7


# ---------------- metrics ----------------

def normalize(text: str) -> str:
    """NFKC, table separators removed, whitespace collapsed (case kept)."""
    t = unicodedata.normalize("NFKC", text).replace("|", " ")
    return " ".join(t.split())


def edit_distance(a: list | str, b: list | str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(hyp: str, ref: str) -> float:
    h, r = normalize(hyp), normalize(ref)
    return edit_distance(h, r) / max(1, len(r))


def wer(hyp: str, ref: str) -> float:
    h, r = normalize(hyp).split(), normalize(ref).split()
    return edit_distance(h, r) / max(1, len(r))


def reading_order_accuracy(hyp_lines: list[str], ref_lines: list[str]) -> float | None:
    """Share of consecutive ground-truth lines whose best-matching hypothesis lines keep their order."""
    hyp = [normalize(h).lower() for h in hyp_lines if normalize(h)]
    positions = []
    for ref in (normalize(r).lower() for r in ref_lines):
        if len(ref) < 3:
            continue
        best, best_i = 0.0, None
        for i, h in enumerate(hyp):
            ratio = difflib.SequenceMatcher(None, ref, h, autojunk=False).ratio()
            if ratio > best:
                best, best_i = ratio, i
        if best_i is not None and best >= LINE_MATCH_MIN:
            positions.append(best_i)
    pairs = list(zip(positions, positions[1:]))
    return sum(b >= a for a, b in pairs) / len(pairs) if pairs else None


# ---------------- corpus ----------------

def _degrade(src_page: pymupdf.Page, dst: pymupdf.Document, variant: tuple, rng: np.random.Generator) -> None:
    dpi, blur, noise, quality, angle = variant
    pix = src_page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    if angle:
        img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=255)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    if noise:
        arr = np.asarray(img).astype(np.float64) + rng.normal(0, noise, (img.height, img.width))
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    page = dst.new_page(width=src_page.rect.width, height=src_page.rect.height)
    page.insert_image(page.rect, stream=buf.getvalue())


def build_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Synthetic PDFs + ground truth: digital originals, degraded scans of them, and a mixed PDF."""
    corpus_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(SEED)
    items: list[dict[str, Any]] = []
    for name, make in SOURCES.items():
        digital = corpus_dir / f"{name}__digital.pdf"
        gt = make(digital)
        items.append({"file": digital, "source": name, "variant": "digital", "page_texts": gt.page_texts})
        with pymupdf.open(digital) as src:
            for variant, params in SCAN_VARIANTS.items():
                out = pymupdf.open()
                for page in src:
                    _degrade(page, out, params, rng)
                path = corpus_dir / f"{name}__{variant}.pdf"
                out.save(path)
                out.close()
                items.append({"file": path, "source": name, "variant": variant, "page_texts": gt.page_texts})
    mixed = corpus_dir / "report__mixed.pdf"
    gt = synthetic.make_mixed(mixed)
    items.append({"file": mixed, "source": "report", "variant": "mixed", "page_texts": gt.page_texts})
    return items


# ---------------- running one configuration ----------------

def _config_settings(base: Settings, overrides: dict[str, Any]) -> Settings:
    data = {k: v for k, v in base.model_dump().items() if k in Settings.model_fields}
    return Settings(_env_file=None, **{**data, **overrides})  # validated like any runtime configuration


def run_document(s: Settings, item: dict[str, Any]) -> list[dict[str, Any]]:
    path: Path = item["file"]
    parser, layout = DocumentParser(s), LayoutAnalyzer()
    with pymupdf.open(path) as doc:
        detection = PageDetector(s).detect(doc, f"BENCH_{path.stem}")
    pages, seconds = [], {}
    with pymupdf.open(path) as doc, pdfplumber.open(path) as pdf:
        for det in detection.pages:
            started = time.perf_counter()
            plumber = pdf.pages[det.page_number - 1] if det.page_type != PageType.SCANNED else None
            pages.append(parser.parse_page(doc[det.page_number - 1], plumber, det, detection.document_id))
            seconds[det.page_number] = time.perf_counter() - started
    extraction = layout.analyze(DocumentExtraction(document_id=detection.document_id, pages=pages))
    rows = []
    for page, det in zip(extraction.pages, detection.pages, strict=True):
        ref = item["page_texts"][page.page_number - 1] if page.page_number <= len(item["page_texts"]) else ""
        body = [e for e in page.elements if e.element_type not in NOT_BODY]
        hyp_lines = [ln for e in body for ln in (e.attributes.get("lines") or e.content.splitlines())]
        hyp = "\n".join(e.content for e in body)
        ocr = [e for e in body if e.source == ExtractionSource.TESSERACT]
        rows.append({
            "file": path.name, "source": item["source"], "variant": item["variant"], "page": page.page_number,
            "page_type": det.page_type.value,
            "cer": round(cer(hyp, ref), 4), "wer": round(wer(hyp, ref), 4),
            "ocr_mean_word_confidence": (page.ocr_quality or {}).get("mean_word_confidence"),
            "parse_seconds": round(seconds[page.page_number], 3),
            "body_elements": len(body),
            "short_element_share": round(sum(len(e.content.split()) <= 2 for e in body) / len(body), 3) if body else None,
            "headings": sum(e.element_type == ElementType.HEADING for e in body),
            "reading_order_accuracy": reading_order_accuracy(hyp_lines, ref.splitlines()),
            "ocr_elements": len(ocr),
            "unreliable_elements": sum(bool(e.attributes.get("ocr_unreliable")) for e in ocr),
            "unreliable_page": bool((page.ocr_quality or {}).get("unreliable_page")),
        })
    return rows


# ---------------- summary ----------------

def _mean(values: list[Any]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.fmean(vals), 4) if vals else None


def summarize(results: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, dict[str, Any]]]:
    summary: dict[str, dict[str, dict[str, Any]]] = {}
    for config, rows in results.items():
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            groups[r["variant"]].append(r)
            groups["ALL"].append(r)
        summary[config] = {
            variant: {
                "pages": len(rs),
                "cer": _mean([r["cer"] for r in rs]), "wer": _mean([r["wer"] for r in rs]),
                "ocr_mean_word_confidence": _mean([r["ocr_mean_word_confidence"] for r in rs]),
                "parse_seconds": _mean([r["parse_seconds"] for r in rs]),
                "body_elements": _mean([r["body_elements"] for r in rs]),
                "short_element_share": _mean([r["short_element_share"] for r in rs]),
                "reading_order_accuracy": _mean([r["reading_order_accuracy"] for r in rs]),
                "unreliable_pages": sum(r["unreliable_page"] for r in rs),
            }
            for variant, rs in groups.items()
        }
    return summary


def summary_markdown(summary: dict[str, dict[str, dict[str, Any]]], configs: dict[str, dict[str, Any]]) -> str:
    variants = sorted({v for cfg in summary.values() for v in cfg}, key=lambda v: (v == "ALL", v))
    fmt = lambda v: "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = ["# OCR configuration benchmark", "",
             "Synthetic and degraded pages; identical ground truth for every configuration. Lower CER/WER is "
             "better; reading order and confidence: higher is better.", "", "## Configurations", ""]
    lines += [f"- `{name}`: {json.dumps(cfg) if cfg else 'current defaults'}" for name, cfg in configs.items()]
    keys = ["cer", "wer", "ocr_mean_word_confidence", "reading_order_accuracy", "body_elements",
            "short_element_share", "parse_seconds", "unreliable_pages"]
    for variant in variants:
        lines += ["", f"## {variant}", "", "| config | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
        for config, by_variant in summary.items():
            row = by_variant.get(variant)
            if row:
                lines.append(f"| {config} | " + " | ".join(fmt(row[k]) for k in keys) + " |")
    return "\n".join(lines) + "\n"


def run_ocr_benchmark(settings: Settings, configs: dict[str, dict[str, Any]] | None = None,
                      log: Callable[[str], None] = print) -> tuple[dict[str, Any], Path]:
    configs = configs or DEFAULT_CONFIGS
    ts = utc_now().strftime("%Y%m%dT%H%M%S%f")
    root = settings.evaluation_dir / f"ocr_run_{ts}"
    root.mkdir(parents=True, exist_ok=False)  # new directory every run: nothing is overwritten
    corpus = build_corpus(root / "corpus")
    log(f"corpus: {len(corpus)} PDFs, {sum(len(c['page_texts']) for c in corpus)} pages -> {root}")
    results: dict[str, list[dict[str, Any]]] = {}
    for name, overrides in configs.items():
        s = _config_settings(settings, overrides)
        started = time.perf_counter()
        results[name] = [row for item in corpus for row in run_document(s, item)]
        log(f"  {name}: {len(results[name])} pages in {time.perf_counter() - started:.1f}s")
    summary = summarize(results)
    payload = {"generated_at": utc_now().isoformat(), "configs": configs,
               "corpus": [{**c, "file": c["file"].name} for c in corpus], "summary": summary, "pages": results}
    atomic_write_text(root / "results.json", json.dumps(payload, indent=2, ensure_ascii=False), overwrite=False)
    atomic_write_text(root / "summary.json", json.dumps(summary, indent=2), overwrite=False)
    atomic_write_text(root / "summary.md", summary_markdown(summary, configs), overwrite=False)
    return payload, root


def load_configs(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
        raise ValueError('configs file must be a JSON object: {"name": {"setting": value, ...}, ...}')
    unknown = {k for cfg in data.values() for k in cfg if k not in Settings.model_fields}
    if unknown:
        raise ValueError(f"unknown settings in configs file: {sorted(unknown)}")
    return data

