"""OCR configuration benchmark on synthetic and degraded PDFs (testing only; never touches real documents).

Every configuration runs page detection -> parsing -> layout on the SAME pages with the SAME ground
truth. No LLM, no Redis, no network. Results go to a new timestamped directory:
    <evaluation_dir>/ocr_run_<ts>/{corpus/, results.json, summary.json, summary.md}

Metrics per page: CER, WER, character/word accuracy, mean OCR word confidence (Tesseract's own estimate, reported
only, never used to choose), parse/OCR/preprocessing time, layout fragmentation and reading-order accuracy; per
configuration also the peak Python/numpy memory (tracemalloc; the Tesseract subprocess is not included).
Configurations are Settings overrides (defaults below; replace them with `--configs file.json`, a
{"name": {"setting": value}} object). `recommend()` picks a configuration by CER/WER only.

Text normalization for CER/WER (same for hypothesis and reference): Unicode NFKC, table separators "|" removed,
all whitespace collapsed to single spaces; case and punctuation are kept.
"""

from __future__ import annotations

import difflib
import io
import json
import statistics
import time
import tracemalloc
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
    # Stage 3 additions (OpenCV methods, orientation, PSM 11)
    "psm11": {"ocr_psm": 11},
    "orientation": {"ocr_orientation": True},
    "nlm_h10": {"ocr_denoise": True, "ocr_denoise_method": "nlm"},
    "nlm_h15": {"ocr_denoise": True, "ocr_denoise_method": "nlm", "ocr_nlm_h": 15},
    "adaptive_gaussian": {"ocr_adaptive_threshold": True, "ocr_threshold_method": "adaptive_gaussian"},
    "adaptive_mean": {"ocr_adaptive_threshold": True, "ocr_threshold_method": "adaptive_mean"},
    "otsu": {"ocr_adaptive_threshold": True, "ocr_threshold_method": "otsu"},
    "adaptive_gaussian+fallback": {"ocr_adaptive_threshold": True, "ocr_threshold_method": "adaptive_gaussian",
                                   "ocr_threshold_fallback": True},
    "improved": {"ocr_orientation": True, "ocr_denoise": True, "ocr_denoise_method": "nlm", "ocr_deskew": True},
    "improved+otsu+fallback": {"ocr_orientation": True, "ocr_denoise": True, "ocr_denoise_method": "nlm",
                               "ocr_deskew": True, "ocr_adaptive_threshold": True, "ocr_threshold_method": "otsu",
                               "ocr_threshold_fallback": True},
}
# Degradations applied when rasterising digital pages into "scans": (dpi, blur radius, noise sigma,
# JPEG quality, rotation degrees). Seeded => reproducible.
SCAN_VARIANTS: dict[str, tuple[int, float, float, int, float]] = {
    "scan_clean": (200, 0.0, 0.0, 95, 0.0),
    "scan_degraded": (150, 1.0, 18.0, 35, 0.0),
    "scan_skewed": (200, 0.4, 8.0, 70, 2.5),
    "scan_skewed_5deg": (200, 0.4, 8.0, 70, 5.0),
    "scan_heavy_noise": (200, 0.6, 30.0, 50, 0.0),
    # Page scanned sideways/upside down: the image is turned by this many degrees CLOCKWISE (lossless) and the
    # page takes the turned image's shape. Ground truth is unchanged.
    "scan_rot90": (200, 0.3, 6.0, 80, -90.0),
    "scan_rot180": (200, 0.3, 6.0, 80, -180.0),
    "scan_rot270": (200, 0.3, 6.0, 80, -270.0),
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


def character_accuracy(hyp: str, ref: str) -> float:
    """max(0, 1 - CER) x 100 (percent)."""
    return round(max(0.0, 1.0 - cer(hyp, ref)) * 100, 2)


def word_accuracy(hyp: str, ref: str) -> float:
    """max(0, 1 - WER) x 100 (percent)."""
    return round(max(0.0, 1.0 - wer(hyp, ref)) * 100, 2)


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
    quarter_turn = bool(angle) and float(angle) % 90 == 0
    if quarter_turn:  # lossless 90/180/270 (PIL rotates counter-clockwise; negative = clockwise)
        img = img.rotate(angle, expand=True)
    elif angle:
        img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=255)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    if noise:
        arr = np.asarray(img).astype(np.float64) + rng.normal(0, noise, (img.height, img.width))
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    w, h = src_page.rect.width, src_page.rect.height
    if quarter_turn and round(abs(angle)) % 180 == 90:
        w, h = h, w  # sideways scan: the page takes the turned image's shape
    page = dst.new_page(width=w, height=h)
    page.insert_image(page.rect, stream=buf.getvalue())


def build_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Synthetic PDFs + ground truth: digital originals, degraded scans of them, and a mixed PDF."""
    corpus_dir.mkdir(parents=True, exist_ok=False)
    items: list[dict[str, Any]] = []
    for s_idx, (name, make) in enumerate(SOURCES.items()):
        digital = corpus_dir / f"{name}__digital.pdf"
        gt = make(digital)
        items.append({"file": digital, "source": name, "variant": "digital", "page_texts": gt.page_texts})
        with pymupdf.open(digital) as src:
            for v_idx, (variant, params) in enumerate(SCAN_VARIANTS.items()):
                rng = np.random.default_rng([SEED, s_idx, v_idx])  # own seed per scan: adding variants changes nothing else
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
            "char_accuracy": character_accuracy(hyp, ref), "word_accuracy": word_accuracy(hyp, ref),
            "ocr_mean_word_confidence": (page.ocr_quality or {}).get("mean_word_confidence"),
            "parse_seconds": round(seconds[page.page_number], 3),
            "ocr_seconds": (page.ocr_quality or {}).get("ocr_seconds"),
            "preprocess_seconds": (page.ocr_quality or {}).get("preprocess_seconds"),
            "preprocessing": (page.ocr_quality or {}).get("preprocessing"),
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
            if r["variant"].startswith("scan_"):
                groups["SCANS"].append(r)  # only pages that go through OCR in every configuration
        summary[config] = {
            variant: {
                "pages": len(rs),
                "cer": _mean([r["cer"] for r in rs]), "wer": _mean([r["wer"] for r in rs]),
                "char_accuracy": _mean([r.get("char_accuracy") for r in rs]),
                "word_accuracy": _mean([r.get("word_accuracy") for r in rs]),
                "ocr_mean_word_confidence": _mean([r["ocr_mean_word_confidence"] for r in rs]),
                "parse_seconds": _mean([r["parse_seconds"] for r in rs]),
                "ocr_seconds": _mean([r.get("ocr_seconds") for r in rs]),
                "preprocess_seconds": _mean([r.get("preprocess_seconds") for r in rs]),
                "body_elements": _mean([r["body_elements"] for r in rs]),
                "short_element_share": _mean([r["short_element_share"] for r in rs]),
                "reading_order_accuracy": _mean([r["reading_order_accuracy"] for r in rs]),
                "unreliable_pages": sum(r["unreliable_page"] for r in rs),
            }
            for variant, rs in groups.items()
        }
    return summary


MAX_VARIANT_REGRESSION = 0.02  # a configuration may not raise any scan variant's mean CER by more than this


def recommend(summary: dict[str, dict[str, dict[str, Any]]], baseline: str = "baseline",
              max_regression: float = MAX_VARIANT_REGRESSION) -> dict[str, Any]:
    """Choose by ground truth only: lowest mean CER over the scanned pages (SCANS), WER as tie-break, and no scan
    variant more than `max_regression` CER worse than the baseline. OCR confidence is never used."""
    base = summary.get(baseline, {})
    variants = [v for v in base if v.startswith("scan_")]
    eligible, rejected = [], {}
    for name, by_variant in summary.items():
        worse = {v: round(by_variant[v]["cer"] - base[v]["cer"], 4) for v in variants
                 if v in by_variant and by_variant[v]["cer"] is not None and base[v]["cer"] is not None
                 and by_variant[v]["cer"] - base[v]["cer"] > max_regression}
        if worse:
            rejected[name] = worse
        elif by_variant.get("SCANS", {}).get("cer") is not None:
            eligible.append(name)
    eligible.sort(key=lambda n: (summary[n]["SCANS"]["cer"], summary[n]["SCANS"]["wer"] or 0.0))
    best = eligible[0] if eligible else None
    return {
        "rule": (f"lowest mean CER on scanned pages (WER tie-break); no scan variant more than {max_regression} "
                 f"CER worse than '{baseline}'; OCR confidence not used"),
        "recommended": best, "ranking": eligible, "rejected_for_regression": rejected,
        "baseline_scans": base.get("SCANS"), "recommended_scans": summary[best]["SCANS"] if best else None,
    }


def summary_markdown(summary: dict[str, dict[str, dict[str, Any]]], configs: dict[str, dict[str, Any]],
                     recommendation: dict[str, Any] | None = None,
                     peak_memory_mb: dict[str, float] | None = None) -> str:
    variants = sorted({v for cfg in summary.values() for v in cfg}, key=lambda v: (v in ("ALL", "SCANS"), v))
    fmt = lambda v: "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = ["# OCR configuration benchmark", "",
             "Synthetic and degraded pages; identical ground truth for every configuration. Lower CER/WER is "
             "better; accuracy = max(0, 1 - error) x 100. OCR confidence is Tesseract's own estimate: reported, "
             "never used to choose.", "", "## Configurations", ""]
    lines += [f"- `{name}`: {json.dumps(cfg) if cfg else 'current defaults'}" for name, cfg in configs.items()]
    if recommendation:
        lines += ["", "## Recommendation", "", f"Rule: {recommendation['rule']}.", "",
                  f"Recommended: **{recommendation['recommended']}**", "",
                  "Ranking: " + ", ".join(f"`{n}`" for n in recommendation["ranking"])]
        if recommendation["rejected_for_regression"]:
            lines += ["", "Rejected (CER regression on a scan variant vs baseline): " + "; ".join(
                f"`{n}` ({', '.join(f'{v} +{d}' for v, d in w.items())})"
                for n, w in recommendation["rejected_for_regression"].items())]
    if peak_memory_mb:
        lines += ["", "## Peak Python/numpy memory per configuration (tracemalloc; excludes Tesseract)", "",
                  "| config | peak MB |", "|---|---|"] + [f"| {n} | {v:.0f} |" for n, v in peak_memory_mb.items()]
    keys = ["cer", "wer", "char_accuracy", "word_accuracy", "ocr_mean_word_confidence", "reading_order_accuracy",
            "parse_seconds", "ocr_seconds", "preprocess_seconds", "unreliable_pages"]
    for variant in variants:
        lines += ["", f"## {variant}", "", "| config | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
        for config, by_variant in summary.items():
            row = by_variant.get(variant)
            if row:
                lines.append(f"| {config} | " + " | ".join(fmt(row.get(k)) for k in keys) + " |")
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
    peak_mb: dict[str, float] = {}
    for name, overrides in configs.items():
        s = _config_settings(settings, overrides)
        started = time.perf_counter()
        tracemalloc.start()
        try:
            results[name] = [row for item in corpus for row in run_document(s, item)]
            peak_mb[name] = round(tracemalloc.get_traced_memory()[1] / 1e6, 1)
        finally:
            tracemalloc.stop()
        log(f"  {name}: {len(results[name])} pages in {time.perf_counter() - started:.1f}s, peak {peak_mb[name]:.0f} MB")
    summary = summarize(results)
    rec = recommend(summary) if "baseline" in summary else None
    payload = {"generated_at": utc_now().isoformat(), "configs": configs,
               "corpus": [{**c, "file": c["file"].name} for c in corpus], "summary": summary,
               "recommendation": rec, "peak_python_memory_mb": peak_mb, "pages": results}
    atomic_write_text(root / "results.json", json.dumps(payload, indent=2, ensure_ascii=False), overwrite=False)
    atomic_write_text(root / "summary.json", json.dumps({"summary": summary, "recommendation": rec,
                                                         "peak_python_memory_mb": peak_mb}, indent=2), overwrite=False)
    atomic_write_text(root / "summary.md", summary_markdown(summary, configs, rec, peak_mb), overwrite=False)
    return payload, root


def load_configs(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
        raise ValueError('configs file must be a JSON object: {"name": {"setting": value, ...}, ...}')
    unknown = {k for cfg in data.values() for k in cfg if k not in Settings.model_fields}
    if unknown:
        raise ValueError(f"unknown settings in configs file: {sorted(unknown)}")
    return data

