"""Evaluation harness: runs the real pipeline (real OCR, Ollama, Redis) on synthetic ground-truth PDFs.

Outputs go to data/output/evaluation/run_<ts>/ (isolated from normal outputs) with a unique
cache tenant so the first pass starts with a cold cache.
"""

from __future__ import annotations

import difflib
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from src.config.settings import Settings
from src.evaluation import synthetic
from src.models.classification import Category
from src.models.document import utc_now
from src.models.elements import ElementType
from src.monitoring.metrics import ClassificationMetrics
from src.pipeline import Pipeline
from src.utils.fileio import atomic_write_text


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def text_scores(extracted: str, truth: str) -> dict[str, float]:
    ex, tr = _norm(extracted).split(), _norm(truth).split()
    if not tr:
        return {"token_recall": 1.0, "token_precision": 1.0, "sequence_ratio": 1.0}
    ec, tc = Counter(ex), Counter(tr)
    common = sum((ec & tc).values())
    return {
        "token_recall": common / len(tr),
        "token_precision": common / len(ex) if ex else 0.0,
        "sequence_ratio": difflib.SequenceMatcher(None, " ".join(ex), " ".join(tr)).ratio(),
    }


def table_cell_accuracy(rows: list[list[str | None]], truth: list[list[str]]) -> float:
    total = sum(len(r) for r in truth)
    hit = sum(
        1 for ri, trow in enumerate(truth) for ci, cell in enumerate(trow)
        if ri < len(rows) and ci < len(rows[ri]) and _norm(rows[ri][ci] or "") == _norm(cell)
    )
    return hit / total if total else 1.0


def prf(confusion: dict[tuple[str, str], int], label: str) -> dict[str, float]:
    tp = confusion.get((label, label), 0)
    fp = sum(v for (t, p), v in confusion.items() if p == label and t != label)
    fn = sum(v for (t, p), v in confusion.items() if t == label and p != label)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4), "support": tp + fn}


def run_evaluation(settings: Settings) -> tuple[dict[str, Any], Path]:
    ts = utc_now().strftime("%Y%m%dT%H%M%S")
    root = settings.evaluation_dir / f"run_{ts}"
    s = settings.model_copy(update={"input_dir": root / "input", "output_dir": root / "output", "tenant_id": f"eval-{ts}"})
    s.input_dir.mkdir(parents=True, exist_ok=True)

    makers = {
        "digital_report.pdf": synthetic.make_digital_report,
        "digital_table.pdf": synthetic.make_digital_table,
        "multipage.pdf": synthetic.make_multipage,
        "scanned.pdf": synthetic.make_scanned,
        "mixed.pdf": synthetic.make_mixed,
        "corrupted.pdf": synthetic.make_corrupted,
    }
    truths = {name: fn(s.input_dir / name) for name, fn in makers.items()}

    pipeline = Pipeline(s)
    per_doc: list[dict[str, Any]] = []
    det_total = det_correct = 0
    text_by_type: dict[str, list[dict[str, float]]] = {}
    table_scores: list[dict[str, Any]] = []
    confusion: Counter[tuple[str, str]] = Counter()
    label_misses: list[str] = []
    errors = checked = 0
    pass1 = ClassificationMetrics()
    all_elements = []
    page_latencies: list[float] = []

    for name, truth in truths.items():
        r = pipeline.process_file(s.input_dir / name, keep_artifacts=True)
        total_s = sum(r.timings.values())
        per_doc.append({"file": name, "status": r.status.value, "seconds": round(total_s, 3),
                        "page_types": r.page_types, "review_items": r.review_items, "error": r.error})
        if r.artifacts is None:
            continue
        a = r.artifacts
        pages = a["detection"].pages
        page_latencies.append(total_s / max(len(pages), 1))
        for det, expected in zip(pages, truth.page_types, strict=False):
            det_total += 1
            det_correct += det.page_type.value == expected
        for page, expected_text, expected_type in zip(a["extraction"].pages, truth.page_texts, truth.page_types, strict=False):
            body = [e for e in page.elements if e.element_type not in (ElementType.IMAGE, ElementType.HEADER, ElementType.FOOTER)]
            text_by_type.setdefault(expected_type, []).append(text_scores(" ".join(e.content for e in body), expected_text))
        for t_rows in truth.tables:
            tables = [e for e in a["extraction"].elements if e.element_type == ElementType.TABLE]
            best = max((table_cell_accuracy(t.attributes.get("rows", []), t_rows) for t in tables), default=0.0)
            table_scores.append({"file": name, "tables_found": len(tables), "cell_accuracy": round(best, 4),
                                 "source": tables[0].source.value if tables else None})
        for snippet, label in truth.labeled:
            match = next((e for e in a["extraction"].elements if _norm(snippet) in _norm(e.content)), None)
            if match is None:
                label_misses.append(f"{name}: {snippet}")
                confusion[(label, "NOT_FOUND")] += 1
                continue
            confusion[(label, a["results"][match.element_id].category.value)] += 1
        errors += len(a["report"].errors)
        checked += a["report"].records_checked
        pass1.merge(r.classification)
        all_elements.extend(a["extraction"].elements)

    # Pass 2: same elements again -> measures cache effectiveness
    _, pass2 = pipeline.classifier.classify(all_elements)

    def mean_scores(rows: list[dict[str, float]]) -> dict[str, float]:
        return {k: round(statistics.fmean(r[k] for r in rows), 4) for k in rows[0]} if rows else {}

    llm_enabled = pipeline.classifier.backend is not None
    summary = {
        "documents": len(truths),
        "page_detection_accuracy": round(det_correct / det_total, 4) if det_total else None,
        "text_extraction": {k: mean_scores(v) for k, v in text_by_type.items()},
        "table_extraction": table_scores,
        "classification": {
            "STRUCTURED": prf(confusion, Category.STRUCTURED.value),
            "UNSTRUCTURED": prf(confusion, Category.UNSTRUCTURED.value),
            "labeled_elements": sum(confusion.values()),
            "confusion": {f"{t}->{p}": n for (t, p), n in sorted(confusion.items())},
            "labels_not_found": label_misses,
        },
        "validation_failure_rate": round(errors / checked, 4) if checked else 0.0,
        "latency": {
            "mean_seconds_per_document": round(statistics.fmean(d["seconds"] for d in per_doc), 3),
            "mean_seconds_per_page": round(statistics.fmean(page_latencies), 3) if page_latencies else None,
        },
        "llm_enabled": llm_enabled,
        "cache_and_llm": {
            "total_elements": pass1.total_elements,
            "rule_based": pass1.rule_based,
            "ambiguous_after_rules": pass1.ambiguous_after_rules,
            "pass1_llm_calls": pass1.llm_calls,
            "pass1_cache_hit_rate": round(pass1.cache_hit_rate, 4),
            "pass2_llm_calls": pass2.llm_calls,
            "pass2_cache_hit_rate": round(pass2.cache_hit_rate, 4),
            "llm_call_reduction_vs_all_elements": round(pass1.llm_call_reduction, 4),
        },
    }
    report = {"run": ts, "summary": summary, "documents": per_doc,
              "pass1_classification": pass1.report(s.llm_cost_per_call),
              "pass2_classification": pass2.report(s.llm_cost_per_call)}
    path = settings.evaluation_dir / f"evaluation_{ts}.json"
    atomic_write_text(path, json.dumps(report, indent=2, default=str), overwrite=False)
    return report, path
