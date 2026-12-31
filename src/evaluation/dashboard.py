"""S7 evaluation dashboard: read-only aggregation of stored evaluation artifacts and processing outputs.

Sources (all existing files, never written here):
  * synthetic semantic benchmark runs   data/output/evaluation/semantic_run_<ts>/results.json
  * synthetic OCR configuration runs    data/output/evaluation/ocr_run_<ts>/results.json
  * Phase 11 pipeline evaluation        data/output/evaluation/evaluation_<ts>.json (synthetic PDFs, LLM enabled)
  * real uploaded documents             registry status + data/output/metadata/<id>_metrics.json / _classification.json

Building the dashboard never parses a PDF, calls an LLM or Redis, or writes a file. A value an artifact does not
contain is None ("unavailable"), never 0. Synthetic benchmark results and real-document facts are separate sections:
synthetic scores are measured against generated ground truth and are not real-world accuracy.
"""

from __future__ import annotations

import json
import logging
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SEMANTIC_RUN_RE = re.compile(r"^semantic_run_\d{8}T\d+$")
OCR_RUN_RE = re.compile(r"^ocr_run_\d{8}T\d+$")
LEGACY_EVAL_RE = re.compile(r"^evaluation_\d{8}T\d+\.json$")
DOCUMENT_ID_RE = re.compile(r"^DOC_[0-9a-f]+$")

# Development stage of a semantic run, taken from the label the run was saved with (display only).
STAGE_BY_LABEL = {"baseline": "S1", "s2": "S2", "s3-baseline": "S3 (before)", "s3": "S3 (intermediate)",
                  "s3-final": "S3", "s4": "S4", "s5": "S5"}
STAGES = ("S1", "S2", "S3", "S4", "S5", "S6")
STAGE_NOTES = {"S6": "S6 (OCR on rotated pages) was validated with a focused scratch experiment; no evaluation "
                     "artifact was stored, so no S6 result is shown."}
# Comparable history: the documents of one dataset version, scored in every later run through its subset.
COMPARABLE_SERIES = (("sem-gt-v1", "v1_documents"), ("sem-gt-v2", "v2_documents"), ("sem-gt-v3", "v3_documents"))
SCORE_KEYS = ("accuracy", "macro_f1", "weighted_f1")
FIGURE_KEYS = ("gt_regions", "predicted", "true_positives", "false_positives", "false_negatives", "precision",
               "recall", "f1", "mean_iou", "kind_accuracy", "caption_accuracy")
TABLE_KEYS = ("gt_tables", "true_positives", "false_positives", "false_negatives", "precision", "recall", "f1",
              "mean_iou", "row_count_accuracy", "column_count_accuracy", "cells", "cell_exact_accuracy",
              "cell_text_preserved", "caption_accuracy", "by_method")
OCR_KEYS = ("pages", "cer", "wer", "reading_order_accuracy", "parse_seconds", "ocr_seconds")
STATUS_GROUPS = {"completed": "completed", "completed_with_review": "review_required", "failed": "failed",
                 "duplicate": "skipped", "interrupted": "interrupted", "uploaded": "in_progress",
                 "validated": "in_progress", "processing": "in_progress"}
UNAVAILABLE = None


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError) as exc:
        logger.warning("dashboard: could not read %s: %s", path.name, type(exc).__name__)
        return None


def _num(v: Any) -> float | int | None:
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _pick(d: Any, keys: tuple[str, ...]) -> dict[str, Any] | None:
    if not isinstance(d, dict):
        return None
    return {k: d.get(k) for k in keys}


def _scores(m: Any) -> dict[str, Any] | None:
    if not isinstance(m, dict):
        return None
    return {"items": _num(m.get("items")), **{k: _num(m.get(k)) for k in SCORE_KEYS}}


# ---------------- synthetic semantic benchmark ----------------

def semantic_run_summary(run_dir: Path) -> dict[str, Any]:
    """One semantic benchmark run as stored; unreadable runs are listed with readable=False."""
    r = _read(run_dir / "results.json")
    base = {"run_id": run_dir.name}
    if not isinstance(r, dict) or not isinstance(r.get("metrics"), dict):
        return {**base, "readable": False, "reason": "results.json missing or unreadable"}
    metrics = r["metrics"]
    llm_used = r.get("llm_used")
    category, routing = r.get("category") or {}, r.get("routing") or {}
    estimate = r.get("llm_calls_estimate") or {}
    return {
        **base, "readable": True, "label": r.get("label"), "stage": STAGE_BY_LABEL.get(r.get("label")),
        "generated_at": r.get("generated_at"), "dataset_version": r.get("dataset_version"),
        "eval_version": r.get("eval_version"), "synthetic": r.get("synthetic"), "llm_used": llm_used,
        **(_scores(metrics.get("all")) or {}),
        "subsets": {k: _scores(v) for k, v in metrics.items() if k != "all" and isinstance(v, dict)},
        "figures": _pick(r.get("figures"), FIGURE_KEYS),
        "tables": _pick(r.get("tables"), TABLE_KEYS),
        "category": {"rule_decided": _num(category.get("rule_decided")),
                     "rule_decided_accuracy": _num(category.get("rule_decided_accuracy")),
                     "ambiguous_items": _num(category.get("ambiguous_items"))} if category else None,
        "routing_accuracy": _num(routing.get("accuracy")),
        "llm_calls": {
            "estimated": _num(estimate.get("total")),
            "actual": UNAVAILABLE,
            "actual_reason": ("benchmark ran without the LLM (llm_used=false): no calls were made"
                              if llm_used is False else "actual calls are not recorded by this benchmark"),
        },
        "errors": len(r["errors"]) if isinstance(r.get("errors"), list) else None,
    }


def _category_counts(items: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        if it.get("element_id") is None:
            continue  # ground-truth item with no matched element: no category was assigned
        key = it.get("rule_category") or "not classified (figure region)"
        out[key] = out.get(key, 0) + 1
    return out


def semantic_run_detail(run_dir: Path) -> dict[str, Any] | None:
    """Summary + per-class, figure, table, special-element and category detail of one run."""
    summary = semantic_run_summary(run_dir)
    if not summary["readable"]:
        return None
    r = _read(run_dir / "results.json")
    all_m = r["metrics"].get("all") or {}
    per_class = [{"class": c, **{k: v.get(k) for k in ("precision", "recall", "f1", "support", "predicted")}}
                 for c, v in (all_m.get("per_class") or {}).items() if isinstance(v, dict)]
    special = {c: {k: v.get(k) for k in ("support", "precision", "recall", "f1", "false_positives",
                                          "false_negatives")}
               for c, v in (r.get("special") or {}).items() if isinstance(v, dict)}
    tables = r.get("tables") or {}
    category = r.get("category") or {}
    estimate = r.get("llm_calls_estimate") or {}
    errors_by_class: dict[str, int] = {}
    for e in r.get("errors") or []:
        errors_by_class[e.get("class", "?")] = errors_by_class.get(e.get("class", "?"), 0) + 1
    return {
        **summary,
        "per_class": per_class,
        "special": special or None,
        "table_false_negatives": tables.get("false_negative_list"),
        "category_detail": {
            "matched_items": _num(category.get("matched_items")),
            "rule_decided": _num(category.get("rule_decided")),
            "rule_decided_correct": _num(category.get("rule_decided_correct")),
            "rule_decided_accuracy": _num(category.get("rule_decided_accuracy")),
            "ambiguous_items": _num(category.get("ambiguous_items")),
            "ambiguous_by_class": category.get("ambiguous_by_class"),
            "wrong": len(category["wrong"]) if isinstance(category.get("wrong"), list) else None,
            "assigned": _category_counts(r.get("items") or []),
        } if category else None,
        "llm_estimate_per_document": estimate.get("per_document"),
        "errors_by_class": errors_by_class,
    }


def comparable_history(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Scores of the same document set across runs: the dataset's own runs ("all") and later runs' subset.
    Differences in item count or evaluator version are reported, not hidden."""
    out = []
    for dataset, subset in COMPARABLE_SERIES:
        points = []
        for run in runs:
            if not run.get("readable"):
                continue
            scores = ({"items": run.get("items"), **{k: run.get(k) for k in SCORE_KEYS}}
                      if run.get("dataset_version") == dataset else (run.get("subsets") or {}).get(subset))
            if not scores:
                continue
            points.append({"run_id": run["run_id"], "label": run.get("label"), "stage": run.get("stage"),
                           "dataset_version": run.get("dataset_version"), "eval_version": run.get("eval_version"),
                           **scores})
        if not points:
            continue
        notes = []
        if len({p["items"] for p in points}) > 1:
            notes.append("item count differs between runs: the ground truth of these documents changed with a later "
                         "dataset version, so differences are not only due to code changes")
        if len({p["eval_version"] for p in points}) > 1:
            notes.append("evaluator version changed between runs: " + ", ".join(sorted({str(p['eval_version'])
                                                                                       for p in points})))
        first, last = points[0], points[-1]
        delta = {k: (round(last[k] - first[k], 4) if _num(first.get(k)) is not None and _num(last.get(k)) is not None
                     else None) for k in SCORE_KEYS}
        out.append({"document_set": f"{dataset} documents", "dataset": dataset, "subset": subset,
                    "points": points, "delta_first_to_last": delta, "notes": notes})
    return out


# ---------------- synthetic OCR benchmark ----------------

def ocr_run_summary(run_dir: Path) -> dict[str, Any]:
    r = _read(run_dir / "results.json")
    base = {"run_id": run_dir.name}
    if not isinstance(r, dict) or not isinstance(r.get("summary"), dict):
        return {**base, "complete": False, "reason": "results.json missing or unreadable (run did not finish)"}
    rec = r.get("recommendation") if isinstance(r.get("recommendation"), dict) else {}
    configs = []
    for name, groups in r["summary"].items():
        if not isinstance(groups, dict):
            continue
        configs.append({
            "config": name, "overrides": (r.get("configs") or {}).get(name),
            "all_pages": _pick(groups.get("ALL"), OCR_KEYS),
            "scanned_pages": _pick(groups.get("SCANS"), OCR_KEYS),  # absent in older runs -> None
            "variants": {v: {"cer": g.get("cer"), "wer": g.get("wer")} for v, g in groups.items()
                         if v not in ("ALL", "SCANS") and isinstance(g, dict)},
        })
    return {**base, "complete": True, "generated_at": r.get("generated_at"), "synthetic": True,
            "configs": configs, "recommended": rec.get("recommended"), "recommendation_rule": rec.get("rule"),
            "ranking": rec.get("ranking"),
            "note": "CER/WER on synthetic pages with known text. OCR confidence is Tesseract's own estimate and is "
                    "not used. Lower is better."}


# ---------------- Phase 11 pipeline evaluation ----------------

def legacy_evaluation_summary(path: Path) -> dict[str, Any]:
    e = _read(path)
    base = {"file": path.name}
    if not isinstance(e, dict) or not isinstance(e.get("summary"), dict):
        return {**base, "readable": False}
    s = e["summary"]
    cls = s.get("classification") or {}
    cl = s.get("cache_and_llm") or {}
    pass1 = e.get("pass1_classification") or {}
    return {
        **base, "readable": True, "run": e.get("run"), "synthetic": True,
        "source_note": "Phase 11 harness (src/evaluation/evaluate.py): the real pipeline on synthetic PDFs, LLM on",
        "documents": _num(s.get("documents")),
        "llm_enabled": s.get("llm_enabled"),
        "structured_vs_unstructured": {c: _pick(cls.get(c), ("precision", "recall", "f1", "support"))
                                       for c in ("STRUCTURED", "UNSTRUCTURED") if isinstance(cls.get(c), dict)},
        "llm_calls": {"candidates_after_rules": _num(cl.get("ambiguous_after_rules")),
                      "actual_pass1": _num(cl.get("pass1_llm_calls")), "actual_pass2": _num(cl.get("pass2_llm_calls")),
                      "cache_hit_rate_pass1": _num(cl.get("pass1_cache_hit_rate"))},
        "latency": s.get("latency"),
        "failures": _num(pass1.get("llm_failures")),
        "validation_failure_rate": _num(s.get("validation_failure_rate")),
    }


# ---------------- real documents ----------------

def _uploaded_ids(uploads_dir: Path) -> list[str]:
    if not uploads_dir.is_dir():
        return []
    return sorted(p.name for p in uploads_dir.iterdir() if p.is_dir() and DOCUMENT_ID_RE.match(p.name))


def _sum_present(docs: list[dict[str, Any]], key: str) -> dict[str, Any]:
    vals = [d[key] for d in docs if _num(d.get(key)) is not None]
    return {"value": sum(vals) if vals else None, "documents_reporting": len(vals)}


def real_documents(metadata_dir: Path, uploads_dir: Path, registry: Any) -> dict[str, Any]:
    """Measured processing facts of uploaded documents (no accuracy: that needs verified ground truth)."""
    docs = []
    for doc_id in _uploaded_ids(uploads_dir):
        meta = registry.get(doc_id) if registry is not None else None
        status = meta.status.value if meta else "unknown"
        metrics = _read(metadata_dir / f"{doc_id}_metrics.json") or {}
        cls = metrics.get("classification") or {}
        timings = metrics.get("timings_seconds") or {}
        seconds = round(sum(v for v in timings.values() if _num(v) is not None), 3) if timings else None
        classified = _read(metadata_dir / f"{doc_id}_classification.json")
        categories = None
        if isinstance(classified, dict) and isinstance(classified.get("elements"), list):
            categories = {}
            for el in classified["elements"]:
                key = el.get("category") or "unclassified"
                categories[key] = categories.get(key, 0) + 1
        docs.append({
            "document_id": doc_id, "filename": meta.filename if meta else None, "status": status,
            "group": STATUS_GROUPS.get(status, "unknown"), "error": meta.error if meta else None,
            "has_metrics": bool(metrics), "pages": _num(metrics.get("page_count")) or (meta.page_count if meta else None),
            "processing_seconds": seconds, "review_items": _num(metrics.get("review_items")),
            "sent_to_review": _num(cls.get("sent_to_review")),
            "llm_candidates_after_rules": _num(cls.get("ambiguous_after_rules")),
            "llm_calls_actual": _num(cls.get("llm_calls")), "cache_hits": _num(cls.get("cache_hits")),
            "llm_failures": _num(cls.get("llm_failures")),
            "llm_budget_skipped": _num(cls.get("llm_budget_skipped")),
            "llm_skipped_unreliable_ocr": _num(cls.get("llm_skipped_unreliable_ocr")),
            "categories": categories,
        })
    groups: dict[str, int] = {}
    for d in docs:
        groups[d["group"]] = groups.get(d["group"], 0) + 1
    timed = [d for d in docs if d["processing_seconds"] is not None]
    timed_pages = [d for d in timed if _num(d["pages"])]
    categories: dict[str, int] = {}
    for d in docs:
        for k, v in (d["categories"] or {}).items():
            categories[k] = categories.get(k, 0) + v
    attention = [d for d in docs if d["group"] in ("failed", "skipped", "review_required", "interrupted")
                 or (d["review_items"] or 0) > 0]
    return {
        "documents": len(docs), "status_groups": groups,
        "processing_time": {
            "documents_timed": len(timed),
            "total_seconds": round(sum(d["processing_seconds"] for d in timed), 3) if timed else None,
            "median_seconds_per_document": (round(statistics.median(d["processing_seconds"] for d in timed), 3)
                                            if timed else None),
            "seconds_per_page": (round(sum(d["processing_seconds"] for d in timed_pages)
                                       / sum(d["pages"] for d in timed_pages), 3) if timed_pages else None),
            "note": "sum of pipeline stage times of each document's latest run (includes local LLM time)"},
        "llm_calls": {
            "candidates_after_rules": _sum_present(docs, "llm_candidates_after_rules"),
            "actual": _sum_present(docs, "llm_calls_actual"),
            "cache_hits": _sum_present(docs, "cache_hits"),
            "failures": _sum_present(docs, "llm_failures"),
            "budget_skipped": _sum_present(docs, "llm_budget_skipped"),
            "skipped_unreliable_ocr": _sum_present(docs, "llm_skipped_unreliable_ocr"),
            "note": "candidates = elements still ambiguous after the rules (the most the LLM could be asked); actual = "
                    "LLM requests recorded by the pipeline. Older outputs lack some counters (see documents_reporting)."},
        "categories": categories or None,
        "review_items": _sum_present(docs, "review_items"),
        "attention": attention,
        "per_document": docs,
        "accuracy_note": "Real-document accuracy needs verified ground truth: see Model Evaluation & Benchmarking.",
    }


# ---------------- dashboard ----------------

def build_dashboard(evaluation_dir: Path, metadata_dir: Path, uploads_dir: Path, registry: Any) -> dict[str, Any]:
    dirs = sorted(p for p in evaluation_dir.iterdir() if p.is_dir()) if evaluation_dir.is_dir() else []
    semantic = [semantic_run_summary(p) for p in dirs if SEMANTIC_RUN_RE.match(p.name)]
    ocr = [ocr_run_summary(p) for p in dirs if OCR_RUN_RE.match(p.name)]
    legacy = ([legacy_evaluation_summary(p) for p in sorted(evaluation_dir.glob("evaluation_*.json"))
               if LEGACY_EVAL_RE.match(p.name)] if evaluation_dir.is_dir() else [])
    readable = [r for r in semantic if r["readable"]]
    latest = semantic_run_detail(evaluation_dir / readable[-1]["run_id"]) if readable else None
    complete_ocr = [r for r in ocr if r["complete"]]
    # a stage counts as covered by any of its runs except the "(before)" baseline taken with the previous code
    covered = {r["stage"].split()[0] for r in readable if r.get("stage") and "(before)" not in r["stage"]}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "synthetic": {
            "description": "Generated PDFs with known ground truth. Not a measure of real-world accuracy.",
            "latest_semantic_run": latest,
            "latest_ocr_run": complete_ocr[-1] if complete_ocr else None,
            "pipeline_evaluations": legacy,
        },
        "history": {
            "semantic_runs": semantic,
            "comparable": comparable_history(readable),
            "ocr_runs": [{k: r.get(k) for k in ("run_id", "complete", "reason", "generated_at", "recommended")}
                         | {"configs": len(r.get("configs") or [])} for r in ocr],
            "stages_without_artifacts": [s for s in STAGES if s not in covered],
            "stage_notes": STAGE_NOTES,
            "stage_source": "stage is derived from the label each run was saved with",
        },
        "real_documents": real_documents(metadata_dir, uploads_dir, registry),
    }
