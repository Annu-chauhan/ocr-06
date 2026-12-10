"""Accuracy from the API's own results, scored against ground truth where it exists.

Uses the evaluation harness' scorers (text_scores, table_cell_accuracy, prf). Without ground truth
an accuracy metric is reported as None with a reason - never as 100 %.
"""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any

from src.evaluation.evaluate import _norm, prf, table_cell_accuracy, text_scores
from src.evaluation.synthetic import GroundTruth

NO_TRUTH = "not available: no ground truth for these documents"


def _page_texts(doc: dict[str, Any]) -> dict[int, list[str]]:
    """Body text per page, as delivered by the API (headers/footers/images excluded)."""
    pages: dict[int, list[str]] = {}
    for sec in (doc.get("unstructured") or {}).get("sections", []):
        if sec.get("heading"):
            pages.setdefault(sec.get("page_start") or 0, []).append(sec["heading"])
        for p in sec.get("paragraphs", []):
            pages.setdefault(p.get("page_number") or 0, []).append(p.get("text", ""))
    st = doc.get("structured") or {}
    for t in st.get("tables", []):
        n = t.get("provenance", {}).get("page_number") or 0
        for row in [t.get("header") or [], *t.get("rows", [])]:
            pages.setdefault(n, []).append(" ".join(str(c) for c in row if c))
    for kv in st.get("key_values", []):
        pages.setdefault(kv.get("provenance", {}).get("page_number") or 0, []).append(kv.get("original_text", ""))
    return pages


def _tables(doc: dict[str, Any]) -> list[list[list[str | None]]]:
    out = []
    for t in (doc.get("structured") or {}).get("tables", []):
        rows = [list(r) for r in t.get("rows", [])]
        out.append(rows)
        if t.get("header"):
            out.append([list(t["header"]), *rows])
    return out


def score_document(doc: dict[str, Any] | None, truth: GroundTruth | None) -> dict[str, Any]:
    """Per-document accuracy facts (counts, so they can be aggregated)."""
    res: dict[str, Any] = {"has_truth": truth is not None and bool(truth.page_types), "available": doc is not None}
    metrics = (doc or {}).get("metrics") or {}
    val = metrics.get("validation") or {}
    res["validation_errors"] = val.get("errors")
    res["validation_warnings"] = val.get("warnings")
    res["records_checked"] = val.get("records_checked")
    res["review_items"] = metrics.get("review_items")
    if doc is None or not res["has_truth"]:
        return res
    assert truth is not None
    detected = [p.get("page_type") for p in ((doc.get("pages") or {}).get("pages") or [])]
    res["pages_expected"] = len(truth.page_types)
    res["pages_correct"] = sum(1 for d, e in zip(detected, truth.page_types, strict=False) if d == e)
    texts = _page_texts(doc)
    res["text"] = [{"page_type": t, **text_scores(" ".join(texts.get(i, [])), truth_text)}
                   for i, (truth_text, t) in enumerate(zip(truth.page_texts, truth.page_types, strict=False), 1)]
    found = _tables(doc)
    res["tables"] = [round(max((table_cell_accuracy(rows, t) for rows in found), default=0.0), 4) for t in truth.tables]
    cls = (doc.get("classification") or {}).get("elements") or []
    confusion: Counter[tuple[str, str]] = Counter()
    for snippet, label in truth.labeled:
        match = next((e for e in cls if _norm(snippet) in _norm(e.get("content_preview", ""))), None)
        confusion[(label, match.get("category") if match else "NOT_FOUND")] += 1
    res["confusion"] = {f"{t}->{p}": n for (t, p), n in confusion.items()}
    return res


def aggregate(scores: list[dict[str, Any]]) -> dict[str, Any]:
    truthful = [s for s in scores if s.get("has_truth") and "pages_expected" in s]
    checked = sum(s["records_checked"] or 0 for s in scores if s.get("records_checked"))
    errors = sum(s["validation_errors"] or 0 for s in scores if s.get("validation_errors") is not None)
    out: dict[str, Any] = {
        "documents_scored": len([s for s in scores if s.get("available")]),
        "documents_with_ground_truth": len(truthful),
        "validation_failure_rate": round(errors / checked, 4) if checked else None,
        "validation_errors": errors,
        "records_checked": checked,
        "review_items": sum(s["review_items"] or 0 for s in scores if s.get("review_items") is not None),
    }
    if not truthful:
        out.update({"page_detection_accuracy": None, "text_extraction": None, "table_cell_accuracy": None,
                    "classification": None, "note": NO_TRUTH})
        return out
    exp = sum(s["pages_expected"] for s in truthful)
    out["page_detection_accuracy"] = round(sum(s["pages_correct"] for s in truthful) / exp, 4) if exp else None
    by_type: dict[str, list[dict[str, float]]] = {}
    for s in truthful:
        for t in s["text"]:
            by_type.setdefault(t["page_type"], []).append(t)
    out["text_extraction"] = {
        k: {m: round(statistics.fmean(r[m] for r in v), 4) for m in ("token_recall", "token_precision", "sequence_ratio")}
        | {"pages": len(v)}
        for k, v in by_type.items()
    } or None
    tables = [x for s in truthful for x in s["tables"]]
    out["table_cell_accuracy"] = (
        {"mean": round(statistics.fmean(tables), 4), "tables": len(tables)} if tables else None)
    confusion: Counter[tuple[str, str]] = Counter()
    for s in truthful:
        for k, n in s["confusion"].items():
            t, p = k.split("->")
            confusion[(t, p)] += n
    out["classification"] = (
        {"STRUCTURED": prf(confusion, "STRUCTURED"), "UNSTRUCTURED": prf(confusion, "UNSTRUCTURED"),
         "labeled_elements": sum(confusion.values()),
         "confusion": {f"{t}->{p}": n for (t, p), n in sorted(confusion.items())}}
        if confusion else None)
    if len(truthful) < len([s for s in scores if s.get("available")]):
        out["note"] = "accuracy covers only the documents with ground truth (synthetic); real PDFs are excluded"
    return out
