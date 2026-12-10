"""Extraction accuracy against human-verified ground truth.

Accuracy is reported ONLY when `<ground_truth_dir>/<document_id>.json` exists, parses, has `"verified": true`
and (when present) its `content_sha256` still matches the reference content. Otherwise the status is
"Not Evaluated" with the reason. OCR confidence, classification confidence or any other model self-assessment is
never used as a stand-in for accuracy.

File format (every reference section optional, at least one required):
{
  "document_id": "DOC_...",
  "verified": true,                        # set only by an explicit verification (or by hand for imported files)
  "verified_by": "name or role", "verified_at": "2026-12-09T10:00:00+00:00",
  "content_sha256": "...",                 # written at verification; any later edit invalidates the verification
  "pages": {"1": "expected text of page 1" | {"text": "...", "origin": "...", "confirmed": true}},
  "tables": [{"page_number": 2, "rows": [["h1","h2"],["a","b"]]}],
  "key_values": [{"page_number": 1, "key": "Invoice No", "value": "INV-1"}],
  "labels": [{"snippet": "Invoice No: 1", "category": "STRUCTURED", "page_number": 1}]
}
Every item may carry "origin" ("manual" | "imported" | "prefilled_from_extraction") and "confirmed" (bool).
Items prefilled from the pipeline's own output must be confirmed one by one before the file can be verified,
and evaluation reports how many reference items started from the model's output (that biases the score upward).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.evaluation.evaluate import _norm, table_cell_accuracy, text_scores

MAX_GROUND_TRUTH_BYTES = 5 * 1024 * 1024
NOT_EVALUATED = "Not Evaluated"
EVALUATED = "Evaluated"
SECTIONS = ("pages", "tables", "key_values", "labels")
EXTRACTION_COMPONENTS = ("text", "tables", "key_values")  # classification is reported separately
PREFILLED = "prefilled_from_extraction"
MAX_WORD_SAMPLES = 30
MAX_CELL_MISMATCHES = 50

METHOD = {
    "text": "Word-level F1 per page: precision = matched words / extracted words, recall = matched words / reference "
            "words (lower-cased, punctuation removed, order ignored). Score = mean F1 over the reference pages.",
    "tables": "Exact cell match after normalisation (case, punctuation, spacing); for each reference table the best "
              "matching extracted table on the same page is used. Score = correct cells / reference cells.",
    "key_values": "A reference pair is correct when an extracted pair on the same page (any page if none is given) "
                  "has the same normalised key and the same normalised value. Score = correct pairs / reference pairs.",
    "classification": "A labelled snippet is correct when the extracted element containing it received the labelled "
                      "category (STRUCTURED / UNSTRUCTURED). Snippets not found count as incorrect.",
    "overall": "Overall extraction accuracy = unweighted mean of the available extraction scores (text, tables, "
               "key-values). Classification accuracy is reported separately.",
}


def _not_evaluated(reason: str) -> dict[str, Any]:
    return {"status": NOT_EVALUATED, "reason": reason, "accuracy": None, "method": None, "components": {},
            "totals": None}


# ---------------- file content ----------------

def page_entries(gt: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """pages section -> {page_number: {"text", "origin", "confirmed"}} (accepts plain strings)."""
    out = {}
    for key, v in (gt.get("pages") or {}).items():
        try:
            n = int(key)
        except (TypeError, ValueError):
            continue
        out[n] = {"text": v, "origin": "manual", "confirmed": True} if isinstance(v, str) else {
            "text": str((v or {}).get("text", "")), "origin": (v or {}).get("origin", "manual"),
            "confirmed": bool((v or {}).get("confirmed", True))}
    return out


def all_items(gt: dict[str, Any]) -> list[dict[str, Any]]:
    items = [{"section": "pages", **v} for v in page_entries(gt).values()]
    for sec in ("tables", "key_values", "labels"):
        items += [{"section": sec, **i} for i in (gt.get(sec) or []) if isinstance(i, dict)]
    return items


def content_hash(gt: dict[str, Any]) -> str:
    ref = {k: gt.get(k) for k in SECTIONS}
    return hashlib.sha256(json.dumps(ref, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def provenance(gt: dict[str, Any]) -> dict[str, int]:
    items = all_items(gt)
    return {"items": len(items),
            "prefilled_from_extraction": sum(1 for i in items if i.get("origin") == PREFILLED),
            "prefilled_unconfirmed": sum(1 for i in items if i.get("origin") == PREFILLED and not i.get("confirmed"))}


def load_ground_truth(ground_truth_dir: Path, document_id: str) -> tuple[dict[str, Any] | None, str | None]:
    """(verified ground truth, None) or (None, reason it cannot be used)."""
    gt, reason = read_ground_truth(ground_truth_dir, document_id)
    if gt is None:
        return None, reason
    if gt.get("verified") is not True:
        return None, "ground truth exists but is not marked verified"
    if gt.get("content_sha256") and gt["content_sha256"] != content_hash(gt):
        return None, "ground truth was modified after verification; verify it again"
    if not any(gt.get(k) for k in SECTIONS):
        return None, "ground truth has no pages, tables, key-values or labels"
    if provenance(gt)["prefilled_unconfirmed"]:
        return None, "ground truth has prefilled items that were never confirmed"
    return gt, None


def read_ground_truth(ground_truth_dir: Path, document_id: str) -> tuple[dict[str, Any] | None, str | None]:
    """The file as stored (verified or not), or (None, reason)."""
    path = ground_truth_dir / f"{document_id}.json"
    if not path.is_file():
        return None, "no ground truth file for this document"
    if path.stat().st_size > MAX_GROUND_TRUTH_BYTES:
        return None, "ground truth file too large"
    try:
        gt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None, "ground truth file is not valid JSON"
    if not isinstance(gt, dict):
        return None, "ground truth file must be a JSON object"
    if gt.get("document_id") not in (None, document_id):
        return None, "ground truth file belongs to a different document"
    return gt, None


# ---------------- evaluation ----------------

def _f1(scores: dict[str, float]) -> float:
    p, r = scores["token_precision"], scores["token_recall"]
    return 2 * p * r / (p + r) if p + r else 0.0


def _ratio(correct: int, total: int) -> float | None:
    return round(correct / total, 4) if total else None


def _eval_text(gt, pages) -> dict[str, Any] | None:
    per_page: list[dict[str, Any]] = []
    correct = incorrect = 0
    for n, entry in sorted(page_entries(gt).items()):
        extracted = "\n".join(e.get("content", "") for e in pages.get(n, []) if e.get("element_type") != "IMAGE")
        s = text_scores(extracted, entry["text"])
        ex, tr = Counter(_norm(extracted).split()), Counter(_norm(entry["text"]).split())
        matched = sum((ex & tr).values())
        missing, extra = tr - ex, ex - tr
        correct += matched
        incorrect += sum(missing.values()) + sum(extra.values())
        per_page.append({
            "page_number": n, "f1": round(_f1(s), 4), "precision": round(s["token_precision"], 4),
            "recall": round(s["token_recall"], 4), "missing_page": n not in pages,
            "reference_words": sum(tr.values()), "matched_words": matched,
            "missing_words": sorted(missing.elements())[:MAX_WORD_SAMPLES],
            "extra_words": sorted(extra.elements())[:MAX_WORD_SAMPLES],
            "origin": entry["origin"],
        })
    if not per_page:
        return None
    return {"score": round(sum(p["f1"] for p in per_page) / len(per_page), 4), "evaluated": len(per_page),
            "unit": "pages (words counted below)", "correct": correct, "incorrect": incorrect,
            "correct_unit": "matched words", "incorrect_unit": "missing + extra words", "items": per_page}


def _eval_tables(gt, pages) -> dict[str, Any] | None:
    results = []
    for i, t in enumerate(gt.get("tables") or []):
        rows = [[str(c) for c in r] for r in (t.get("rows") or [])]
        page = t.get("page_number")
        candidates = [(e.get("element_id"), e.get("attributes", {}).get("rows") or []) for e in pages.get(page, [])
                      if e.get("element_type") == "TABLE"]
        best_id, best_rows, best = None, [], -1.0
        for eid, c in candidates:
            acc = table_cell_accuracy(c, rows)
            if acc > best:
                best_id, best_rows, best = eid, c, acc
        cells = sum(len(r) for r in rows)
        mismatches = [{"row": ri + 1, "col": ci + 1, "expected": cell,
                       "extracted": (best_rows[ri][ci] if ri < len(best_rows) and ci < len(best_rows[ri]) else None)}
                      for ri, r in enumerate(rows) for ci, cell in enumerate(r)
                      if not (ri < len(best_rows) and ci < len(best_rows[ri]) and
                              _norm(best_rows[ri][ci] or "") == _norm(cell))]
        results.append({"table": i + 1, "page_number": page, "element_id": best_id, "cells": cells,
                        "correct": cells - len(mismatches), "incorrect": len(mismatches),
                        "score": round((cells - len(mismatches)) / cells, 4) if cells else None,
                        "mismatches": mismatches[:MAX_CELL_MISMATCHES], "origin": t.get("origin", "manual")})
    if not results:
        return None
    total = sum(r["cells"] for r in results)
    correct = sum(r["correct"] for r in results)
    return {"score": _ratio(correct, total), "evaluated": total, "unit": "table cells", "correct": correct,
            "incorrect": total - correct, "items": results}


def _extracted_pairs(pages) -> list[dict[str, Any]]:
    out = []
    for n, els in pages.items():
        for e in els:
            for p in (e.get("attributes") or {}).get("pairs") or []:
                out.append({"page_number": n, "element_id": e.get("element_id"),
                            "key": p.get("key"), "value": p.get("value")})
    return out


def _eval_key_values(gt, pages) -> dict[str, Any] | None:
    refs = [kv for kv in (gt.get("key_values") or []) if isinstance(kv, dict) and kv.get("key")]
    if not refs:
        return None
    extracted = _extracted_pairs(pages)
    results = []
    for kv in refs:
        page = kv.get("page_number")
        same_key = [x for x in extracted if _norm(x["key"] or "") == _norm(kv["key"])
                    and (page is None or x["page_number"] == page)]
        hit = next((x for x in same_key if _norm(x["value"] or "") == _norm(str(kv.get("value", "")))), None)
        found = hit or (same_key[0] if same_key else None)
        results.append({"page_number": page if page is not None else (found or {}).get("page_number"),
                        "key": kv["key"], "expected": kv.get("value", ""),
                        "extracted": found["value"] if found else None,
                        "element_id": found["element_id"] if found else None, "correct": hit is not None,
                        "problem": None if hit else ("key not found" if not same_key else "different value"),
                        "origin": kv.get("origin", "manual")})
    correct = sum(r["correct"] for r in results)
    return {"score": _ratio(correct, len(results)), "evaluated": len(results), "unit": "key-value pairs",
            "correct": correct, "incorrect": len(results) - correct, "items": results}


def _eval_labels(gt, pages, classification) -> dict[str, Any] | None:
    labels = [lab for lab in (gt.get("labels") or []) if isinstance(lab, dict)]
    if not labels:
        return None
    cats = {c["element_id"]: c.get("category") for c in (classification or {}).get("elements", [])}
    elements = [(n, _norm(e.get("content", "")), e["element_id"]) for n, els in pages.items() for e in els]
    results = []
    for lab in labels:
        snippet, page = _norm(str(lab.get("snippet", ""))), lab.get("page_number")
        match = next(((n, eid) for n, text, eid in elements
                      if snippet and snippet in text and (page is None or n == page)), None)
        predicted = cats.get(match[1]) if match else None
        results.append({"page_number": match[0] if match else page, "snippet": str(lab.get("snippet", ""))[:200],
                        "expected": lab.get("category"), "predicted": predicted,
                        "element_id": match[1] if match else None,
                        "correct": match is not None and predicted == lab.get("category"),
                        "problem": None if match else "snippet not found in the extracted elements",
                        "origin": lab.get("origin", "manual")})
    correct = sum(r["correct"] for r in results)
    return {"score": _ratio(correct, len(results)), "evaluated": len(results), "unit": "labelled snippets",
            "correct": correct, "incorrect": len(results) - correct, "items": results}


def evaluate_document(gt: dict[str, Any], normalized: dict[str, Any], classification: dict[str, Any] | None
                      ) -> dict[str, Any]:
    pages = {p["page_number"]: p.get("elements", []) for p in normalized.get("pages", [])}
    components = {k: v for k, v in (
        ("text", _eval_text(gt, pages)), ("tables", _eval_tables(gt, pages)),
        ("key_values", _eval_key_values(gt, pages)), ("classification", _eval_labels(gt, pages, classification)),
    ) if v is not None}
    if not components:
        return _not_evaluated("ground truth sections are empty or malformed")
    extraction = [components[k]["score"] for k in EXTRACTION_COMPONENTS
                  if k in components and components[k]["score"] is not None]
    overall = round(sum(extraction) / len(extraction), 4) if extraction else None
    return {
        "status": EVALUATED, "reason": None, "accuracy": overall,
        "method": METHOD, "components": components,
        "totals": {"evaluated_items": sum(c["evaluated"] for c in components.values()),
                   "correct": sum(c["correct"] for c in components.values()),
                   "incorrect": sum(c["incorrect"] for c in components.values()),
                   "note": "items are counted in each component's own unit (pages, cells, pairs, labels); "
                           "text correct/incorrect are words"},
        "provenance": provenance(gt),
        "verified_by": str(gt.get("verified_by") or "")[:80] or None,
        "verified_at": str(gt.get("verified_at") or "")[:40] or None,
    }


def document_accuracy(ground_truth_dir: Path, document_id: str, normalized: dict[str, Any] | None,
                      classification: dict[str, Any] | None) -> dict[str, Any]:
    gt, reason = load_ground_truth(ground_truth_dir, document_id)
    if gt is None:
        return _not_evaluated(reason or "ground truth unavailable")
    if not normalized:
        return _not_evaluated("no extraction results for this document")
    return evaluate_document(gt, normalized, classification)
