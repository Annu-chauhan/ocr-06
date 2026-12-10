"""Benchmark management: ground-truth drafts, explicit verification, evaluation runs, history and comparison.

* Drafts are saved as `<ground_truth_dir>/<document_id>.json` with `verified: false`. Saving always clears any
  earlier verification: a changed reference must be verified again.
* `verify` is the only code path that sets `verified: true`. It refuses while prefilled items are unconfirmed and
  records who verified, when, and a hash of the reference content (a later hand edit invalidates it).
* Prefill copies the pipeline's own extraction into a draft, marked `origin: prefilled_from_extraction` and
  `confirmed: false` per item. It is a starting point for a person to correct, never a reference by itself.
* Each evaluation run evaluates the document's CURRENT saved output (never reprocesses) and is written to its own
  new file under `<output_dir>/evaluation/benchmarks/<document_id>/`; runs are never overwritten.
* The pipeline version of a run is the fingerprint recorded in `<id>_metrics.json` when the output was produced
  (`pipeline_version`); outputs produced before that was recorded say "not recorded".
"""

from __future__ import annotations

import json
import secrets
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.config.settings import Settings
from src.evaluation.ground_truth import (
    EVALUATED, PREFILLED, SECTIONS, content_hash, evaluate_document, load_ground_truth, provenance,
    read_ground_truth,
)
from src.monitoring.version import pipeline_fingerprint
from src.utils.fileio import atomic_write_text

# ---------------- ground-truth drafts ----------------

class _Item(BaseModel):
    model_config = ConfigDict(extra="forbid")
    origin: str = Field(default="manual", pattern="^(manual|imported|prefilled_from_extraction)$")
    confirmed: bool = True


class _Page(_Item):
    text: str = Field(max_length=200_000)


class _Table(_Item):
    page_number: int = Field(ge=1)
    rows: list[list[str | None]] = Field(min_length=1)


class _KeyValue(_Item):
    page_number: int | None = Field(default=None, ge=1)
    key: str = Field(min_length=1, max_length=500)
    value: str = Field(default="", max_length=5000)


class _Label(_Item):
    page_number: int | None = Field(default=None, ge=1)
    snippet: str = Field(min_length=3, max_length=1000)
    category: str = Field(pattern="^(STRUCTURED|UNSTRUCTURED)$")


class GroundTruthDraft(BaseModel):
    """What a client may send. Verification fields are not accepted here (see `verify`)."""
    model_config = ConfigDict(extra="ignore")
    notes: str | None = Field(default=None, max_length=2000)
    pages: dict[str, str | _Page] = Field(default_factory=dict)
    tables: list[_Table] = Field(default_factory=list)
    key_values: list[_KeyValue] = Field(default_factory=list)
    labels: list[_Label] = Field(default_factory=list)

    @field_validator("pages")
    @classmethod
    def _page_keys(cls, v: dict) -> dict:
        for k in v:
            if not str(k).isdigit() or int(k) < 1:
                raise ValueError(f"page key {k!r} must be a page number >= 1")
        return v


class BenchmarkError(ValueError):
    pass


def _gt_path(settings: Settings, document_id: str) -> Path:
    return settings.ground_truth_dir / f"{document_id}.json"


def _write_gt(settings: Settings, document_id: str, gt: dict[str, Any]) -> None:
    settings.ground_truth_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(_gt_path(settings, document_id), json.dumps(gt, indent=2, ensure_ascii=False))


def ground_truth_status(settings: Settings, document_id: str) -> dict[str, Any]:
    gt, reason = read_ground_truth(settings.ground_truth_dir, document_id)
    if gt is None:
        return {"state": "none", "reason": reason}
    usable, why = load_ground_truth(settings.ground_truth_dir, document_id)
    counts = {"pages": len(gt.get("pages") or {}), "tables": len(gt.get("tables") or []),
              "key_values": len(gt.get("key_values") or []), "labels": len(gt.get("labels") or [])}
    return {"state": "verified" if usable else "draft", "reason": why, "counts": counts, **provenance(gt),
            "verified_by": gt.get("verified_by") if usable else None,
            "verified_at": gt.get("verified_at") if usable else None,
            "content_sha256": content_hash(gt)}


def save_draft(settings: Settings, document_id: str, payload: dict[str, Any], origin: str | None = None
               ) -> dict[str, Any]:
    """Validate and store as an UNVERIFIED draft (any earlier verification is cleared)."""
    try:
        draft = GroundTruthDraft.model_validate(payload)
    except ValidationError as exc:
        raise BenchmarkError("; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:10])) from None
    gt = draft.model_dump(mode="json", exclude_none=False)
    if origin:  # e.g. "imported": items without an explicit origin get this one
        for sec in ("tables", "key_values", "labels"):
            for i, raw in zip(gt[sec], payload.get(sec) or [], strict=False):
                if isinstance(raw, dict) and "origin" not in raw:
                    i["origin"] = origin
        for k, raw in (payload.get("pages") or {}).items():
            if isinstance(raw, str) or (isinstance(raw, dict) and "origin" not in raw):
                text = raw if isinstance(raw, str) else raw.get("text", "")
                gt["pages"][str(k)] = {"text": text, "origin": origin, "confirmed": True}
    out = {"document_id": document_id, "verified": False, "verified_by": None, "verified_at": None,
           "content_sha256": None, "updated_at": datetime.now(UTC).isoformat(), **gt}
    _write_gt(settings, document_id, out)
    return ground_truth_status(settings, document_id)


def prefill_from_extraction(settings: Settings, document_id: str, normalized: dict[str, Any],
                            classification: dict[str, Any] | None, sections: tuple[str, ...] = SECTIONS
                            ) -> dict[str, Any]:
    """A draft copied from the pipeline's output: every item unconfirmed until a person checks it."""
    if _gt_path(settings, document_id).exists():
        raise BenchmarkError("a ground-truth file already exists for this document; edit it instead")
    item = {"origin": PREFILLED, "confirmed": False}
    pages, tables, kvs, labels = {}, [], [], []
    cats = {c["element_id"]: c.get("category") for c in (classification or {}).get("elements", [])}
    for p in normalized.get("pages", []):
        n, els = p["page_number"], p.get("elements", [])
        if "pages" in sections:
            text = "\n".join(e.get("content", "") for e in els if e.get("element_type") != "IMAGE")
            if text.strip():
                pages[str(n)] = {"text": text, **item}
        for e in els:
            attrs = e.get("attributes") or {}
            if "tables" in sections and e.get("element_type") == "TABLE" and attrs.get("rows"):
                tables.append({"page_number": n, "rows": attrs["rows"], **item})
            if "key_values" in sections:
                kvs += [{"page_number": n, "key": kv["key"], "value": kv.get("value") or "", **item}
                        for kv in attrs.get("pairs") or [] if kv.get("key")]
            if "labels" in sections and cats.get(e["element_id"]) in ("STRUCTURED", "UNSTRUCTURED") \
                    and len(e.get("content", "").strip()) >= 3:
                labels.append({"page_number": n, "snippet": e["content"].strip()[:300],
                               "category": cats[e["element_id"]], **item})
    return save_draft(settings, document_id, {"pages": pages, "tables": tables, "key_values": kvs, "labels": labels})


def verify(settings: Settings, document_id: str, verified_by: str, expected_sha256: str | None = None
           ) -> dict[str, Any]:
    """The only way a file becomes verified. `expected_sha256` guards against verifying content the person did
    not see (the hash shown in the UI must still match)."""
    who = (verified_by or "").strip()
    if not 2 <= len(who) <= 80:
        raise BenchmarkError("enter who verified the reference data (2-80 characters)")
    gt, reason = read_ground_truth(settings.ground_truth_dir, document_id)
    if gt is None:
        raise BenchmarkError(reason or "no ground truth")
    if not any(gt.get(k) for k in SECTIONS):
        raise BenchmarkError("nothing to verify: the reference data is empty")
    prov = provenance(gt)
    if prov["prefilled_unconfirmed"]:
        raise BenchmarkError(f"{prov['prefilled_unconfirmed']} prefilled item(s) are not confirmed yet; check and "
                             "confirm or correct each one before verifying")
    digest = content_hash(gt)
    if expected_sha256 and expected_sha256 != digest:
        raise BenchmarkError("the reference data changed since it was loaded; reload and review it again")
    gt.update(verified=True, verified_by=who, verified_at=datetime.now(UTC).isoformat(), content_sha256=digest)
    _write_gt(settings, document_id, gt)
    return ground_truth_status(settings, document_id)


# ---------------- evaluation runs ----------------

def runs_dir(settings: Settings, document_id: str) -> Path:
    return settings.output_dir / "evaluation" / "benchmarks" / document_id


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, json.JSONDecodeError):
        return None


def run_evaluation(settings: Settings, document_id: str) -> dict[str, Any]:
    gt, reason = load_ground_truth(settings.ground_truth_dir, document_id)
    if gt is None:
        raise BenchmarkError(f"No verified benchmark available: {reason}")
    md = settings.metadata_dir
    normalized = _read(md / f"{document_id}_normalized.json")
    if not normalized:
        raise BenchmarkError("no extraction results for this document")
    classification = _read(md / f"{document_id}_classification.json")
    metrics = _read(md / f"{document_id}_metrics.json") or {}
    report = _read(settings.reports_dir / f"{document_id}_report.json") or {}
    result = evaluate_document(gt, normalized, classification)
    d = runs_dir(settings, document_id)
    d.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    # Run IDs sort newest-first by their timestamp; two runs within the clock's resolution would otherwise tie and
    # be ordered by the random suffix. Keep the stamp strictly after the newest existing run of this document.
    fmt = "%Y%m%dT%H%M%S%fZ"
    stamps = []
    for p in d.glob("*.json"):
        try:
            stamps.append(datetime.strptime(p.stem.split("_")[0], fmt).replace(tzinfo=UTC))
        except ValueError:
            continue
    if stamps and now <= max(stamps):
        now = max(stamps) + timedelta(microseconds=1)
    run_id = f"{now.strftime(fmt)}_{secrets.token_hex(3)}"
    run = {
        "run_id": run_id, "document_id": document_id, "evaluated_at": now.isoformat(),
        "output_generated_at": report.get("generated_at"),
        "pipeline_version": metrics.get("pipeline_version") or {"label": "not recorded (processed before version "
                                                                          "recording was added)"},
        "ground_truth": {"content_sha256": gt.get("content_sha256") or content_hash(gt),
                         "verified_by": gt.get("verified_by"), "verified_at": gt.get("verified_at"),
                         **provenance(gt)},
        "result": result,
    }
    atomic_write_text(d / f"{run_id}.json", json.dumps(run, indent=2, ensure_ascii=False), overwrite=False)
    return run


def _summary(run: dict[str, Any]) -> dict[str, Any]:
    r = run["result"]
    return {"run_id": run["run_id"], "evaluated_at": run["evaluated_at"],
            "output_generated_at": run.get("output_generated_at"),
            "pipeline_version": run["pipeline_version"].get("label"),
            "accuracy": r.get("accuracy"),
            "components": {k: c.get("score") for k, c in r.get("components", {}).items()},
            "totals": r.get("totals"), "ground_truth_sha256": run["ground_truth"]["content_sha256"],
            "prefilled_items": run["ground_truth"].get("prefilled_from_extraction", 0)}


def list_runs(settings: Settings, document_id: str) -> list[dict[str, Any]]:
    d = runs_dir(settings, document_id)
    runs = [_read(p) for p in sorted(d.glob("*.json"), reverse=True)] if d.is_dir() else []
    return [_summary(r) for r in runs if r and r.get("document_id") == document_id]


def get_run(settings: Settings, document_id: str, run_id: str) -> dict[str, Any] | None:
    if not run_id.replace("_", "").replace("T", "").replace("Z", "").isalnum() or len(run_id) > 40:
        return None
    run = _read(runs_dir(settings, document_id) / f"{run_id}.json")
    return run if run and run.get("document_id") == document_id else None


def _item_key(section: str, item: dict[str, Any]) -> str:
    if section == "text":
        return f"page {item['page_number']}"
    if section == "tables":
        return f"table {item['table']} (p.{item['page_number']})"
    if section == "key_values":
        return f"{item['key']} (p.{item.get('page_number')})"
    return f"{item['snippet'][:60]} (p.{item.get('page_number')})"


def compare_runs(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """b relative to a: score deltas per component and items that changed between correct and incorrect."""
    ca, cb = a["result"].get("components", {}), b["result"].get("components", {})
    deltas, changed = {}, []
    for k in sorted(set(ca) | set(cb)):
        sa, sb = (ca.get(k) or {}).get("score"), (cb.get(k) or {}).get("score")
        deltas[k] = {"a": sa, "b": sb, "delta": round(sb - sa, 4) if sa is not None and sb is not None else None}
        if k in ("key_values", "classification"):
            ia = {_item_key(k, i): i["correct"] for i in (ca.get(k) or {}).get("items", [])}
            for i in (cb.get(k) or {}).get("items", []):
                key = _item_key(k, i)
                if key in ia and ia[key] != i["correct"]:
                    changed.append({"component": k, "item": key, "page_number": i.get("page_number"),
                                    "now": "correct" if i["correct"] else "incorrect"})
    oa, ob = a["result"].get("accuracy"), b["result"].get("accuracy")
    return {"a": _summary(a), "b": _summary(b),
            "same_ground_truth": a["ground_truth"]["content_sha256"] == b["ground_truth"]["content_sha256"],
            "overall": {"a": oa, "b": ob, "delta": round(ob - oa, 4) if oa is not None and ob is not None else None},
            "components": deltas, "changed_items": changed}


def latest_evaluated_run(settings: Settings, document_id: str) -> dict[str, Any] | None:
    runs = list_runs(settings, document_id)
    return get_run(settings, document_id, runs[0]["run_id"]) if runs else None


__all__ = ["BenchmarkError", "EVALUATED", "compare_runs", "get_run", "ground_truth_status", "latest_evaluated_run",
           "list_runs", "pipeline_fingerprint", "prefill_from_extraction", "run_evaluation", "save_draft", "verify"]
