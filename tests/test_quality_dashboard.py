"""S7 evaluation & quality dashboard: aggregation of stored artifacts and the read-only API."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config.settings import Settings
from src.evaluation import dashboard as dash

ROOT = Path(__file__).parents[1]


# ---------------- fixtures: synthetic evaluation artifacts with known values ----------------

def _semantic(label, dataset, evaluator, items, acc, macro, weighted, subsets=None, figures=None, tables=None,
              special=None, llm_used=False, estimate=7):
    return {
        "run_id": "x", "label": label, "generated_at": "2026-12-15T00:00:00+00:00", "dataset_version": dataset,
        "eval_version": evaluator, "synthetic": True, "llm_used": llm_used,
        "metrics": {"all": {"items": items, "accuracy": acc, "macro_f1": macro, "weighted_f1": weighted,
                            "per_class": {"HEADING": {"precision": 0.5, "recall": 1.0, "f1": 0.6667, "support": 2,
                                                      "predicted": 4},
                                          "STAMP": {"precision": None, "recall": 0.0, "f1": 0.0, "support": 1,
                                                    "predicted": 0}}},
                    **(subsets or {})},
        "category": {"matched_items": 10, "rule_decided": 8, "rule_decided_correct": 8, "rule_decided_accuracy": 1.0,
                     "ambiguous_items": 2, "ambiguous_by_class": {"LIST": 2}, "wrong": []},
        "routing": {"checked_items": 5, "correct": 4, "accuracy": 0.8, "wrong": [{}]},
        **({"figures": figures} if figures else {}), **({"tables": tables} if tables else {}),
        **({"special": special} if special else {}),
        "llm_calls_estimate": {"total": estimate, "per_document": {"a": estimate}},
        "errors": [{"class": "HEADING"}, {"class": "HEADING"}, {"class": "STAMP"}],
        "items": [{"element_id": "E1", "rule_category": "STRUCTURED"}, {"element_id": "E2", "rule_category": None},
                  {"element_id": None, "rule_category": None}, {"element_id": "E3", "rule_category": "UNSTRUCTURED"}],
    }


FIG = {"gt_regions": 4, "predicted": 4, "true_positives": 3, "false_positives": 1, "false_negatives": 1,
       "precision": 0.75, "recall": 0.75, "f1": 0.75, "mean_iou": 0.9, "kind_accuracy": 1.0, "caption_accuracy": 0.5}
TAB = {"gt_tables": 2, "true_positives": 1, "false_positives": 0, "false_negatives": 1, "precision": 1.0,
       "recall": 0.5, "f1": 0.6667, "mean_iou": 0.99, "row_count_accuracy": 1.0, "column_count_accuracy": 1.0,
       "cells": 6, "cell_exact_accuracy": 1.0, "cell_text_preserved": 1.0, "caption_accuracy": 1.0,
       "by_method": {"horizontal_rules": 1}, "false_negative_list": [{"document": "d", "page": 1, "scenario": "s"}]}


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) if not isinstance(data, str) else data, encoding="utf-8")


@pytest.fixture()
def eval_dir(tmp_path: Path) -> Path:
    d = tmp_path / "evaluation"
    _write(d / "semantic_run_20261201T000000000001" / "results.json",
           _semantic("baseline", "sem-gt-v1", "sem-eval-v1", 10, 0.6, 0.5, 0.55))
    _write(d / "semantic_run_20261202T000000000001" / "results.json",
           _semantic("s3", "sem-gt-v2", "sem-eval-v2", 14, 0.8, 0.7, 0.75,
                     subsets={"v1_documents": {"items": 10, "accuracy": 0.9, "macro_f1": 0.8, "weighted_f1": 0.85}},
                     figures=FIG))
    _write(d / "semantic_run_20261203T000000000001" / "results.json",
           _semantic("my-experiment", "sem-gt-v2", "sem-eval-v2", 14, 0.85, 0.75, 0.8,
                     subsets={"v1_documents": {"items": 11, "accuracy": 0.95, "macro_f1": 0.9, "weighted_f1": 0.9}},
                     figures=FIG, tables=TAB,
                     special={"STAMP": {"support": 1, "precision": None, "recall": 0.0, "f1": 0.0,
                                        "false_positives": 0, "false_negatives": 1}}))
    _write(d / "semantic_run_20261204T000000000001" / "results.json", "{not json")  # unreadable run
    _write(d / "ocr_run_20261201T000000000001" / "results.json", {
        "generated_at": "2026-12-01", "configs": {"baseline": {}, "denoise": {"ocr_denoise": True}},
        "summary": {"baseline": {"ALL": {"pages": 3, "cer": 0.3, "wer": 0.4, "parse_seconds": 1.5},
                                 "scan_rot90": {"cer": 0.9, "wer": 1.0}},
                    "denoise": {"ALL": {"pages": 3, "cer": 0.2, "wer": 0.3, "parse_seconds": 2.0},
                                "SCANS": {"pages": 2, "cer": 0.25, "wer": 0.35}}},
        "recommendation": {"recommended": "denoise", "rule": "lowest CER", "ranking": ["denoise", "baseline"]},
        "pages": {"baseline": [], "denoise": []}})
    (d / "ocr_run_20261202T000000000001" / "corpus").mkdir(parents=True)  # a run that never finished
    _write(d / "evaluation_20261201T000000.json", {
        "run": "20261201T000000", "summary": {
            "documents": 2, "llm_enabled": True, "validation_failure_rate": 0.0,
            "classification": {"STRUCTURED": {"precision": 1.0, "recall": 0.5, "f1": 0.6667, "support": 2},
                               "UNSTRUCTURED": {"precision": 0.9, "recall": 1.0, "f1": 0.9474, "support": 9}},
            "latency": {"mean_seconds_per_document": 2.0, "mean_seconds_per_page": 1.0},
            "cache_and_llm": {"ambiguous_after_rules": 5, "pass1_llm_calls": 3, "pass2_llm_calls": 0,
                              "pass1_cache_hit_rate": 0.4}},
        "pass1_classification": {"llm_failures": 0}})
    _write(d / "notes.txt", "ignored")
    return d


# ---------------- synthetic aggregation ----------------

def test_semantic_run_summary_reports_stored_values(eval_dir):
    s = dash.semantic_run_summary(eval_dir / "semantic_run_20261203T000000000001")
    assert s["readable"] and (s["accuracy"], s["macro_f1"], s["weighted_f1"], s["items"]) == (0.85, 0.75, 0.8, 14)
    assert s["stage"] is None  # a label that is not a development stage is not given one
    assert s["subsets"]["v1_documents"] == {"items": 11, "accuracy": 0.95, "macro_f1": 0.9, "weighted_f1": 0.9}
    assert s["figures"]["f1"] == 0.75 and s["tables"]["f1"] == 0.6667 and s["tables"]["by_method"] == {"horizontal_rules": 1}
    assert s["category"] == {"rule_decided": 8, "rule_decided_accuracy": 1.0, "ambiguous_items": 2}
    assert s["routing_accuracy"] == 0.8 and s["errors"] == 3


def test_estimated_and_actual_llm_calls_are_distinct_and_unmeasured_actual_is_unavailable(eval_dir):
    s = dash.semantic_run_summary(eval_dir / "semantic_run_20261203T000000000001")
    assert s["llm_calls"]["estimated"] == 7
    assert s["llm_calls"]["actual"] is None and "llm_used=false" in s["llm_calls"]["actual_reason"]


def test_missing_metrics_are_none_not_zero(eval_dir):
    s = dash.semantic_run_summary(eval_dir / "semantic_run_20261201T000000000001")
    assert s["figures"] is None and s["tables"] is None  # not measured in that run
    bad = dash.semantic_run_summary(eval_dir / "semantic_run_20261204T000000000001")
    assert bad == {"run_id": "semantic_run_20261204T000000000001", "readable": False,
                   "reason": "results.json missing or unreadable"}
    detail = dash.semantic_run_detail(eval_dir / "semantic_run_20261203T000000000001")
    stamp = next(c for c in detail["per_class"] if c["class"] == "STAMP")
    assert stamp["precision"] is None and stamp["f1"] == 0.0  # a real 0 stays 0; a missing value stays None


def test_semantic_detail_per_class_special_and_category(eval_dir):
    d = dash.semantic_run_detail(eval_dir / "semantic_run_20261203T000000000001")
    assert [c["class"] for c in d["per_class"]] == ["HEADING", "STAMP"]
    assert d["per_class"][0] == {"class": "HEADING", "precision": 0.5, "recall": 1.0, "f1": 0.6667, "support": 2,
                                 "predicted": 4}
    assert d["special"]["STAMP"]["false_negatives"] == 1
    assert d["table_false_negatives"] == [{"document": "d", "page": 1, "scenario": "s"}]
    cat = d["category_detail"]
    assert cat["rule_decided_correct"] == 8 and cat["wrong"] == 0
    assert cat["assigned"] == {"STRUCTURED": 1, "not classified (figure region)": 1, "UNSTRUCTURED": 1}
    assert d["errors_by_class"] == {"HEADING": 2, "STAMP": 1}
    assert dash.semantic_run_detail(eval_dir / "semantic_run_20261204T000000000001") is None


def test_comparable_history_follows_one_document_set_and_flags_changes(eval_dir):
    runs = [dash.semantic_run_summary(p) for p in sorted(eval_dir.glob("semantic_run_*"))]
    series = {s["dataset"]: s for s in dash.comparable_history(runs)}
    v1 = series["sem-gt-v1"]
    assert [(p["label"], p["items"], p["accuracy"]) for p in v1["points"]] == [
        ("baseline", 10, 0.6), ("s3", 10, 0.9), ("my-experiment", 11, 0.95)]
    assert v1["delta_first_to_last"] == {"accuracy": 0.35, "macro_f1": 0.4, "weighted_f1": 0.35}
    assert any("item count differs" in n for n in v1["notes"])
    assert any("sem-eval-v1, sem-eval-v2" in n for n in v1["notes"])
    v2 = series["sem-gt-v2"]
    assert [p["accuracy"] for p in v2["points"]] == [0.8, 0.85] and v2["notes"] == []
    assert "sem-gt-v3" not in series  # no run contains it: no invented points


def test_ocr_runs_complete_and_incomplete(eval_dir):
    o = dash.ocr_run_summary(eval_dir / "ocr_run_20261201T000000000001")
    assert o["complete"] and o["recommended"] == "denoise" and o["ranking"] == ["denoise", "baseline"]
    base = next(c for c in o["configs"] if c["config"] == "baseline")
    assert base["all_pages"]["cer"] == 0.3 and base["scanned_pages"] is None  # older run without the SCANS group
    assert base["variants"] == {"scan_rot90": {"cer": 0.9, "wer": 1.0}}
    assert base["all_pages"]["reading_order_accuracy"] is None
    inc = dash.ocr_run_summary(eval_dir / "ocr_run_20261202T000000000001")
    assert inc["complete"] is False and "did not finish" in inc["reason"]


def test_legacy_pipeline_evaluation(eval_dir):
    e = dash.legacy_evaluation_summary(eval_dir / "evaluation_20261201T000000.json")
    assert e["readable"] and e["structured_vs_unstructured"]["STRUCTURED"]["f1"] == 0.6667
    assert e["llm_calls"] == {"candidates_after_rules": 5, "actual_pass1": 3, "actual_pass2": 0,
                              "cache_hit_rate_pass1": 0.4}


# ---------------- real documents ----------------

class _Registry:
    def __init__(self, metas):
        self.metas = metas

    def get(self, doc_id):
        return self.metas.get(doc_id)


def _meta(status, filename="f.pdf", error=None, pages=2):
    return SimpleNamespace(status=SimpleNamespace(value=status), filename=filename, error=error, page_count=pages)


def test_real_documents_groups_sums_and_unavailable_counters(tmp_path):
    md, up = tmp_path / "metadata", tmp_path / "uploads"
    for i in ("DOC_aa", "DOC_bb", "DOC_cc", "DOC_dd"):
        (up / i).mkdir(parents=True)
    (up / "not_a_doc").mkdir()
    _write(md / "DOC_aa_metrics.json", {"page_count": 2, "timings_seconds": {"parsing": 1.0, "classification": 3.0},
                                        "review_items": 0, "classification": {
                                            "ambiguous_after_rules": 4, "llm_calls": 1, "cache_hits": 3,
                                            "llm_failures": 0, "sent_to_review": 0, "llm_budget_skipped": 0}})
    _write(md / "DOC_bb_metrics.json", {"page_count": 3, "timings_seconds": {"parsing": 2.0}, "review_items": 5,
                                        "classification": {"ambiguous_after_rules": 6, "llm_calls": 6,
                                                           "cache_hits": 0, "llm_failures": 1}})
    _write(md / "DOC_aa_classification.json", {"elements": [{"category": "STRUCTURED"}, {"category": "UNSTRUCTURED"},
                                                            {"category": None}]})
    reg = _Registry({"DOC_aa": _meta("completed"), "DOC_bb": _meta("completed_with_review"),
                     "DOC_cc": _meta("failed", error="boom"), "DOC_dd": _meta("duplicate")})
    r = dash.real_documents(md, up, reg)
    assert r["documents"] == 4
    assert r["status_groups"] == {"completed": 1, "review_required": 1, "failed": 1, "skipped": 1}
    t = r["processing_time"]
    assert t["documents_timed"] == 2 and t["total_seconds"] == 6.0 and t["median_seconds_per_document"] == 3.0
    assert t["seconds_per_page"] == 1.2  # (4 + 2) s / (2 + 3) pages
    llm = r["llm_calls"]
    assert llm["candidates_after_rules"] == {"value": 10, "documents_reporting": 2}
    assert llm["actual"] == {"value": 7, "documents_reporting": 2}
    assert llm["budget_skipped"] == {"value": 0, "documents_reporting": 1}  # reported 0 is a real 0
    assert llm["skipped_unreliable_ocr"] == {"value": None, "documents_reporting": 0}  # never recorded: unavailable
    assert r["categories"] == {"STRUCTURED": 1, "UNSTRUCTURED": 1, "unclassified": 1}
    assert r["review_items"] == {"value": 5, "documents_reporting": 2}
    assert {d["document_id"] for d in r["attention"]} == {"DOC_bb", "DOC_cc", "DOC_dd"}
    failed = next(d for d in r["per_document"] if d["document_id"] == "DOC_cc")
    assert failed["error"] == "boom" and failed["processing_seconds"] is None and failed["llm_calls_actual"] is None


def test_real_documents_empty(tmp_path):
    r = dash.real_documents(tmp_path / "md", tmp_path / "missing", _Registry({}))
    assert r["documents"] == 0 and r["status_groups"] == {} and r["categories"] is None
    assert r["processing_time"]["total_seconds"] is None and r["llm_calls"]["actual"]["value"] is None


# ---------------- whole dashboard ----------------

def test_build_dashboard_latest_run_history_and_missing_stages(eval_dir, tmp_path):
    d = dash.build_dashboard(eval_dir, tmp_path / "md", tmp_path / "up", _Registry({}))
    assert d["read_only"] is True
    latest = d["synthetic"]["latest_semantic_run"]
    assert latest["run_id"] == "semantic_run_20261203T000000000001"  # newest readable run, unreadable one skipped
    assert d["synthetic"]["latest_ocr_run"]["run_id"] == "ocr_run_20261201T000000000001"
    assert [r["readable"] for r in d["history"]["semantic_runs"]] == [True, True, True, False]
    assert [(r["run_id"][-6:], r["complete"]) for r in d["history"]["ocr_runs"]] == [("000001", True), ("000001", False)]
    assert d["history"]["stages_without_artifacts"] == ["S2", "S4", "S5", "S6"]  # S1 (baseline), S3 (s3) exist
    assert len(d["synthetic"]["pipeline_evaluations"]) == 1


def test_build_dashboard_without_any_artifacts(tmp_path):
    d = dash.build_dashboard(tmp_path / "none", tmp_path / "md", tmp_path / "up", None)
    assert d["synthetic"]["latest_semantic_run"] is None and d["synthetic"]["latest_ocr_run"] is None
    assert d["history"]["semantic_runs"] == [] and d["history"]["comparable"] == []
    assert d["history"]["stages_without_artifacts"] == list(dash.STAGES)


def _tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        h.update(str(p.relative_to(root)).encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


# ---------------- API ----------------

@pytest.fixture()
def api_settings(settings: Settings, eval_dir: Path) -> Settings:
    target = settings.evaluation_dir
    target.mkdir(parents=True, exist_ok=True)
    for p in eval_dir.rglob("*"):
        dest = target / p.relative_to(eval_dir)
        if p.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
        else:
            dest.write_bytes(p.read_bytes())
    return settings


def _no_pipeline(_reprocess):
    raise AssertionError("the dashboard must never start document processing")


def test_dashboard_module_does_not_import_processing_or_llm_code():
    src = (ROOT / "src" / "evaluation" / "dashboard.py").read_text(encoding="utf-8")
    imports = [ln for ln in src.splitlines() if ln.startswith(("import ", "from "))]
    assert not any(m in ln for ln in imports for m in ("classification", "pipeline", "parsing", "cache", "pymupdf"))


def test_dashboard_api_response_is_read_only(api_settings: Settings):
    before = _tree_hash(api_settings.output_dir)
    with TestClient(create_app(api_settings, pipeline_factory=_no_pipeline)) as c:
        r = c.get("/api/quality/dashboard")
        assert c.get("/api/quality/dashboard").status_code == 200
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/json")
    body = r.json()
    assert set(body) == {"generated_at", "read_only", "synthetic", "history", "real_documents"}
    assert body["synthetic"]["latest_semantic_run"]["accuracy"] == 0.85
    assert body["synthetic"]["latest_semantic_run"]["llm_calls"]["actual"] is None
    assert body["real_documents"]["documents"] == 0
    assert _tree_hash(api_settings.output_dir) == before  # nothing written; _no_pipeline proves no processing


def test_dashboard_api_with_empty_output_dir(settings: Settings):
    with TestClient(create_app(settings, pipeline_factory=_no_pipeline)) as c:
        r = c.get("/api/quality/dashboard")
    assert r.status_code == 200
    assert r.json()["synthetic"]["latest_semantic_run"] is None


def test_dashboard_route_is_only_a_get(settings: Settings):
    paths = create_app(settings).openapi()["paths"]
    assert set(paths["/api/quality/dashboard"]) == {"get"}
    assert not any(p.startswith("/api/quality") and p != "/api/quality/dashboard" for p in paths)


def test_frontend_uses_the_dashboard_and_existing_summary_routes(settings: Settings):
    js = (ROOT / "src" / "api" / "static" / "quality.js").read_text(encoding="utf-8")
    assert 'api("/api/quality/dashboard")' in js and 'api("/api/evaluation/summary")' in js
    assert not re.search(r"method:\s*\"(POST|PUT|PATCH|DELETE)\"", js)  # read-only view: GET requests only
    paths = create_app(settings).openapi()["paths"]
    assert "/api/evaluation/summary" in paths and "/api/quality/dashboard" in paths
    index = (ROOT / "src" / "api" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'href="#/quality"' in index and 'id="view-quality"' in index and "/static/quality.js?v=" in index


def test_frontend_shows_no_synthetic_benchmark_sections():
    # The view shows real-document data only; synthetic artifacts stay on disk and in the API response.
    js = (ROOT / "src" / "api" / "static" / "quality.js").read_text(encoding="utf-8")
    assert "d.synthetic" not in js and "d.history" not in js and "SYNTHETIC BENCHMARK" not in js
    assert "realSection(d.real_documents, ev)" in js


# ---------------- the project's stored artifacts (skipped when absent) ----------------

def test_aggregation_matches_the_stored_latest_semantic_run():
    eval_dir = ROOT / "data" / "output" / "evaluation"
    runs = sorted(p for p in eval_dir.glob("semantic_run_*") if (p / "results.json").is_file()) if eval_dir.is_dir() else []
    if not runs:
        pytest.skip("no stored semantic benchmark run")
    raw = json.loads((runs[-1] / "results.json").read_text(encoding="utf-8"))
    s = dash.semantic_run_summary(runs[-1])
    assert (s["accuracy"], s["macro_f1"], s["weighted_f1"], s["items"]) == tuple(
        raw["metrics"]["all"][k] for k in ("accuracy", "macro_f1", "weighted_f1", "items"))
    assert s["llm_calls"]["estimated"] == raw["llm_calls_estimate"]["total"]
