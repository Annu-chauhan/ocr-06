"""Stage trace, per-document report files and failures.log."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.evaluation import synthetic
from src.models.document import ProcessingStatus
from src.monitoring.stage_trace import STAGES, StageStatus, StageTrace
from tests.test_api import _upload, _wait
from tests.test_pipeline import make_pipeline

AFTER_PARSING = ["layout", "classification", "extraction", "validation", "output"]


def _statuses(stages) -> dict[str, str]:
    return {s.name if hasattr(s, "name") else s["name"]: str(s.status if hasattr(s, "status") else s["status"])
            for s in stages}


def _report(settings, doc_id: str) -> dict:
    return json.loads((settings.reports_dir / f"{doc_id}_report.json").read_text(encoding="utf-8"))


def _failures_log(settings) -> str:
    p = settings.logs_dir / "failures.log"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _break_parsing(pipe):
    def boom(*_a, **_k):
        raise RuntimeError("parser exploded")
    pipe.parser.parse = boom
    return pipe


# ---------------- unit ----------------

def test_stage_trace_unit():
    t = StageTrace()
    assert [s.name for s in t.stages] == list(STAGES)
    t.complete("ingestion", 0.1)
    t.complete("detection", 0.2)
    t.fail("parsing", "OCRError: x")
    t.close("not executed: 'parsing' stage failed")
    assert t.completed == ["ingestion", "detection"]
    assert t.failed.name == "parsing" and t.failed.error == "OCRError: x"
    assert t.not_executed == AFTER_PARSING
    assert all(s.reason for s in t.stages if s.status == StageStatus.NOT_EXECUTED)
    line = t.summary_line("DOC_1", "a.pdf", "failed")
    assert "FAILED at parsing: OCRError: x" in line
    assert "completed: ingestion, detection" in line and "not executed: " + ", ".join(AFTER_PARSING) in line
    with pytest.raises(KeyError):
        t.complete("nope")


# ---------------- pipeline ----------------

def test_success_writes_full_report(settings, table_pdf):
    r = make_pipeline(settings).process_file(table_pdf[0])
    assert r.status == ProcessingStatus.COMPLETED, r.error
    assert set(_statuses(r.stages).values()) == {"completed"}
    rep = _report(settings, r.document_id)
    assert r.report_path and r.report_path.endswith(f"{r.document_id}_report.json")
    assert rep["status"] == "completed" and rep["failed_stage"] is None and rep["not_executed_stages"] == []
    assert rep["completed_stages"] == list(STAGES)
    for key in ("metadata", "pages", "metrics", "validation", "classification", "structured", "unstructured"):
        assert rep[key] is not None, key
    assert rep["structured"]["tables"][0]["header"] == synthetic.TABLE_ROWS[0]
    assert rep["outputs"] and rep["intermediate_files"]
    txt = (settings.reports_dir / f"{r.document_id}_report.txt").read_text(encoding="utf-8")
    assert "Processing stages" in txt and "Table 1" in txt and "All prices are in USD" in txt
    assert _failures_log(settings) == ""


def test_parsing_failure_traced_everywhere(settings, table_pdf):
    r = _break_parsing(make_pipeline(settings)).process_file(table_pdf[0])
    assert r.status == ProcessingStatus.FAILED and "parser exploded" in r.error
    st = _statuses(r.stages)
    assert st["ingestion"] == st["detection"] == "completed" and st["parsing"] == "failed"
    assert all(st[s] == "not_executed" for s in AFTER_PARSING)

    failed = json.loads(next(settings.failed_dir.glob("*.json")).read_text())
    assert failed["stage"] == "parsing"
    assert failed["completed_stages"] == ["ingestion", "detection"]
    assert failed["not_executed_stages"] == AFTER_PARSING

    log = _failures_log(settings)
    assert f"{r.document_id} ({table_pdf[0].name}) FAILED at parsing: RuntimeError: parser exploded" in log
    assert "not executed: " + ", ".join(AFTER_PARSING) in log

    rep = _report(settings, r.document_id)
    assert rep["failed_stage"] == "parsing" and rep["not_executed_stages"] == AFTER_PARSING
    assert rep["pages"] is not None  # detection did run
    assert rep["structured"] is None and rep["metrics"] is None  # never produced in this run
    assert all("'parsing' stage failed" in s["reason"] for s in rep["stages"] if s["status"] == "not_executed")
    txt = (settings.reports_dir / f"{r.document_id}_report.txt").read_text(encoding="utf-8")
    assert "FAILED at stage: parsing" in txt and "not produced" in txt


def test_failure_outside_timed_block_marks_that_stage(settings, table_pdf):
    pipe = make_pipeline(settings)
    original = pipe.writer.write_metadata

    def flaky(name, payload):
        if name.endswith("_classification.json"):
            raise OSError("disk full")
        return original(name, payload)
    pipe.writer.write_metadata = flaky
    r = pipe.process_file(table_pdf[0])
    st = _statuses(r.stages)
    assert r.status == ProcessingStatus.FAILED
    assert st["layout"] == "completed" and st["classification"] == "failed"
    assert [s for s, v in st.items() if v == "not_executed"] == ["extraction", "validation", "output"]


def test_ingestion_failure_traced(settings, tmp_path):
    bad = tmp_path / "bad.pdf"
    synthetic.make_corrupted(bad)
    r = make_pipeline(settings).process_file(bad)
    st = _statuses(r.stages)
    assert st["ingestion"] == "failed" and all(v == "not_executed" for k, v in st.items() if k != "ingestion")
    assert len(list(settings.failed_dir.glob("*.json"))) == 1  # ingestion's own record, not duplicated
    assert "FAILED at ingestion: corrupted_pdf" in _failures_log(settings)
    assert _report(settings, r.document_id)["failed_stage"] == "ingestion"


def test_output_exists_traced(settings, table_pdf):
    r = make_pipeline(settings).process_file(table_pdf[0])
    (settings.metadata_dir / f"{r.document_id}.json").unlink()  # status record lost, outputs remain
    r2 = make_pipeline(settings).process_file(table_pdf[0])
    st = _statuses(r2.stages)
    assert r2.status == ProcessingStatus.FAILED and st["output"] == "failed"
    assert all(st[s] == "not_executed" for s in STAGES[1:-1])
    rec = json.loads(next(settings.failed_dir.glob("*.json")).read_text())
    assert rec["code"] == "output_exists" and rec["not_executed_stages"] == list(STAGES[1:-1])


def test_duplicate_keeps_existing_report(settings, table_pdf):
    pipe = make_pipeline(settings)
    first = pipe.process_file(table_pdf[0])
    report = settings.reports_dir / f"{first.document_id}_report.json"
    mtime = report.stat().st_mtime_ns
    dup = pipe.process_file(table_pdf[0])
    assert dup.status == ProcessingStatus.DUPLICATE and dup.report_path is None
    assert report.stat().st_mtime_ns == mtime
    st = _statuses(dup.stages)
    assert st["ingestion"] == "completed" and all(v == "not_executed" for k, v in st.items() if k != "ingestion")
    assert "duplicate" in dup.stages[1].reason
    assert _failures_log(settings) == ""


def test_reprocess_archives_previous_report(settings, table_pdf):
    first = make_pipeline(settings).process_file(table_pdf[0])
    make_pipeline(settings, overwrite=True).process_file(table_pdf[0])
    archived = list((settings.output_dir / "superseded").rglob(f"{first.document_id}_report.*"))
    assert {p.suffix for p in archived} == {".json", ".txt"}
    assert (settings.reports_dir / f"{first.document_id}_report.json").exists()


# ---------------- API ----------------

def test_api_exposes_stages_and_report_downloads(settings, table_pdf):
    app = create_app(settings, pipeline_factory=lambda r: make_pipeline(settings, overwrite=r))
    with TestClient(app) as c:
        job = _wait(c, _upload(c, table_pdf[0]).json()["job_id"])
        assert job["status"] == "completed" and {s["status"] for s in job["stages"]} == {"done"}
        doc = c.get(f"/api/documents/{job['document_id']}").json()
        assert [s["status"] for s in doc["stages"]] == ["completed"] * len(STAGES)
        assert {"report", "report-txt"} <= set(doc["downloads"])
        assert c.get(doc["downloads"]["report"]).json()["document_id"] == job["document_id"]
        assert "Processing stages" in c.get(doc["downloads"]["report-txt"]).text


def test_api_failed_job_shows_failed_and_skipped_stages(settings, table_pdf):
    app = create_app(settings, pipeline_factory=lambda r: _break_parsing(make_pipeline(settings, overwrite=r)))
    with TestClient(app) as c:
        job = _wait(c, _upload(c, table_pdf[0]).json()["job_id"])
        stages = {s["name"]: s for s in job["stages"]}
        assert job["status"] == "failed"
        assert stages["detection"]["status"] == "done" and stages["parsing"]["status"] == "failed"
        assert "parser exploded" in stages["parsing"]["detail"]
        assert all(stages[s]["status"] == "skipped" and stages[s]["detail"] for s in AFTER_PARSING)
        doc = c.get(f"/api/documents/{job['document_id']}").json()
        assert [s["name"] for s in doc["stages"] if s["status"] == "not_executed"] == AFTER_PARSING
