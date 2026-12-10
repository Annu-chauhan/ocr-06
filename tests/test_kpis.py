"""Operational KPIs: measured processing facts only (no accuracy here); OCR confidence labelled, never accuracy."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.kpis import DEFINITIONS, _ocr_confidence
from src.config.settings import Settings
from tests.conftest import requires_tesseract
from tests.test_pipeline import make_pipeline


@pytest.fixture()
def client(settings: Settings):
    app = create_app(settings, pipeline_factory=lambda reprocess: make_pipeline(settings, overwrite=reprocess))
    with TestClient(app) as c:
        yield c


def _process(client: TestClient, path: Path) -> str:
    with path.open("rb") as fh:
        r = client.post("/api/documents", files={"file": (path.name, fh, "application/pdf")})
    job_id, deadline = r.json()["job_id"], time.time() + 180
    while time.time() < deadline:
        if client.get(f"/api/jobs/{job_id}").json()["status"] not in ("queued", "running"):
            return r.json()["document_id"]
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_ocr_confidence_is_word_weighted_and_labelled():
    norm = {"pages": [{"ocr_quality": {"mean_word_confidence": 90.0, "words": 300}},
                      {"ocr_quality": {"mean_word_confidence": 50.0, "words": 100}}, {}]}
    o = _ocr_confidence(norm)
    assert o["value"] == 0.8 and o["ocr_pages"] == 2 and "not a measure of accuracy" in o["note"]


def test_no_ocr_reports_none():
    assert _ocr_confidence({"pages": [{"elements": [{"source": "pymupdf", "content": "x"}]}]})["value"] is None


def test_document_kpis_match_outputs_and_have_no_accuracy(client, table_pdf):
    doc_id = _process(client, table_pdf[0])
    k = client.get(f"/api/documents/{doc_id}/kpis").json()
    els = client.get(f"/api/documents/{doc_id}/elements").json()["elements"]
    with pymupdf.open(table_pdf[0]) as pdf:
        assert k["total_pages"] == pdf.page_count
    assert k["elements_total"] == len(els)
    assert k["elements_needing_review"] == sum(e["review_status"] == "needs_review" for e in els)
    assert 0 < k["elements_extracted"] <= len(els)
    assert k["processing_seconds"] > 0
    assert k["ocr_confidence"]["value"] is None  # digital document: no OCR -> N/A
    assert "accuracy" not in k


def test_portfolio_kpis_success_rate_and_definitions(client, table_pdf, digital_pdf, tmp_path, settings):
    _process(client, table_pdf[0])
    _process(client, digital_pdf[0])
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"%PDF-1.4\n" + b"\x00" * 64)  # rejected at upload: never becomes a document
    with bad.open("rb") as fh:
        assert client.post("/api/documents", files={"file": ("broken.pdf", fh, "application/pdf")}).status_code == 422
    p = client.get("/api/kpis").json()
    assert "accuracy" not in p and set(DEFINITIONS) <= set(p["definitions"])
    sr = p["processing_success_rate"]
    assert sr == {"value": 1.0, "succeeded": 2, "failed": 0, "finished": 2, "not_counted": {}}
    assert p["total_pages"] > 0 and p["elements_extracted"] > 0 and p["processing_seconds"] > 0
    assert p["ocr_confidence"]["value"] is None


def test_success_rate_counts_failed_and_excludes_unfinished(client, table_pdf, digital_pdf, settings):
    a = _process(client, table_pdf[0])
    b = _process(client, digital_pdf[0])
    reg = client.app.state.registry
    from src.models.document import ProcessingStatus
    reg.save(reg.get(a).with_status(ProcessingStatus.FAILED, "synthetic failure for the test"))
    reg.save(reg.get(b).with_status(ProcessingStatus.INTERRUPTED))
    sr = client.get("/api/kpis").json()["processing_success_rate"]
    assert sr["value"] == 0.0 and sr["finished"] == 1 and sr["failed"] == 1 and sr["not_counted"] == {"interrupted": 1}


def test_success_rate_na_when_nothing_finished(client):
    p = client.get("/api/kpis").json()
    assert p["documents"] == 0 and p["processing_success_rate"]["value"] is None and p["processing_seconds"] is None


@requires_tesseract
def test_scanned_document_reports_ocr_confidence(client, scanned_pdf):
    doc_id = _process(client, scanned_pdf[0])
    k = client.get(f"/api/documents/{doc_id}/kpis").json()
    assert 0 < k["ocr_confidence"]["value"] <= 1 and "accuracy" not in k


def test_kpis_unknown_document_404(client):
    assert client.get("/api/documents/DOC_000000000000/kpis").status_code == 404
    assert client.get("/api/documents/bad-id/kpis").status_code == 404


def test_metrics_record_pipeline_version(client, table_pdf, settings):
    doc_id = _process(client, table_pdf[0])
    m = json.loads((settings.metadata_dir / f"{doc_id}_metrics.json").read_text(encoding="utf-8"))
    pv = m["pipeline_version"]
    assert pv["app_version"] and pv["prompt_version"] and len(pv["settings_hash"]) == 12 and pv["label"]
