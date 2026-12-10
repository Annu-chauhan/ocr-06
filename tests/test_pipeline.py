"""End-to-end integration tests (real PDFs, real OCR; LLM/Redis replaced with fakes for determinism)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from src.cache import ClassificationCache
from src.classification.service import ClassificationService
from src.config.settings import Settings
from src.evaluation import synthetic
from src.models.classification import LLMClassificationResponse
from src.models.document import ProcessingStatus
from src.pipeline import Pipeline
from src.utils import fileio
from tests.conftest import requires_tesseract
from tests.test_llm_cache import DownRedis, FakeBackend, FakeRedis

CONFIDENT = LLMClassificationResponse(category="STRUCTURED", confidence=0.9, reason="code/reference")
UNSURE = LLMClassificationResponse(category="UNSTRUCTURED", confidence=0.3, reason="unclear")


def make_pipeline(settings: Settings, response=CONFIDENT, redis_client=None, overwrite=False) -> Pipeline:
    s = settings.model_copy(update={"llm_model": "fake"})
    cache = ClassificationCache("redis://unused", 60, client=redis_client or FakeRedis())
    return Pipeline(s, ClassificationService(s, backend=FakeBackend(response), cache=cache), overwrite=overwrite)


def outputs_for(settings: Settings, doc_id: str) -> dict[str, Path]:
    return {
        ext: d / f"{doc_id}.{ext}"
        for d, exts in ((settings.structured_dir, ("json", "csv", "xlsx")), (settings.unstructured_dir, ("md", "txt")))
        for ext in exts
    }


def _no_preservation_errors(settings: Settings, doc_id: str) -> bool:
    report = json.loads((settings.metadata_dir / f"{doc_id}_validation.json").read_text())
    return not [i for i in report["issues"] if i["code"] == "element_not_preserved"]


def test_digital_pdf_end_to_end(settings, digital_pdf, table_pdf):
    pipe = make_pipeline(settings)
    r = pipe.process_file(table_pdf[0])
    assert r.status == ProcessingStatus.COMPLETED, r.error
    paths = outputs_for(settings, r.document_id)
    assert all(p.exists() for p in paths.values())
    sheets = pd.read_excel(paths["xlsx"], sheet_name=None)
    assert {"summary", "key_values", "all_records", "table_1_p1"} <= set(sheets)
    assert sheets["table_1_p1"].columns.tolist() == synthetic.TABLE_ROWS[0]
    csv = pd.read_csv(paths["csv"])
    assert (csv["record_type"] == "table_cell").sum() == 16
    assert "All prices are in USD" in paths["md"].read_text(encoding="utf-8")
    assert _no_preservation_errors(settings, r.document_id)

    r2 = pipe.process_file(digital_pdf[0])
    assert r2.status in (ProcessingStatus.COMPLETED, ProcessingStatus.COMPLETED_WITH_REVIEW)
    kv = json.loads(outputs_for(settings, r2.document_id)["json"].read_text())["key_values"]
    assert {k["key"]: k["value"] for k in kv}["Invoice Number"] == "INV-2024-001"
    assert r2.classification.llm_calls < r2.classification.total_elements
    assert json.loads((settings.metadata_dir / f"{r2.document_id}.json").read_text())["status"] == r2.status.value


@requires_tesseract
def test_scanned_pdf_end_to_end(settings, scanned_pdf):
    r = make_pipeline(settings).process_file(scanned_pdf[0])
    assert r.status in (ProcessingStatus.COMPLETED, ProcessingStatus.COMPLETED_WITH_REVIEW), r.error
    assert r.page_types["SCANNED"] == 2
    md = outputs_for(settings, r.document_id)["md"].read_text(encoding="utf-8")
    assert "Payment must be completed within 30 days" in md
    assert _no_preservation_errors(settings, r.document_id)


@requires_tesseract
def test_mixed_pdf_end_to_end(settings, mixed_pdf):
    r = make_pipeline(settings).process_file(mixed_pdf[0])
    assert r.status in (ProcessingStatus.COMPLETED, ProcessingStatus.COMPLETED_WITH_REVIEW), r.error
    assert (r.page_types["DIGITAL"], r.page_types["SCANNED"], r.page_types["MIXED"]) == (1, 1, 1)
    data = json.loads(outputs_for(settings, r.document_id)["json"].read_text())
    assert data["tables"][0]["provenance"]["source"] == "tesseract"
    normalized = json.loads((settings.metadata_dir / f"{r.document_id}_normalized.json").read_text())
    assert [p["page_type"] for p in normalized["pages"]] == ["DIGITAL", "SCANNED", "MIXED"]


def test_duplicate_is_idempotent(settings, digital_pdf):
    pipe = make_pipeline(settings)
    first = pipe.process_file(digital_pdf[0])
    md = outputs_for(settings, first.document_id)["md"]
    mtime = md.stat().st_mtime_ns
    second = pipe.process_file(digital_pdf[0])
    assert second.status == ProcessingStatus.DUPLICATE
    assert md.stat().st_mtime_ns == mtime
    forced = make_pipeline(settings, overwrite=True).process_file(digital_pdf[0])  # --force reprocesses
    assert forced.status in (ProcessingStatus.COMPLETED, ProcessingStatus.COMPLETED_WITH_REVIEW)
    assert md.stat().st_mtime_ns != mtime


def test_corrupted_pdf_tracked(settings, tmp_path):
    bad = tmp_path / "bad.pdf"
    synthetic.make_corrupted(bad)
    r = make_pipeline(settings).process_file(bad)
    assert r.status == ProcessingStatus.FAILED and "corrupted_pdf" in r.error
    assert len(list(settings.failed_dir.glob("*.json"))) == 1


def test_existing_outputs_not_overwritten_without_force(settings, digital_pdf):
    r = make_pipeline(settings).process_file(digital_pdf[0])
    meta = settings.metadata_dir / f"{r.document_id}.json"
    meta.unlink()  # forget processing state, outputs remain
    again = make_pipeline(settings).process_file(digital_pdf[0])
    assert again.status == ProcessingStatus.FAILED and "--force" in again.error
    forced = make_pipeline(settings, overwrite=True).process_file(digital_pdf[0])
    assert forced.status != ProcessingStatus.FAILED
    archived = list((settings.output_dir / "superseded").rglob(f"{r.document_id}.md"))
    assert len(archived) == 1  # previous output kept, not deleted


def test_force_rerun_archives_stale_review_file(settings, digital_pdf):
    first = make_pipeline(settings, response=UNSURE).process_file(digital_pdf[0])
    review = settings.review_dir / f"{first.document_id}_review.json"
    assert review.exists()
    second = make_pipeline(settings, response=CONFIDENT, overwrite=True).process_file(digital_pdf[0])
    assert second.review_items == 0
    assert not review.exists()  # stale review moved away ...
    assert list((settings.output_dir / "superseded").rglob(review.name))  # ... but preserved


def test_low_confidence_llm_routes_to_review(settings, digital_pdf):
    r = make_pipeline(settings, response=UNSURE).process_file(digital_pdf[0])
    assert r.status == ProcessingStatus.COMPLETED_WITH_REVIEW
    review = json.loads((settings.review_dir / f"{r.document_id}_review.json").read_text(encoding="utf-8"))
    contents = [i["content"] for i in review["items"] if i["reason"] == "classification_needs_review"]
    assert "Batch 7 QC 14/03 ok" in contents


def test_llm_disabled_keeps_ambiguous_in_review(settings, digital_pdf):
    pipe = Pipeline(settings, ClassificationService(settings, backend=None))
    r = pipe.process_file(digital_pdf[0])
    assert r.status == ProcessingStatus.COMPLETED_WITH_REVIEW
    assert r.classification.llm_calls == 0
    assert _no_preservation_errors(settings, r.document_id)


def test_redis_unavailable_falls_back(settings, digital_pdf):
    r = make_pipeline(settings, redis_client=DownRedis()).process_file(digital_pdf[0])
    assert r.status in (ProcessingStatus.COMPLETED, ProcessingStatus.COMPLETED_WITH_REVIEW)
    assert r.classification.cache_errors >= 1 and r.classification.llm_calls >= 1


def test_output_write_failure_retried_then_failed(settings, digital_pdf, monkeypatch):
    calls = {"n": 0}
    real = fileio.atomic_write_bytes

    def flaky(path, data, overwrite=True):
        if path.suffix == ".xlsx":
            calls["n"] += 1
            raise PermissionError("file locked by Excel")
        return real(path, data, overwrite=overwrite)

    monkeypatch.setattr("src.extraction.writers.atomic_write_bytes", flaky)
    s = settings.model_copy(update={"output_write_retries": 2})
    r = make_pipeline(s).process_file(digital_pdf[0])
    assert r.status == ProcessingStatus.FAILED and r.error.startswith("output")
    assert calls["n"] == 3  # 1 try + 2 retries
    assert json.loads((s.metadata_dir / f"{r.document_id}.json").read_text())["status"] == "failed"


def test_directory_run_metrics(settings, digital_pdf, table_pdf, tmp_path):
    for p in (digital_pdf[0], table_pdf[0]):
        shutil.copy(p, settings.input_dir / p.name)
    synthetic.make_corrupted(settings.input_dir / "broken.pdf")
    _, run = make_pipeline(settings).process_directory()
    assert (run.documents_found, run.documents_completed, run.documents_failed) == (3, 2, 1)
    assert run.pages_by_type["DIGITAL"] == 3
    assert list(settings.metadata_dir.glob("run_*.json"))
