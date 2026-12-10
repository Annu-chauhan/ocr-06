"""Upload API + end-to-end workflow tests (real pipeline, real OCR; fake LLM/Redis for determinism)."""

from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config.settings import Settings
from src.evaluation import synthetic
from src.pipeline.orchestrator import STAGES
from tests.conftest import requires_tesseract
from tests.test_pipeline import make_pipeline


@pytest.fixture()
def client(settings: Settings):
    app = create_app(settings, pipeline_factory=lambda reprocess: make_pipeline(settings, overwrite=reprocess))
    with TestClient(app) as c:
        yield c


def _upload(client: TestClient, path: Path, name: str | None = None, reprocess: bool = False):
    with path.open("rb") as fh:
        return client.post("/api/documents", files={"file": (name or path.name, fh, "application/pdf")},
                           data={"reprocess": str(reprocess).lower()})


def _wait(client: TestClient, job_id: str, timeout: float = 180) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def _process(client: TestClient, path: Path, **kw) -> tuple[dict, dict]:
    r = _upload(client, path, **kw)
    assert r.status_code == 202, r.text
    job = _wait(client, r.json()["job_id"])
    return r.json(), job


# ---------------- happy paths ----------------

def test_index_and_health(client):
    assert "PDF Document Intelligence" in client.get("/").text
    h = client.get("/api/health").json()
    assert set(h) == {"tesseract", "ollama", "redis", "limits"}
    assert h["limits"]["accepted"] == [".pdf"]


def test_digital_upload_end_to_end(client, table_pdf, settings):
    up, job = _process(client, table_pdf[0])
    assert job["status"] == "completed" and job["document_status"] == "completed"
    assert [s["name"] for s in job["stages"]] == list(STAGES)
    assert all(s["status"] == "done" and s["seconds"] is not None for s in job["stages"])

    stored = list((settings.uploads_dir / up["document_id"]).glob("*.pdf"))
    assert [p.name for p in stored] == ["table.pdf"]

    doc = client.get(up["document_url"]).json()
    assert doc["metadata"]["status"] == "completed"
    assert doc["structured"]["tables"][0]["header"] == synthetic.TABLE_ROWS[0]
    # metrics shown to the user are exactly what the pipeline measured
    assert doc["metrics"]["classification"]["total_elements"] == job["result"]["classification"]["total_elements"]
    assert len(doc["classification"]["elements"]) == job["result"]["classification"]["total_elements"]
    assert {"json", "csv", "xlsx", "md", "txt", "text-json", "normalized"} <= set(doc["downloads"])

    for fmt, ctype in {"json": "application/json", "csv": "text/csv", "md": "text/markdown", "txt": "text/plain"}.items():
        r = client.get(doc["downloads"][fmt])
        assert r.status_code == 200 and r.headers["content-type"].startswith(ctype)
    xlsx = client.get(doc["downloads"]["xlsx"])
    assert "table_1_p1" in pd.read_excel(io.BytesIO(xlsx.content), sheet_name=None)


@requires_tesseract
def test_scanned_upload_end_to_end(client, scanned_pdf):
    up, job = _process(client, scanned_pdf[0])
    assert job["status"] == "completed", job
    doc = client.get(up["document_url"]).json()
    assert doc["metrics"]["page_types"]["SCANNED"] == 2
    md = client.get(doc["downloads"]["md"]).text
    assert "Payment must be completed within 30 days" in md


@requires_tesseract
def test_mixed_upload_page_by_page(client, mixed_pdf):
    up, job = _process(client, mixed_pdf[0])
    assert job["status"] == "completed", job
    pages = client.get(up["document_url"]).json()["pages"]["pages"]
    assert [p["page_type"] for p in pages] == ["DIGITAL", "SCANNED", "MIXED"]


def test_duplicate_upload_and_reprocess(client, digital_pdf):
    _, first = _process(client, digital_pdf[0])
    assert first["status"] == "completed"
    up, dup = _process(client, digital_pdf[0], name="renamed_copy.pdf")
    assert dup["document_status"] == "duplicate" and dup["status"] == "completed"
    assert all(s["status"] == "skipped" for s in dup["stages"][1:])
    _, again = _process(client, digital_pdf[0], reprocess=True)
    assert again["document_status"] in ("completed", "completed_with_review")
    assert client.get(up["document_url"]).status_code == 200


def test_list_shows_only_uploaded_documents(client, digital_pdf, table_pdf, settings):
    make_pipeline(settings).process_file(digital_pdf[0])  # processed via CLI path, not uploaded
    up, _ = _process(client, table_pdf[0])
    ids = [d["document_id"] for d in client.get("/api/documents").json()]
    assert ids == [up["document_id"]]


# ---------------- validation / errors ----------------

def test_wrong_extension_rejected(client, tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("hello")
    r = _upload(client, p)
    assert r.status_code == 415 and r.json()["error"] == "unsupported_extension"


def test_renamed_non_pdf_rejected(client, tmp_path):
    p = tmp_path / "image.pdf"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 200)
    r = _upload(client, p)
    assert r.status_code == 415 and r.json()["error"] == "not_a_pdf"


def test_empty_file_rejected(client, tmp_path):
    p = tmp_path / "empty.pdf"
    p.write_bytes(b"")
    assert _upload(client, p).status_code == 400


def test_corrupted_pdf_rejected_and_tracked(client, tmp_path, settings):
    p = tmp_path / "broken.pdf"
    synthetic.make_corrupted(p)
    r = _upload(client, p)
    assert r.status_code == 422 and r.json()["error"] == "corrupted_pdf"
    assert len(list(settings.failed_dir.glob("*.json"))) == 1
    assert not [d for d in settings.uploads_dir.iterdir() if d.name.startswith("DOC_")]
    assert not list((settings.uploads_dir / ".incoming").iterdir())  # temp file cleaned up


def test_encrypted_pdf_rejected(client, tmp_path):
    p = tmp_path / "secret.pdf"
    synthetic.make_encrypted(p)
    r = _upload(client, p)
    assert r.status_code == 422 and r.json()["error"] == "encrypted_pdf"


def test_oversized_upload_rejected(settings, digital_pdf):
    small = settings.model_copy(update={"max_file_size_mb": 0.001})
    with TestClient(create_app(small, pipeline_factory=lambda r: make_pipeline(small))) as c:
        r = _upload(c, digital_pdf[0])
    assert r.status_code == 413 and r.json()["error"] == "file_too_large"


def test_path_traversal_and_unknown_ids(client):
    assert client.get("/api/documents/..%2F..%2Fsecrets").status_code == 404
    assert client.get("/api/documents/DOC_000000000000").status_code == 404
    assert client.get("/api/documents/DOC_000000000000/download/json").status_code == 404
    assert client.get("/api/jobs/nope").status_code == 404


def test_unknown_download_format(client, table_pdf):
    up, _ = _process(client, table_pdf[0])
    assert client.get(f"/api/documents/{up['document_id']}/download/exe").status_code == 404
    assert client.get(f"/api/documents/{up['document_id']}/download/review").status_code == 404  # none produced


def test_pipeline_crash_reported_as_failed_job(settings, table_pdf):
    def broken(_reprocess):
        raise RuntimeError("worker exploded")

    with TestClient(create_app(settings, pipeline_factory=broken)) as c:
        job = _wait(c, _upload(c, table_pdf[0]).json()["job_id"])
    assert job["status"] == "failed" and "worker exploded" in job["error"]


def test_pipeline_reports_stages_in_order(settings, table_pdf):
    events: list[tuple[str, str]] = []
    make_pipeline(settings).process_file(table_pdf[0], on_stage=lambda s, e: events.append((s, e)))
    assert [s for s, e in events if e == "done"] == list(STAGES)
