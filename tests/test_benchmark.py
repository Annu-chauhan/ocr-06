"""Model Evaluation & Benchmarking: verified-only evaluation, item-level results, draft -> verify lifecycle,
prefill safeguards, run history / comparison and the API. Synthetic data only."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.api.app import create_app
from src.config.settings import Settings
from src.evaluation import benchmark as bm
from src.evaluation.ground_truth import (
    EVALUATED, NOT_EVALUATED, content_hash, document_accuracy, evaluate_document, load_ground_truth,
)
from tests.test_pipeline import make_pipeline

DOC = "DOC_aaaaaaaaaaaa"


def _el(eid: str, text: str, etype: str = "TEXT_BLOCK", **attrs) -> dict:
    return {"element_id": eid, "element_type": etype, "content": text, "attributes": attrs, "source": "pymupdf"}


NORM = {"document_id": DOC, "pages": [
    {"page_number": 1, "elements": [_el("e1", "Invoice Number INV-2041"), _el("e2", "Total due 120.00"),
                                     _el("k1", "Invoice No: INV-2041\nDate: 2026-01-05", "KEY_VALUE",
                                         pairs=[{"key": "Invoice No", "value": "INV-2041"},
                                                {"key": "Date", "value": "2026-01-05"}])]},
    {"page_number": 2, "elements": [_el("t1", "a | b", "TABLE", rows=[["Item", "Qty"], ["Bolt", "4"]])]},
]}
CLS = {"elements": [{"element_id": "e1", "category": "STRUCTURED"}, {"element_id": "e2", "category": "UNSTRUCTURED"},
                    {"element_id": "t1", "category": "STRUCTURED"}, {"element_id": "k1", "category": "STRUCTURED"}]}
REF = {
    "pages": {"1": "Invoice Number INV-2041\nTotal due 120.00\nInvoice No: INV-2041\nDate: 2026-01-05"},
    "tables": [{"page_number": 2, "rows": [["Item", "Qty"], ["Bolt", "5"]]}],
    "key_values": [{"page_number": 1, "key": "Invoice No", "value": "INV-2041"},
                   {"page_number": 1, "key": "Date", "value": "2026-01-06"},
                   {"key": "Due date", "value": "2026-02-01"}],
    "labels": [{"snippet": "Invoice Number", "category": "STRUCTURED"},
               {"snippet": "Total due", "category": "STRUCTURED"},
               {"snippet": "not in the document", "category": "STRUCTURED"}],
}


def _verified(**extra) -> dict:
    gt = {"document_id": DOC, "verified": True, **REF, **extra}
    return gt


def _write(d: Path, gt: dict, doc: str = DOC) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{doc}.json").write_text(json.dumps(gt), encoding="utf-8")


# ---------------- engine ----------------

def test_item_level_results_for_all_four_types():
    r = evaluate_document(_verified(), NORM, CLS)
    c = r["components"]
    assert r["status"] == EVALUATED
    assert c["text"]["score"] == 1.0 and c["text"]["items"][0]["page_number"] == 1
    t = c["tables"]
    assert (t["evaluated"], t["correct"], t["incorrect"], t["score"]) == (4, 3, 1, 0.75)
    assert t["items"][0]["mismatches"] == [{"row": 2, "col": 2, "expected": "5", "extracted": "4"}]
    kv = {i["key"]: i for i in c["key_values"]["items"]}
    assert kv["Invoice No"]["correct"] and kv["Invoice No"]["page_number"] == 1
    assert not kv["Date"]["correct"] and kv["Date"]["extracted"] == "2026-01-05" and kv["Date"]["problem"] == "different value"
    assert kv["Due date"]["problem"] == "key not found" and kv["Due date"]["extracted"] is None
    assert c["key_values"]["score"] == pytest.approx(1 / 3, abs=1e-3)
    lab = c["classification"]
    assert (lab["correct"], lab["incorrect"]) == (1, 2)
    assert [i["problem"] for i in lab["items"]][2] == "snippet not found in the extracted elements"
    # overall = mean of extraction components (text, tables, key-values); classification separate
    assert r["accuracy"] == pytest.approx((1.0 + 0.75 + 1 / 3) / 3, abs=1e-3)
    assert r["totals"]["evaluated_items"] == 1 + 4 + 3 + 3
    assert set(r["method"]) >= {"text", "tables", "key_values", "classification", "overall"}


def test_text_errors_listed_with_page():
    gt = _verified(pages={"1": "Invoice Number INV-2041 Total due 999.00"}, tables=[], key_values=[], labels=[])
    item = evaluate_document(gt, NORM, CLS)["components"]["text"]["items"][0]
    assert "999 00" not in item["missing_words"] and "999" in item["missing_words"]
    assert "120" in item["extra_words"] and item["page_number"] == 1 and item["f1"] < 1


@pytest.mark.parametrize("gt,reason", [
    ({"verified": False, **REF}, "not marked verified"),
    ({**REF}, "not marked verified"),
    ({"verified": "true", **REF}, "not marked verified"),
    ({"verified": True}, "no pages, tables, key-values or labels"),
    ({"verified": True, "document_id": "DOC_bbbbbbbbbbbb", **REF}, "different document"),
    ({"verified": True, "content_sha256": "0" * 64, **REF}, "modified after verification"),
    ({"verified": True, "pages": {"1": {"text": "x", "origin": "prefilled_from_extraction", "confirmed": False}}},
     "never confirmed"),
])
def test_only_verified_unmodified_ground_truth_is_used(tmp_path, gt, reason):
    _write(tmp_path, gt)
    r = document_accuracy(tmp_path, DOC, NORM, CLS)
    assert r["status"] == NOT_EVALUATED and r["accuracy"] is None and reason in r["reason"]


def test_ocr_confidence_never_used_as_accuracy(tmp_path):
    norm = {**NORM, "pages": [{**p, "ocr_quality": {"mean_word_confidence": 99.0, "words": 50}} for p in NORM["pages"]]}
    assert document_accuracy(tmp_path, DOC, norm, CLS)["accuracy"] is None


# ---------------- lifecycle ----------------

def test_draft_verify_edit_cycle(settings):
    s = bm.save_draft(settings, DOC, REF)
    assert s["state"] == "draft" and "not marked verified" in s["reason"]
    with pytest.raises(bm.BenchmarkError, match="who verified"):
        bm.verify(settings, DOC, "")
    with pytest.raises(bm.BenchmarkError, match="changed since it was loaded"):
        bm.verify(settings, DOC, "QA reviewer", expected_sha256="f" * 64)
    v = bm.verify(settings, DOC, "QA reviewer", expected_sha256=s["content_sha256"])
    assert v["state"] == "verified" and v["verified_by"] == "QA reviewer" and v["verified_at"]
    assert load_ground_truth(settings.ground_truth_dir, DOC)[0] is not None
    # any saved change clears the verification
    edited = {**REF, "key_values": REF["key_values"][:1]}
    assert bm.save_draft(settings, DOC, edited)["state"] == "draft"
    # a hand edit of a verified file is detected through the content hash
    bm.verify(settings, DOC, "QA reviewer")
    path = settings.ground_truth_dir / f"{DOC}.json"
    gt = json.loads(path.read_text(encoding="utf-8"))
    gt["key_values"][0]["value"] = "tampered"
    path.write_text(json.dumps(gt), encoding="utf-8")
    assert bm.ground_truth_status(settings, DOC)["state"] == "draft"


def test_client_cannot_set_verified_through_a_draft(settings):
    s = bm.save_draft(settings, DOC, {**REF, "verified": True, "verified_by": "me", "content_sha256": "x"})
    assert s["state"] == "draft"
    gt = json.loads((settings.ground_truth_dir / f"{DOC}.json").read_text(encoding="utf-8"))
    assert gt["verified"] is False and gt["verified_by"] is None


def test_invalid_draft_rejected(settings):
    for bad in ({"tables": [{"page_number": 0, "rows": [["a"]]}]}, {"labels": [{"snippet": "abc", "category": "X"}]},
                {"pages": {"zero": "x"}}, {"key_values": [{"key": ""}]}):
        with pytest.raises(bm.BenchmarkError):
            bm.save_draft(settings, DOC, bad)
    assert not (settings.ground_truth_dir / f"{DOC}.json").exists()


def test_prefill_requires_confirmation_of_every_item(settings):
    s = bm.prefill_from_extraction(settings, DOC, NORM, CLS)
    assert s["state"] == "draft" and s["prefilled_from_extraction"] == s["items"] == s["prefilled_unconfirmed"] > 0
    with pytest.raises(bm.BenchmarkError, match="not confirmed"):
        bm.verify(settings, DOC, "QA reviewer")
    with pytest.raises(bm.BenchmarkError, match="already exists"):
        bm.prefill_from_extraction(settings, DOC, NORM, CLS)
    gt = json.loads((settings.ground_truth_dir / f"{DOC}.json").read_text(encoding="utf-8"))
    for sec in ("tables", "key_values", "labels"):
        for i in gt[sec]:
            i["confirmed"] = True
    for p in gt["pages"].values():
        p["confirmed"] = True
    bm.save_draft(settings, DOC, gt)
    v = bm.verify(settings, DOC, "QA reviewer")
    assert v["state"] == "verified" and v["prefilled_from_extraction"] == v["items"]  # origin kept for reports


def test_runs_history_and_comparison(settings):
    md = settings.metadata_dir
    md.mkdir(parents=True, exist_ok=True)
    (md / f"{DOC}_normalized.json").write_text(json.dumps(NORM), encoding="utf-8")
    (md / f"{DOC}_classification.json").write_text(json.dumps(CLS), encoding="utf-8")
    (md / f"{DOC}_metrics.json").write_text(json.dumps({"pipeline_version": {"label": "v-old"}}), encoding="utf-8")
    with pytest.raises(bm.BenchmarkError, match="No verified benchmark available"):
        bm.run_evaluation(settings, DOC)
    bm.save_draft(settings, DOC, REF)
    bm.verify(settings, DOC, "QA reviewer")
    a = bm.run_evaluation(settings, DOC)
    assert a["pipeline_version"]["label"] == "v-old" and a["ground_truth"]["verified_by"] == "QA reviewer"
    # a "new pipeline version" fixes the Date value and the table cell
    norm2 = json.loads(json.dumps(NORM))
    norm2["pages"][0]["elements"][2]["attributes"]["pairs"][1]["value"] = "2026-01-06"
    norm2["pages"][1]["elements"][0]["attributes"]["rows"][1][1] = "5"
    (md / f"{DOC}_normalized.json").write_text(json.dumps(norm2), encoding="utf-8")
    (md / f"{DOC}_metrics.json").write_text(json.dumps({"pipeline_version": {"label": "v-new"}}), encoding="utf-8")
    b = bm.run_evaluation(settings, DOC)
    runs = bm.list_runs(settings, DOC)
    assert [r["run_id"] for r in runs] == [b["run_id"], a["run_id"]]  # newest first, both kept
    assert len(list(bm.runs_dir(settings, DOC).glob("*.json"))) == 2
    cmp = bm.compare_runs(a, b)
    assert cmp["same_ground_truth"] and cmp["a"]["pipeline_version"] == "v-old" and cmp["b"]["pipeline_version"] == "v-new"
    assert cmp["components"]["tables"]["delta"] == 0.25 and cmp["overall"]["delta"] > 0
    assert {"component": "key_values", "item": "Date (p.1)", "page_number": 1, "now": "correct"} in cmp["changed_items"]
    assert bm.get_run(settings, DOC, "../../etc/passwd") is None


def test_content_hash_ignores_verification_fields():
    assert content_hash({**REF, "verified": True, "verified_by": "x"}) == content_hash(REF)


# ---------------- API ----------------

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


ORIGIN = {"Origin": "http://testserver"}


def test_api_end_to_end(client, table_pdf, settings):
    doc = _process(client, table_pdf[0])
    s = client.get("/api/evaluation/summary").json()
    assert s["available"] is False and s["message"] == "No verified benchmark available"
    assert s["overall_accuracy"] is None and s["documents"][0]["ground_truth"]["state"] == "none"
    r = client.post(f"/api/evaluation/documents/{doc}/evaluate", headers=ORIGIN)
    assert r.status_code == 422 and "No verified benchmark available" in r.json()["detail"]

    assert client.post(f"/api/evaluation/documents/{doc}/ground-truth/prefill", headers=ORIGIN).json()["state"] == "draft"
    gt = client.get(f"/api/evaluation/documents/{doc}/ground-truth").json()["ground_truth"]
    assert gt["tables"] and all(t["origin"] == "prefilled_from_extraction" and not t["confirmed"] for t in gt["tables"])
    r = client.post(f"/api/evaluation/documents/{doc}/ground-truth/verify", json={"verified_by": "QA"}, headers=ORIGIN)
    assert r.status_code == 422 and "not confirmed" in r.json()["detail"]

    # import an independent reference (stored as an unverified draft even though it claims verified)
    rows = gt["tables"][0]["rows"]
    imported = {"document_id": doc, "verified": True, "tables": [{"page_number": gt["tables"][0]["page_number"], "rows": rows}]}
    st = client.post(f"/api/evaluation/documents/{doc}/ground-truth/import", json=imported, headers=ORIGIN).json()
    assert st["state"] == "draft" and st["prefilled_from_extraction"] == 0
    st = client.post(f"/api/evaluation/documents/{doc}/ground-truth/verify",
                     json={"verified_by": "QA reviewer", "content_sha256": st["content_sha256"]}, headers=ORIGIN).json()
    assert st["state"] == "verified"
    run = client.post(f"/api/evaluation/documents/{doc}/evaluate", headers=ORIGIN).json()
    assert run["result"]["components"]["tables"]["score"] == 1.0
    assert run["pipeline_version"]["app_version"] and run["output_generated_at"]
    s = client.get("/api/evaluation/summary").json()
    assert s["available"] and s["benchmark_documents"] == 1 and s["components"]["tables"]["value"] == 1.0
    assert s["components"]["text"]["value"] is None  # no text reference -> N/A, not 0
    assert client.get(f"/api/evaluation/documents/{doc}/runs/{run['run_id']}").json()["run_id"] == run["run_id"]
    run2 = client.post(f"/api/evaluation/documents/{doc}/evaluate", headers=ORIGIN).json()
    cmp = client.get(f"/api/evaluation/documents/{doc}/compare", params={"a": run["run_id"], "b": run2["run_id"]}).json()
    assert cmp["overall"]["delta"] == 0
    # editing the reference after the runs: summary excludes runs made with the old reference
    client.put(f"/api/evaluation/documents/{doc}/ground-truth", json={"tables": imported["tables"], "notes": "edited"}, headers=ORIGIN)
    s = client.get("/api/evaluation/summary").json()
    assert s["available"] is False and s["documents"][0]["ground_truth"]["state"] == "draft"
    audit = (settings.logs_dir / "audit.log").read_text(encoding="utf-8")
    for ev in ("ground_truth_prefilled", "ground_truth_imported", "ground_truth_verified", "evaluation_run"):
        assert ev in audit
    assert rows[0][0] not in audit  # no reference values in the audit log


def test_api_rejects_cross_origin_writes_and_unknown_documents(client, table_pdf):
    doc = _process(client, table_pdf[0])
    r = client.put(f"/api/evaluation/documents/{doc}/ground-truth", json=REF, headers={"Origin": "http://evil.example"})
    assert r.status_code == 403
    assert client.get("/api/evaluation/documents/DOC_000000000000/ground-truth").status_code == 404
    assert client.post("/api/evaluation/documents/bad-id/evaluate", headers=ORIGIN).status_code == 404
    imported = {"document_id": "DOC_bbbbbbbbbbbb", **REF}
    assert client.post(f"/api/evaluation/documents/{doc}/ground-truth/import", json=imported, headers=ORIGIN).status_code == 422


def test_api_requires_token_when_configured(settings, table_pdf):
    token = "bench-token-not-real"
    s = settings.model_copy(update={"api_auth_token": SecretStr(token)})
    with TestClient(create_app(s, pipeline_factory=lambda r: make_pipeline(s, overwrite=r))) as c:
        c.headers["Authorization"] = f"Bearer {token}"
        doc = _process(c, table_pdf[0])
        del c.headers["Authorization"]
        assert c.get("/api/evaluation/summary").status_code == 401
        assert c.put(f"/api/evaluation/documents/{doc}/ground-truth", json=REF, headers=ORIGIN).status_code == 401
        assert c.post(f"/api/evaluation/documents/{doc}/ground-truth/verify", json={"verified_by": "x"}, headers=ORIGIN).status_code == 401
        assert not (s.ground_truth_dir / f"{doc}.json").exists()


# ---------------- frontend/backend contract ----------------

# Every evaluation request made by static/evaluation.js: (method, path as written in the JS, backend route).
FRONTEND_CALLS = [
    ("GET", 'api("/api/evaluation/summary"', "/api/evaluation/summary"),
    ("GET", "api(`/api/evaluation/documents/${docId}/ground-truth`", "/api/evaluation/documents/{document_id}/ground-truth"),
    ("PUT", "api(`/api/evaluation/documents/${ed.doc}/ground-truth`, { method: \"PUT\"", "/api/evaluation/documents/{document_id}/ground-truth"),
    ("GET", "api(`/api/evaluation/documents/${docId}/runs`", "/api/evaluation/documents/{document_id}/runs"),
    ("GET", "api(`/api/evaluation/documents/${ed.doc}/runs/${r.run_id}`", "/api/evaluation/documents/{document_id}/runs/{run_id}"),
    ("GET", "api(`/api/evaluation/documents/${ed.doc}/compare?a=", "/api/evaluation/documents/{document_id}/compare"),
    ("POST", 'post("ground-truth/prefill")', "/api/evaluation/documents/{document_id}/ground-truth/prefill"),
    ("POST", 'post("ground-truth/import"', "/api/evaluation/documents/{document_id}/ground-truth/import"),
    ("POST", 'post("ground-truth/verify"', "/api/evaluation/documents/{document_id}/ground-truth/verify"),
    ("POST", 'post("evaluate")', "/api/evaluation/documents/{document_id}/evaluate"),
]


def test_frontend_evaluation_requests_match_backend_routes(settings):
    js = (Path(__file__).parents[1] / "src" / "api" / "static" / "evaluation.js").read_text(encoding="utf-8")
    assert "api(`/api/evaluation/documents/${ed.doc}/${path}`,\n      { method: \"POST\"" in js  # the post() helper
    # the OpenAPI schema lists every mounted route (app.routes holds included routers as single entries)
    paths = create_app(settings).openapi()["paths"]
    routes = {(m.upper(), p) for p, ops in paths.items() for m in ops}
    for method, js_call, path in FRONTEND_CALLS:
        assert js_call in js, f"frontend no longer makes: {js_call}"
        assert (method, path) in routes, f"backend has no {method} {path}"


def test_summary_without_any_documents_is_valid_empty_response(client):
    r = client.get("/api/evaluation/summary")
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/json")
    s = r.json()
    assert s["available"] is False and s["message"] == "No verified benchmark available"
    assert s["benchmark_documents"] == 0 and s["documents"] == []
    # nothing evaluated -> no accuracy at all (None, never 0 % or a value derived from OCR confidence)
    assert s["overall_accuracy"] is None
    assert all(c["value"] is None and c["evaluated"] == 0 for c in s["components"].values())
    assert client.get("/api/kpis").status_code == 200  # operational KPIs unaffected
