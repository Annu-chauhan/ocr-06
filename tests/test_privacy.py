"""Privacy reporting: local vs (mocked) external LLM, Redis usage, outputs, secrets never returned, no public URLs.
No real network: the "external" provider is a fake backend that only records a simulated connection event."""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.api.app import create_app
from src.cache import ClassificationCache
from src.classification.service import ClassificationService
from src.config.settings import Settings
from src.monitoring.audit import get_network_monitor
from src.monitoring.privacy import endpoint, llm_destination, redis_destination
from src.pipeline import Pipeline
from tests.test_llm_cache import FakeBackend, FakeRedis
from tests.test_pipeline import CONFIDENT, make_pipeline

EXTERNAL_IP = "203.0.113.10"  # TEST-NET-3 documentation range: never routed
SECRET_PW = "redis-pw-not-real-123"
TOKEN = "api-token-not-real-456"
FORBIDDEN_CLAIMS = ("100% secure", "zero data leakage", "no data leaves")


class RemoteFakeBackend(FakeBackend):
    """Behaves like an Ollama at a remote host: each call records the connection it would have made."""

    def classify(self, content: str, element_type: str):
        get_network_monitor().record("connect", EXTERNAL_IP, 11434)
        return super().classify(content, element_type)


# ---------------- unit ----------------

def test_endpoint_never_returns_credentials_or_path():
    ep = endpoint(f"redis://user:{SECRET_PW}@10.1.2.3:6380/0?x=1")
    assert ep == {"scheme": "redis", "host": "10.1.2.3", "port": 6380, "loopback": False, "valid": True}
    assert SECRET_PW not in json.dumps(ep)


@pytest.mark.parametrize("url,mode", [("http://127.0.0.1:11434", "local"), ("http://localhost:11434", "local"),
                                      ("http://[::1]:11434", "local"), ("http://gpu.example.test:11434", "external"),
                                      ("http://192.168.1.20:11434", "external")])
def test_llm_mode_from_endpoint(settings, url, mode):
    s = settings.model_copy(update={"llm_model": "m", "ollama_base_url": url})
    assert llm_destination(s)["mode"] == mode


def test_llm_disabled_sends_nothing(settings):
    d = llm_destination(settings)  # fixture: llm_model=None
    assert d["mode"] == "disabled" and "no element text is sent" in d["summary"]


def test_redis_destination_reports_what_is_stored(settings):
    s = settings.model_copy(update={"cache_enabled": True, "redis_url": f"redis://:{SECRET_PW}@127.0.0.1:1/0"})
    r = redis_destination(s)
    assert r["local"] and "SHA-256" in r["stored_value"] and SECRET_PW not in json.dumps(r)


# ---------------- per-document record from a real pipeline run ----------------

def _external_pipeline(settings: Settings) -> tuple[Pipeline, Settings]:
    s = settings.model_copy(update={"llm_model": "fake", "ollama_base_url": f"http://{EXTERNAL_IP}:11434"})
    cache = ClassificationCache("redis://unused", 60, client=FakeRedis())
    return Pipeline(s, ClassificationService(s, backend=RemoteFakeBackend(CONFIDENT), cache=cache)), s


def _privacy(settings: Settings, doc_id: str) -> dict:
    return json.loads((settings.metadata_dir / f"{doc_id}_metrics.json").read_text(encoding="utf-8"))["privacy"]


def test_local_run_record(settings, digital_pdf):
    get_network_monitor().install()
    r = make_pipeline(settings).process_file(digital_pdf[0])
    p = _privacy(settings, r.document_id)
    m = json.loads((settings.metadata_dir / f"{r.document_id}_metrics.json").read_text())["classification"]
    assert p["llm"]["mode"] == "local" and p["llm"]["calls"] == m["llm_calls"]
    assert p["processed_locally"] is True and p["content_sent_externally"] is False
    assert EXTERNAL_IP not in p["external_hosts_contacted"]
    assert p["redis"]["results_written"] == m["cache_writes"] and p["redis"]["pdf_stored_in_redis"] is False
    assert p["outputs"] and all(not o.startswith(("C:", "/")) for o in p["outputs"])
    assert p["network"]["monitored"] is True and p["network"]["limits"]


def test_mocked_external_run_record(settings, digital_pdf):
    get_network_monitor().install()
    pipe, s = _external_pipeline(settings)
    r = pipe.process_file(digital_pdf[0])
    p = _privacy(s, r.document_id)
    assert p["llm"]["calls"] > 0, "the synthetic report must produce ambiguous elements for this test"
    assert p["llm"]["mode"] == "external"
    assert p["processed_locally"] is False and p["content_sent_externally"] is True
    assert EXTERNAL_IP in p["content_sent_detail"] and EXTERNAL_IP in p["external_hosts_contacted"]
    assert p["network"]["external_connections"] >= p["llm"]["calls"]
    assert any(d["host"] == EXTERNAL_IP and not d["loopback"] for d in p["network"]["destinations"])


def test_llm_disabled_run_record(settings, digital_pdf):
    cache = ClassificationCache("redis://unused", 60, client=FakeRedis())
    r = Pipeline(settings, ClassificationService(settings, backend=None, cache=cache)).process_file(digital_pdf[0])
    p = _privacy(settings, r.document_id)
    assert p["llm"]["mode"] == "disabled" and p["llm"]["calls"] == 0 and p["content_sent_externally"] is False


# ---------------- API ----------------

def _wait(c: TestClient, job_id: str) -> None:
    deadline = time.time() + 180
    while time.time() < deadline:
        if c.get(f"/api/jobs/{job_id}").json()["status"] not in ("queued", "running"):
            return
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def _upload(c: TestClient, path) -> str:
    with path.open("rb") as fh:
        r = c.post("/api/documents", files={"file": (path.name, fh, "application/pdf")})
    _wait(c, r.json()["job_id"])
    return r.json()["document_id"]


@pytest.fixture()
def secret_settings(settings):
    return settings.model_copy(update={"api_auth_token": SecretStr(TOKEN), "cache_enabled": True,
                                       "redis_url": f"redis://:{SECRET_PW}@127.0.0.1:1/0"})


def test_privacy_api_local_scenario_without_secrets(secret_settings, table_pdf):
    s = secret_settings
    with TestClient(create_app(s, pipeline_factory=lambda r: make_pipeline(s, overwrite=r))) as c:
        c.headers["Authorization"] = f"Bearer {TOKEN}"
        doc_id = _upload(c, table_pdf[0])
        resp = c.get("/api/privacy")
        body = resp.text
        assert resp.status_code == 200
        data = resp.json()
        keys = [i["key"] for i in data["system"]]
        assert keys == ["processing_mode", "document_storage", "redis_cache", "external_api", "outbound_network",
                        "retention", "audit_log", "auth"]
        items = {i["key"]: i for i in data["system"]}
        assert items["auth"]["value"] == "Access token required"
        assert items["processing_mode"]["value"].startswith("Local")  # fixture llm_model None -> disabled
        assert all(i["evidence"] in ("verified", "configured", "not_measured") for i in data["system"])
        doc = next(d for d in data["documents"] if d["document_id"] == doc_id)
        assert doc["recorded"] and doc["processed_locally"] and not doc["content_sent_externally"]

        report = c.get("/api/privacy/report")
        assert report.json()["verified_controls"] and report.json()["untested_controls"]
        saved = c.post("/api/privacy/report", headers={"Origin": "http://testserver"}).json()
        out = s.output_dir / "privacy"
        assert len(list(out.glob("privacy_report_*.json"))) == 1 and saved["saved_to"]
        for text in (body, report.text, next(out.glob("*.json")).read_text(encoding="utf-8"),
                     (s.logs_dir / "audit.log").read_text(encoding="utf-8")):
            assert TOKEN not in text and SECRET_PW not in text
            assert not any(claim in text.lower() for claim in FORBIDDEN_CLAIMS)

        del c.headers["Authorization"]
        for u in ("/api/privacy", "/api/privacy/report", f"/api/documents/{doc_id}/privacy", "/api/kpis"):
            assert c.get(u).status_code == 401


def test_privacy_api_mocked_external_scenario(settings, digital_pdf):
    get_network_monitor().install()
    with TestClient(create_app(settings, pipeline_factory=lambda r: _external_pipeline(settings)[0])) as c:
        doc_id = _upload(c, digital_pdf[0])
        d = c.get(f"/api/documents/{doc_id}/privacy").json()
        assert d["recorded"] and d["content_sent_externally"] and EXTERNAL_IP in d["external_hosts_contacted"]
        report = c.get("/api/privacy/report").json()
        assert doc_id in report["external_api_requests"]["documents_with_external_llm_calls"]
        assert any(e["host"] == EXTERNAL_IP for e in report["network_evidence"]["recent_external"])


def test_document_without_privacy_record_is_reported_as_such(settings, table_pdf):
    with TestClient(create_app(settings, pipeline_factory=lambda r: make_pipeline(settings, overwrite=r))) as c:
        doc_id = _upload(c, table_pdf[0])
        mp = settings.metadata_dir / f"{doc_id}_metrics.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        m.pop("privacy")  # simulate output written before this feature existed (synthetic tmp output)
        mp.write_text(json.dumps(m), encoding="utf-8")
        d = c.get(f"/api/documents/{doc_id}/privacy").json()
        assert d["recorded"] is False and "no privacy record" in d["reason"]


def test_documents_not_reachable_through_public_urls(settings, table_pdf):
    with TestClient(create_app(settings, pipeline_factory=lambda r: make_pipeline(settings, overwrite=r))) as c:
        doc_id = _upload(c, table_pdf[0])
        pdf_name = table_pdf[0].name
        assert c.get("/static/app.js").status_code == 200
        for u in (f"/uploads/{doc_id}/{pdf_name}", f"/data/uploads/{doc_id}/{pdf_name}",
                  f"/static/../uploads/{doc_id}/{pdf_name}", f"/static/..%2F..%2F..%2Fdata%2Fuploads%2F{doc_id}",
                  f"/output/structured/{doc_id}.json", f"/static/{doc_id}.json"):
            assert c.get(u).status_code == 404, u


def test_privacy_unknown_document_404(settings):
    with TestClient(create_app(settings, pipeline_factory=lambda r: make_pipeline(settings))) as c:
        assert c.get("/api/documents/DOC_000000000000/privacy").status_code == 404
        assert c.get("/api/documents/nope/privacy").status_code == 404
