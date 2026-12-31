"""Host/Origin protection, optional access token, audit log, outbound-connection monitor and log masking.
No network: outbound events are simulated with sys.audit(); the LLM and Redis are faked."""

from __future__ import annotations

import io
import json
import logging
import sys
import urllib.error

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.api.app import create_app
from src.api.security import bind_allowed
from src.cache import ClassificationCache
from src.classification.llm import LLMRejectedError, LLMResponseError, OllamaBackend, parse_llm_json
from src.monitoring.audit import AuditLog, get_network_monitor, is_loopback
from src.monitoring.redact import mask_text
from tests.test_pipeline import make_pipeline

SECRET_TEXT = "Patient Jane Roe, account 4111-1111-1111-1111"
TOKEN = "unit-test-token-7f3a"


def _app(settings, **kw):
    s = settings.model_copy(update=kw)
    return create_app(s, pipeline_factory=lambda r: make_pipeline(s, overwrite=r))


@pytest.fixture()
def client(settings):
    with TestClient(_app(settings)) as c:
        yield c


# ---------------- host / origin ----------------

def test_foreign_host_header_rejected(client):
    assert client.get("/api/documents", headers={"host": "evil.example"}).status_code == 400
    assert client.get("/api/documents", headers={"host": "127.0.0.1:8010"}).status_code == 200
    assert client.get("/api/documents", headers={"host": "localhost:8010"}).status_code == 200
    assert client.get("/api/documents", headers={"host": "[::1]:8010"}).status_code == 200


def test_cross_origin_post_rejected_but_same_origin_and_cli_allowed(client, digital_pdf):
    def post(headers):
        with digital_pdf[0].open("rb") as fh:
            return client.post("/api/documents", files={"file": ("a.pdf", fh, "application/pdf")}, headers=headers)
    assert post({"origin": "https://evil.example"}).status_code == 403
    assert post({"origin": "null"}).status_code == 403
    assert post({"origin": "http://127.0.0.1:8010"}).status_code == 202
    assert post({}).status_code == 202  # CLI / curl: no Origin header


def test_api_responses_are_not_cached(client):
    r = client.get("/api/documents")
    assert r.headers["cache-control"] == "no-store" and r.headers["x-content-type-options"] == "nosniff"


# ---------------- optional token ----------------

def test_without_token_access_is_open_and_reported(client):
    assert client.get("/api/auth/status").json() == {"token_required": False, "authenticated": True}
    assert client.get("/api/documents").status_code == 200


def test_token_protects_document_and_output_endpoints(settings):
    with TestClient(_app(settings, api_auth_token=SecretStr(TOKEN))) as c:
        for path in ("/api/documents", "/api/documents/DOC_0123456789ab", "/api/jobs/x",
                     "/api/documents/DOC_0123456789ab/download/json"):
            assert c.get(path).status_code == 401, path
        assert c.get("/api/health").status_code == 200  # open: no document data
        assert c.get("/api/documents", headers={"authorization": f"Bearer {TOKEN}"}).status_code == 200
        assert c.get("/api/documents", headers={"authorization": "Bearer wrong"}).status_code == 401


def test_login_cookie_flow_and_token_never_returned(settings):
    with TestClient(_app(settings, api_auth_token=SecretStr(TOKEN))) as c:
        assert c.post("/api/auth/login", json={"token": "wrong"}).status_code == 401
        r = c.post("/api/auth/login", json={"token": TOKEN})
        assert r.status_code == 200 and TOKEN not in r.text
        cookie = r.headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=strict" in cookie
        assert c.get("/api/documents").status_code == 200  # cookie sent automatically
        bodies = [c.get(p).text for p in ("/api/health", "/api/auth/status", "/api/documents")]
        assert all(TOKEN not in b for b in bodies)
        c.post("/api/auth/logout")
        c.cookies.clear()
        assert c.get("/api/documents").status_code == 401


def test_server_refuses_non_loopback_bind_without_token(settings):
    assert bind_allowed(settings, "127.0.0.1") and bind_allowed(settings, "::1")
    assert not bind_allowed(settings, "0.0.0.0") and not bind_allowed(settings, "192.168.1.20")
    assert bind_allowed(settings.model_copy(update={"api_auth_token": SecretStr(TOKEN)}), "0.0.0.0")


def test_empty_token_setting_means_no_token(settings):
    from src.config.settings import Settings
    assert Settings(_env_file=None, api_auth_token="  ").api_auth_token is None


# ---------------- audit log ----------------

def test_audit_events_have_no_document_text(settings, digital_pdf):
    with TestClient(_app(settings)) as c:
        with digital_pdf[0].open("rb") as fh:
            doc = c.post("/api/documents", files={"file": ("a.pdf", fh, "application/pdf")}).json()["document_id"]
        c.get("/api/documents", headers={"host": "evil.example"})
    events = AuditLog(settings.logs_dir).tail(20)
    kinds = {e["event"] for e in events}
    assert {"upload", "request_denied"} <= kinds
    upload = next(e for e in events if e["event"] == "upload")
    assert upload["document_id"] == doc and set(upload) <= {"ts", "event", "document_id", "size_bytes", "pages",
                                                            "reprocess", "job_id"}
    raw = (settings.logs_dir / "audit.log").read_text(encoding="utf-8")
    assert "Service Agreement" not in raw and "ACME" not in raw


def test_audit_log_can_be_disabled(tmp_path):
    log = AuditLog(tmp_path, enabled=False)
    log.record("upload", document_id="DOC_x")
    assert not (tmp_path / "audit.log").exists() and log.status()["enabled"] is False


# ---------------- outbound-connection monitor ----------------

@pytest.mark.parametrize("host, loop", [("127.0.0.1", True), ("::1", True), ("localhost", True),
                                        ("10.0.0.5", False), ("api.example.com", False), ("", False)])
def test_loopback_detection(host, loop):
    assert is_loopback(host) is loop


def test_monitor_records_host_and_port_only():
    mon = get_network_monitor()
    mon.install()
    start = mon.position
    sys.audit("socket.connect", None, ("127.0.0.1", 11434))
    sys.audit("socket.connect", None, ("203.0.113.9", 443))
    sys.audit("socket.getaddrinfo", "api.example.com", 443, 0, 0, 0)
    summary = mon.summarize(mon.events_since(start))
    assert summary["connections"] == 2 and summary["external_connections"] == 1
    assert summary["external_lookups"] == 1
    hosts = {(d["host"], d["port"], d["loopback"]) for d in summary["destinations"]}
    assert ("203.0.113.9", 443, False) in hosts and ("127.0.0.1", 11434, True) in hosts
    assert "not_monitored" in mon.status() and mon.status()["installed"]


def test_monitor_never_raises_on_odd_events():
    mon = get_network_monitor()
    mon.install()
    sys.audit("socket.connect", None, "/tmp/unix.sock")  # AF_UNIX path: ignored
    sys.audit("socket.getaddrinfo", None, None, 0, 0, 0)


# ---------------- masking ----------------

def test_mask_text_reveals_only_size_and_hash():
    m = mask_text(SECRET_TEXT)
    assert "Jane" not in m and "4111" not in m and m.startswith("<") and "sha256" in m
    assert mask_text("") == "<empty>"


@pytest.mark.parametrize("raw", [f"I think: {SECRET_TEXT}", f'["{SECRET_TEXT}"]',
                                 f'{{"category": "STRUCTURED", "confidence": 0.5, "reason": 5, "x": "{SECRET_TEXT}"}}',
                                 f'{{"category": "{SECRET_TEXT}", "confidence": 0.5, "reason": "r"}}'])
def test_llm_errors_do_not_contain_model_output(raw):
    with pytest.raises(LLMResponseError) as info:
        parse_llm_json(raw)
    assert "Jane" not in str(info.value) and "4111" not in str(info.value)


def test_http_error_body_is_masked(monkeypatch, settings):
    s = settings.model_copy(update={"llm_model": "m", "llm_max_retries": 0})
    b = OllamaBackend(s)
    err = urllib.error.HTTPError("http://x", 400, "bad", {}, io.BytesIO(SECRET_TEXT.encode()))
    monkeypatch.setattr(b, "_request", lambda *a, **k: (_ for _ in ()).throw(err))
    with pytest.raises(LLMRejectedError) as info:
        b.classify("text", "PARAGRAPH")
    assert "Jane" not in str(info.value) and "bytes, sha256" in str(info.value)


def test_invalid_cache_entry_log_has_no_cached_text(caplog):
    class R:
        def ping(self):
            return True

        def get(self, k):
            return json.dumps({"category": "STRUCTURED", "confidence": 7, "reason": SECRET_TEXT})

    cache = ClassificationCache("redis://unused", 60, client=R())
    with caplog.at_level(logging.WARNING):
        cache.get("k")
    assert "Ignoring invalid cache entry" in caplog.text and "Jane" not in caplog.text


def test_page_and_static_assets_always_revalidate(client):
    """A stale cached app.js next to a new index.html broke navigation: assets must never be reused unchecked."""
    import re

    index = client.get("/")
    assert index.headers["cache-control"] == "no-cache"
    scripts = re.findall(r'src="(/static/[^"]+)"', index.text)
    assert {s.split("?")[0] for s in scripts} == {"/static/app.js", "/static/dashboard.js", "/static/privacy.js", "/static/evaluation.js",
                                                  "/static/realworld.js", "/static/quality.js", "/static/review.js"}
    assert all("?v=" in s for s in scripts) and 'href="/static/styles.css?v=' in index.text
    for s in scripts:
        r = client.get(s)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache" and r.headers.get("etag")
    assert client.get("/api/documents").headers["cache-control"] == "no-store"
