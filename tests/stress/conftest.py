"""Fakes for the stress framework's unit tests: an in-memory API that mimics the real endpoints
(POST /api/documents -> 202, GET /api/jobs/{id}, GET /api/documents/{id}). No server, Ollama or Redis."""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from src.evaluation.synthetic import GroundTruth

STAGES = ("ingestion", "detection", "parsing", "layout", "classification", "extraction", "validation", "output")


def api_document(truth: GroundTruth | None, *, page_types: list[str] | None = None,
                 parsing_s: float = 1.0, classification_s: float = 3.0) -> dict[str, Any]:
    """What GET /api/documents/{id} returns for a perfectly processed document."""
    truth = truth or GroundTruth("real.pdf", ["DIGITAL"], ["some real text"])
    types = page_types or truth.page_types
    return {
        "pages": {"pages": [{"page_number": i, "page_type": t} for i, t in enumerate(types, 1)]},
        "unstructured": {"sections": [{"heading": None, "page_start": 1, "paragraphs": [
            {"text": txt, "page_number": i} for i, txt in enumerate(truth.page_texts, 1)]}]},
        "structured": {"tables": [{"provenance": {"page_number": 2}, "header": t[0], "rows": t[1:]}
                                  for t in truth.tables], "key_values": []},
        "classification": {"elements": [{"content_preview": s, "category": lab} for s, lab in truth.labeled]},
        "metrics": {
            "review_items": 2,
            "validation": {"errors": 1, "warnings": 0, "records_checked": 10},
            "classification": {"llm_calls": 3, "llm_failures": 0, "cache_hits": 1, "cache_misses": 3,
                               "cache_errors": 0, "cache_write_errors": 0,
                               "llm_latency": {"count": 3, "mean_ms": 4000.0},
                               "cache_latency": {"count": 4, "mean_ms": 0.5}},
        },
        "_stage_seconds": {"parsing": parsing_s, "classification": classification_s},
    }


class FakeAPI:
    def __init__(self, truths: dict[str, GroundTruth | None] | None = None, *, fail: set[str] = frozenset(),
                 reject: dict[str, int] | None = None, polls_until_done: int = 2,
                 on_upload: Callable[[str], None] | None = None, document: Callable[..., dict] = api_document) -> None:
        self.truths = truths or {}
        self.fail, self.reject = set(fail), reject or {}
        self.polls_until_done = polls_until_done
        self.on_upload = on_upload
        self.make_document = document
        self.jobs: dict[str, dict[str, Any]] = {}
        self.docs: dict[str, dict[str, Any]] = {}
        self.uploads: list[str] = []
        self.requests: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(f"{request.method} {request.url.path}")
        path = request.url.path
        if request.method == "POST" and path == "/api/documents":
            name = re.search(rb'filename="([^"]+)"', request.read()).group(1).decode()
            self.uploads.append(name)
            if self.on_upload:
                self.on_upload(name)
            if name in self.reject:
                return httpx.Response(self.reject[name], json={"error": "x", "message": f"rejected {name}"})
            job_id, doc_id = uuid.uuid4().hex, f"DOC_{uuid.uuid4().hex[:12]}"
            self.jobs[job_id] = {"file": name, "doc": doc_id, "polls": 0}
            self.docs[doc_id] = self.make_document(self.truths.get(name))
            return httpx.Response(202, json={"job_id": job_id, "document_id": doc_id})
        if path.startswith("/api/jobs/"):
            j = self.jobs[path.rsplit("/", 1)[1]]
            j["polls"] += 1
            if j["polls"] < self.polls_until_done:
                return httpx.Response(200, json={"status": "running", "stages": []})
            secs = self.docs[j["doc"]]["_stage_seconds"]
            failed = j["file"] in self.fail
            return httpx.Response(200, json={
                "status": "failed" if failed else "completed",
                "document_status": "failed" if failed else "completed_with_review",
                "error": "boom" if failed else None,
                "stages": [{"name": s, "seconds": secs.get(s, 0.01)} for s in STAGES]})
        if path.startswith("/api/documents/"):
            return httpx.Response(200, json=self.docs[path.rsplit("/", 1)[1]])
        if path == "/api/health":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)


@pytest.fixture()
def make_client():
    from tests.stress.client import StressClient

    clients = []

    def factory(api: FakeAPI, **kw: Any) -> StressClient:
        http = httpx.Client(base_url="http://127.0.0.1:8020", transport=httpx.MockTransport(api))
        c = StressClient("http://127.0.0.1:8020", http=http, poll_interval_s=0, sleep=lambda _s: None, **kw)
        clients.append(c)
        return c

    yield factory
    for c in clients:
        c.close()
