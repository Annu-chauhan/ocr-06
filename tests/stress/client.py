"""HTTP client for the isolated server: upload, poll the background job, fetch the results.

Latencies are kept separate:
* upload_s      - POST /api/documents until the 202 (or error) response: HTTP + validation + storage.
* e2e_s         - upload start until the job reached a final state (observed by polling, so it has
                  a resolution of about one poll interval).
* processing_s  - sum of the pipeline's own stage timings (server side).
* queue_wait_s  - e2e_s - upload_s - processing_s: time queued behind other jobs (+ poll granularity).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from tests.stress.config import HOST, POLL_INTERVAL_S, PRODUCTION_PORT, SafetyError

FINAL = {"completed", "failed"}


@dataclass
class Upload:
    file: str
    http_status: int | None
    upload_s: float
    started: float
    job_id: str | None = None
    document_id: str | None = None
    error: str | None = None


@dataclass
class Outcome:
    file: str
    kind: str
    pages: int | None
    size_bytes: int
    phase: str = ""
    concurrency: int = 1
    http_status: int | None = None
    upload_s: float | None = None
    e2e_s: float | None = None
    processing_s: float | None = None
    queue_wait_s: float | None = None
    job_status: str | None = None          # completed | failed | timeout | rejected | not_submitted | error
    document_status: str | None = None
    document_id: str | None = None
    stages: dict[str, float | None] = field(default_factory=dict)
    error: str | None = None
    expected_rejection: bool = False
    document: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        if self.expected_rejection:
            return self.http_status == 413
        return self.job_status == "completed"

    def row(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("document")
        d["ok"] = self.ok
        return d


def check_target(base_url: str) -> None:
    u = urlparse(base_url)
    if u.hostname not in (HOST, "localhost") or u.port in (None, PRODUCTION_PORT):
        raise SafetyError(f"refusing to send load to {base_url}: only the isolated loopback server is allowed")


class StressClient:
    def __init__(self, base_url: str, *, http: httpx.Client | None = None, poll_interval_s: float = POLL_INTERVAL_S,
                 job_timeout_s: float = 1800.0, request_timeout_s: float = 300.0,
                 clock: Callable[[], float] = time.perf_counter, sleep: Callable[[float], None] = time.sleep) -> None:
        check_target(base_url)
        self.http = http or httpx.Client(base_url=base_url, timeout=request_timeout_s)
        self.poll_interval_s, self.job_timeout_s = poll_interval_s, job_timeout_s
        self.clock, self.sleep = clock, sleep

    def health(self) -> dict[str, Any]:
        r = self.http.get("/api/health")
        r.raise_for_status()
        return r.json()

    def upload(self, path: Path) -> Upload:
        t0 = self.clock()
        try:
            with path.open("rb") as fh:
                r = self.http.post("/api/documents", files={"file": (path.name, fh, "application/pdf")},
                                   data={"reprocess": "false"})
        except httpx.HTTPError as exc:
            return Upload(path.name, None, round(self.clock() - t0, 4), t0, error=f"{type(exc).__name__}: {exc}")
        dt = round(self.clock() - t0, 4)
        body: dict[str, Any] = {}
        try:
            body = r.json()
        except ValueError:
            pass
        if r.status_code != 202:
            return Upload(path.name, r.status_code, dt, t0, error=body.get("message") or body.get("detail") or r.text[:200])
        return Upload(path.name, 202, dt, t0, job_id=body["job_id"], document_id=body["document_id"])

    def job(self, job_id: str) -> dict[str, Any] | None:
        try:
            r = self.http.get(f"/api/jobs/{job_id}")
            return r.json() if r.status_code == 200 else None
        except httpx.HTTPError:
            return None

    def document(self, document_id: str) -> dict[str, Any] | None:
        try:
            r = self.http.get(f"/api/documents/{document_id}")
            return r.json() if r.status_code == 200 else None
        except httpx.HTTPError:
            return None

    def finish(self, up: Upload, out: Outcome, job: dict[str, Any] | None, ended: float) -> Outcome:
        out.http_status, out.upload_s, out.document_id = up.http_status, up.upload_s, up.document_id
        if job is None:
            out.job_status, out.error = "timeout", f"job not finished within {self.job_timeout_s:g}s"
            return out
        out.e2e_s = round(ended - up.started, 3)
        out.job_status, out.document_status, out.error = job.get("status"), job.get("document_status"), job.get("error")
        out.stages = {s["name"]: s.get("seconds") for s in job.get("stages", [])}
        out.processing_s = round(sum(v for v in out.stages.values() if v), 3)
        out.queue_wait_s = round(max(out.e2e_s - out.upload_s - out.processing_s, 0.0), 3)
        out.document = self.document(up.document_id) if up.document_id else None
        return out

    def wait(self, jobs: dict[str, Upload]) -> dict[str, tuple[dict[str, Any] | None, float]]:
        """Poll several jobs until each is final or timed out. Returns job_id -> (job, end time)."""
        pending, done = dict(jobs), {}
        while pending:
            for job_id, up in list(pending.items()):
                j = self.job(job_id)
                now = self.clock()
                if j is not None and j.get("status") in FINAL:
                    done[job_id] = (j, now)
                    pending.pop(job_id)
                elif now - up.started > self.job_timeout_s:
                    done[job_id] = (None, now)
                    pending.pop(job_id)
            if pending:
                self.sleep(self.poll_interval_s)
        return done

    def run_one(self, out: Outcome, path: Path) -> Outcome:
        up = self.upload(path)
        if up.job_id is None:
            out.http_status, out.upload_s, out.error = up.http_status, up.upload_s, up.error
            out.job_status = "rejected" if up.http_status else "error"
            return out
        job, ended = self.wait({up.job_id: up})[up.job_id]
        return self.finish(up, out, job, ended)

    def close(self) -> None:
        self.http.close()
