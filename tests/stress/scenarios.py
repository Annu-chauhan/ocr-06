"""Scenario execution: baseline, batch, concurrent levels, large documents.

Rules enforced here:
* the RAM guard is checked before every single submission; once tripped nothing new is submitted;
* concurrency levels run in the given (ascending) order and are never raised automatically;
  after a level with failures, timeouts, skipped jobs or a RAM trip, the remaining levels are skipped.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from tests.stress.client import Outcome, StressClient, Upload
from tests.stress.monitor import ResourceMonitor
from tests.stress.pdf_factory import TestDoc


@dataclass
class Phase:
    scenario: str
    name: str
    concurrency: int
    docs: list[TestDoc]
    outcomes: list[Outcome] = field(default_factory=list)
    wall_s: float = 0.0
    ram_guard_tripped: bool = False
    skipped_reason: str | None = None

    @property
    def clean(self) -> bool:
        return (not self.ram_guard_tripped and self.skipped_reason is None
                and all(o.ok for o in self.outcomes) and len(self.outcomes) == len(self.docs))


def _outcome(doc: TestDoc, phase: str, concurrency: int) -> Outcome:
    return Outcome(file=doc.path.name, kind=doc.kind, pages=doc.pages, size_bytes=doc.size_bytes, phase=phase,
                   concurrency=concurrency, expected_rejection=doc.expect_rejection)


def _not_submitted(doc: TestDoc, phase: str, concurrency: int, why: str) -> Outcome:
    o = _outcome(doc, phase, concurrency)
    o.job_status, o.error = "not_submitted", why
    return o


def _tripped(monitor: ResourceMonitor, phase: str) -> bool:
    return any(e["event"].startswith("ram_") and e.get("phase") == phase for e in monitor.events)


def run_concurrent(client: StressClient, phase: Phase, monitor: ResourceMonitor,
                   clock: Callable[[], float] = time.perf_counter) -> Phase:
    """At most `phase.concurrency` documents in flight (upload + processing) at any time."""
    monitor.set_phase(phase.name)
    reason = "RAM threshold reached: not submitted"

    def task(doc: TestDoc) -> Outcome:
        if not monitor.may_submit:
            return _not_submitted(doc, phase.name, phase.concurrency, reason)
        return client.run_one(_outcome(doc, phase.name, phase.concurrency), doc.path)

    t0 = clock()
    with ThreadPoolExecutor(max_workers=phase.concurrency, thread_name_prefix="stress-upload") as ex:
        phase.outcomes = list(ex.map(task, phase.docs))
    phase.wall_s = round(clock() - t0, 3)
    phase.ram_guard_tripped = _tripped(monitor, phase.name)
    return phase


def run_batch(client: StressClient, phase: Phase, monitor: ResourceMonitor,
              clock: Callable[[], float] = time.perf_counter) -> Phase:
    """Upload the whole batch one file at a time, then wait for all jobs (the server queues them on
    its configured worker pool, exactly as it would for a user uploading several files)."""
    monitor.set_phase(phase.name)
    t0 = clock()
    uploads: list[tuple[TestDoc, Upload | None]] = []
    for doc in phase.docs:
        if not monitor.may_submit:
            uploads.append((doc, None))
            continue
        uploads.append((doc, client.upload(doc.path)))
    finished = client.wait({u.job_id: u for _, u in uploads if u is not None and u.job_id})
    for doc, up in uploads:
        out = _outcome(doc, phase.name, phase.concurrency)
        if up is None:
            out = _not_submitted(doc, phase.name, phase.concurrency, "RAM threshold reached: not submitted")
        elif up.job_id is None:
            out.http_status, out.upload_s, out.error = up.http_status, up.upload_s, up.error
            out.job_status = "rejected" if up.http_status else "error"
        else:
            job, ended = finished[up.job_id]
            out = client.finish(up, out, job, ended)
        phase.outcomes.append(out)
    phase.wall_s = round(clock() - t0, 3)
    phase.ram_guard_tripped = _tripped(monitor, phase.name)
    return phase


def run_levels(client: StressClient, levels: list[int], docs_for: Callable[[int], list[TestDoc]],
               monitor: ResourceMonitor, scenario: str = "concurrent",
               log: Callable[[str], None] = print) -> list[Phase]:
    phases: list[Phase] = []
    stop_reason: str | None = None
    for level in levels:
        docs = docs_for(level)
        phase = Phase(scenario, f"{scenario}_c{level}", level, docs)
        if stop_reason:
            phase.skipped_reason = stop_reason
            phase.outcomes = [_not_submitted(d, phase.name, level, stop_reason) for d in docs]
            phases.append(phase)
            log(f"  level {level}: skipped ({stop_reason})")
            continue
        log(f"  level {level}: {len(docs)} document(s), {level} in flight")
        run_concurrent(client, phase, monitor)
        phases.append(phase)
        if not phase.clean:
            stop_reason = f"previous level {level} was not clean (failures, timeouts or RAM guard); not escalating"
    return phases


def run_sequential(client: StressClient, phase: Phase, monitor: ResourceMonitor) -> Phase:
    phase.concurrency = 1
    return run_concurrent(client, phase, monitor)


def phase_meta(p: Phase) -> dict[str, Any]:
    return {"scenario": p.scenario, "name": p.name, "concurrency": p.concurrency, "wall_s": p.wall_s,
            "ram_guard_tripped": p.ram_guard_tripped, "skipped_reason": p.skipped_reason, "clean": p.clean}
