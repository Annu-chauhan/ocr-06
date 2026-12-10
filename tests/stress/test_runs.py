"""Client latencies, scenario rules (RAM guard, no automatic escalation), accuracy, benchmarks, reports."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.cache.redis_cache import ClassificationCache
from tests.stress import pdf_factory as F
from tests.stress.accuracy import NO_TRUTH, aggregate, score_document
from tests.stress.bench_llm import run_llm_benchmark
from tests.stress.bench_redis import run_redis_benchmark
from tests.stress.client import Outcome
from tests.stress.conftest import FakeAPI, api_document
from tests.stress.monitor import ResourceMonitor
from tests.stress.report import build_report, to_markdown, write_outputs
from tests.stress.scenarios import Phase, run_batch, run_concurrent, run_levels
from tests.test_llm_cache import GOOD, FakeBackend, FakeRedis


@pytest.fixture(scope="module")
def docs(tmp_path_factory):
    return F.generate_synthetic(tmp_path_factory.mktemp("in"), 9, kinds=("digital",), seed=100)


def _truths(docs):
    return {d.path.name: d.truth for d in docs}


def _monitor(*ram):
    vm = lambda: SimpleNamespace(percent=ram[0] if ram else 40.0, total=1, available=1)  # noqa: E731
    return ResourceMonitor(vm=vm)


# ---------------- client ----------------

def test_upload_and_end_to_end_latency_are_separate(docs, make_client):
    api = FakeAPI(_truths(docs), polls_until_done=3)
    out = make_client(api).run_one(Outcome(docs[0].path.name, "digital", 2, 1), docs[0].path)
    assert out.ok and out.http_status == 202 and out.job_status == "completed"
    assert 0 <= out.upload_s <= out.e2e_s
    assert out.processing_s == pytest.approx(1.0 + 3.0 + 6 * 0.01)  # server-side stage time
    assert out.queue_wait_s >= 0 and out.stages["classification"] == 3.0
    assert out.document is not None and api.requests.count("POST /api/documents") == 1


def test_rejections_and_failed_jobs_are_counted(docs, make_client):
    api = FakeAPI(_truths(docs), fail={docs[1].path.name}, reject={docs[2].path.name: 413})
    c = make_client(api)
    failed = c.run_one(Outcome(docs[1].path.name, "digital", 2, 1), docs[1].path)
    rejected = c.run_one(Outcome(docs[2].path.name, "digital", 2, 1), docs[2].path)
    assert not failed.ok and failed.job_status == "failed" and failed.error == "boom"
    assert not rejected.ok and rejected.http_status == 413 and rejected.job_status == "rejected"
    expected = Outcome("x.pdf", "over_limit", 1, 1, expected_rejection=True, http_status=413)
    assert expected.ok  # a 413 is the *correct* answer for the over-limit document


def test_job_timeout(docs, make_client):
    api = FakeAPI(_truths(docs), polls_until_done=10**9)
    out = make_client(api, job_timeout_s=0.0).run_one(Outcome("f", "digital", 2, 1), docs[0].path)
    assert out.job_status == "timeout" and not out.ok


# ---------------- scenarios ----------------

def test_concurrent_phase_processes_all_documents(docs, make_client):
    phase = Phase("concurrent", "concurrent_c3", 3, docs[:3])
    run_concurrent(make_client(FakeAPI(_truths(docs))), phase, _monitor())
    assert phase.clean and len(phase.outcomes) == 3 and all(o.concurrency == 3 for o in phase.outcomes)


def test_ram_guard_stops_new_submissions(docs, make_client):
    ram = {"pct": 40.0}
    monitor = ResourceMonitor(ram_soft_pct=85, vm=lambda: SimpleNamespace(percent=ram["pct"], total=1, available=1))

    def after_upload(_name):  # RAM jumps after the first upload
        ram["pct"] = 90.0
        monitor.check()

    api = FakeAPI(_truths(docs), on_upload=after_upload)
    phase = run_batch(make_client(api), Phase("batch", "batch_4", 1, docs[:4]), monitor)
    assert len(api.uploads) == 1  # nothing submitted after the threshold
    assert [o.job_status for o in phase.outcomes] == ["completed", "not_submitted", "not_submitted", "not_submitted"]
    assert phase.ram_guard_tripped and not phase.clean


def test_levels_never_escalate_after_an_unclean_level(docs, make_client):
    api = FakeAPI(_truths(docs), fail={docs[1].path.name})
    pools = {1: docs[0:1], 2: docs[1:3], 3: docs[3:6]}
    phases = run_levels(make_client(api), [1, 2, 3], pools.__getitem__, _monitor(), log=lambda _m: None)
    assert [p.clean for p in phases] == [True, False, False]
    assert phases[2].skipped_reason and all(o.job_status == "not_submitted" for o in phases[2].outcomes)
    assert docs[3].path.name not in api.uploads  # level 3 was never sent


# ---------------- accuracy ----------------

def test_accuracy_against_ground_truth(docs):
    truth = docs[0].truth
    perfect = score_document(api_document(truth), truth)
    wrong = score_document(api_document(truth, page_types=["SCANNED", "DIGITAL"]), truth)
    agg = aggregate([perfect, wrong])
    assert agg["page_detection_accuracy"] == 0.75  # 2 + 1 of 4 pages correct
    assert agg["table_cell_accuracy"]["mean"] == 1.0
    assert agg["classification"]["STRUCTURED"]["f1"] == 1.0 and agg["classification"]["UNSTRUCTURED"]["f1"] == 1.0
    assert agg["text_extraction"]["DIGITAL"]["token_recall"] == 1.0
    assert agg["validation_failure_rate"] == 0.1 and agg["review_items"] == 4


def test_no_ground_truth_is_never_reported_as_perfect():
    agg = aggregate([score_document(api_document(None), None)])
    assert agg["page_detection_accuracy"] is None and agg["classification"] is None
    assert agg["table_cell_accuracy"] is None and agg["text_extraction"] is None
    assert agg["note"] == NO_TRUTH
    assert agg["validation_failure_rate"] == 0.1 and agg["review_items"] == 2  # still measured


# ---------------- benchmarks ----------------

class FlakyBackend(FakeBackend):
    def classify(self, content, element_type):
        self.calls += 1
        if self.calls % 4 == 0:
            raise TimeoutError("slow")
        return self.response, 1


def test_llm_benchmark_counts_failures_and_latency():
    r = run_llm_benchmark(FlakyBackend(GOOD), 8, [1, 2])
    assert [lv["concurrency"] for lv in r["levels"]] == [1, 2]
    lv = r["levels"][0]
    assert lv["requests"] == 8 and lv["successful"] == 6 and lv["failed"] == 2
    assert lv["errors"] == {"TimeoutError": 2} and lv["latency_s"]["count"] == 6


class NoDeleteRedis(FakeRedis):
    def delete(self, *_a):
        raise AssertionError("the benchmark must never delete keys")

    def flushdb(self, *_a):
        raise AssertionError("never flush")

    flushall = flushdb


def test_redis_benchmark_hits_misses_and_never_deletes():
    fake = NoDeleteRedis()
    cache = ClassificationCache("redis://unused", 600, "stress-test", client=fake)
    r = run_redis_benchmark(cache, 30)
    assert r["cache_hits"] == 10 and r["cache_misses"] == 10 and r["read_errors"] == 0
    assert r["hit_rate"] == 0.5 and r["phases"]["set"]["outcomes"] == {"stored": 10}
    assert all(k.startswith("pdfi:cls:stress-test:") for k in fake.store)  # own namespace only
    assert set(fake.ttls.values()) == {600}
    assert r["phases"]["get_hit"]["latency_ms"]["count"] == 10


# ---------------- report ----------------

def _phases(docs, make_client):
    api = FakeAPI(_truths(docs))
    c = make_client(api)
    p1 = run_concurrent(c, Phase("concurrent", "concurrent_c1", 1, docs[0:1]), _monitor())
    p2 = run_concurrent(c, Phase("concurrent", "concurrent_c2", 2, docs[1:3]), _monitor())
    return [p1, p2]


def test_report_metrics_bottlenecks_and_files(docs, make_client, tmp_path):
    phases = _phases(docs, make_client)
    res = {"concurrent_c1": {"system_cpu_pct": {"avg": 50, "peak": 95}, "system_ram_pct": {"avg": 50, "peak": 60}}}
    r = build_report({"scenario": "concurrent", "run_id": "t", "ram_soft_pct": 85}, phases, res, [])
    s = r["phases"][1]["summary"]
    assert s["total_requests"] == 2 and s["successful"] == 2 and s["failure_rate"] == 0.0
    assert s["http_status_codes"] == {"202": 2}
    for k in ("mean", "p50", "p90", "p95", "p99"):
        assert k in s["end_to_end_latency_s"] and k in s["upload_latency_s"]
    assert s["pages"] == 4 and s["pages_per_s"] is not None and s["throughput_docs_per_min"] is not None
    assert s["pipeline"]["llm_calls"] == 6 and s["pipeline"]["cache_hit_rate"] == 0.25
    assert s["pipeline"]["redis_mean_latency_ms"] == 0.5 and s["pipeline"]["llm_mean_latency_s"] == 4.0
    keys = {b["key"] for b in r["bottlenecks"]}
    assert {"llm", "cpu"} <= keys  # classification 3 s of ~4 s, CPU peak 95 %
    assert r["accuracy_overall"]["page_detection_accuracy"] == 1.0
    md = to_markdown(r)
    for section in ("Test configuration", "Phases", "OCR, LLM and Redis", "CPU and RAM", "Accuracy", "Bottlenecks"):
        assert section in md
    paths = write_outputs(tmp_path, r, [{"t": 0, "phase": "x", "system_cpu_pct": 1}])
    assert {p.name for p in paths} == {"results.json", "results.csv", "phases.csv", "resource_samples.csv", "report.md"}
    with pytest.raises(FileExistsError):  # never overwritten
        write_outputs(tmp_path, r, [])
