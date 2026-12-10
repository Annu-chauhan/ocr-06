"""R1-R5: Redis per-document resilience, in-document de-duplication, progress, interrupted jobs,
bounded LLM concurrency. All mocked: no Redis, no Ollama, no PDF processing."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import pytest
import redis
from pydantic import ValidationError

from src.api.jobs import Job, JobManager
from src.cache import ClassificationCache
from src.classification.llm import LLMTimeoutError
from src.classification.service import ClassificationService
from src.config.settings import Settings
from src.ingestion.registry import DocumentRegistry, owner_is_gone
from src.models.classification import Category, ClassificationMethod, LLMClassificationResponse
from src.models.document import DocumentMetadata, ProcessingStatus
from src.models.elements import ElementType
from src.monitoring.metrics import ClassificationProgress
from tests.test_llm_cache import AMBIG, CLEAR, GOOD, FakeBackend, FakeRedis, el


class CountingRedis(FakeRedis):
    """FakeRedis that counts every call and can fail PING / GET / SET on demand. Deleting is an error."""

    def __init__(self, ping_ok=True, get_errors=(), set_errors=()) -> None:
        super().__init__()
        self.ping_ok, self.get_errors, self.set_errors = ping_ok, list(get_errors), list(set_errors)
        self.calls: list[str] = []

    def ping(self):
        self.calls.append("ping")
        if self.ping_ok is True:
            return True
        raise self.ping_ok

    def get(self, k):
        self.calls.append("get")
        if self.get_errors:
            raise self.get_errors.pop(0)
        return super().get(k)

    def setex(self, k, ttl, v):
        self.calls.append("set")
        if self.set_errors:
            raise self.set_errors.pop(0)
        return super().setex(k, ttl, v)

    def delete(self, k):
        raise AssertionError("classification must never delete Redis keys")

    def flushdb(self, *_a):
        raise AssertionError("never flush")

    flushall = flushdb


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, llm_model="fake", llm_confidence_threshold=0.7, **kw)


def _svc(backend, client=None, **kw) -> ClassificationService:
    cache = ClassificationCache("redis://unused", 60, "t1", client=client) if client is not None else None
    return ClassificationService(_settings(**kw), backend=backend, cache=cache)


B = el("Ref 2231 rev B", eid="E2")  # a second, different ambiguous element


# ---------------- R1: Redis resilience ----------------

def test_connect_timeout_is_not_retried():
    fake = CountingRedis(get_errors=[redis.TimeoutError("Timeout connecting to server")])
    cache = ClassificationCache("redis://unused", 60, client=fake)
    assert cache.get("k")[1].value == "error"
    assert fake.calls == ["get"]  # one attempt only


def test_read_timeout_is_still_retried_once():
    fake = CountingRedis(get_errors=[redis.TimeoutError("Timeout reading from 127.0.0.1:6379")])
    cache = ClassificationCache("redis://unused", 60, client=fake)
    assert cache.get("k")[1].value == "miss" and fake.calls == ["get", "get"]


def test_connect_vs_read_timeout_detection():
    assert ClassificationCache.is_connect_timeout(redis.TimeoutError("Timeout connecting to server"))
    assert not ClassificationCache.is_connect_timeout(redis.TimeoutError("Timeout reading from localhost:6379"))
    assert not ClassificationCache.is_connect_timeout(redis.ConnectionError("Timeout connecting"))


def test_failed_startup_check_disables_cache_for_the_document(caplog):
    fake = CountingRedis(ping_ok=redis.TimeoutError("Timeout connecting to server"))
    backend = FakeBackend(GOOD)
    with caplog.at_level(logging.WARNING, logger="src.cache.redis_cache"):
        results, m = _svc(backend, fake).classify([AMBIG, CLEAR, B])
    assert fake.calls == ["ping"]  # one check, then no Redis traffic at all for this document
    assert backend.calls == 2 and all(r.method != ClassificationMethod.FALLBACK for r in results)
    assert (m.cache_skipped, m.cache_errors, m.cache_write_errors, m.cache_misses) == (2, 0, 0, 0)
    assert caplog.text.count("caching disabled for this document") == 1


def test_failure_mid_document_stops_further_redis_attempts():
    fake = CountingRedis(get_errors=[redis.ConnectionError("refused")])
    backend = FakeBackend(GOOD)
    results, m = _svc(backend, fake).classify([AMBIG, B, el("Lot 9 / 44", eid="E3")])
    assert fake.calls == ["ping", "get"]  # no SET for the result, no GET for the next elements
    assert backend.calls == 3 and all(r.method == ClassificationMethod.LLM for r in results)
    # every result kept, none could be cached: 1 genuine GET error, the rest skipped (not counted as errors)
    assert (m.cache_errors, m.cache_bypassed) == (1, 2) and (m.cache_write_errors, m.cache_write_skipped) == (0, 3)


def test_next_document_checks_redis_again_and_reuses_cache():
    fake = CountingRedis(ping_ok=redis.ConnectionError("down"))
    backend = FakeBackend(GOOD)
    svc = _svc(backend, fake)
    svc.classify([AMBIG])                      # Redis down: not cached
    fake.ping_ok = True                        # Redis is back for the next document
    _, m2 = svc.classify([AMBIG])
    _, m3 = svc.classify([el("Batch  7 QC 14/03 ok", eid="E7")])
    assert (m2.cache_misses, m2.llm_calls) == (1, 1)      # stored this time
    assert (m3.cache_hits, m3.llm_calls) == (1, 0)
    assert fake.calls.count("ping") == 3


def test_no_redis_check_when_nothing_is_ambiguous():
    fake = CountingRedis()
    _, m = _svc(FakeBackend(GOOD), fake).classify([CLEAR])
    assert fake.calls == [] and m.llm_calls == 0


def test_cache_session_is_closed_after_a_document():
    fake = CountingRedis(get_errors=[redis.ConnectionError("x")])
    svc = _svc(FakeBackend(GOOD), fake)
    svc.classify([AMBIG])
    assert not svc.cache.disabled_for_document and not svc.cache._in_document


# ---------------- R2: in-document de-duplication ----------------

def test_duplicates_are_classified_once_and_order_is_preserved():
    backend = FakeBackend(GOOD)
    elements = [AMBIG, CLEAR, el("Batch  7 QC 14/03 ok ", eid="E5"), B, el("Batch 7 QC 14/03 ok", eid="E6")]
    results, m = _svc(backend, CountingRedis()).classify(elements)
    assert [r.element_id for r in results] == [e.element_id for e in elements]
    assert backend.calls == 2  # AMBIG (+2 duplicates) and B
    assert m.duplicates_skipped == 2 and m.llm_calls == 2 and m.ambiguous_after_rules == 4
    assert results[2].category == results[4].category == results[0].category == Category.STRUCTURED
    assert results[2].method == ClassificationMethod.LLM
    assert "duplicate of E1" in results[2].reason and "duplicate" not in results[0].reason


def test_deduplication_works_without_redis():
    backend = FakeBackend(GOOD)
    _, m = _svc(backend, client=None).classify([AMBIG, el("Batch 7 QC 14/03 ok", eid="E5")])
    assert backend.calls == 1 and m.duplicates_skipped == 1


def test_same_text_with_different_element_type_is_not_deduplicated():
    backend = FakeBackend(GOOD)
    as_list = el("Batch 7 QC 14/03 ok", ElementType.LIST, eid="L1")  # numeric-heavy list item -> ambiguous
    results, m = _svc(backend, CountingRedis()).classify([AMBIG, as_list])
    assert m.ambiguous_after_rules == 2 and backend.calls == 2 and m.duplicates_skipped == 0
    assert all("duplicate" not in r.reason for r in results)


def test_case_differences_are_not_deduplicated():
    backend = FakeBackend(GOOD)
    _, m = _svc(backend, None).classify([AMBIG, el("BATCH 7 QC 14/03 OK", eid="E5")])
    assert backend.calls == 2 and m.duplicates_skipped == 0  # case can carry meaning (same as the cache)


def test_failed_classification_is_reused_for_duplicates_and_sent_to_review():
    backend = FakeBackend(LLMTimeoutError("slow"))
    results, m = _svc(backend, CountingRedis()).classify([AMBIG, el("Batch 7 QC 14/03 ok", eid="E5")])
    assert backend.calls == 1 and m.llm_failures == 1 and m.duplicates_skipped == 1
    assert all(r.method == ClassificationMethod.FALLBACK and r.needs_review for r in results)
    assert m.sent_to_review == 2


def test_low_confidence_applies_to_duplicates_too():
    low = LLMClassificationResponse(category="UNSTRUCTURED", confidence=0.4, reason="unsure")
    results, m = _svc(FakeBackend(low), None).classify([AMBIG, el("Batch 7 QC 14/03 ok", eid="E5")])
    assert all(r.needs_review for r in results) and m.sent_to_review == 2


# ---------------- R3: progress and metrics ----------------

def test_progress_reports_counts_and_finishes_at_zero_eta(caplog):
    seen: list[ClassificationProgress] = []
    elements = [AMBIG, CLEAR, el("Batch 7 QC 14/03 ok", eid="E5"), B]
    with caplog.at_level(logging.INFO, logger="src.classification.service"):
        _, m = _svc(FakeBackend(GOOD), CountingRedis()).classify(elements, on_progress=seen.append, label="DOC_x")
    final = seen[-1]
    assert final.phase == "done" and final.processed_elements == final.total_elements == 4
    assert (final.rule_based, final.ambiguous, final.unique_ambiguous, final.resolved_unique) == (1, 3, 2, 2)
    assert (final.llm_calls, final.duplicates_skipped, final.failures) == (2, 1, 0)
    assert final.estimated_remaining_seconds == 0.0 and final.cache_enabled is True
    assert "Classification done DOC_x: 4/4 elements" in caplog.text
    assert "Classification latency DOC_x" in caplog.text
    assert m.report()["llm_latency"]["p95_ms"] >= 0


def test_progress_callback_errors_never_break_classification():
    def boom(_p):
        raise RuntimeError("ui gone")
    results, _ = _svc(FakeBackend(GOOD), None).classify([AMBIG], on_progress=boom)
    assert results[0].method == ClassificationMethod.LLM


def test_job_status_keeps_existing_fields_and_adds_progress():
    dumped = Job(job_id="j", document_id="d", filename="f.pdf", reprocess=False).model_dump(mode="json")
    for key in ("job_id", "document_id", "filename", "reprocess", "status", "document_status", "created_at",
                "updated_at", "stages", "error", "result"):
        assert key in dumped
    assert dumped["classification_progress"] is None


def test_job_manager_publishes_classification_progress(tmp_path):
    from src.models.document import ProcessingStatus as PS
    from src.pipeline.orchestrator import DocumentRunResult

    gate = threading.Event()

    class FakePipeline:
        def process_file(self, path, on_stage=None, on_progress=None):
            on_progress(ClassificationProgress(phase="llm", total_elements=10, processed_elements=4))
            gate.wait(5)
            return DocumentRunResult(document_id="DOC_1", filename=path.name, status=PS.COMPLETED)

    mgr = JobManager(lambda _r: FakePipeline(), workers=1)
    job = mgr.submit("DOC_1", "a.pdf", tmp_path / "a.pdf", False)
    deadline = time.time() + 5
    while time.time() < deadline and (mgr.get(job.job_id).classification_progress is None):
        time.sleep(0.01)
    live = mgr.get(job.job_id).classification_progress
    gate.set()
    mgr.shutdown()
    assert live is not None and (live.processed_elements, live.total_elements) == (4, 10)


# ---------------- R4: interrupted jobs ----------------

def _meta(doc_id: str, status: ProcessingStatus, owner: str | None = None) -> DocumentMetadata:
    return DocumentMetadata(document_id=doc_id, filename=f"{doc_id}.pdf", source_path=Path(f"{doc_id}.pdf"),
                            file_size_bytes=1, sha256="0" * 64, status=status, processing_owner=owner)


def test_orphaned_processing_documents_are_marked_interrupted(tmp_path):
    reg = DocumentRegistry(tmp_path / "metadata", tmp_path / "failed")
    reg.metadata_dir.mkdir(parents=True)
    reg.save(_meta("DOC_aaa", ProcessingStatus.PROCESSING))                # no owner recorded
    reg.save(_meta("DOC_bbb", ProcessingStatus.PROCESSING, "api:111"))     # dead API server
    reg.save(_meta("DOC_ccc", ProcessingStatus.PROCESSING, "cli:222"))     # live CLI run
    reg.save(_meta("DOC_fff", ProcessingStatus.PROCESSING, "cli:333"))     # crashed CLI run
    reg.save(_meta("DOC_ggg", ProcessingStatus.PROCESSING, "api:444"))     # live API server
    reg.save(_meta("DOC_ddd", ProcessingStatus.COMPLETED))
    side = reg.metadata_dir / "DOC_aaa_normalized.json"
    side.write_text(json.dumps({"status": "processing"}), encoding="utf-8")  # not a status record
    before = {p.name: p.read_bytes() for p in reg.metadata_dir.iterdir()}
    alive = {222, 444}.__contains__

    marked = reg.mark_interrupted(lambda m: owner_is_gone(m, alive=alive))

    assert marked == ["DOC_aaa", "DOC_bbb", "DOC_fff"]
    for d in marked:
        assert reg.get(d).status == ProcessingStatus.INTERRUPTED and "interrupted" in reg.get(d).error
    assert reg.get("DOC_ccc").status == reg.get("DOC_ggg").status == ProcessingStatus.PROCESSING
    after = {p.name: p.read_bytes() for p in reg.metadata_dir.iterdir()}
    assert set(after) == set(before)                                       # nothing deleted or added
    unchanged = {"DOC_ccc.json", "DOC_ggg.json", "DOC_ddd.json", "DOC_aaa_normalized.json"}
    assert all(after[n] == before[n] for n in unchanged)                   # unrelated files byte-identical
    assert not reg.is_processed("DOC_aaa")  # can be processed again on re-upload


def test_api_startup_marks_orphans_interrupted(settings):
    from src.api.app import create_app

    reg = DocumentRegistry(settings.metadata_dir, settings.failed_dir)
    settings.ensure_dirs()
    reg.save(_meta("DOC_eee", ProcessingStatus.PROCESSING))
    create_app(settings, pipeline_factory=lambda _r: None)
    assert reg.get("DOC_eee").status == ProcessingStatus.INTERRUPTED


# ---------------- R5: bounded concurrency ----------------

class SlowBackend(FakeBackend):
    """Thread-safe backend that records the maximum number of calls in flight."""

    def __init__(self, delay=0.05) -> None:
        super().__init__(GOOD)
        self.delay, self.in_flight, self.max_in_flight = delay, 0, 0
        self._lock = threading.Lock()

    def classify(self, content, element_type):
        with self._lock:
            self.calls += 1
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        time.sleep(self.delay)
        with self._lock:
            self.in_flight -= 1
        cat = "STRUCTURED" if content.endswith("0") else "UNSTRUCTURED"
        return LLMClassificationResponse(category=cat, confidence=0.9, reason=content), 1


def _many(n: int):
    return [el(f"Batch {i} QC 1{i}/0{i % 10}", eid=f"E{i}") for i in range(n)]


def test_default_concurrency_is_one_and_sequential():
    assert Settings(_env_file=None).llm_concurrency == 1
    backend = SlowBackend(delay=0.01)
    _svc(backend, None).classify(_many(5))
    assert backend.max_in_flight == 1


def test_bounded_concurrency_preserves_order_and_counts():
    backend = SlowBackend()
    elements = _many(12) + [el("Batch 0 QC 10/00", eid="DUP")]  # one duplicate of E0
    results, m = _svc(backend, CountingRedis(), llm_concurrency=4).classify(elements)
    assert 1 < backend.max_in_flight <= 4
    assert [r.element_id for r in results] == [e.element_id for e in elements]
    for e, r in zip(elements, results, strict=True):  # each result belongs to its own element
        assert r.reason.startswith(e.content if e.element_id != "DUP" else "Batch 0 QC 10/00")
    assert (m.llm_calls, m.duplicates_skipped, m.cache_misses, m.ambiguous_after_rules) == (12, 1, 12, 13)
    assert len(m.llm_latencies_ms) == 12 and len(m.latencies_ms) == 13


@pytest.mark.parametrize("bad", [0, 9])
def test_concurrency_bounds_are_validated(bad):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_concurrency=bad)
