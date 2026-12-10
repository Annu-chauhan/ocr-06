from __future__ import annotations

import socket
import threading

import pytest
import redis

from src.cache import CacheStatus, ClassificationCache, build_cache_key
from src.classification.llm import (
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    OllamaBackend,
    parse_llm_json,
)
from src.classification.service import ClassificationService
from src.config.settings import Settings
from src.models.classification import Category, ClassificationMethod, LLMClassificationResponse
from src.models.elements import Element, ElementType, ExtractionSource

# ---------------- fakes ----------------


class FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int] = {}

    def ping(self) -> bool:
        return True

    def get(self, k: str) -> str | None:
        return self.store.get(k)

    def setex(self, k: str, ttl: int, v: str) -> None:
        self.store[k], self.ttls[k] = v, ttl

    def delete(self, k: str) -> None:
        self.store.pop(k, None)


class DownRedis(FakeRedis):
    def get(self, k):
        raise redis.ConnectionError("down")

    def setex(self, k, ttl, v):
        raise redis.ConnectionError("down")


class FakeBackend:
    def __init__(self, response: LLMClassificationResponse | Exception, model_id: str = "fake:m@1") -> None:
        self.response = response
        self.calls = 0
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    def classify(self, content: str, element_type: str):
        self.calls += 1
        if isinstance(self.response, Exception):
            raise self.response
        return self.response, 1


GOOD = LLMClassificationResponse(category="STRUCTURED", confidence=0.9, reason="reference code")


def el(content: str, etype: ElementType = ElementType.PARAGRAPH, eid: str = "E1") -> Element:
    return Element(element_id=eid, document_id="D", page_number=1, element_type=etype,
                   content=content, source=ExtractionSource.PYMUPDF)


CLEAR = el("Payment must be completed within 30 days of the invoice date. Late payments may incur interest.", eid="E0")
AMBIG = el("Batch 7 QC 14/03 ok")


@pytest.fixture()
def s() -> Settings:
    return Settings(_env_file=None, llm_model="fake", llm_confidence_threshold=0.7)


def _svc(s, backend, client=None):
    cache = ClassificationCache("redis://unused", 60, "t1", client=client) if client is not None else None
    return ClassificationService(s, backend=backend, cache=cache)


# ---------------- service flow ----------------

def test_only_ambiguous_elements_reach_llm(s):
    backend = FakeBackend(GOOD)
    results, m = _svc(s, backend, FakeRedis()).classify([CLEAR, AMBIG])
    assert backend.calls == 1
    assert results[0].method == ClassificationMethod.RULE
    assert results[1].method == ClassificationMethod.LLM and results[1].category == Category.STRUCTURED
    assert (m.total_elements, m.rule_based, m.llm_calls, m.cache_misses) == (2, 1, 1, 1)
    assert m.llm_call_reduction == 0.5


def test_cache_hit_avoids_second_llm_call(s):
    backend, fake = FakeBackend(GOOD), FakeRedis()
    svc = _svc(s, backend, fake)
    svc.classify([AMBIG])
    results, m = svc.classify([el("Batch  7 QC 14/03 ok ", eid="E9")])  # whitespace-normalized identical
    assert backend.calls == 1
    assert results[0].method == ClassificationMethod.CACHE
    assert (m.cache_hits, m.cache_misses, m.llm_calls) == (1, 0, 0)
    assert m.cache_hit_rate == 1.0
    assert list(fake.ttls.values()) == [60]


def test_failed_llm_not_cached_and_sent_to_review(s):
    fake = FakeRedis()
    results, m = _svc(s, FakeBackend(LLMResponseError("bad json")), fake).classify([AMBIG])
    assert fake.store == {}
    r = results[0]
    assert r.category == Category.AMBIGUOUS and r.needs_review and r.method == ClassificationMethod.FALLBACK
    assert m.llm_failures == 1 and m.sent_to_review == 1


def test_low_llm_confidence_goes_to_review(s):
    low = LLMClassificationResponse(category="UNSTRUCTURED", confidence=0.4, reason="unsure")
    r = _svc(s, FakeBackend(low), FakeRedis()).classify([AMBIG])[0][0]
    assert r.needs_review and r.category == Category.UNSTRUCTURED


def test_redis_down_falls_back_to_llm(s):
    backend = FakeBackend(GOOD)
    results, m = _svc(s, backend, DownRedis()).classify([AMBIG, el("Ref 2231 rev B", eid="E2")])
    assert backend.calls == 2
    assert all(r.method == ClassificationMethod.LLM for r in results)
    assert (m.cache_errors, m.cache_bypassed) == (1, 1)  # first error, then skipped for the rest of the document


def test_llm_disabled_routes_ambiguous_to_review(s):
    results, m = ClassificationService(s, backend=None).classify([CLEAR, AMBIG])
    assert results[1].needs_review and results[1].category == Category.AMBIGUOUS
    assert m.llm_calls == 0


# ---------------- cache key ----------------

def test_cache_key_depends_on_all_scope_fields():
    base = dict(context={"element_type": "PARAGRAPH"}, prompt_version="v1", model_id="m@1", tenant_id="t")
    k = build_cache_key("Ref  2231", **base)
    assert k == build_cache_key(" Ref 2231 ", **base)
    for change in ({"prompt_version": "v2"}, {"model_id": "m@2"}, {"tenant_id": "u"},
                   {"context": {"element_type": "LIST"}}):
        assert build_cache_key("Ref 2231", **{**base, **change}) != k
    assert build_cache_key("ref 2231", **base) != k


def test_corrupt_cache_entry_is_invalid_and_kept():
    fake = FakeRedis()
    fake.store["k"] = '{"category": "MAYBE"}'
    cache = ClassificationCache("redis://unused", 60, client=fake)
    assert cache.get("k") == (None, CacheStatus.INVALID)
    assert fake.store["k"] == '{"category": "MAYBE"}'  # never deleted, never rewritten


# ---------------- LLM response parsing / transport ----------------

@pytest.mark.parametrize("raw", ["not json", '{"category": "OTHER", "confidence": 0.5, "reason": "x"}',
                                 '{"category": "STRUCTURED", "confidence": 1.7, "reason": "x"}',
                                 '{"category": "STRUCTURED", "confidence": 0.5}'])
def test_invalid_llm_json_rejected(raw):
    with pytest.raises(LLMResponseError):
        parse_llm_json(raw)


def test_llm_category_case_normalized():
    assert parse_llm_json('{"category": "structured", "confidence": 0.8, "reason": "x"}').category == "STRUCTURED"


def test_ollama_timeout_is_retried_then_raised():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)
    conns: list[socket.socket] = []
    stop = threading.Event()

    def accept() -> None:
        srv.settimeout(0.2)
        while not stop.is_set():
            try:
                conns.append(srv.accept()[0])  # accept but never respond
            except OSError:
                pass

    t = threading.Thread(target=accept, daemon=True)
    t.start()
    port = srv.getsockname()[1]
    s = Settings(_env_file=None, llm_model="x", ollama_base_url=f"http://127.0.0.1:{port}",
                 llm_timeout_seconds=0.3, llm_max_retries=1)
    try:
        with pytest.raises(LLMTimeoutError):
            OllamaBackend(s).classify("text", "PARAGRAPH")
        assert len(conns) == 2  # 1 try + 1 retry
    finally:
        stop.set()
        t.join()
        for c in conns:
            c.close()
        srv.close()


def test_ollama_unreachable():
    s = Settings(_env_file=None, llm_model="x", ollama_base_url="http://127.0.0.1:9", llm_max_retries=0)
    with pytest.raises(LLMUnavailableError):
        OllamaBackend(s).classify("text", "PARAGRAPH")


# ---------------- live services (skipped when not running) ----------------

def _live_settings() -> Settings:
    return Settings(_env_file=None, llm_model="qwen2.5:3b")


def test_default_ollama_url_avoids_ipv6_localhost_delay():
    assert "localhost" not in Settings(_env_file=None).ollama_base_url


def _ollama_ready() -> bool:
    try:
        return OllamaBackend(_live_settings()).is_available()
    except Exception:
        return False


def _redis_ready() -> bool:
    return ClassificationCache(_live_settings().redis_url, 10).ping()


@pytest.mark.ollama
@pytest.mark.skipif(not _ollama_ready(), reason="Ollama not running")
def test_live_ollama_returns_valid_json():
    backend = OllamaBackend(_live_settings())
    resp, attempts = backend.classify("Invoice No: 4471 | Qty: 12 | Unit: 3.50", "PARAGRAPH")
    assert resp.category in ("STRUCTURED", "UNSTRUCTURED") and 0 <= resp.confidence <= 1
    assert backend.model_id.startswith("ollama:qwen2.5:3b@")


@pytest.mark.redis
@pytest.mark.skipif(not _redis_ready(), reason="Redis not running")
def test_live_redis_roundtrip():
    cache = ClassificationCache(_live_settings().redis_url, 30, "pytest")
    key = build_cache_key("live-test", context={}, prompt_version="t", model_id="t", tenant_id="pytest")
    assert cache.set(key, GOOD)
    assert cache.get(key) == (GOOD, CacheStatus.HIT)
    cache._client.delete(key)
