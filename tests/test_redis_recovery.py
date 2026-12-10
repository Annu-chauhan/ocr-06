"""In-document Redis recovery (PDFI_REDIS_DOCUMENT_RETRY_SECONDS) and the skipped / error / recovery metrics.
No real Redis: a switchable fake client and a fake monotonic clock."""

from __future__ import annotations

import threading

import pytest
import redis

from src.cache import ClassificationCache
from src.cache.redis_cache import CacheStatus
from src.classification.service import ClassificationService
from src.config.settings import Settings
from src.models.classification import ClassificationResult, LLMClassificationResponse
from src.models.elements import Element, ElementType, ExtractionSource
from tests.test_llm_cache import GOOD, FakeRedis

RESP = LLMClassificationResponse(category="STRUCTURED", confidence=0.9, reason="r")


class SwitchRedis(FakeRedis):
    """Fake Redis that can be switched down/up; counts every call including PING."""

    def __init__(self) -> None:
        super().__init__()
        self.down = False
        self.calls = {"ping": 0, "get": 0, "set": 0}

    def _check(self, op):
        self.calls[op] += 1
        if self.down:
            raise redis.ConnectionError("refused")

    def ping(self):
        self._check("ping")
        return True

    def get(self, k):
        self._check("get")
        return super().get(k)

    def setex(self, k, ttl, v):
        self._check("set")
        return super().setex(k, ttl, v)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture()
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr("src.cache.redis_cache.time.monotonic", c)
    return c


def cache(client, retry=60.0, max_retry=600.0) -> ClassificationCache:
    return ClassificationCache("redis://unused", 60, "t", client=client, document_retry_seconds=retry,
                               document_retry_max_seconds=max_retry)


# ---------------- settings ----------------

def test_defaults_preserve_existing_behaviour():
    s = Settings(_env_file=None)
    assert (s.redis_document_retry_seconds, s.redis_document_retry_max_seconds) == (0.0, 600.0)
    c = ClassificationCache.from_settings(s)
    assert (c.document_retry_seconds, c.document_retry_max_seconds) == (0.0, 600.0)


def test_settings_validation():
    with pytest.raises(ValueError):
        Settings(_env_file=None, redis_document_retry_seconds=-1)
    with pytest.raises(ValueError):
        Settings(_env_file=None, redis_document_retry_max_seconds=0)
    s = Settings(_env_file=None, redis_document_retry_seconds=60, redis_document_retry_max_seconds=300)
    c = ClassificationCache.from_settings(s)
    assert (c.document_retry_seconds, c.document_retry_max_seconds) == (60, 300)


# ---------------- default 0: unchanged ----------------

def test_retry_zero_disables_cache_for_rest_of_document(clock):
    fake = SwitchRedis()
    c = cache(fake, retry=0)
    assert c.begin_document()
    fake.down = True
    assert c.get("k") == (None, CacheStatus.ERROR)
    fake.down = False
    clock.t += 10_000
    assert c.get("k") == (None, CacheStatus.SKIPPED)  # still off: no re-check with the default
    assert fake.calls["ping"] == 1 and fake.calls["get"] == 1
    c.end_document()
    assert c.begin_document() and c.get("k") == (None, CacheStatus.MISS)  # next document starts fresh


# ---------------- recovery ----------------

def test_failure_pauses_then_one_ping_recovers(clock):
    fake = SwitchRedis()
    c = cache(fake, retry=60)
    c.begin_document()
    fake.down = True
    assert c.get("a")[1] == CacheStatus.ERROR
    fake.down = False
    clock.t += 59
    assert c.get("a")[1] == CacheStatus.SKIPPED  # still paused: no Redis call at all
    assert fake.calls["ping"] == 1 and fake.calls["get"] == 1
    clock.t += 2
    assert c.get("a")[1] == CacheStatus.MISS  # pause over: one PING, then the GET
    assert fake.calls["ping"] == 2 and c.document_recoveries == 1
    assert c.set("a", RESP) and c.get("a")[1] == CacheStatus.HIT


def test_failed_rechecks_back_off_exponentially_up_to_the_cap(clock):
    fake = SwitchRedis()
    c = cache(fake, retry=60, max_retry=300)
    c.begin_document()
    fake.down = True
    c.get("a")  # failure -> pause 60
    waits = []
    for _ in range(5):
        start = clock.t
        while c.get("a")[1] == CacheStatus.SKIPPED and fake.calls["ping"] == 1 + len(waits):
            clock.t += 1
        waits.append(clock.t - start)
    assert waits == [60, 120, 240, 300, 300]  # each failed PING doubles the pause, capped at max
    assert fake.calls["get"] == 1  # only the original GET reached Redis; re-checks are single PINGs


def test_startup_check_failure_is_recoverable_when_enabled(clock):
    fake = SwitchRedis()
    fake.down = True
    c = cache(fake, retry=30)
    assert c.begin_document() is True  # cache used once a re-check succeeds
    assert c.get("a")[1] == CacheStatus.SKIPPED
    fake.down = False
    clock.t += 31
    assert c.get("a")[1] == CacheStatus.MISS and c.document_recoveries == 1


def test_recovery_state_resets_between_documents(clock):
    fake = SwitchRedis()
    c = cache(fake, retry=60)
    c.begin_document()
    fake.down = True
    c.get("a")
    c.end_document()
    fake.down = False
    assert c.begin_document() and c.get("a")[1] == CacheStatus.MISS and c.document_recoveries == 0


def test_outside_document_sessions_keep_the_cooldown(clock):
    fake = SwitchRedis()
    c = ClassificationCache("redis://unused", 60, "t", client=fake, outage_cooldown_seconds=30,
                            document_retry_seconds=60)
    fake.down = True
    assert c.get("a")[1] == CacheStatus.ERROR
    fake.down = False
    assert c.get("a")[1] == CacheStatus.SKIPPED
    clock.t += 31
    assert c.get("a")[1] == CacheStatus.MISS and fake.calls["ping"] == 0


def test_only_one_thread_probes_at_a_time(clock):
    entered, release = threading.Event(), threading.Event()

    class SlowPing(SwitchRedis):
        def ping(self):
            self.calls["ping"] += 1
            if self.calls["ping"] > 1:  # the re-check blocks until released
                entered.set()
                release.wait(5)
            return True

    fake = SlowPing()
    c = cache(fake, retry=10)
    c.begin_document()
    fake.down = True
    c.get("a")
    fake.down = False
    clock.t += 11
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("probe", c.get("a")[1]))
    t.start()
    assert entered.wait(5)
    others = [c.get("b")[1] for _ in range(5)]  # while the probe is in flight
    release.set()
    t.join(5)
    assert others == [CacheStatus.SKIPPED] * 5
    assert out["probe"] == CacheStatus.MISS and fake.calls["ping"] == 2 and c.document_recoveries == 1


# ---------------- service metrics ----------------

class AllAmbiguous:
    def classify(self, e):
        from src.models.classification import Category, ClassificationMethod
        return ClassificationResult(element_id=e.element_id, category=Category.AMBIGUOUS, confidence=0.5,
                                    method=ClassificationMethod.RULE, reason="stub")


class StepBackend:
    """Each LLM call advances the fake clock and can flip Redis down/up (simulates an outage mid-document)."""

    model_id = "fake:m@1"

    def __init__(self, clock, fake, plan) -> None:
        self.clock, self.fake, self.plan, self.calls = clock, fake, plan, 0

    def classify(self, content, element_type):
        self.calls += 1
        self.fake.down = self.plan.get(self.calls, self.fake.down)
        self.clock.t += 20
        return GOOD, 1


def _elements(n):
    return [Element(element_id=f"E{i}", document_id="D", page_number=1, element_type=ElementType.PARAGRAPH,
                    content=f"item {i}", source=ExtractionSource.PYMUPDF) for i in range(n)]


def test_service_separates_skipped_errors_and_recoveries(clock):
    fake = SwitchRedis()
    # call 1: Redis goes down before the SET; call 3: Redis is back
    backend = StepBackend(clock, fake, {1: True, 3: False})
    s = Settings(_env_file=None, llm_model="fake", redis_document_retry_seconds=30)
    svc = ClassificationService(s, rules=AllAmbiguous(), backend=backend, cache=ClassificationCache.from_settings(s))
    svc.cache._client = fake
    results, m = svc.classify(_elements(6))
    assert len(results) == 6 and backend.calls == 6
    assert m.cache_write_errors == 1  # the SET that hit the outage
    assert m.cache_recoveries == 1
    assert m.cache_bypassed >= 1 and m.cache_errors == 0
    assert m.cache_misses + m.cache_bypassed == 6
    assert m.cache_write_skipped + m.cache_write_errors + sum(1 for _ in fake.store) == 6


def test_service_default_reports_skips_not_errors(clock):
    fake = SwitchRedis()
    backend = StepBackend(clock, fake, {1: True})
    s = Settings(_env_file=None, llm_model="fake")
    svc = ClassificationService(s, rules=AllAmbiguous(), backend=backend, cache=ClassificationCache.from_settings(s))
    svc.cache._client = fake
    _, m = svc.classify(_elements(4))
    assert (m.cache_write_errors, m.cache_write_skipped, m.cache_bypassed, m.cache_errors) == (1, 3, 3, 0)
    assert m.cache_recoveries == 0
    assert fake.calls["ping"] == 1  # only the startup check; no re-checks with the default
