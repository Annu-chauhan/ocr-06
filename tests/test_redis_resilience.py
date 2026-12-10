"""Fix #4: Redis timeouts, retry, GET/SET error accounting, durations, configuration."""

from __future__ import annotations

import logging

import redis

from src.cache import ClassificationCache
from src.classification.service import ClassificationService
from src.config.settings import Settings
from src.models.classification import ClassificationMethod, LLMClassificationResponse
from tests.test_llm_cache import AMBIG, GOOD, FakeBackend, FakeRedis

RESP = LLMClassificationResponse(category="STRUCTURED", confidence=0.9, reason="r")


class FlakyRedis(FakeRedis):
    """Raises the given errors on the first calls of an operation, then behaves normally."""

    def __init__(self, get_errors=(), set_errors=()) -> None:
        super().__init__()
        self.get_errors, self.set_errors = list(get_errors), list(set_errors)
        self.get_calls = self.set_calls = 0

    def get(self, k):
        self.get_calls += 1
        if self.get_errors:
            raise self.get_errors.pop(0)
        return super().get(k)

    def setex(self, k, ttl, v):
        self.set_calls += 1
        if self.set_errors:
            raise self.set_errors.pop(0)
        return super().setex(k, ttl, v)


def _svc(client) -> ClassificationService:
    s = Settings(_env_file=None, llm_model="fake")
    return ClassificationService(s, backend=FakeBackend(GOOD),
                                 cache=ClassificationCache("redis://unused", 60, "t", client=client))


def test_default_redis_host_is_ipv4_loopback():
    s = Settings(_env_file=None)
    assert s.redis_url.startswith("redis://127.0.0.1:6379")
    assert (s.redis_socket_timeout_seconds, s.redis_connect_timeout_seconds) == (1.0, 1.0)  # unchanged defaults


def test_timeouts_are_configurable():
    s = Settings(_env_file=None, redis_socket_timeout_seconds=2.5, redis_connect_timeout_seconds=0.7)
    kw = ClassificationCache.from_settings(s)._client.connection_pool.connection_kwargs  # no connection opened
    assert (kw["socket_timeout"], kw["socket_connect_timeout"]) == (2.5, 0.7)


def test_get_timeout_is_retried_once_then_succeeds(caplog):
    fake = FlakyRedis(get_errors=[redis.TimeoutError("Timeout reading from socket")])
    cache = ClassificationCache("redis://unused", 60, client=fake)
    cache.set("k", RESP)
    with caplog.at_level(logging.INFO, logger="src.cache.redis_cache"):
        value, status = cache.get("k")
    assert status.value == "hit" and value == RESP and fake.get_calls == 2
    assert cache._available()  # no cool-down after a successful retry
    assert "GET timed out" in caplog.text and "retrying once" in caplog.text
    assert cache.last_duration_ms > 0


def test_repeated_get_timeout_enters_cooldown_and_logs_get(caplog):
    fake = FlakyRedis(get_errors=[redis.TimeoutError("t1"), redis.TimeoutError("t2")])
    cache = ClassificationCache("redis://unused", 60, client=fake)
    with caplog.at_level(logging.WARNING, logger="src.cache.redis_cache"):
        assert cache.get("k")[1].value == "error"
    assert fake.get_calls == 2 and not cache._available()
    assert "Redis GET failed" in caplog.text and "lookups bypass the cache" in caplog.text


def test_connection_error_is_not_retried():
    fake = FlakyRedis(get_errors=[redis.ConnectionError("refused")])
    cache = ClassificationCache("redis://unused", 60, client=fake)
    assert cache.get("k")[1].value == "error" and fake.get_calls == 1


def test_set_failure_keeps_result_and_counts_write_error(caplog):
    fake = FlakyRedis(set_errors=[redis.TimeoutError("w1"), redis.TimeoutError("w2")])
    with caplog.at_level(logging.WARNING, logger="src.cache.redis_cache"):
        results, m = _svc(fake).classify([AMBIG])
    assert results[0].method == ClassificationMethod.LLM and results[0].category.value == "STRUCTURED"  # not discarded
    assert (m.cache_misses, m.cache_errors, m.cache_write_errors, m.llm_calls) == (1, 0, 1, 1)
    assert fake.set_calls == 2  # retried once
    assert "Redis SET failed" in caplog.text and "kept but not cached" in caplog.text


def test_read_and_write_errors_are_counted_separately():
    fake = FlakyRedis(get_errors=[redis.ConnectionError("down")])
    _, m = _svc(fake).classify([AMBIG])
    # GET failed -> cache off for the document -> the SET of the fresh LLM result is skipped (not an error)
    assert (m.cache_errors, m.cache_write_errors, m.cache_write_skipped, m.llm_calls) == (1, 0, 1, 1)


def test_cache_operation_durations_are_reported():
    fake = FlakyRedis()
    svc = _svc(fake)
    _, m1 = svc.classify([AMBIG])   # miss + set
    _, m2 = svc.classify([AMBIG])   # hit
    assert len(m1.cache_latencies_ms) == 2 and len(m2.cache_latencies_ms) == 1
    rep = m1.report()
    assert rep["cache_latency"]["count"] == 2 and rep["cache_write_errors"] == 0
