"""Redis cache benchmark through the production ClassificationCache (retry/timeout behaviour included).

Uses a run-specific tenant, so keys are `pdfi:cls:<stress tenant>:...` and never collide with
production entries. Keys are written with a short TTL and expire by themselves: this benchmark never
deletes keys and never flushes Redis.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from src.cache.redis_cache import CacheStatus, ClassificationCache, build_cache_key
from src.models.classification import LLMClassificationResponse
from tests.stress.stats import rate, summarize

VALUE = LLMClassificationResponse(category="STRUCTURED", confidence=0.9, reason="stress benchmark value")


def bench_keys(tenant: str, n: int, tag: str) -> list[str]:
    return [build_cache_key(f"stress {tag} {i}", context={"element_type": "PARAGRAPH"}, prompt_version="stress",
                            model_id="stress-bench", tenant_id=tenant) for i in range(n)]


def run_redis_benchmark(cache: ClassificationCache, ops: int, *,
                        clock: Callable[[], float] = time.perf_counter) -> dict[str, Any]:
    tenant = cache.tenant_id
    n = max(ops // 3, 1)
    written, absent = bench_keys(tenant, n, "set"), bench_keys(tenant, n, "absent")
    phases: dict[str, Any] = {}

    def run(name: str, keys: list[str], fn: Callable[[str], Any]) -> None:
        lat, statuses = [], Counter()
        t0 = clock()
        for k in keys:
            statuses[str(fn(k))] += 1
            lat.append(cache.last_duration_ms)
        wall = clock() - t0
        phases[name] = {"ops": len(keys), "outcomes": dict(statuses), "latency_ms": summarize(lat),
                        "wall_s": round(wall, 3), "ops_per_s": rate(len(keys), wall)}

    run("set", written, lambda k: "stored" if cache.set(k, VALUE) else "error")
    run("get_hit", written, lambda k: cache.get(k)[1].value)
    run("get_miss", absent, lambda k: cache.get(k)[1].value)
    gets = Counter()
    for p in ("get_hit", "get_miss"):
        gets.update(phases[p]["outcomes"])
    total_gets = sum(gets.values())
    return {
        "tenant": tenant, "ttl_s": cache.ttl, "phases": phases,
        "cache_hits": gets[CacheStatus.HIT.value], "cache_misses": gets[CacheStatus.MISS.value],
        "read_errors": gets[CacheStatus.ERROR.value], "write_errors": phases["set"]["outcomes"].get("error", 0),
        "hit_rate": round(gets[CacheStatus.HIT.value] / total_gets, 4) if total_gets else None,
        "note": "expected hit rate is 0.5 (half the GETs target keys that were never written)",
    }
