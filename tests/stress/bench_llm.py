"""Local Ollama benchmark through the production backend class (same prompt, model and timeout).

Sends synthetic, non-sensitive texts only. Does not use or modify the Redis cache.
"""

from __future__ import annotations

import time
import uuid
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from tests.stress.stats import rate, summarize

SAMPLES: list[tuple[str, str]] = [
    ("Ref {n} rev B batch {m}", "PARAGRAPH"),
    ("Invoice Number: INV-{n}-{m}", "PARAGRAPH"),
    ("The supplier shall deliver the goods within {n} days of the purchase order.", "PARAGRAPH"),
    ("Total {n} units  {m}.50  2026-03-{d}", "PARAGRAPH"),
    ("QC {d}/03 ok lot {n}", "PARAGRAPH"),
    ("Section {d}: Scope of services and responsibilities of the parties", "HEADING"),
    ("Item  Qty  Price\nScanning  {n}  {m}.00", "TABLE"),
    ("Payment is due {n} days after the invoice date; late fees may apply.", "PARAGRAPH"),
]


def sample_texts(count: int, nonce: str | None = None) -> list[tuple[str, str]]:
    nonce = nonce or uuid.uuid4().hex[:6]
    out = []
    for i in range(count):
        tpl, et = SAMPLES[i % len(SAMPLES)]
        out.append((tpl.format(n=f"{nonce}{i}", m=100 + i, d=1 + i % 28), et))
    return out


def run_llm_benchmark(backend: Any, requests: int, levels: list[int], *,
                      clock: Callable[[], float] = time.perf_counter,
                      on_level: Callable[[int], None] | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"model_id": getattr(backend, "model_id", None), "requests_per_level": requests, "levels": []}
    for level in levels:
        if on_level:
            on_level(level)
        texts = sample_texts(requests)

        def call(item: tuple[str, str]) -> dict[str, Any]:
            t0 = clock()
            try:
                _, attempts = backend.classify(item[0], item[1])
                return {"ok": True, "s": clock() - t0, "attempts": attempts}
            except Exception as exc:  # noqa: BLE001 - every failure type is counted
                return {"ok": False, "s": clock() - t0, "error": type(exc).__name__, "msg": str(exc)[:200]}

        t0 = clock()
        with ThreadPoolExecutor(max_workers=level, thread_name_prefix="llm-bench") as ex:
            rows = list(ex.map(call, texts))
        wall = clock() - t0
        ok = [r for r in rows if r["ok"]]
        result["levels"].append({
            "concurrency": level, "requests": len(rows), "successful": len(ok), "failed": len(rows) - len(ok),
            "failure_rate": round((len(rows) - len(ok)) / len(rows), 4) if rows else None,
            "errors": dict(Counter(r["error"] for r in rows if not r["ok"])),
            "latency_s": summarize(r["s"] for r in ok),
            "retries": sum(r["attempts"] - 1 for r in ok),
            "wall_s": round(wall, 3), "throughput_rps": rate(len(ok), wall),
        })
    return result
