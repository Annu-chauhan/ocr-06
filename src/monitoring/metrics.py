"""Processing metrics: counters, stage timings, classification/cache statistics."""

from __future__ import annotations

import statistics
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from pydantic import BaseModel, Field


class ClassificationMetrics(BaseModel):
    total_elements: int = 0
    rule_based: int = 0
    ambiguous_after_rules: int = 0
    llm_calls: int = 0
    llm_failures: int = 0
    llm_retries: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_errors: int = 0  # read (GET) attempts that failed (genuine Redis errors only)
    cache_write_errors: int = 0  # write attempts that failed (result still used, just not cached)
    cache_writes: int = 0  # results successfully written to Redis
    cache_bypassed: int = 0  # lookups not attempted: cache unavailable (disabled, paused or cooling down)
    cache_write_skipped: int = 0  # writes not attempted for the same reason (result still used)
    cache_recoveries: int = 0  # in-document re-checks that found Redis reachable again
    cache_skipped: int = 0  # lookups not attempted: Redis failed the per-document startup check
    cache_invalid: int = 0  # entries that failed schema validation: ignored, never deleted or overwritten
    duplicates_skipped: int = 0  # ambiguous elements that reused the result of an identical earlier element
    ocr_unreliable: int = 0  # elements below PDFI_OCR_UNRELIABLE_ELEMENT_CONFIDENCE (always sent to review)
    llm_skipped_unreliable_ocr: int = 0  # ambiguous unreliable-OCR elements not sent to the LLM
    llm_input_truncated: int = 0  # LLM calls whose element text exceeded the input limit and was cut
    llm_budget_skipped: int = 0  # unique ambiguous keys not sent: PDFI_LLM_MAX_CALLS_PER_DOCUMENT reached
    sent_to_review: int = 0
    latencies_ms: list[float] = Field(default_factory=list, exclude=True)
    llm_latencies_ms: list[float] = Field(default_factory=list, exclude=True)
    cache_latencies_ms: list[float] = Field(default_factory=list, exclude=True)  # per Redis GET/SET

    @property
    def cache_hit_rate(self) -> float:
        lookups = self.cache_hits + self.cache_misses
        return self.cache_hits / lookups if lookups else 0.0

    @property
    def llm_call_reduction(self) -> float:
        """Share of elements that did NOT need an LLM call (vs. calling the LLM for every element)."""
        return 1 - self.llm_calls / self.total_elements if self.total_elements else 0.0

    def merge(self, other: ClassificationMetrics) -> None:
        for name in type(self).model_fields:
            mine, theirs = getattr(self, name), getattr(other, name)
            setattr(self, name, mine + theirs)

    # Compatibility default only: production passes settings.llm_cost_per_call (PDFI_LLM_COST_PER_CALL). Keep in sync with src/config/settings.py.
    def report(self, cost_per_call: float = 0.0) -> dict[str, Any]:
        def _stats(values: list[float]) -> dict[str, float]:
            if not values:
                return {"count": 0}
            ordered = sorted(values)
            return {
                "count": len(values),
                "mean_ms": round(statistics.fmean(values), 2),
                "p50_ms": round(statistics.median(values), 2),
                "p95_ms": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 2),
                "max_ms": round(max(values), 2),
            }

        return {
            **self.model_dump(),
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "llm_call_reduction": round(self.llm_call_reduction, 4),
            "estimated_llm_cost": round(self.llm_calls * cost_per_call, 6),
            "classification_latency": _stats(self.latencies_ms),
            "llm_latency": _stats(self.llm_latencies_ms),
            "cache_latency": _stats(self.cache_latencies_ms),
        }


class ClassificationProgress(BaseModel):
    """Live, element-level progress of the classification stage (additive job-status field)."""

    phase: str = "rules"  # rules | llm | done
    total_elements: int = 0
    processed_elements: int = 0
    rule_based: int = 0
    ambiguous: int = 0
    unique_ambiguous: int = 0  # ambiguous elements after in-document de-duplication
    resolved_unique: int = 0
    llm_calls: int = 0
    cache_hits: int = 0
    duplicates_skipped: int = 0
    failures: int = 0
    cache_enabled: bool | None = None  # None = no cache configured / not needed
    elapsed_seconds: float = 0.0
    estimated_remaining_seconds: float | None = None  # None until the first ambiguous element is resolved


class StageTimer:
    """Accumulates wall-clock time per named stage."""

    def __init__(self) -> None:
        self.timings: dict[str, float] = defaultdict(float)

    @contextmanager
    def time(self, stage: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.timings[stage] += time.perf_counter() - start

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in self.timings.items()}


class RunMetrics(BaseModel):
    """Aggregate over a pipeline run (many documents)."""

    documents_found: int = 0
    documents_completed: int = 0
    documents_with_review: int = 0
    documents_failed: int = 0
    documents_duplicate: int = 0
    pages_by_type: dict[str, int] = Field(default_factory=dict)
    classification: ClassificationMetrics = Field(default_factory=ClassificationMetrics)
    failed_documents: list[dict[str, str]] = Field(default_factory=list)
    total_seconds: float = 0.0
