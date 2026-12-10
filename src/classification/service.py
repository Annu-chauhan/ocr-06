"""Classification orchestration: rules first; only AMBIGUOUS elements go cache -> LLM.

Flow per document (`classify`):
  1. rules for every element (unchanged, deterministic);
  2. ambiguous elements are grouped by their logical cache key (normalized content + element type +
     prompt version + model + inference-parameter fingerprint + tenant). Each unique key is resolved ONCE
     (Redis get -> (hit) reuse | (miss) LLM -> validate -> Redis set); repeated elements reuse that
     result, whether or not Redis is available. Same key => same deterministic answer, so this
     does not change classification results;
  3. results are assembled in the original element order.

Unique keys are resolved with up to `llm_concurrency` calls in flight (default 1 = sequential).
Workers only return an immutable outcome; every counter is updated by the calling thread.
LLM failure or low LLM confidence => needs_review (never silently dropped).
PDFI_LLM_MAX_CALLS_PER_DOCUMENT (0 = unlimited) caps LLM calls per document; keys beyond it go to review.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from src.cache.redis_cache import CacheStatus, ClassificationCache, build_cache_key
from src.classification.llm import ClassifierBackend, LLMBudgetExhaustedError, LLMError
from src.classification.prompts import PROMPT_VERSION
from src.classification.rules import RuleBasedClassifier
from src.config.settings import Settings
from src.models.classification import (
    Category,
    ClassificationMethod,
    ClassificationResult,
    LLMClassificationResponse,
)
from src.models.elements import Element
from src.monitoring.metrics import ClassificationMetrics, ClassificationProgress

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[ClassificationProgress], None]
INVALID_CACHE_NOTE = " [cache entry invalid: ignored and left unchanged]"


@dataclass(frozen=True)
class _Outcome:
    """Result of resolving one unique ambiguous key. Built in a worker, aggregated by the caller."""

    response: LLMClassificationResponse | None = None
    method: ClassificationMethod | None = None  # LLM or CACHE when a response exists
    error: LLMError | None = None
    cache_status: CacheStatus | None = None  # GET outcome; None when the cache was not consulted
    cache_get_ms: float = 0.0
    cache_set_ms: float = 0.0
    cache_stored: bool | None = None  # None when no SET was attempted
    cache_write_skipped: bool = False  # SET not attempted: cache unavailable (paused/disabled)
    llm_called: bool = False
    input_truncated: bool = False  # element text longer than the backend's input limit (cut before sending)
    llm_ms: float = 0.0
    attempts: int = 0
    seconds: float = 0.0


class _CallBudget:
    """Per-document cap on LLM calls (limit 0 = unlimited). Thread-safe: workers take slots."""

    def __init__(self, limit: int) -> None:
        self.limit, self.used, self._lock = limit, 0, threading.Lock()

    def take(self) -> bool:
        with self._lock:
            if self.limit and self.used >= self.limit:
                return False
            self.used += 1
            return True


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


class _Progress:
    """Element-level progress for one `classify` call; lives in the calling thread only."""

    def __init__(self, label: str, total: int, log_every_s: float, callback_every_s: float,
                 callback: ProgressCallback | None) -> None:
        self.label, self.callback, self.log_every_s, self.callback_every_s = label, callback, log_every_s, callback_every_s
        self.started = time.perf_counter()
        self.state = ClassificationProgress(total_elements=total)
        self._resolve_started: float | None = None
        self._last_log = self._last_cb = float("-inf")

    def start_resolution(self, unique: int, cache_enabled: bool | None) -> None:
        self._resolve_started = time.perf_counter()
        self.state.unique_ambiguous = unique
        self.state.cache_enabled = cache_enabled
        self.state.phase = "llm" if unique else "done"

    def update(self, m: ClassificationMetrics, processed: int, resolved: int, *, final: bool = False) -> None:
        now = time.perf_counter()
        st = self.state
        st.processed_elements = processed
        st.resolved_unique = resolved
        st.rule_based, st.ambiguous = m.rule_based, m.ambiguous_after_rules
        st.llm_calls, st.cache_hits = m.llm_calls, m.cache_hits
        st.duplicates_skipped, st.failures = m.duplicates_skipped, m.llm_failures
        st.elapsed_seconds = round(now - self.started, 1)
        remaining = st.unique_ambiguous - resolved
        if final or remaining <= 0:
            st.estimated_remaining_seconds = 0.0
        elif resolved and self._resolve_started is not None:
            st.estimated_remaining_seconds = round((now - self._resolve_started) / resolved * remaining, 1)
        else:
            st.estimated_remaining_seconds = None
        if final:
            st.phase = "done"
        if self.callback and (final or now - self._last_cb >= self.callback_every_s):
            self._last_cb = now
            try:
                self.callback(st.model_copy())
            except Exception:  # progress reporting must never break classification
                logger.exception("Classification progress callback failed")
        if final or now - self._last_log >= self.log_every_s:
            self._last_log = now
            logger.info(
                "Classification %s %s: %d/%d elements | rules %d, ambiguous %d (unique %d, resolved %d) | "
                "LLM calls %d, cache hits %d, duplicates skipped %d, failures %d | elapsed %s, ETA %s",
                "done" if final else "progress", self.label, st.processed_elements, st.total_elements,
                st.rule_based, st.ambiguous, st.unique_ambiguous, st.resolved_unique, st.llm_calls,
                st.cache_hits, st.duplicates_skipped, st.failures, _fmt_duration(st.elapsed_seconds),
                _fmt_duration(st.estimated_remaining_seconds),
            )


class ClassificationService:
    def __init__(
        self,
        settings: Settings,
        rules: RuleBasedClassifier | None = None,
        backend: ClassifierBackend | None = None,
        cache: ClassificationCache | None = None,
    ) -> None:
        self.settings = settings
        self.rules = rules or RuleBasedClassifier(settings.rule_confidence_threshold)
        self.backend = backend
        self.cache = cache

    def _from_llm(
        self, element_id: str, resp: LLMClassificationResponse, method: ClassificationMethod, started: float
    ) -> ClassificationResult:
        low = resp.confidence < self.settings.llm_confidence_threshold
        return ClassificationResult(
            element_id=element_id,
            category=Category(resp.category),
            confidence=resp.confidence,
            method=method,
            reason=resp.reason + (" [below LLM confidence threshold]" if low else ""),
            needs_review=low,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def _key(self, e: Element, model_id: str) -> str:
        """The logical cache key; also the in-document de-duplication key."""
        return build_cache_key(
            e.content,
            context={"task": "structured_vs_unstructured", "element_type": e.element_type.value},
            prompt_version=PROMPT_VERSION,
            model_id=model_id,
            tenant_id=self.settings.tenant_id,
            inference=getattr(self.backend, "inference_fingerprint", ""),
        )

    def _resolve(self, key: str, e: Element, use_cache: bool, budget: _CallBudget | None = None) -> _Outcome:
        """Cache -> LLM -> cache for one unique key. Runs in a worker thread when concurrency > 1:
        it must not touch shared counters (it returns everything in the outcome)."""
        assert self.backend is not None
        start = time.perf_counter()
        cache = self.cache if use_cache else None
        status, get_ms = None, 0.0
        if cache is not None:
            cached, status = cache.get(key)
            get_ms = cache.last_duration_ms
            if status == CacheStatus.HIT and cached is not None:
                return _Outcome(response=cached, method=ClassificationMethod.CACHE, cache_status=status,
                                cache_get_ms=get_ms, seconds=time.perf_counter() - start)
        if budget is not None and not budget.take():
            return _Outcome(error=LLMBudgetExhaustedError(
                f"PDFI_LLM_MAX_CALLS_PER_DOCUMENT={budget.limit} reached"), cache_status=status,
                cache_get_ms=get_ms, seconds=time.perf_counter() - start)
        limit = getattr(self.backend, "max_input_chars", None)
        truncated = limit is not None and len(e.content) > limit
        llm_start = time.perf_counter()
        try:
            resp, attempts = self.backend.classify(e.content, e.element_type.value)
        except LLMError as exc:
            return _Outcome(error=exc, cache_status=status, cache_get_ms=get_ms, llm_called=True,
                            input_truncated=truncated, seconds=time.perf_counter() - start)
        llm_ms = (time.perf_counter() - llm_start) * 1000
        stored, set_ms, write_skipped = None, 0.0, False
        if cache is not None and status != CacheStatus.INVALID:  # validated responses only; never overwrite an invalid entry
            stored = cache.set(key, resp)
            set_ms = cache.last_duration_ms
            write_skipped = not stored and cache.last_set_skipped
        return _Outcome(response=resp, method=ClassificationMethod.LLM, cache_status=status, cache_get_ms=get_ms,
                        cache_set_ms=set_ms, cache_stored=stored, cache_write_skipped=write_skipped,
                        llm_called=True, llm_ms=llm_ms,
                        input_truncated=truncated,
                        attempts=attempts, seconds=time.perf_counter() - start)

    def _record(self, o: _Outcome, e: Element, m: ClassificationMetrics, cache_configured: bool,
                use_cache: bool) -> None:
        """Aggregate one outcome into the metrics (calling thread only)."""
        if cache_configured and not use_cache:
            m.cache_skipped += 1
        if o.cache_status == CacheStatus.SKIPPED:
            m.cache_bypassed += 1
        elif o.cache_status is not None:
            if o.cache_status != CacheStatus.ERROR or o.cache_get_ms:
                m.cache_latencies_ms.append(o.cache_get_ms)
            if o.cache_status == CacheStatus.HIT:
                m.cache_hits += 1
            elif o.cache_status == CacheStatus.MISS:
                m.cache_misses += 1
            elif o.cache_status == CacheStatus.ERROR:
                m.cache_errors += 1
            elif o.cache_status == CacheStatus.INVALID:
                m.cache_invalid += 1
        if isinstance(o.error, LLMBudgetExhaustedError):
            m.llm_budget_skipped += 1
        if o.input_truncated:
            m.llm_input_truncated += 1
        if o.llm_called:
            m.llm_calls += 1
            if o.error is not None:
                m.llm_failures += 1
                logger.warning("LLM classification failed for %s: [%s] %s", e.element_id, o.error.code, o.error)
            else:
                m.llm_retries += o.attempts - 1
                m.llm_latencies_ms.append(o.llm_ms)
        if o.cache_set_ms:
            m.cache_latencies_ms.append(o.cache_set_ms)
        if o.cache_write_skipped:
            m.cache_write_skipped += 1
        elif o.cache_stored:
            m.cache_writes += 1
        elif o.cache_stored is False:  # never discarded: the result is still used, it just isn't cached
            m.cache_write_errors += 1
            logger.info("Cache write skipped for %s: classification kept, not cached", e.element_id)

    def _result_for(self, o: _Outcome, e: Element, rule_result: ClassificationResult, started: float,
                    duplicate_of: str | None) -> ClassificationResult:
        note = f" [in-document duplicate of {duplicate_of}: result reused]" if duplicate_of else ""
        if o.cache_status == CacheStatus.INVALID:
            note = INVALID_CACHE_NOTE + note
        if o.response is not None and o.method is not None:
            r = self._from_llm(e.element_id, o.response, o.method, started)
            return r.model_copy(update={"reason": r.reason + note}) if note else r
        err = o.error
        return rule_result.model_copy(update={
            "method": ClassificationMethod.FALLBACK, "needs_review": True,
            "reason": f"{rule_result.reason} | LLM failed: {err.code}: {err}{note}" if err is not None
                      else f"{rule_result.reason} | LLM failed{note}",
            "latency_ms": (time.perf_counter() - started) * 1000,
        })

    def classify(
        self, elements: list[Element], on_progress: ProgressCallback | None = None, label: str | None = None,
    ) -> tuple[list[ClassificationResult], ClassificationMetrics]:
        m = ClassificationMetrics()
        label = label or (elements[0].document_id if elements else "")
        progress = _Progress(label, len(elements), self.settings.classification_progress_log_seconds,
                             self.settings.classification_progress_callback_seconds, on_progress)
        results: list[ClassificationResult | None] = [None] * len(elements)
        rule_results: list[ClassificationResult] = []
        ambiguous: list[int] = []
        unreliable: list[int] = []  # unreliable OCR: always reviewed, never sent to the LLM when skip is on
        skipped: set[int] = set()
        skip_llm = self.settings.ocr_unreliable_skip_llm

        # 1) rules, in order
        for i, e in enumerate(elements):
            started = time.perf_counter()
            m.total_elements += 1
            r = self.rules.classify(e)
            r.latency_ms = (time.perf_counter() - started) * 1000
            rule_results.append(r)
            if e.attributes.get("ocr_unreliable"):
                m.ocr_unreliable += 1
                unreliable.append(i)
            if r.category != Category.AMBIGUOUS:
                m.rule_based += 1
                results[i] = r
            else:
                m.ambiguous_after_rules += 1
                if e.attributes.get("ocr_unreliable") and skip_llm:
                    m.llm_skipped_unreliable_ocr += 1
                    skipped.add(i)
                    results[i] = r.model_copy(update={"method": ClassificationMethod.FALLBACK})
                else:
                    ambiguous.append(i)

        if self.backend is None:  # LLM disabled: ambiguous -> review
            for i in ambiguous:
                results[i] = rule_results[i].model_copy(update={
                    "method": ClassificationMethod.FALLBACK, "needs_review": True,
                    "reason": rule_results[i].reason + " | LLM disabled",
                })
            progress.start_resolution(0, None)
            return self._finish(results, m, progress, elements, unreliable, skipped)

        # 2) group ambiguous elements by logical key (first occurrence order preserved)
        groups: dict[str, list[int]] = {}
        if ambiguous:
            model_id = self.backend.model_id  # resolved once, before any worker starts
            for i in ambiguous:
                groups.setdefault(self._key(elements[i], model_id), []).append(i)

        cache_configured = self.cache is not None
        use_cache = False
        if cache_configured and groups:  # one connectivity check per document, only if needed
            use_cache = self.cache.begin_document()
        progress.start_resolution(len(groups), use_cache if cache_configured else None)
        progress.update(m, processed=m.rule_based + len(skipped), resolved=0)

        processed, resolved = m.rule_based + len(skipped), 0
        budget = _CallBudget(self.settings.llm_max_calls_per_document)
        try:
            def apply(key: str, o: _Outcome) -> None:
                nonlocal processed, resolved
                idxs = groups[key]
                first = elements[idxs[0]]
                self._record(o, first, m, cache_configured, use_cache)
                done = time.perf_counter()
                for n, i in enumerate(idxs):
                    dup_of = first.element_id if n else None
                    r = self._result_for(o, elements[i], rule_results[i], done, dup_of)
                    r.latency_ms = (rule_results[i].latency_ms + o.seconds * 1000) if n == 0 else r.latency_ms
                    results[i] = r
                m.duplicates_skipped += len(idxs) - 1
                processed += len(idxs)
                resolved += 1
                progress.update(m, processed=processed, resolved=resolved)

            workers = max(1, int(self.settings.llm_concurrency))
            if workers == 1 or len(groups) <= 1:
                for key, idxs in groups.items():
                    apply(key, self._resolve(key, elements[idxs[0]], use_cache, budget))
            else:
                pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="llm")
                try:
                    futures = {pool.submit(self._resolve, key, elements[idxs[0]], use_cache, budget): key
                               for key, idxs in groups.items()}
                    for fut in as_completed(futures):
                        apply(futures[fut], fut.result())
                finally:
                    pool.shutdown(wait=True, cancel_futures=True)
        finally:
            if cache_configured and groups:
                m.cache_recoveries += self.cache.document_recoveries
                self.cache.end_document()
        return self._finish(results, m, progress, elements, unreliable, skipped)

    def _mark_unreliable(self, r: ClassificationResult, e: Element, llm_skipped: bool) -> ClassificationResult:
        conf = f"{e.confidence:.2f}" if e.confidence is not None else "n/a"
        note = (f" | unreliable OCR (confidence {conf} < {self.settings.ocr_unreliable_element_confidence:.2f})"
                + (": LLM skipped" if llm_skipped else ""))
        return r.model_copy(update={"needs_review": True, "reason": r.reason + note})

    def _finish(self, results: list[ClassificationResult | None], m: ClassificationMetrics,
                progress: _Progress, elements: list[Element], unreliable: list[int],
                skipped: set[int]) -> tuple[list[ClassificationResult], ClassificationMetrics]:
        for i in unreliable:  # never silently trusted: always routed to review
            results[i] = self._mark_unreliable(results[i], elements[i], i in skipped)
        final: list[ClassificationResult] = []
        for r in results:
            assert r is not None
            m.latencies_ms.append(r.latency_ms)
            if r.needs_review:
                m.sent_to_review += 1
            final.append(r)
        progress.update(m, processed=len(final), resolved=progress.state.unique_ambiguous, final=True)
        if m.llm_latencies_ms:
            rep = m.report()["llm_latency"]
            logger.info("Classification latency %s: LLM p50 %.0f ms, p95 %.0f ms, max %.0f ms over %d calls; "
                        "element mean %.1f ms", progress.label, rep["p50_ms"], rep["p95_ms"], rep["max_ms"],
                        rep["count"], sum(m.latencies_ms) / len(m.latencies_ms))
        return final, m


def build_classification_service(settings: Settings) -> ClassificationService:
    """Wire real backends from settings; missing/unreachable services degrade gracefully.
    Redis connectivity is checked once per document (in `classify`), not here."""
    from src.classification.llm import create_llm_backend

    backend = create_llm_backend(settings)

    cache = None
    if settings.cache_enabled and backend is not None:
        cache = ClassificationCache.from_settings(settings)
    return ClassificationService(settings, backend=backend, cache=cache)
