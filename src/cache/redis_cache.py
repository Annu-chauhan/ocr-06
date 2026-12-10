"""Redis cache-aside store for validated LLM classification results.

Key = SHA-256 over (normalized content, classification context, prompt version, model id, tenant).
Only validated responses are stored. Redis failures degrade gracefully (treated as a miss).

Resilience rules:
- A *connection* failure (refused, or "Timeout connecting") is never retried. Retrying an
  unreachable server only doubles the wait (each attempt costs the full connect timeout).
- A *read* timeout on an established connection is retried once.
- Per document (`begin_document`): one PING decides whether the cache is used at all; any
  failure during the document disables the cache for the rest of that document, so an outage
  costs at most one timeout per document instead of one per cool-down window.
- Optional in-document recovery (PDFI_REDIS_DOCUMENT_RETRY_SECONDS > 0; default 0 = off): a failure (or a
  failed startup check) pauses the cache for that long; the next operation after the pause sends ONE PING
  (bounded by the connect timeout). Success resumes caching; failure doubles the pause, up to
  PDFI_REDIS_DOCUMENT_RETRY_MAX_SECONDS. Only one thread probes at a time; others skip the cache meanwhile.
- Operations skipped while the cache is unavailable are reported as SKIPPED (not as errors).
- Outside a document session a failure starts a cool-down (legacy behaviour for direct use).
- An entry that fails schema validation is INVALID: it is ignored (the element is classified
  normally) and never deleted or overwritten, so existing cache data is preserved.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import unicodedata
from enum import StrEnum
from typing import Any

import redis
from pydantic import ValidationError

from src.config.settings import setting_default

from src.models.classification import LLMClassificationResponse
from src.monitoring.redact import safe_errors

logger = logging.getLogger(__name__)

KEY_PREFIX = "pdfi:cls"


class CacheStatus(StrEnum):
    HIT = "hit"
    MISS = "miss"
    ERROR = "error"
    INVALID = "invalid"  # entry exists but fails schema validation: ignored, left untouched
    DISABLED = "disabled"
    SKIPPED = "skipped"  # not attempted: cache unavailable (disabled for the document, paused or cooling down)


def normalize_content(text: str) -> str:
    """Unicode NFKC + whitespace collapse. Case is preserved (it can carry meaning)."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


def build_cache_key(
    content: str, *, context: dict[str, Any], prompt_version: str, model_id: str, tenant_id: str,
    inference: str = "",
) -> str:
    """`inference` = InferenceConfig fingerprint. It is added to the key material only when non-empty, so
    keys for the original inference configuration are byte-identical to those written before it existed."""
    fields: dict[str, Any] = {
        "content": normalize_content(content),
        "context": context,
        "prompt_version": prompt_version,
        "model_id": model_id,
        "tenant": tenant_id,
    }
    if inference:
        fields["inference"] = inference
    material = json.dumps(
        fields,
        sort_keys=True,
        ensure_ascii=False,
    )
    return f"{KEY_PREFIX}:{tenant_id}:{hashlib.sha256(material.encode('utf-8')).hexdigest()}"


class ClassificationCache:
    def __init__(
        self, redis_url: str, ttl_seconds: int, tenant_id: str = "default", client: Any | None = None,
        *, socket_timeout: float | None = None, connect_timeout: float | None = None,
        outage_cooldown_seconds: float | None = None, document_retry_seconds: float | None = None,
        document_retry_max_seconds: float | None = None,
    ) -> None:
        # Defaults come from Settings (single source); from_settings() passes the configured values.
        socket_timeout = setting_default("redis_socket_timeout_seconds") if socket_timeout is None else socket_timeout
        connect_timeout = setting_default("redis_connect_timeout_seconds") if connect_timeout is None else connect_timeout
        self.outage_cooldown_seconds = (setting_default("redis_outage_cooldown_seconds")
                                        if outage_cooldown_seconds is None else outage_cooldown_seconds)
        self.document_retry_seconds = (setting_default("redis_document_retry_seconds")
                                       if document_retry_seconds is None else document_retry_seconds)
        self.document_retry_max_seconds = (setting_default("redis_document_retry_max_seconds")
                                           if document_retry_max_seconds is None else document_retry_max_seconds)
        self.ttl = ttl_seconds
        self.tenant_id = tenant_id
        self._client = client or redis.Redis.from_url(
            redis_url, socket_timeout=socket_timeout, socket_connect_timeout=connect_timeout,
            decode_responses=True,
        )
        self._down_until = 0.0
        self._in_document = False
        self._disabled_for_document = False
        # In-document recovery state (only used when document_retry_seconds > 0), guarded by _lock.
        self._lock = threading.Lock()
        self._paused_until: float | None = None  # None = cache usable
        self._retry_wait = self.document_retry_seconds
        self._probing = False
        self.document_recoveries = 0  # successful re-checks in the current document
        self._local = threading.local()  # last_duration_ms is per thread (LLM calls may run concurrently)

    @property
    def last_duration_ms(self) -> float:
        """Wall time of this thread's latest get/set, incl. a retry (0.0 if it was skipped)."""
        return getattr(self._local, "last_duration_ms", 0.0)

    @last_duration_ms.setter
    def last_duration_ms(self, value: float) -> None:
        self._local.last_duration_ms = value

    @classmethod
    def from_settings(cls, settings: Any) -> ClassificationCache:
        return cls(settings.redis_url, settings.cache_ttl_seconds, settings.tenant_id,
                   socket_timeout=settings.redis_socket_timeout_seconds,
                   connect_timeout=settings.redis_connect_timeout_seconds,
                   outage_cooldown_seconds=settings.redis_outage_cooldown_seconds,
                   document_retry_seconds=settings.redis_document_retry_seconds,
                   document_retry_max_seconds=settings.redis_document_retry_max_seconds)

    @property
    def last_set_skipped(self) -> bool:
        """True if this thread's latest set() was not attempted because the cache was unavailable."""
        return getattr(self._local, "last_set_skipped", False)

    @property
    def _recovery_enabled(self) -> bool:
        return self._in_document and self.document_retry_seconds > 0

    def _available(self) -> bool:
        if self._disabled_for_document:
            return False
        if not self._recovery_enabled:
            return time.monotonic() >= self._down_until
        with self._lock:
            if self._paused_until is None:
                return True
            if self._probing or time.monotonic() < self._paused_until:
                return False
            self._probing = True  # this thread re-checks; the others keep skipping the cache meanwhile
        start = time.perf_counter()
        ok = self.ping()
        with self._lock:
            self._probing = False
            if ok:
                self._paused_until = None
                self._retry_wait = self.document_retry_seconds
                self.document_recoveries += 1
                logger.info("Redis reachable again (re-check took %.0f ms): caching resumed for this document",
                            (time.perf_counter() - start) * 1000)
                return True
            self._retry_wait = min(self.document_retry_max_seconds, self._retry_wait * 2)
            self._paused_until = time.monotonic() + self._retry_wait
            logger.warning("Redis re-check failed after %.0f ms: cache paused for another %.0fs",
                           (time.perf_counter() - start) * 1000, self._retry_wait)
            return False

    def _pause(self) -> None:
        with self._lock:
            if self._paused_until is None:
                self._retry_wait = self.document_retry_seconds
            self._paused_until = time.monotonic() + self._retry_wait

    @property
    def disabled_for_document(self) -> bool:
        return self._disabled_for_document

    def _mark_down(self, op: str, exc: Exception, elapsed_ms: float) -> None:
        consequence = ("lookups bypass the cache (LLM is called directly)" if op == "GET"
                       else "the classification result is kept but not cached")
        if self._recovery_enabled:
            self._pause()
            logger.warning("Redis %s failed after %.0f ms (%s: %s); cache paused for %.0fs, then re-checked "
                           "(PDFI_REDIS_DOCUMENT_RETRY_SECONDS): %s", op, elapsed_ms, type(exc).__name__, exc,
                           self._retry_wait, consequence)
            return
        if self._in_document:
            self._disabled_for_document = True
            logger.warning("Redis %s failed after %.0f ms (%s: %s); cache disabled for the rest of this "
                           "document: %s", op, elapsed_ms, type(exc).__name__, exc, consequence)
            return
        self._down_until = time.monotonic() + self.outage_cooldown_seconds
        logger.warning("Redis %s failed after %.0f ms (%s: %s); for the next %.0fs %s",
                       op, elapsed_ms, type(exc).__name__, exc, self.outage_cooldown_seconds, consequence)

    @staticmethod
    def is_connect_timeout(exc: BaseException) -> bool:
        """redis-py raises TimeoutError("Timeout connecting to server") when the TCP connect times out
        and TimeoutError("Timeout reading from ...") when an established connection is slow."""
        return isinstance(exc, redis.TimeoutError) and "connecting" in str(exc).lower()

    def _call(self, op: str, fn: Any) -> tuple[Any, bool]:
        """Run one Redis operation. A read timeout is retried once; a connection failure (refused or
        connect timeout) is not retried. A remaining failure disables the cache for the document
        (or starts the cool-down outside a document). Returns (result, ok); the duration is
        recorded in `last_duration_ms`."""
        start = time.perf_counter()
        try:
            try:
                return fn(), True
            except redis.TimeoutError as first:
                if self.is_connect_timeout(first):
                    raise
                logger.info("Redis %s timed out after %.0f ms (%s); retrying once",
                            op, (time.perf_counter() - start) * 1000, first)
                return fn(), True
        except redis.RedisError as exc:
            self._mark_down(op, exc, (time.perf_counter() - start) * 1000)
            return None, False
        finally:
            self.last_duration_ms = (time.perf_counter() - start) * 1000

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except redis.RedisError:
            return False

    def begin_document(self) -> bool:
        """Start a per-document session with ONE connectivity check (a single PING, no retry).
        Returns whether the cache will be used for this document."""
        self._in_document = True
        with self._lock:
            self._paused_until, self._probing, self.document_recoveries = None, False, 0
            self._retry_wait = self.document_retry_seconds
        start = time.perf_counter()
        ok = self.ping()
        if not ok and self.document_retry_seconds > 0:
            self._pause()
            logger.warning("Redis not reachable (startup check failed after %.0f ms): cache paused for %.0fs, "
                           "then re-checked (PDFI_REDIS_DOCUMENT_RETRY_SECONDS)",
                           (time.perf_counter() - start) * 1000, self._retry_wait)
            return True  # the document uses the cache once a re-check succeeds
        self._disabled_for_document = not ok
        if ok:
            self._down_until = 0.0  # Redis is back: forget an earlier cool-down
        else:
            logger.warning("Redis not reachable (startup check failed after %.0f ms): caching disabled for "
                           "this document, no further Redis attempts until the next document",
                           (time.perf_counter() - start) * 1000)
        return ok

    def end_document(self) -> None:
        self._in_document = False
        self._disabled_for_document = False
        with self._lock:
            self._paused_until, self._probing = None, False

    def get(self, key: str) -> tuple[LLMClassificationResponse | None, CacheStatus]:
        self.last_duration_ms = 0.0
        if not self._available():
            return None, CacheStatus.SKIPPED
        raw, ok = self._call("GET", lambda: self._client.get(key))
        if not ok:
            return None, CacheStatus.ERROR
        if raw is None:
            return None, CacheStatus.MISS
        try:
            return LLMClassificationResponse.model_validate_json(raw), CacheStatus.HIT
        except ValidationError as exc:
            # Conservative: never DELETE and never overwrite. The caller classifies normally and skips the SET.
            logger.warning("Ignoring invalid cache entry %s (fails schema validation: %s); entry left unchanged, "
                           "element classified without the cache", key, safe_errors(exc, 2))
            return None, CacheStatus.INVALID

    def set(self, key: str, value: LLMClassificationResponse) -> bool:
        """Store a *validated* response with TTL. Returns False if it was not stored (Redis failure
        or cool-down); the caller still uses the result, it is only not cached."""
        self.last_duration_ms = 0.0
        self._local.last_set_skipped = False
        if not self._available():
            self._local.last_set_skipped = True
            return False
        _, ok = self._call("SET", lambda: self._client.setex(key, self.ttl, value.model_dump_json()))
        return ok
