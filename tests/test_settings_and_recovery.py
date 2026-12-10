"""Central configuration (every setting documented, precedence, knobs honoured), conservative handling of
invalid cache entries, and process-alive startup recovery. Mocked: no Redis, no Ollama, no PDFs."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.cache import CacheStatus, ClassificationCache
from src.classification.llm import OllamaBackend
from src.config.settings import PROJECT_ROOT, Settings, setting_default
from src.ingestion.registry import DocumentRegistry, owner_is_gone
from src.models.classification import ClassificationMethod
from src.models.document import DocumentMetadata, ProcessingStatus
from src.utils import fileio
from src.utils.process import pid_alive
from tests.test_classification_resilience import CountingRedis, _svc
from tests.test_llm_cache import AMBIG, GOOD, FakeBackend, el

ENV_EXAMPLE = PROJECT_ROOT / ".env.example"


# ---------------- configuration ----------------

def test_every_setting_is_documented_in_env_example():
    documented = set(re.findall(r"^PDFI_([A-Z0-9_]+)=", ENV_EXAMPLE.read_text(encoding="utf-8"), re.M))
    fields = {name.upper() for name in Settings.model_fields}
    assert fields - documented == set(), f"undocumented settings: {sorted(fields - documented)}"
    assert documented - fields == set(), f"documented but unsupported: {sorted(documented - fields)}"


def test_env_example_values_are_valid_settings():
    Settings(_env_file=ENV_EXAMPLE)  # raises if any documented value is invalid


def test_environment_overrides_env_file_which_overrides_defaults(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("PDFI_LLM_CONCURRENCY=2\nPDFI_CLASSIFICATION_PROGRESS_LOG_SECONDS=30\n", encoding="utf-8")
    monkeypatch.delenv("PDFI_CLASSIFICATION_PROGRESS_LOG_SECONDS", raising=False)
    monkeypatch.setenv("PDFI_LLM_CONCURRENCY", "3")
    s = Settings(_env_file=env_file)
    assert s.llm_concurrency == 3                              # environment beats .env
    assert s.classification_progress_log_seconds == 30         # .env beats the default
    assert s.redis_outage_cooldown_seconds == setting_default("redis_outage_cooldown_seconds") == 30.0


def test_runtime_knob_defaults_are_unchanged():
    s = Settings(_env_file=None)
    assert (s.ollama_health_timeout_seconds, s.ollama_tags_timeout_seconds) == (3.0, 5.0)
    assert (s.llm_retry_backoff_seconds, s.llm_retry_backoff_max_seconds) == (0.5, 2.0)
    assert (s.redis_outage_cooldown_seconds, s.classification_progress_callback_seconds) == (30.0, 1.0)
    assert (s.ocr_retry_backoff_seconds, s.output_write_retry_delay_seconds) == (0.2, 0.5)
    assert (s.llm_concurrency, s.classification_progress_log_seconds) == (1, 15.0)


def test_ollama_backend_uses_configured_timeouts_and_backoff(monkeypatch):
    s = Settings(_env_file=None, llm_model="m", ollama_health_timeout_seconds=1.5, ollama_tags_timeout_seconds=2.5,
                 llm_retry_backoff_seconds=0.25, llm_retry_backoff_max_seconds=0.3, llm_max_retries=2)
    b = OllamaBackend(s)
    seen: list[tuple[str, float]] = []

    def fake_request(path, payload, timeout):
        seen.append((path, timeout))
        if path == "/api/chat":
            raise TimeoutError("slow")
        return {"models": []}

    sleeps: list[float] = []
    monkeypatch.setattr(b, "_request", fake_request)
    monkeypatch.setattr("src.classification.llm.time.sleep", sleeps.append)
    assert b.is_available() and b.model_id.endswith("@unknown")
    with pytest.raises(Exception):
        b.classify("x", "PARAGRAPH")
    assert ("/api/version", 1.5) in seen and ("/api/tags", 2.5) in seen
    assert sleeps == [0.25, 0.3]  # min(max, backoff x attempt) after attempts 1..2; no sleep after the last


def test_redis_cooldown_comes_from_settings():
    from src.classification.service import ClassificationService  # noqa: F401  (import check only)

    s = Settings(_env_file=None, redis_outage_cooldown_seconds=5.0)
    import redis
    fake = CountingRedis(get_errors=[redis.ConnectionError("down")])
    cache = ClassificationCache(s.redis_url, 60, client=fake, outage_cooldown_seconds=s.redis_outage_cooldown_seconds)
    before = time.monotonic()
    cache.get("k")
    assert before + 4.9 <= cache._down_until <= time.monotonic() + 5.0
    assert ClassificationCache.from_settings(s).outage_cooldown_seconds == 5.0


def test_write_retry_delay_default_comes_from_settings(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(fileio.time, "sleep", sleeps.append)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("locked")
        return "ok"

    assert fileio.with_retries(flaky, retries=3, what="x") == "ok"
    assert sleeps == [0.5, 1.0]
    sleeps.clear(); calls["n"] = 0
    assert fileio.with_retries(flaky, retries=3, what="x", delay=0.1) == "ok"
    assert sleeps == pytest.approx([0.1, 0.2])


def test_progress_callback_interval_is_configurable():
    seen = []
    svc = _svc(FakeBackend(GOOD), None, classification_progress_callback_seconds=3600)
    svc.classify([el(f"Batch {i} QC 1{i}/0{i}", eid=f"E{i}") for i in range(5)], on_progress=seen.append)
    assert len(seen) == 2  # the first update and the final one; everything between is throttled


# ---------------- invalid cache entries ----------------

def test_invalid_entry_is_ignored_never_deleted_or_overwritten(caplog):
    fake = CountingRedis()  # its delete()/flush raise AssertionError
    backend = FakeBackend(GOOD)
    svc = _svc(backend, fake)
    key = svc._key(AMBIG, backend.model_id)
    fake.store[key] = '{"category": "MAYBE"}'
    with caplog.at_level(logging.WARNING, logger="src.cache.redis_cache"):
        results, m = svc.classify([AMBIG, el("Batch 7 QC 14/03 ok", eid="E5")])
    assert fake.store[key] == '{"category": "MAYBE"}'      # untouched
    assert "set" not in fake.calls                          # never overwritten
    assert backend.calls == 1 and m.cache_invalid == 1 and m.cache_misses == 0
    assert results[0].method == ClassificationMethod.LLM and not results[0].needs_review
    assert "cache entry invalid: ignored and left unchanged" in results[0].reason
    assert "cache entry invalid" in results[1].reason and "duplicate of E1" in results[1].reason
    assert "Ignoring invalid cache entry" in caplog.text and "left unchanged" in caplog.text


def test_invalid_entry_with_failing_llm_goes_to_review():
    from src.classification.llm import LLMTimeoutError

    fake = CountingRedis()
    backend = FakeBackend(LLMTimeoutError("slow"))
    svc = _svc(backend, fake)
    fake.store[svc._key(AMBIG, backend.model_id)] = "not json"
    results, m = svc.classify([AMBIG])
    assert results[0].method == ClassificationMethod.FALLBACK and results[0].needs_review
    assert "cache entry invalid" in results[0].reason and m.cache_invalid == 1


def test_cache_status_invalid_is_distinct():
    assert CacheStatus.INVALID.value == "invalid" and CacheStatus.INVALID != CacheStatus.MISS


# ---------------- startup recovery: process-alive check ----------------

def _meta(owner: str | None) -> DocumentMetadata:
    return DocumentMetadata(document_id="DOC_abc", filename="a.pdf", source_path=Path("a.pdf"), file_size_bytes=1,
                            sha256="0" * 64, status=ProcessingStatus.PROCESSING, processing_owner=owner)


def _dead_pid() -> int:
    proc = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True,
                          check=True)
    return int(proc.stdout.strip())


def test_pid_alive_for_this_process_and_not_for_a_finished_one():
    assert pid_alive(os.getpid())
    assert not pid_alive(_dead_pid())
    assert not pid_alive(0) and not pid_alive(-5)


@pytest.mark.parametrize("kind", ["api", "cli"])
def test_live_owner_is_left_unchanged(kind):
    assert not owner_is_gone(_meta(f"{kind}:{os.getpid()}"))


@pytest.mark.parametrize("kind", ["api", "cli"])
def test_dead_owner_is_orphaned(kind):
    assert owner_is_gone(_meta(f"{kind}:{_dead_pid()}"))


def test_missing_or_unparsable_owner_is_orphaned():
    assert owner_is_gone(_meta(None)) and owner_is_gone(_meta("")) and owner_is_gone(_meta("api:abc"))


def test_reused_pid_counts_as_alive():
    # A PID now used by an unrelated process: liveness says "alive", so the record is left alone.
    assert not owner_is_gone(_meta("cli:4242"), alive=lambda pid: True)


def test_startup_summary_is_logged_and_only_orphans_change(tmp_path, caplog):
    reg = DocumentRegistry(tmp_path / "metadata", tmp_path / "failed")
    reg.metadata_dir.mkdir(parents=True)
    for doc, owner, status in (("DOC_a1", None, ProcessingStatus.PROCESSING),
                               ("DOC_b2", f"cli:{os.getpid()}", ProcessingStatus.PROCESSING),
                               ("DOC_c3", None, ProcessingStatus.COMPLETED_WITH_REVIEW)):
        m = _meta(owner).model_copy(update={"document_id": doc, "status": status})
        reg.save(m)
    with caplog.at_level(logging.INFO, logger="src.ingestion.registry"):
        marked = reg.mark_interrupted(owner_is_gone)
    assert marked == ["DOC_a1"]
    assert reg.get("DOC_b2").status == ProcessingStatus.PROCESSING          # live CLI run untouched
    assert reg.get("DOC_c3").status == ProcessingStatus.COMPLETED_WITH_REVIEW
    assert "Startup recovery: 2 document(s) found in 'processing': 1 marked interrupted" in caplog.text
    assert "1 left unchanged (owner still running)" in caplog.text
