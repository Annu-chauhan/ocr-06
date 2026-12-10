"""Pipeline version fingerprint: recorded with every run's metrics so evaluations can be compared by version."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from src import __version__
from src.classification.inference import InferenceConfig
from src.classification.prompts import PROMPT_VERSION
from src.config.settings import Settings

# Settings that cannot change extraction results (paths, server, auth, cache plumbing, timeouts, retries, logging).
_NOT_OUTPUT_AFFECTING = ("dir", "api_", "audit_", "redis_", "cache_", "log_", "tenant", "timeout", "retries",
                         "retry", "backoff", "ollama_base_url", "max_file_size", "workers", "concurrency", "cost",
                         "health")


def pipeline_fingerprint(settings: Settings) -> dict[str, Any]:
    """Versions + a hash of every output-affecting setting. Stored with each run's metrics."""
    cfg = {k: v for k, v in settings.model_dump(mode="json").items()
           if not any(p in k for p in _NOT_OUTPUT_AFFECTING)}
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return {
        "app_version": __version__, "prompt_version": PROMPT_VERSION, "llm_model": settings.llm_model or None,
        "llm_inference": InferenceConfig.from_settings(settings).fingerprint(0) or "default",
        "settings_hash": digest,
        "label": f"app {__version__} · {PROMPT_VERSION} · {settings.llm_model or 'no LLM'} · cfg {digest[:8]}",
    }
