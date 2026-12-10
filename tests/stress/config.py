"""Hard safety limits and validation for every stress run. All checks raise SafetyError *before*
anything is created, started or sent."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config.settings import PROJECT_ROOT, Settings

STRESS_ROOT = PROJECT_ROOT / "data" / "stress"
HOST = "127.0.0.1"                 # loopback only, never exposed
PRODUCTION_PORT = 8010             # the user's running app: never used for stress tests
DEFAULT_PORT = 8020

MAX_CONCURRENCY = 5
SAFE_LEVELS = (1, 2, 3)            # level 5 only after these completed safely in an earlier run
GATED_LEVEL = 5
MAX_BATCH = 20
MAX_SERVER_WORKERS = 3
MAX_LLM_CONCURRENCY = 3
MAX_LLM_REQUESTS = 200
MAX_REDIS_OPS = 50_000
SIZE_MARGIN_BYTES = 512 * 1024     # large documents stay this far below the configured upload limit

RAM_SOFT_PCT = 85.0                # stop submitting new jobs
RAM_CRITICAL_PCT = 92.0            # stop the isolated stress server (and only that)
JOB_TIMEOUT_S = 1800.0
POLL_INTERVAL_S = 1.0
SAMPLE_INTERVAL_S = 0.5
STRESS_CACHE_TTL_S = 3600          # stress cache entries expire by themselves (never deleted)
REDIS_BENCH_TTL_S = 600


class SafetyError(RuntimeError):
    """A stress run was refused before it started."""


@dataclass(frozen=True)
class Limits:
    ram_soft_pct: float = RAM_SOFT_PCT
    ram_critical_pct: float = RAM_CRITICAL_PCT
    job_timeout_s: float = JOB_TIMEOUT_S

    def validate(self) -> None:
        if not 50 <= self.ram_soft_pct < self.ram_critical_pct <= 97:
            raise SafetyError("RAM thresholds must satisfy 50 <= soft < critical <= 97 (percent)")
        if not 30 <= self.job_timeout_s <= 6 * 3600:
            raise SafetyError("job timeout must be between 30 s and 6 h")


def production_settings() -> Settings:
    """The user's real configuration (.env), read-only: used to know what must be protected."""
    return Settings()


def protected_dirs(settings: Settings) -> list[Path]:
    return [p.resolve() for p in (settings.input_dir, settings.output_dir, settings.uploads_dir, settings.logs_dir)]


def _inside(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def validate_run_dir(run_dir: Path, protected: list[Path], stress_root: Path = STRESS_ROOT) -> Path:
    run_dir = run_dir.resolve()
    root = stress_root.resolve()
    if not _inside(run_dir, root) or run_dir == root:
        raise SafetyError(f"run directory must be a new folder inside {root}")
    for p in protected:
        if _inside(run_dir, p) or _inside(p, run_dir):
            raise SafetyError(f"run directory {run_dir} overlaps production data {p}")
    if run_dir.exists():
        raise SafetyError(f"run directory already exists (never overwritten): {run_dir}")
    return run_dir


def validate_port(port: int, production_port: int = PRODUCTION_PORT) -> int:
    if port in (PRODUCTION_PORT, production_port):
        raise SafetyError(f"port {port} is the production app; stress tests use an isolated server (default {DEFAULT_PORT})")
    if not 1024 < port < 65536:
        raise SafetyError("port must be between 1025 and 65535")
    return port


def validate_workers(workers: int) -> int:
    if not 1 <= workers <= MAX_SERVER_WORKERS:
        raise SafetyError(f"server workers must be 1..{MAX_SERVER_WORKERS}")
    return workers


def validate_batch_sizes(sizes: list[int]) -> list[int]:
    if not sizes or any(not 1 <= s <= MAX_BATCH for s in sizes):
        raise SafetyError(f"batch sizes must be 1..{MAX_BATCH}")
    return sizes


def level5_proof(previous_run: Path | None) -> tuple[bool, str]:
    """Level 5 is allowed only when an earlier concurrent run completed levels 1, 2 and 3 safely."""
    if previous_run is None:
        return False, "no earlier concurrent run given (--after-run)"
    path = previous_run / "results.json"
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"cannot read {path}: {exc}"
    phases = {p.get("concurrency"): p for p in data.get("phases", []) if p.get("scenario") == "concurrent"}
    for level in SAFE_LEVELS:
        p = phases.get(level)
        if p is None:
            return False, f"level {level} missing from {path}"
        s = p.get("summary", {})
        if s.get("failed", 1) or s.get("not_submitted", 1) or p.get("ram_guard_tripped", True):
            return False, f"level {level} in {path} was not clean (failures, skipped jobs or RAM guard)"
    return True, "levels 1, 2 and 3 completed safely"


def validate_levels(levels: list[int], previous_run: Path | None = None) -> list[int]:
    if not levels or any(not 1 <= lv <= MAX_CONCURRENCY for lv in levels):
        raise SafetyError(f"concurrency levels must be 1..{MAX_CONCURRENCY}")
    if levels != sorted(set(levels)):
        raise SafetyError("concurrency levels must be unique and ascending (they are never raised automatically)")
    if GATED_LEVEL in levels or any(lv > max(SAFE_LEVELS) for lv in levels):
        ok, why = level5_proof(previous_run)
        if not ok:
            raise SafetyError(f"level {GATED_LEVEL} refused: {why}")
    return levels


def validate_large_sizes(sizes_mb: list[float], limit_bytes: int) -> list[float]:
    ceiling = limit_bytes - SIZE_MARGIN_BYTES
    for mb in sizes_mb:
        if mb <= 0 or mb * 1024 * 1024 > ceiling:
            raise SafetyError(f"{mb} MB is not below the configured upload limit "
                              f"({limit_bytes / 1024 / 1024:g} MB minus a {SIZE_MARGIN_BYTES // 1024} KB margin)")
    return sizes_mb


def validate_llm(requests: int, levels: list[int]) -> None:
    if not 1 <= requests <= MAX_LLM_REQUESTS:
        raise SafetyError(f"LLM requests must be 1..{MAX_LLM_REQUESTS}")
    if not levels or levels != sorted(set(levels)) or any(not 1 <= lv <= MAX_LLM_CONCURRENCY for lv in levels):
        raise SafetyError(f"LLM concurrency levels must be unique, ascending, 1..{MAX_LLM_CONCURRENCY}")


def validate_redis_ops(ops: int) -> int:
    if not 10 <= ops <= MAX_REDIS_OPS:
        raise SafetyError(f"Redis ops must be 10..{MAX_REDIS_OPS}")
    return ops
