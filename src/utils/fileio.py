"""Safe file-writing helpers: atomic writes, bounded retries, filename sanitising."""

from __future__ import annotations

import logging
import os
import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from src.config.settings import setting_default

logger = logging.getLogger(__name__)
T = TypeVar("T")

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


class OutputExistsError(FileExistsError):
    """Raised instead of silently overwriting an existing output file."""


def safe_name(name: str, max_len: int = 80) -> str:
    cleaned = _UNSAFE.sub("_", name).strip("._") or "file"
    return cleaned[:max_len]


def with_retries(fn: Callable[[], T], *, retries: int, what: str, delay: float | None = None) -> T:
    """Retry *fn* on OSError (e.g. file locked by Excel on Windows) with linear backoff."""
    attempt = 0
    while True:
        try:
            return fn()
        except OSError as exc:
            if isinstance(exc, OutputExistsError) or attempt >= retries:
                raise
            attempt += 1
            logger.warning("Write failed for %s (%s); retry %d/%d", what, exc, attempt, retries)
            time.sleep((setting_default("output_write_retry_delay_seconds") if delay is None else delay) * attempt)


def atomic_write_bytes(path: Path, data: bytes, *, overwrite: bool = True) -> None:
    if not overwrite and path.exists():
        raise OutputExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str, *, overwrite: bool = True) -> None:
    atomic_write_bytes(path, text.encode("utf-8"), overwrite=overwrite)


def write_model_json(path: Path, model: BaseModel, *, overwrite: bool = True) -> None:
    atomic_write_text(path, model.model_dump_json(indent=2), overwrite=overwrite)
