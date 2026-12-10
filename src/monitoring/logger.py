"""Central logging configuration: console + rotating file."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_CONFIGURED_MARK = "_pdfi_configured"


def setup_logging(logs_dir: Path, level: str = "INFO") -> None:
    """Idempotent: safe to call multiple times (e.g. from tests and CLI)."""
    root = logging.getLogger()
    if getattr(root, _CONFIGURED_MARK, False):
        root.setLevel(level.upper())
        return
    logs_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    file_handler = RotatingFileHandler(
        logs_dir / "pipeline.log", maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    root.addHandler(console)
    root.addHandler(file_handler)
    root.setLevel(level.upper())
    # Quieten noisy third-party loggers
    for noisy in ("pdfminer", "PIL", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    setattr(root, _CONFIGURED_MARK, True)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
