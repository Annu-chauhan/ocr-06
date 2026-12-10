"""Redaction helpers: describe untrusted text (LLM output, HTTP bodies, validation inputs) without revealing it.
Such text can quote the document, so logs, error messages and API errors carry only its size and a short hash."""

from __future__ import annotations

import hashlib
from typing import Any

from pydantic import ValidationError


def mask_text(text: str | bytes | None) -> str:
    if not text:
        return "<empty>"
    data = text if isinstance(text, bytes) else text.encode("utf-8", "replace")
    return f"<{len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()[:12]}>"


def safe_errors(exc: ValidationError, limit: int = 3) -> list[dict[str, Any]]:
    """Pydantic errors without the offending input values."""
    return [{"type": e.get("type"), "loc": list(e.get("loc", ()))} for e in exc.errors()[:limit]]
