"""Evaluation dashboard API (S7): GET /api/quality/dashboard.

Read-only: aggregates stored evaluation artifacts and per-document processing outputs (src/evaluation/dashboard.py).
Loading it never processes a PDF, calls the LLM or writes a file. Authorization follows the server-wide rules
(src/api/security.py).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from src.config.settings import Settings
from src.evaluation.dashboard import build_dashboard
from src.ingestion.registry import DocumentRegistry


def build_quality_router(settings: Settings, registry: DocumentRegistry) -> APIRouter:
    router = APIRouter(prefix="/api/quality")

    @router.get("/dashboard")
    def dashboard() -> dict[str, Any]:
        return build_dashboard(settings.evaluation_dir, settings.metadata_dir, settings.uploads_dir, registry)

    return router
