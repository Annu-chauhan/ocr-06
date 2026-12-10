"""Data Privacy & Security endpoints.

GET  /api/privacy                       8 system items + per-document privacy summaries
GET  /api/documents/{id}/privacy        one document's privacy summary
GET  /api/privacy/report                verification report (verified controls vs. controls not tested)
POST /api/privacy/report                same, also saved to <output_dir>/privacy/privacy_report_<UTC time>.json

No secrets are returned: the access token is reported only as configured/not configured, and endpoints only as
scheme/host/port (see src/monitoring/privacy.py). Statements carry an evidence level instead of absolute claims.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException

from src.api import security
from src.api.review import _read_json
from src.api.uploads import is_valid_document_id, upload_dir_for
from src.config.settings import Settings
from src.ingestion.registry import DocumentRegistry
from src.monitoring.audit import AuditLog, NetworkMonitor
from src.monitoring.privacy import (
    CONFIGURED, MONITOR_LIMITS, NOT_MEASURED, VERIFIED, display_path, llm_destination, recent_external_events,
    redis_destination, temporary_locations,
)
from src.utils.fileio import atomic_write_text

NOT_TESTED = "not_tested"

# Controls backed by automated tests in this repository (test file named as evidence).
TESTED_CONTROLS = [
    ("Host header allowlist (DNS-rebinding protection)", "tests/test_security.py"),
    ("Cross-origin state-changing requests rejected", "tests/test_security.py"),
    ("Access token required on document, page, search and output endpoints when configured",
     "tests/test_security.py, tests/test_review_api.py"),
    ("Server refuses a non-loopback bind without an access token", "tests/test_security.py"),
    ("API responses sent with Cache-Control: no-store", "tests/test_security.py, tests/test_review_api.py"),
    ("Audit log records identifiers only (no document text, no search queries)",
     "tests/test_security.py, tests/test_review_api.py"),
    ("Invalid LLM responses and cache entries logged without their content", "tests/test_security.py"),
    ("Uploaded PDFs and outputs not reachable through static/public URLs", "tests/test_privacy.py"),
    ("Remote (non-loopback) LLM endpoint reported as external processing", "tests/test_privacy.py"),
    ("Endpoint credentials never returned by the privacy API", "tests/test_privacy.py"),
    ("Outbound connection monitor records connections made by this process", "tests/test_security.py"),
]
UNTESTED_CONTROLS = [
    ("Network activity of the Ollama, Tesseract, Redis and Docker processes", "outside this Python process"),
    ("Data sent over already-open pooled connections", "socket-level monitor sees only new connections"),
    ("Deletion of pytesseract temporary files", "library behaviour, not verified here"),
    ("Redis persistence to disk (RDB/AOF)", "depends on the Redis server configuration, which is not read"),
    ("Disk encryption of the data folders", "operating-system setting, not checked"),
    ("Transport encryption", "the server speaks plain HTTP; acceptable only on loopback"),
    ("Per-user authorization", "a single shared token; no user accounts or roles exist"),
]


def _item(key: str, title: str, value: Any, evidence: str, detail: Any = None, note: str | None = None) -> dict:
    return {"key": key, "title": title, "value": value, "evidence": evidence, "detail": detail, "note": note}


def build_privacy_router(settings: Settings, registry: DocumentRegistry, audit: AuditLog,
                         monitor: NetworkMonitor) -> APIRouter:
    router = APIRouter()

    def uploaded_ids() -> list[str]:
        d = settings.uploads_dir
        return sorted(x.name for x in d.iterdir() if x.is_dir() and is_valid_document_id(x.name)) if d.is_dir() else []

    def system_items() -> list[dict[str, Any]]:
        llm, redis, net = llm_destination(settings), redis_destination(settings), monitor.status()
        totals = net["totals_since_start"]
        external_connects = totals.get("connect_external", 0)
        auth = security.auth_status(settings)
        auth.pop("host_check", None)  # host names only; kept short for display
        return [
            _item("processing_mode", "Processing mode",
                  {"disabled": "Local (LLM disabled)", "local": "Local (Ollama on loopback)",
                   "external": "External API (remote Ollama endpoint)"}[llm["mode"]], CONFIGURED,
                  {"llm": llm, "pdf_parsing_and_ocr": "in this process (PyMuPDF, pdfplumber) and a local Tesseract "
                                                     "child process"},
                  "Mode is derived from the configured endpoint; per-run LLM calls are recorded per document."),
            _item("document_storage", "Document storage location", "Local filesystem", CONFIGURED,
                  {"uploads": display_path(settings.uploads_dir), "outputs": display_path(settings.output_dir),
                   "public_urls": "none: files are served only through the API endpoints, which apply the host "
                                  "check and (when configured) the access token"}),
            _item("redis_cache", "Redis cache",
                  ("Disabled" if not redis["enabled"] else
                   f"{'Local' if redis['local'] else 'Remote'} Redis at "
                   f"{(redis['endpoint'] or {}).get('host')}:{(redis['endpoint'] or {}).get('port')}"),
                  CONFIGURED, redis, "Persistence to disk depends on the Redis server and is not measured."),
            _item("external_api", "External API usage",
                  "External LLM endpoint configured" if llm["mode"] == "external" else
                  "No external API configured", CONFIGURED,
                  {"llm_providers_in_code": ["Ollama"], "paid_api": "none implemented",
                   "external_connections_since_server_start": external_connects if net["installed"] else None},
                  "Counted connections come from the outbound monitor; see its limits."),
            _item("outbound_network", "Outbound network activity",
                  (f"{external_connects} external connection(s), {totals.get('resolve_external', 0)} external "
                   f"DNS lookup(s) since {net['installed_at']}") if net["installed"] else "Not measured",
                  VERIFIED if net["installed"] else NOT_MEASURED,
                  {"totals": totals, "recent_external": recent_external_events(monitor),
                   "not_monitored": net["not_monitored"]}, MONITOR_LIMITS),
            _item("retention", "Document retention", "Kept until deleted manually", CONFIGURED,
                  {"uploads_and_outputs": "no automatic deletion; reprocessing archives the previous outputs",
                   "redis_ttl_seconds": settings.cache_ttl_seconds,
                   "audit_log": "append-only, no rotation",
                   "temporary_files": temporary_locations(settings)}),
            _item("audit_log", "Audit log", "Enabled" if audit.enabled else "Disabled", CONFIGURED,
                  {**audit.status(), "path": display_path(audit.path)}),
            _item("auth", "Authentication & authorization",
                  "Access token required" if auth["token_required"] else "No token: loopback-only access",
                  CONFIGURED, auth),
        ]

    def document_privacy(document_id: str) -> dict[str, Any]:
        meta = registry.get(document_id)
        metrics = _read_json(settings.metadata_dir / f"{document_id}_metrics.json") or {}
        rec = metrics.get("privacy")
        base = {"document_id": document_id, "filename": meta.filename if meta else None,
                "status": meta.status.value if meta else "unknown",
                "stored_pdf": display_path(upload_dir_for(settings, document_id))}
        if not rec:
            return {**base, "recorded": False,
                    "reason": "no privacy record: processed before privacy recording was added, or not processed"}
        return {**base, "recorded": True, **rec}

    @router.get("/api/privacy")
    def overview() -> dict[str, Any]:
        audit.record("privacy_viewed")
        return {"system": system_items(), "documents": [document_privacy(i) for i in uploaded_ids()]}

    @router.get("/api/documents/{document_id}/privacy")
    def one(document_id: str) -> dict[str, Any]:
        if not is_valid_document_id(document_id) or not upload_dir_for(settings, document_id).is_dir():
            raise HTTPException(status_code=404, detail="Unknown document")
        return document_privacy(document_id)

    def report() -> dict[str, Any]:
        docs = [document_privacy(i) for i in uploaded_ids()]
        recorded = [d for d in docs if d["recorded"]]
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "configuration": {i["key"]: {"value": i["value"], "evidence": i["evidence"]} for i in system_items()},
            "external_api_requests": {
                "documents_with_external_llm_calls": [d["document_id"] for d in recorded if d["content_sent_externally"]],
                "documents_recorded": len(recorded), "documents_without_record": len(docs) - len(recorded),
            },
            "storage_paths": {"uploads": display_path(settings.uploads_dir), "outputs": display_path(settings.output_dir),
                              "logs": display_path(settings.logs_dir)},
            "cache_usage": {"documents_with_cache_writes": sum(1 for d in recorded if d["redis"]["results_written"]),
                            "results_written": sum(d["redis"]["results_written"] for d in recorded)},
            "audit_events": audit.tail(30),
            "network_evidence": {**monitor.status(), "recent_external": recent_external_events(monitor),
                                 "limits": MONITOR_LIMITS},
            "verified_controls": [{"control": c, "status": VERIFIED, "evidence": e} for c, e in TESTED_CONTROLS],
            "untested_controls": [{"control": c, "status": NOT_TESTED, "why": w} for c, w in UNTESTED_CONTROLS],
            "statement": ("This report lists measured facts and their limits. It does not claim that no data can "
                          "leave the machine; see untested_controls."),
        }

    @router.get("/api/privacy/report")
    def get_report() -> dict[str, Any]:
        return report()

    @router.post("/api/privacy/report")
    def save_report() -> dict[str, Any]:
        r = report()
        out = settings.output_dir / "privacy" / f"privacy_report_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(out, json.dumps(r, indent=2, ensure_ascii=False, default=str))
        audit.record("privacy_report_saved")
        return {**r, "saved_to": display_path(out)}

    return router
