"""Privacy facts about this deployment and about each processing run.

Rules followed here:
  * Every statement carries an evidence level: "verified" (measured at runtime or covered by an automated test in
    this repository), "configured" (what the settings say; not proven at runtime) or "not_measured".
  * Endpoints are reported as scheme/host/port only: user names, passwords, tokens, paths and query strings in a
    URL are never returned.
  * Local processing is not presented as "no network traffic": the outbound monitor sees new connections made by
    this Python process only, not traffic on already-open (pooled) connections and not other processes.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from src.config.settings import Settings
from src.monitoring.audit import NetworkMonitor, event_dict, is_loopback

VERIFIED, CONFIGURED, NOT_MEASURED = "verified", "configured", "not_measured"

MONITOR_LIMITS = ("Only new connections and DNS lookups made by this Python process are seen. Data sent over a "
                  "connection that was already open (Redis or HTTP connection pools) does not appear as a new "
                  "event. Tesseract, Ollama, Redis, Docker and the browser are separate processes and are not "
                  "monitored.")
CACHE_VALUE = ("LLM classification result per ambiguous element: category, confidence and the model's reason "
               "(up to 500 characters, which may quote element text). Keys are SHA-256 hashes; the PDF and the "
               "element text are not stored.")


def endpoint(url: str | None) -> dict[str, Any] | None:
    """scheme/host/port of a URL; credentials, path and query are dropped."""
    if not url:
        return None
    try:
        u = urlsplit(url)
        host, port = u.hostname, u.port
    except ValueError:
        return {"scheme": None, "host": None, "port": None, "loopback": False, "valid": False}
    return {"scheme": u.scheme or None, "host": host, "port": port, "loopback": is_loopback(host), "valid": bool(host)}


def display_path(p: Path | str) -> str:
    """Path relative to the working directory when inside it (avoids exposing user-profile paths)."""
    path = Path(p)
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name if path.is_absolute() else path.as_posix()


def llm_destination(settings: Settings) -> dict[str, Any]:
    ep = endpoint(settings.ollama_base_url)
    if not settings.llm_model:
        return {"enabled": False, "provider": None, "endpoint": None, "mode": "disabled",
                "summary": "LLM disabled: ambiguous elements go to human review; no element text is sent anywhere."}
    local = bool(ep and ep["loopback"])
    return {
        "enabled": True, "provider": "Ollama (self-hosted)", "model": settings.llm_model, "endpoint": ep,
        "mode": "local" if local else "external",
        "max_chars_per_call": settings.llm_max_input_chars,
        "summary": ("Local Ollama on this machine (loopback address). Ambiguous element text is sent to it over "
                    "the loopback interface; it does not leave the machine through this connection."
                    if local else
                    "Ollama endpoint is NOT a loopback address: the text of ambiguous elements is sent over the "
                    "network to that host."),
    }


def redis_destination(settings: Settings) -> dict[str, Any]:
    ep = endpoint(settings.redis_url)
    return {"enabled": settings.cache_enabled, "endpoint": ep if settings.cache_enabled else None,
            "local": bool(ep and ep["loopback"]), "ttl_seconds": settings.cache_ttl_seconds,
            "tenant": settings.tenant_id, "stored_value": CACHE_VALUE}


def temporary_locations(settings: Settings) -> list[dict[str, str]]:
    return [
        {"path": display_path(settings.uploads_dir / ".incoming"),
         "what": "upload in progress; moved into the document's upload folder when accepted, deleted when rejected"},
        {"path": "system temp folder (" + ("%TEMP%" if os.name == "nt" else tempfile.gettempdir()) + ")",
         "what": "pytesseract writes each OCR page image and Tesseract's output there and deletes them after the "
                 "call (library behaviour; not verified by a test here). Only when OCR runs."},
    ]


def run_record(settings: Settings, *, llm_calls: int, cache_writes: int, ocr_pages: int, outputs: list[Path],
               intermediate: list[str], monitor: NetworkMonitor, net_start: int, started_thread: str) -> dict[str, Any]:
    """Per-document privacy facts for one pipeline run (stored in <id>_metrics.json under "privacy")."""
    llm = llm_destination(settings)
    redis = redis_destination(settings)
    events = monitor.events_since(net_start)
    net = monitor.summarize(events)
    external_hosts = sorted({e.host for e in events if not e.loopback})
    llm_external = llm["enabled"] and llm["mode"] == "external" and llm_calls > 0
    llm_host = (llm.get("endpoint") or {}).get("host")
    contacted = sorted(set(external_hosts) | ({llm_host} if llm_external and llm_host else set()))
    return {
        "llm": {"mode": llm["mode"], "provider": llm["provider"], "endpoint": llm.get("endpoint"),
                "calls": llm_calls},
        "processed_locally": not llm_external,
        "content_sent_externally": llm_external,
        "content_sent_detail": (f"text of up to {llm_calls} ambiguous element(s), each cut to "
                                f"{settings.llm_max_input_chars} characters, sent to {llm_host}" if llm_external else
                                "no LLM call to a non-loopback endpoint during this run"),
        "external_hosts_contacted": contacted,
        "redis": {"enabled": redis["enabled"], "endpoint": redis["endpoint"], "local": redis["local"],
                  "results_written": cache_writes, "stored_value": CACHE_VALUE if cache_writes else None,
                  "pdf_stored_in_redis": False},
        "outputs": sorted({display_path(p) for p in [*outputs, *intermediate]}),
        "temporary_files": {"ocr_pages": ocr_pages, "locations": [t for t in temporary_locations(settings)
                                                                   if ocr_pages or "upload" in t["what"]]},
        "network": {
            "monitored": net["monitored"],
            "evidence": VERIFIED if net["monitored"] else NOT_MEASURED,
            "window": "from the start of this document's processing to the metrics write",
            "connections": net["connections"], "external_connections": net["external_connections"],
            "external_lookups": net["external_lookups"],
            "destinations": net["destinations"][:20],
            "processing_thread": started_thread,
            "other_threads_in_window": sorted({e.thread for e in events} - {started_thread}),
            "limits": MONITOR_LIMITS,
        },
    }


def recent_external_events(monitor: NetworkMonitor, limit: int = 20) -> list[dict[str, Any]]:
    return [event_dict(e) for e in monitor.events_since(0) if not e.loopback][-limit:]
