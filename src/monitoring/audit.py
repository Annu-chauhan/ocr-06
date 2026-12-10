"""Audit log and in-process outbound-connection monitor.

AuditLog: append-only JSON lines (logs/audit.log). Records WHAT happened (event, document ID, format, page,
outcome), never document text, extracted values, search queries or secrets.

NetworkMonitor: a Python audit hook (sys.addaudithook) that sees every `socket.connect` and
`socket.getaddrinfo` made by THIS Python process, whatever library makes the call. It records destination host,
port and whether it is loopback, never payloads. Limits (reported wherever its data is shown):
  * child/other processes are not seen: Tesseract, the Ollama server, Docker/Redis, the browser;
  * a Python audit hook cannot be removed, so it is installed once per process;
  * events are attributed to a document by time window; exact only while one job runs at a time.
"""

from __future__ import annotations

import collections
import ipaddress
import json
import logging
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

AUDIT_FILE = "audit.log"
MAX_EVENTS = 5000  # in-memory ring buffer of network events
MAX_FIELD_CHARS = 200  # audit fields are identifiers; anything longer is truncated defensively


def is_loopback(host: str | None) -> bool:
    if not host:
        return False
    h = host.strip().lower().strip("[]")
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h.split("%")[0]).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class NetworkEvent:
    seq: int
    ts: float  # time.time()
    kind: str  # connect | resolve
    host: str
    port: int | None
    loopback: bool
    thread: str


class NetworkMonitor:
    """Process-wide; use `get_network_monitor()`."""

    def __init__(self) -> None:
        self._events: collections.deque[NetworkEvent] = collections.deque(maxlen=MAX_EVENTS)
        self._lock = threading.Lock()
        self._seq = 0
        self.installed_at: float | None = None
        self.totals = collections.Counter()

    def install(self) -> None:
        with self._lock:
            if self.installed_at is not None:
                return
            sys.addaudithook(self._hook)
            self.installed_at = time.time()

    def _hook(self, event: str, args: tuple) -> None:
        # Must never raise and must stay cheap: it runs for every audited operation in the process.
        try:
            if event == "socket.connect":
                addr = args[1]
                if isinstance(addr, tuple) and len(addr) >= 2:
                    self.record("connect", str(addr[0]), addr[1])
            elif event == "socket.getaddrinfo":
                host, port = args[0], args[1]
                if host is not None:
                    self.record("resolve", host.decode() if isinstance(host, bytes) else str(host),
                                port if isinstance(port, int) else None)
        except Exception:  # noqa: BLE001
            pass

    def record(self, kind: str, host: str, port: int | None) -> None:
        loop = is_loopback(host)
        with self._lock:
            self._seq += 1
            self._events.append(NetworkEvent(self._seq, time.time(), kind, host[:MAX_FIELD_CHARS], port, loop,
                                             threading.current_thread().name))
            self.totals[(kind, "loopback" if loop else "external")] += 1

    @property
    def position(self) -> int:
        with self._lock:
            return self._seq

    def events_since(self, position: int) -> list[NetworkEvent]:
        with self._lock:
            return [e for e in self._events if e.seq > position]

    def summarize(self, events: list[NetworkEvent]) -> dict[str, Any]:
        dest: collections.Counter = collections.Counter()
        for e in events:
            dest[(e.kind, e.host, e.port, e.loopback)] += 1
        return {
            "monitored": self.installed_at is not None,
            "connections": sum(1 for e in events if e.kind == "connect"),
            "external_connections": sum(1 for e in events if e.kind == "connect" and not e.loopback),
            "external_lookups": sum(1 for e in events if e.kind == "resolve" and not e.loopback),
            "destinations": [{"kind": k, "host": h, "port": p, "loopback": lb, "count": n}
                             for (k, h, p, lb), n in sorted(dest.items(), key=lambda x: -x[1])],
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            totals = {f"{k}_{scope}": n for (k, scope), n in self.totals.items()}
            buffered = len(self._events)
        return {
            "installed": self.installed_at is not None,
            "installed_at": datetime.fromtimestamp(self.installed_at, UTC).isoformat() if self.installed_at else None,
            "totals_since_start": totals,
            "events_buffered": buffered,
            "scope": "this Python server process only (sys.addaudithook on socket.connect / socket.getaddrinfo)",
            "not_monitored": ["Tesseract (child process)", "Ollama server process", "Redis / Docker",
                              "the web browser", "other processes on this machine"],
        }


_MONITOR = NetworkMonitor()


def get_network_monitor() -> NetworkMonitor:
    return _MONITOR


class AuditLog:
    def __init__(self, logs_dir: Path, enabled: bool = True) -> None:
        self.path = logs_dir / AUDIT_FILE
        self.enabled = enabled
        self._lock = threading.Lock()

    def record(self, event: str, **fields: Any) -> None:
        if not self.enabled:
            return
        entry = {"ts": datetime.now(UTC).isoformat(), "event": event}
        for k, v in fields.items():
            entry[k] = v[:MAX_FIELD_CHARS] if isinstance(v, str) else v
        line = json.dumps(entry, ensure_ascii=False, default=str)
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        except OSError as exc:  # auditing must never break processing
            logger.error("Audit log write failed (%s): %s", self.path, type(exc).__name__)

    def tail(self, n: int = 50, document_id: str | None = None) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for ln in reversed(lines):
            try:
                e = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if document_id is None or e.get("document_id") == document_id:
                out.append(e)
            if len(out) >= n:
                break
        return out

    def status(self) -> dict[str, Any]:
        exists = self.path.exists()
        return {"enabled": self.enabled, "path": str(self.path), "exists": exists,
                "size_bytes": self.path.stat().st_size if exists else 0,
                "contents": "event name, document ID, format/page, outcome; no document text or secrets"}


def event_dict(e: NetworkEvent) -> dict[str, Any]:
    return asdict(e)
