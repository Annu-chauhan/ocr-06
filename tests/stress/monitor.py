"""psutil resource sampling (system, isolated FastAPI server tree, Ollama) and the RAM guard.

CPU percentages of processes are normalised to the whole machine (0-100 %, all cores), the same
scale as the system CPU figure.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import psutil

from tests.stress.stats import summarize

OLLAMA_NAMES = ("ollama", "llama")


class ResourceMonitor:
    def __init__(
        self,
        *,
        interval_s: float = 0.5,
        ram_soft_pct: float = 85.0,
        ram_critical_pct: float = 92.0,
        server_pid: Callable[[], int | None] = lambda: None,
        on_critical: Callable[[], None] | None = None,
        vm: Callable[[], Any] = psutil.virtual_memory,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.interval_s = interval_s
        self.ram_soft_pct, self.ram_critical_pct = ram_soft_pct, ram_critical_pct
        self._server_pid, self._on_critical, self._vm, self._clock = server_pid, on_critical, vm, clock
        self.phase = "idle"
        self.samples: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.soft_tripped = threading.Event()
        self.critical_tripped = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._procs: dict[int, psutil.Process] = {}
        self._ollama: list[int] = []
        self._ollama_refreshed = -1e9
        self._t0 = clock()
        self._cores = psutil.cpu_count() or 1

    # ---------------- guard ----------------

    def set_phase(self, phase: str) -> None:
        self.phase = phase  # trips are permanent for the run: no later phase starts after one
        self.events.append({"t": self._elapsed(), "event": "phase", "phase": phase})

    def check(self, vm: Any = None) -> float:
        """Read RAM once (or use the given reading) and apply the thresholds. Returns the RAM percentage."""
        pct = float((vm or self._vm()).percent)
        if pct >= self.ram_soft_pct and not self.soft_tripped.is_set():
            self.soft_tripped.set()
            self.events.append({"t": self._elapsed(), "event": "ram_soft", "phase": self.phase, "ram_pct": pct,
                                "action": "stop submitting new jobs"})
        if pct >= self.ram_critical_pct and not self.critical_tripped.is_set():
            self.critical_tripped.set()
            self.soft_tripped.set()
            self.events.append({"t": self._elapsed(), "event": "ram_critical", "phase": self.phase, "ram_pct": pct,
                                "action": "stop the isolated stress server"})
            if self._on_critical:
                self._on_critical()
        return pct

    @property
    def may_submit(self) -> bool:
        return not (self.soft_tripped.is_set() or self.critical_tripped.is_set())

    # ---------------- sampling ----------------

    def _elapsed(self) -> float:
        return round(self._clock() - self._t0, 3)

    def _proc(self, pid: int) -> psutil.Process | None:
        p = self._procs.get(pid)
        if p is None:
            try:
                p = psutil.Process(pid)
                p.cpu_percent(None)  # prime
            except psutil.Error:
                return None
            self._procs[pid] = p
        return p

    def _usage(self, pids: list[int]) -> tuple[float, float]:
        cpu = rss = 0.0
        for pid in pids:
            p = self._proc(pid)
            if p is None:
                continue
            try:
                cpu += p.cpu_percent(None) / self._cores
                rss += p.memory_info().rss
            except psutil.Error:
                self._procs.pop(pid, None)
        return round(cpu, 2), round(rss / 2**20, 1)

    def _server_pids(self) -> list[int]:
        pid = self._server_pid()
        if not pid:
            return []
        try:
            root = psutil.Process(pid)
            return [pid, *(c.pid for c in root.children(recursive=True))]
        except psutil.Error:
            return []

    def _ollama_pids(self) -> list[int]:
        if time.monotonic() - self._ollama_refreshed > 10:
            self._ollama = [p.pid for p in psutil.process_iter(["name"])
                            if any(n in (p.info.get("name") or "").lower() for n in OLLAMA_NAMES)]
            self._ollama_refreshed = time.monotonic()
        return self._ollama

    def sample(self) -> dict[str, Any]:
        vm = self._vm()
        ram_pct = self.check(vm)
        server_cpu, server_rss = self._usage(self._server_pids())
        ollama_cpu, ollama_rss = self._usage(self._ollama_pids())
        s = {
            "t": self._elapsed(), "phase": self.phase,
            "system_cpu_pct": psutil.cpu_percent(None), "system_ram_pct": ram_pct,
            "system_ram_used_mb": round((vm.total - vm.available) / 2**20, 1),
            "server_cpu_pct": server_cpu, "server_rss_mb": server_rss,
            "ollama_cpu_pct": ollama_cpu, "ollama_rss_mb": ollama_rss,
        }
        self.samples.append(s)
        return s

    def _loop(self) -> None:
        psutil.cpu_percent(None)
        while not self._stop.wait(self.interval_s):
            try:
                self.sample()
            except Exception as exc:  # noqa: BLE001 - monitoring must never crash a run
                self.events.append({"t": self._elapsed(), "event": "monitor_error", "error": str(exc)})

    def start(self) -> ResourceMonitor:
        self._thread = threading.Thread(target=self._loop, name="stress-monitor", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    # ---------------- summaries ----------------

    def summary(self, phase: str | None = None) -> dict[str, Any]:
        rows = [s for s in self.samples if phase is None or s["phase"] == phase]
        keys = ("system_cpu_pct", "system_ram_pct", "system_ram_used_mb", "server_cpu_pct", "server_rss_mb",
                "ollama_cpu_pct", "ollama_rss_mb")
        out: dict[str, Any] = {"samples": len(rows)}
        for k in keys:
            st = summarize((r[k] for r in rows), digits=2)
            out[k] = {"avg": st["mean"], "peak": st["max"]}
        return out

    def by_phase(self) -> dict[str, Any]:
        phases = list(dict.fromkeys(s["phase"] for s in self.samples))
        return {p: self.summary(p) for p in phases}
