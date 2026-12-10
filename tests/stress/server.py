"""Start/stop an isolated copy of the app on 127.0.0.1:<port> (never the production port).

All data folders are redirected into the run directory through PDFI_* environment variables
(which take precedence over .env), and the Redis cache uses a run-specific tenant, so the
production registry, outputs, logs and cache entries are never touched. Only the process tree
started here is ever stopped.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

from src.config.settings import PROJECT_ROOT
from tests.stress.config import HOST, STRESS_CACHE_TTL_S, SafetyError, validate_port, validate_workers


def port_in_use(port: int, host: str = HOST) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def isolated_env(run_dir: Path, *, port: int, workers: int, tenant_id: str,
                 cache_ttl_s: int = STRESS_CACHE_TTL_S, base: dict[str, str] | None = None) -> dict[str, str]:
    srv = run_dir / "server"
    env = dict(os.environ if base is None else base)
    env.update({
        "PDFI_INPUT_DIR": str(srv / "input"),
        "PDFI_OUTPUT_DIR": str(srv / "output"),
        "PDFI_UPLOADS_DIR": str(srv / "uploads"),
        "PDFI_LOGS_DIR": str(srv / "logs"),
        "PDFI_TENANT_ID": tenant_id,
        "PDFI_CACHE_TTL_SECONDS": str(cache_ttl_s),
        "PDFI_API_HOST": HOST,
        "PDFI_API_PORT": str(port),
        "PDFI_API_WORKERS": str(workers),
        "PYTHONUNBUFFERED": "1",
    })
    return env


def server_command(port: int, python: str = sys.executable) -> list[str]:
    return [python, "-m", "src.main", "serve", "--host", HOST, "--port", str(port)]


class IsolatedServer:
    def __init__(self, run_dir: Path, *, port: int, workers: int, tenant_id: str,
                 production_port: int, startup_timeout_s: float = 90.0) -> None:
        self.run_dir = run_dir
        self.port = validate_port(port, production_port)
        self.workers = validate_workers(workers)
        self.tenant_id = tenant_id
        self.startup_timeout_s = startup_timeout_s
        self.base_url = f"http://{HOST}:{port}"
        self.proc: subprocess.Popen[bytes] | None = None
        self.console_log = run_dir / "server" / "console.log"
        self.stopped_reason: str | None = None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def start(self) -> IsolatedServer:
        if port_in_use(self.port):
            raise SafetyError(f"port {self.port} is already in use; refusing to start (choose another --port)")
        self.console_log.parent.mkdir(parents=True, exist_ok=True)
        env = isolated_env(self.run_dir, port=self.port, workers=self.workers, tenant_id=self.tenant_id)
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        with self.console_log.open("xb") as log:  # never overwrite
            self.proc = subprocess.Popen(server_command(self.port), cwd=PROJECT_ROOT, env=env,
                                         stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"isolated server exited during startup (code {self.proc.returncode}); see {self.console_log}")
            try:
                if httpx.get(f"{self.base_url}/api/health", timeout=10).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        self.stop("startup timeout")
        raise RuntimeError(f"isolated server did not become healthy within {self.startup_timeout_s}s")

    def stop(self, reason: str = "run finished") -> None:
        """Stop only the process tree this object started."""
        if self.proc is None or self.proc.poll() is not None:
            return
        self.stopped_reason = reason
        try:
            root = psutil.Process(self.proc.pid)
            tree = [*root.children(recursive=True), root]
        except psutil.Error:
            tree = []
        for p in tree:
            try:
                p.terminate()
            except psutil.Error:
                pass
        _, alive = psutil.wait_procs(tree, timeout=10)
        for p in alive:
            try:
                p.kill()
            except psutil.Error:
                pass

    def __enter__(self) -> IsolatedServer:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()
