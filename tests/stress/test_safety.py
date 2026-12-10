"""Safety controls: refused ports, run folders, concurrency gating, size limits, isolation, dry run."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from src.config.settings import Settings
from tests.stress import cli
from tests.stress import config as C
from tests.stress.client import check_target
from tests.stress.server import IsolatedServer, isolated_env, port_in_use


@pytest.fixture()
def prod(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, input_dir=tmp_path / "p_in", output_dir=tmp_path / "p_out",
                    uploads_dir=tmp_path / "p_up", logs_dir=tmp_path / "p_logs", max_file_size_mb=50)


# ---------------- ports and targets ----------------

@pytest.mark.parametrize("port", [8010, 80, 70000])
def test_production_and_invalid_ports_are_refused(port):
    with pytest.raises(C.SafetyError):
        C.validate_port(port)


def test_configured_production_port_is_refused_too():
    with pytest.raises(C.SafetyError):
        C.validate_port(9000, production_port=9000)
    assert C.validate_port(C.DEFAULT_PORT) == 8020


@pytest.mark.parametrize("url", ["http://127.0.0.1:8010", "http://localhost:8010", "http://192.168.1.5:8020",
                                 "http://example.com:8020", "http://127.0.0.1"])
def test_client_refuses_production_and_non_loopback_targets(url):
    with pytest.raises(C.SafetyError):
        check_target(url)


def test_server_refuses_production_port(tmp_path):
    with pytest.raises(C.SafetyError):
        IsolatedServer(tmp_path / "run", port=8010, workers=1, tenant_id="t", production_port=8010)


def test_server_refuses_a_port_already_in_use(tmp_path):
    with socket.socket() as s:
        s.bind((C.HOST, 0))
        s.listen()
        port = s.getsockname()[1]
        assert port_in_use(port)
        srv = IsolatedServer(tmp_path / "run", port=port, workers=1, tenant_id="t", production_port=8010)
        with pytest.raises(C.SafetyError, match="already in use"):
            srv.start()
    assert srv.proc is None  # nothing was started


def test_stop_only_terminates_the_process_it_started(tmp_path):
    srv = IsolatedServer(tmp_path / "run", port=8021, workers=1, tenant_id="t", production_port=8010)
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    srv.proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        srv.stop("test")
        assert srv.proc.wait(timeout=15) is not None
        assert bystander.poll() is None  # untouched
        assert srv.stopped_reason == "test"
    finally:
        bystander.kill()


# ---------------- folders ----------------

def test_run_dir_must_be_new_and_inside_stress_root(tmp_path, prod):
    root = tmp_path / "stress"
    protected = C.protected_dirs(prod)
    with pytest.raises(C.SafetyError, match="inside"):
        C.validate_run_dir(tmp_path / "elsewhere", protected, root)
    with pytest.raises(C.SafetyError, match="inside"):
        C.validate_run_dir(root, protected, root)
    existing = root / "run_1"
    existing.mkdir(parents=True)
    with pytest.raises(C.SafetyError, match="already exists"):
        C.validate_run_dir(existing, protected, root)
    assert C.validate_run_dir(root / "run_2", protected, root) == (root / "run_2").resolve()


def test_run_dir_overlapping_production_data_is_refused(tmp_path, prod):
    with pytest.raises(C.SafetyError, match="overlaps production"):
        C.validate_run_dir(prod.output_dir / "stress" / "run", C.protected_dirs(prod), prod.output_dir)


def test_isolated_env_redirects_every_folder_and_sets_tenant(tmp_path):
    env = isolated_env(tmp_path / "run", port=8020, workers=1, tenant_id="stress-x", base={})
    for k in ("PDFI_INPUT_DIR", "PDFI_OUTPUT_DIR", "PDFI_UPLOADS_DIR", "PDFI_LOGS_DIR"):
        assert Path(env[k]).is_relative_to(tmp_path / "run")
    assert env["PDFI_TENANT_ID"] == "stress-x" and env["PDFI_API_HOST"] == "127.0.0.1"
    assert env["PDFI_API_PORT"] == "8020" and env["PDFI_API_WORKERS"] == "1"
    s = Settings(_env_file=None, **{k[5:].lower(): v for k, v in env.items()
                                    if k.startswith("PDFI_") and k != "PDFI_CACHE_TTL_SECONDS"})
    assert s.output_dir == tmp_path / "run" / "server" / "output" and s.tenant_id == "stress-x"


# ---------------- concurrency, batches, sizes ----------------

def test_default_levels_allowed_and_must_ascend():
    assert C.validate_levels([1, 2, 3]) == [1, 2, 3]
    for bad in ([3, 2], [1, 1], [0], [6], []):
        with pytest.raises(C.SafetyError):
            C.validate_levels(bad)


def _prev_run(tmp_path: Path, clean: bool) -> Path:
    d = tmp_path / "prev"
    d.mkdir()
    phases = [{"scenario": "concurrent", "concurrency": lv, "ram_guard_tripped": False,
               "summary": {"failed": 0 if clean or lv < 3 else 1, "not_submitted": 0}} for lv in (1, 2, 3)]
    (d / "results.json").write_text(json.dumps({"phases": phases}), encoding="utf-8")
    return d


def test_level_5_needs_a_clean_earlier_run(tmp_path):
    with pytest.raises(C.SafetyError, match="level 5 refused"):
        C.validate_levels([5])
    dirty, clean = tmp_path / "dirty", tmp_path / "clean"
    dirty.mkdir()
    clean.mkdir()
    with pytest.raises(C.SafetyError, match="not clean"):
        C.validate_levels([5], _prev_run(dirty, clean=False))
    assert C.validate_levels([1, 2, 3, 5], _prev_run(clean, clean=True)) == [1, 2, 3, 5]


def test_batch_worker_llm_and_redis_limits():
    with pytest.raises(C.SafetyError):
        C.validate_batch_sizes([5, 21])
    with pytest.raises(C.SafetyError):
        C.validate_workers(4)
    assert C.validate_workers(1) == 1
    with pytest.raises(C.SafetyError):
        C.validate_llm(30, [1, 2, 4])
    with pytest.raises(C.SafetyError):
        C.validate_redis_ops(10**6)


def test_large_sizes_must_stay_below_the_upload_limit():
    limit = 50 * 2**20
    assert C.validate_large_sizes([10, 25, 49], limit) == [10, 25, 49]
    for bad in ([50], [49.9], [0]):
        with pytest.raises(C.SafetyError):
            C.validate_large_sizes(bad, limit)


def test_ram_thresholds_are_validated():
    C.Limits().validate()
    with pytest.raises(C.SafetyError):
        C.Limits(ram_soft_pct=95, ram_critical_pct=90).validate()


# ---------------- dry run ----------------

def test_dry_run_creates_and_sends_nothing(tmp_path, prod, monkeypatch, capsys):
    root = tmp_path / "stress"
    monkeypatch.setattr(C, "STRESS_ROOT", root)
    monkeypatch.setattr(C, "production_settings", lambda: prod)
    monkeypatch.setattr(cli, "port_in_use", lambda port: False)
    started = []
    monkeypatch.setattr(IsolatedServer, "start", lambda self: started.append(self))
    assert cli.main(["baseline", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "PDFI_OUTPUT_DIR=" in out and "stress-" in out and "8020" in out
    assert not root.exists() and not started  # no folder, no PDFs, no server


def test_cli_refuses_unsafe_requests(tmp_path, prod, monkeypatch, capsys):
    monkeypatch.setattr(C, "STRESS_ROOT", tmp_path / "stress")
    monkeypatch.setattr(C, "production_settings", lambda: prod)
    monkeypatch.setattr(cli, "port_in_use", lambda port: False)
    assert cli.main(["baseline", "--dry-run", "--port", "8010"]) == 2
    assert cli.main(["concurrent", "--dry-run", "--levels", "1", "2", "3", "5"]) == 2
    assert cli.main(["large", "--dry-run", "--sizes-mb", "50"]) == 2
    assert cli.main(["batch", "--dry-run", "--sizes", "25"]) == 2
    assert capsys.readouterr().err.count("REFUSED") == 4
