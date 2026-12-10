"""Command-line entry point. Every scenario must be started explicitly; --dry-run prints the plan
and changes nothing (no folders, no PDFs, no server, no requests).

    python -m tests.stress.cli baseline   [--dry-run] [--source-dir DIR]
    python -m tests.stress.cli batch      --sizes 5 10 20
    python -m tests.stress.cli concurrent --levels 1 2 3 [--after-run DIR for level 5]
    python -m tests.stress.cli large      --sizes-mb 10 25 [--over-limit]
    python -m tests.stress.cli llm        --requests 30 --concurrency 1 2 3
    python -m tests.stress.cli redis      --ops 5000
    python -m tests.stress.cli report     --run data/stress/<run>
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from tests.stress import config as C
from tests.stress.server import isolated_env, port_in_use, server_command

SCENARIOS = ("baseline", "batch", "concurrent", "large", "llm", "redis")
PAGES_PER_KIND = {"digital": 2, "scanned": 2, "mixed": 3}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tests.stress.cli", description="Isolated local stress tests")
    sub = p.add_subparsers(dest="scenario", required=True)

    def common(sp: argparse.ArgumentParser, server: bool = True) -> None:
        sp.add_argument("--dry-run", action="store_true", help="print the plan only; create and send nothing")
        sp.add_argument("--ram-soft", type=float, default=C.RAM_SOFT_PCT, help="stop submitting at this RAM %%")
        sp.add_argument("--ram-critical", type=float, default=C.RAM_CRITICAL_PCT,
                        help="stop the isolated server at this RAM %%")
        sp.add_argument("--label", default="", help="optional suffix for the run folder name")
        if server:
            sp.add_argument("--port", type=int, default=C.DEFAULT_PORT)
            sp.add_argument("--server-workers", type=int, default=None,
                            help="isolated server PDFI_API_WORKERS (default: production value)")
            sp.add_argument("--job-timeout", type=float, default=C.JOB_TIMEOUT_S)
            sp.add_argument("--source-dir", type=Path, default=None, help="use copies of real PDFs from this folder")
            sp.add_argument("--kinds", nargs="+", default=["digital", "scanned", "mixed"],
                            choices=["digital", "scanned", "mixed"], help="synthetic document kinds (cycled)")
            sp.add_argument("--seed", type=int, default=None, help="seed for synthetic content (default: time based)")

    common(sub.add_parser("baseline", help="A: one document"))
    b = sub.add_parser("batch", help="B: batches of unique PDFs (uploaded one by one, processed by the server queue)")
    b.add_argument("--sizes", type=int, nargs="+", default=[5])
    common(b)
    c = sub.add_parser("concurrent", help="C: 1, 2, 3 (and, gated, 5) documents in flight")
    c.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    c.add_argument("--waves", type=int, default=1, help="documents per level = level x waves (1..3)")
    c.add_argument("--after-run", type=Path, default=None, help="earlier clean run with levels 1-3 (required for 5)")
    common(c)
    lg = sub.add_parser("large", help="D: large scanned-style documents below the upload limit")
    lg.add_argument("--sizes-mb", type=float, nargs="+", default=[10])
    lg.add_argument("--over-limit", action="store_true", help="also send one file above the limit (expects 413)")
    common(lg)
    llm = sub.add_parser("llm", help="E: direct Ollama latency / throughput / failures")
    llm.add_argument("--requests", type=int, default=30)
    llm.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 3])
    common(llm, server=False)
    rd = sub.add_parser("redis", help="F: Redis GET/SET latency, hits, misses, errors")
    rd.add_argument("--ops", type=int, default=5000)
    common(rd, server=False)
    rp = sub.add_parser("report", help="regenerate the Markdown report of a finished run (new file)")
    rp.add_argument("--run", type=Path, required=True)
    return p


# ---------------- planning (pure: no side effects) ----------------

def _estimate(prod: Any, pages: int, ocr_heavy: bool) -> str:
    """Rough duration from the production per-document metrics (read only)."""
    rates: dict[bool, list[float]] = {True: [], False: []}
    for f in sorted(prod.metadata_dir.glob("DOC_*_metrics.json")):
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
            secs, n = sum((m.get("timings_seconds") or {}).values()), m.get("page_count") or 0
            types = m.get("page_types") or {}
        except (OSError, ValueError):
            continue
        if n and secs:
            rates[bool(types.get("SCANNED") or types.get("MIXED"))].append(secs / n)
    r = rates[ocr_heavy] or rates[not ocr_heavy]
    if not r:
        return "unknown (no production metrics to extrapolate from)"
    med = statistics.median(r)
    return (f"~{pages * med / 60:.1f} min of processing ({pages} pages x {med:.1f} s/page median of "
            f"{len(r)} earlier {'OCR' if ocr_heavy else 'digital'} documents; queueing adds to this)")


def build_plan(ns: argparse.Namespace, prod: Any, now: datetime | None = None) -> dict[str, Any]:
    C.Limits(ns.ram_soft, ns.ram_critical, getattr(ns, "job_timeout", C.JOB_TIMEOUT_S)).validate()
    now = now or datetime.now()
    run_id = now.strftime("%Y%m%dT%H%M%S") + (f"_{ns.label}" if ns.label else "")
    run_dir = C.validate_run_dir(C.STRESS_ROOT / f"run_{run_id}_{ns.scenario}", C.protected_dirs(prod),
                                 stress_root=C.STRESS_ROOT)
    plan: dict[str, Any] = {"scenario": ns.scenario, "run_id": run_id, "run_dir": str(run_dir),
                            "ram_soft_pct": ns.ram_soft, "ram_critical_pct": ns.ram_critical,
                            "production_app_running": port_in_use(prod.api_port)}
    if ns.scenario == "llm":
        C.validate_llm(ns.requests, ns.concurrency)
        plan.update(requests=ns.requests, llm_levels=ns.concurrency, model=prod.llm_model,
                    ollama=prod.ollama_base_url, estimate=f"~{ns.requests * len(ns.concurrency) * 4.4 / 60:.1f} min "
                    "at the last measured 4.4 s/call (CPU inference)")
        return plan
    if ns.scenario == "redis":
        C.validate_redis_ops(ns.ops)
        plan.update(ops=ns.ops, redis_url=prod.redis_url, tenant=f"stress-{run_id}", ttl_s=C.REDIS_BENCH_TTL_S)
        return plan

    workers = C.validate_workers(ns.server_workers or prod.api_workers)
    port = C.validate_port(ns.port, prod.api_port)
    tenant = f"stress-{run_id}"
    seed = ns.seed if ns.seed is not None else int(time.time()) % 90_000
    plan.update(port=port, server_workers=workers, production_workers=prod.api_workers, tenant=tenant,
                job_timeout_s=ns.job_timeout, seed=seed, kinds=ns.kinds,
                upload_limit_mb=prod.max_file_size_mb,
                server_command=" ".join(server_command(port)),
                env_overrides={k: v for k, v in isolated_env(run_dir, port=port, workers=workers, tenant_id=tenant,
                                                             base={}).items() if k.startswith("PDFI_")})
    phases: list[dict[str, Any]] = []
    if ns.scenario == "baseline":
        phases = [{"name": "baseline", "concurrency": 1, "documents": 1}]
    elif ns.scenario == "batch":
        phases = [{"name": f"batch_{n}", "concurrency": 1, "documents": n, "mode": "sequential uploads, server queue"}
                  for n in C.validate_batch_sizes(ns.sizes)]
    elif ns.scenario == "concurrent":
        if not 1 <= ns.waves <= 3:
            raise C.SafetyError("--waves must be 1..3")
        levels = C.validate_levels(ns.levels, ns.after_run)
        phases = [{"name": f"concurrent_c{lv}", "concurrency": lv, "documents": lv * ns.waves} for lv in levels]
    elif ns.scenario == "large":
        sizes = C.validate_large_sizes(ns.sizes_mb, prod.max_file_size_bytes)
        phases = [{"name": f"large_{mb:g}mb", "concurrency": 1, "documents": 1, "target_mb": mb} for mb in sizes]
        if ns.over_limit:
            phases.append({"name": "over_limit", "concurrency": 1, "documents": 1,
                           "expect": "HTTP 413, never processed"})
    total_docs = sum(p["documents"] for p in phases if p["name"] != "over_limit")
    if ns.source_dir:
        plan["source_dir"] = str(ns.source_dir.resolve())
        plan["documents"] = f"{total_docs} copied real PDF(s) (no ground truth: accuracy reported as n/a)"
        pages = total_docs * 10
        plan["estimate"] = "unknown until copied (depends on the real PDFs); " + _estimate(prod, pages, True)
    else:
        if ns.scenario == "large":
            pages = int(sum(p.get("target_mb", 0) for p in phases) / 5) + len(phases)
            plan["documents"] = "noisy scanned-style pages (~5 MB per 300 DPI page) with ground truth"
            plan["estimate"] = _estimate(prod, pages, True)
        else:
            kinds = [ns.kinds[i % len(ns.kinds)] for i in range(total_docs)]
            pages = sum(PAGES_PER_KIND[k] for k in kinds)
            plan["documents"] = f"{total_docs} unique synthetic PDF(s), {pages} pages, kinds cycled {ns.kinds}"
            plan["estimate"] = _estimate(prod, pages, any(k != "digital" for k in ns.kinds))
    plan["phases"] = phases
    return plan


def print_plan(plan: dict[str, Any], dry_run: bool) -> None:
    print(f"{'DRY RUN - nothing will be created, started or sent' if dry_run else 'STRESS RUN'}: {plan['scenario']}")
    for k, v in plan.items():
        if k in ("env_overrides", "phases"):
            continue
        print(f"  {k:24} {v}")
    if plan.get("phases"):
        print("  phases:")
        for p in plan["phases"]:
            print("    - " + ", ".join(f"{k}={v}" for k, v in p.items()))
    if plan.get("env_overrides"):
        print("  isolated server environment (overrides .env):")
        for k, v in plan["env_overrides"].items():
            print(f"    {k}={v}")
    print("  safety: loopback only; production port refused; run folder must be new; RAM guard "
          f"{plan['ram_soft_pct']}% (stop submitting) / {plan['ram_critical_pct']}% (stop isolated server); "
          "Redis keys never deleted or flushed; Docker untouched")
    if plan.get("production_app_running"):
        print("  WARNING: the production app on its port is running. It shares CPU, Ollama and Redis with this "
              "test and will skew the results; it is not touched.")


# ---------------- execution ----------------

def _write_manifest(run_dir: Path, docs: list[Any], skipped: list[dict[str, Any]] | None = None) -> None:
    rows = [d.to_dict() for d in docs]
    (run_dir / "inputs").mkdir(parents=True, exist_ok=True)
    with (run_dir / "inputs" / "manifest.json").open("x", encoding="utf-8") as fh:
        json.dump({"documents": rows, "skipped": skipped or []}, fh, indent=2, default=str)


def _documents(ns: argparse.Namespace, plan: dict[str, Any], prod: Any, run_dir: Path) -> dict[str, list[Any]]:
    from tests.stress import pdf_factory as F

    inputs = run_dir / "inputs"
    per_phase: dict[str, list[Any]] = {}
    if ns.source_dir:
        docs, skipped = F.copy_sources(ns.source_dir, inputs / "real", prod.max_file_size_bytes)
        need = sum(p["documents"] for p in plan["phases"] if p["name"] != "over_limit")
        if len(docs) < need:
            raise C.SafetyError(f"{need} unique PDFs are needed but {ns.source_dir} has {len(docs)} usable "
                                "(documents are never re-used: the server would skip them as duplicates)")
        it = iter(docs)
        for p in plan["phases"]:
            per_phase[p["name"]] = [next(it) for _ in range(p["documents"])]
        _write_manifest(run_dir, docs, skipped)
        return per_phase
    seed = plan["seed"]
    all_docs = []
    for i, p in enumerate(plan["phases"]):
        out = inputs / p["name"]
        if p["name"] == "over_limit":
            out.mkdir(parents=True)
            docs = [F.make_over_limit(out / "over_limit.pdf", prod.max_file_size_bytes)]
        elif "target_mb" in p:
            out.mkdir(parents=True)
            docs = [F.make_large(out / f"large_{p['target_mb']:g}mb.pdf", int(p["target_mb"] * 2**20),
                                 prod.max_file_size_bytes, seed=seed + i)]
        else:
            docs = F.generate_synthetic(out, p["documents"], tuple(ns.kinds), seed=seed + 1000 * i)
        per_phase[p["name"]] = docs
        all_docs += docs
    F.assert_unique(all_docs)
    _write_manifest(run_dir, all_docs)
    return per_phase


def _execute_documents(ns: argparse.Namespace, plan: dict[str, Any], prod: Any, run_dir: Path) -> tuple[dict[str, Any], list]:
    from tests.stress.client import StressClient
    from tests.stress.monitor import ResourceMonitor
    from tests.stress.report import build_report
    from tests.stress.scenarios import Phase, run_batch, run_concurrent, run_levels
    from tests.stress.server import IsolatedServer

    docs = _documents(ns, plan, prod, run_dir)
    server = IsolatedServer(run_dir, port=plan["port"], workers=plan["server_workers"], tenant_id=plan["tenant"],
                            production_port=prod.api_port)
    monitor = ResourceMonitor(ram_soft_pct=ns.ram_soft, ram_critical_pct=ns.ram_critical,
                              server_pid=lambda: server.pid, on_critical=lambda: server.stop("critical RAM threshold"))
    phases: list[Phase] = []
    monitor.start()
    client = None
    try:
        monitor.set_phase("startup")
        server.start()
        client = StressClient(server.base_url, job_timeout_s=ns.job_timeout)
        print(f"isolated server healthy at {server.base_url} (pid {server.pid})")
        if ns.scenario == "concurrent":
            phases = run_levels(client, [p["concurrency"] for p in plan["phases"]],
                                lambda lv: docs[f"concurrent_c{lv}"], monitor)
        else:
            for p in plan["phases"]:
                if not monitor.may_submit:
                    print(f"  {p['name']}: skipped (RAM guard tripped)")
                    ph = Phase(ns.scenario, p["name"], 1, docs[p["name"]], skipped_reason="RAM guard tripped")
                    phases.append(ph)
                    continue
                print(f"  {p['name']}: {p['documents']} document(s)")
                ph = Phase(ns.scenario, p["name"], 1, docs[p["name"]])
                phases.append(run_batch(client, ph, monitor) if ns.scenario == "batch" else run_concurrent(client, ph, monitor))
    finally:
        monitor.set_phase("shutdown")
        if client:
            client.close()
        server.stop()
        monitor.stop()
    cfg = {k: v for k, v in plan.items() if k not in ("phases", "env_overrides")}
    cfg["server_stopped_reason"] = server.stopped_reason
    return build_report(cfg, phases, monitor.by_phase(), monitor.events), monitor.samples


def _execute_llm(ns: argparse.Namespace, plan: dict[str, Any], prod: Any) -> tuple[dict[str, Any], list]:
    from src.classification.llm import OllamaBackend
    from tests.stress.bench_llm import run_llm_benchmark
    from tests.stress.monitor import ResourceMonitor
    from tests.stress.report import build_report

    if not prod.llm_model:
        raise C.SafetyError("PDFI_LLM_MODEL is not configured")
    backend = OllamaBackend(prod)
    if not backend.is_available():
        raise C.SafetyError(f"Ollama is not reachable at {prod.ollama_base_url}")
    monitor = ResourceMonitor(ram_soft_pct=ns.ram_soft, ram_critical_pct=ns.ram_critical).start()
    try:
        llm = run_llm_benchmark(backend, ns.requests, ns.concurrency,
                                on_level=lambda lv: monitor.set_phase(f"llm_c{lv}"))
    finally:
        monitor.stop()
    cfg = {k: v for k, v in plan.items() if k != "phases"}
    return build_report(cfg, [], monitor.by_phase(), monitor.events, llm=llm), monitor.samples


def _execute_redis(ns: argparse.Namespace, plan: dict[str, Any], prod: Any) -> tuple[dict[str, Any], list]:
    from src.cache.redis_cache import ClassificationCache
    from tests.stress.bench_redis import run_redis_benchmark
    from tests.stress.monitor import ResourceMonitor
    from tests.stress.report import build_report

    cache = ClassificationCache(prod.redis_url, C.REDIS_BENCH_TTL_S, plan["tenant"],
                                socket_timeout=prod.redis_socket_timeout_seconds,
                                connect_timeout=prod.redis_connect_timeout_seconds)
    if not cache.ping():
        raise C.SafetyError(f"Redis is not reachable at {prod.redis_url}")
    monitor = ResourceMonitor(ram_soft_pct=ns.ram_soft, ram_critical_pct=ns.ram_critical).start()
    try:
        monitor.set_phase("redis")
        rb = run_redis_benchmark(cache, ns.ops)
    finally:
        monitor.stop()
    cfg = {k: v for k, v in plan.items() if k != "phases"}
    return build_report(cfg, [], monitor.by_phase(), monitor.events, redis=rb), monitor.samples


def _regenerate(run: Path) -> int:
    from tests.stress.report import to_markdown

    run = run.resolve()
    if C.STRESS_ROOT.resolve() not in run.parents:
        raise C.SafetyError(f"{run} is not a stress run folder")
    report = json.loads((run / "results.json").read_text(encoding="utf-8"))
    out = run / f"report_{datetime.now():%Y%m%dT%H%M%S}.md"
    with out.open("x", encoding="utf-8") as fh:
        fh.write(to_markdown(report))
    print(out)
    return 0


def main(argv: list[str] | None = None) -> int:
    ns = _parser().parse_args(argv)
    try:
        if ns.scenario == "report":
            return _regenerate(ns.run)
        prod = C.production_settings()
        plan = build_plan(ns, prod)
        print_plan(plan, ns.dry_run)
        if ns.dry_run:
            return 0
        from tests.stress.report import write_outputs

        run_dir = Path(plan["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=False)
        if ns.scenario == "llm":
            report, samples = _execute_llm(ns, plan, prod)
        elif ns.scenario == "redis":
            report, samples = _execute_redis(ns, plan, prod)
        else:
            report, samples = _execute_documents(ns, plan, prod, run_dir)
        report["config"]["finished_at"] = datetime.now().isoformat(timespec="seconds")
        for p in write_outputs(run_dir, report, samples):
            print(f"  wrote {p}")
        for b in report["bottlenecks"]:
            print(f"  bottleneck: {b['finding']}")
        return 0
    except C.SafetyError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
