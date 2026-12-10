"""Benchmark report: per-phase metrics, accuracy, resources, bottlenecks, recommendations.

Files are written with exclusive create (mode "x"): an existing report is never overwritten.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from tests.stress.accuracy import aggregate, score_document
from tests.stress.client import Outcome
from tests.stress.scenarios import Phase, phase_meta
from tests.stress.stats import rate, summarize

STAGES_OF_INTEREST = ("parsing", "classification")


def _pipeline_metrics(outs: list[Outcome]) -> dict[str, Any]:
    """LLM / cache figures reported by the pipeline itself for each processed document."""
    llm_calls = llm_failures = hits = misses = read_err = write_err = 0
    llm_ms_total = cache_ms_total = 0.0
    cache_ops = 0
    for o in outs:
        cls = (((o.document or {}).get("metrics") or {}).get("classification")) or {}
        if not cls:
            continue
        llm_calls += cls.get("llm_calls", 0)
        llm_failures += cls.get("llm_failures", 0)
        hits += cls.get("cache_hits", 0)
        misses += cls.get("cache_misses", 0)
        read_err += cls.get("cache_errors", 0)
        write_err += cls.get("cache_write_errors", 0)
        lat = cls.get("llm_latency") or {}
        if lat.get("count") and lat.get("mean_ms") is not None:
            llm_ms_total += lat["count"] * lat["mean_ms"]
        cl = cls.get("cache_latency") or {}
        if cl.get("count") and cl.get("mean_ms") is not None:
            cache_ms_total += cl["count"] * cl["mean_ms"]
            cache_ops += cl["count"]
    lookups = hits + misses + read_err
    return {
        "llm_calls": llm_calls, "llm_failures": llm_failures,
        "llm_time_s": round(llm_ms_total / 1000, 3),
        "llm_mean_latency_s": round(llm_ms_total / llm_calls / 1000, 3) if llm_calls else None,
        "cache_hits": hits, "cache_misses": misses, "cache_read_errors": read_err, "cache_write_errors": write_err,
        "cache_hit_rate": round(hits / lookups, 4) if lookups else None,
        "redis_ops": cache_ops, "redis_time_s": round(cache_ms_total / 1000, 4),
        "redis_mean_latency_ms": round(cache_ms_total / cache_ops, 3) if cache_ops else None,
    }


def phase_summary(p: Phase) -> dict[str, Any]:
    outs = p.outcomes
    processed = [o for o in outs if o.e2e_s is not None]
    ok = [o for o in outs if o.ok]
    submitted = [o for o in outs if o.job_status != "not_submitted"]
    pages_done = sum(o.pages or 0 for o in ok if not o.expected_rejection)
    stage_totals = {s: round(sum((o.stages.get(s) or 0) for o in processed), 3) for s in STAGES_OF_INTEREST}
    total_proc = sum(o.processing_s or 0 for o in processed)
    return {
        "documents": len(outs), "pages": sum(o.pages or 0 for o in outs),
        "total_requests": len(submitted), "successful": len(ok), "failed": len(submitted) - len(ok),
        "not_submitted": len(outs) - len(submitted),
        "failure_rate": round((len(submitted) - len(ok)) / len(submitted), 4) if submitted else None,
        "http_status_codes": dict(Counter(str(o.http_status) for o in submitted)),
        "job_status": dict(Counter(o.job_status for o in outs)),
        "upload_latency_s": summarize(o.upload_s for o in submitted if o.upload_s is not None),
        "end_to_end_latency_s": summarize(o.e2e_s for o in processed),
        "processing_s": summarize(o.processing_s for o in processed),
        "queue_wait_s": summarize(o.queue_wait_s for o in processed),
        "ocr_parsing_s": summarize(o.stages.get("parsing") for o in processed if o.stages.get("parsing") is not None),
        "classification_s": summarize(o.stages.get("classification") for o in processed
                                      if o.stages.get("classification") is not None),
        "stage_totals_s": stage_totals,
        "stage_share": {s: round(v / total_proc, 4) if total_proc else None for s, v in stage_totals.items()},
        "wall_s": p.wall_s,
        "throughput_docs_per_min": rate(len(ok) * 60, p.wall_s),
        "pages_per_s": rate(pages_done, p.wall_s),
        "pipeline": _pipeline_metrics(processed),
    }


def bottlenecks(report: dict[str, Any]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    phases = [p for p in report.get("phases", []) if p["summary"]["end_to_end_latency_s"]["count"]]

    def add(key: str, finding: str, rec: str) -> None:
        if key not in {f["key"] for f in found}:
            found.append({"key": key, "finding": finding, "recommendation": rec})

    for p in phases:
        s = p["summary"]
        share = s["stage_share"]
        if (share.get("classification") or 0) > 0.5:
            add("llm", f"{p['name']}: classification (local LLM) is {share['classification']:.0%} of processing time",
                "Reduce LLM calls (skip junk/very short OCR fragments, normalise cache keys), cap prompt/answer "
                "length, or batch several elements per call.")
        if (share.get("parsing") or 0) > 0.4:
            add("ocr", f"{p['name']}: parsing/OCR is {share['parsing']:.0%} of processing time",
                "OCR only content regions, consider 200 DPI for large scans, or OCR pages in parallel processes.")
        q, e = s["queue_wait_s"]["p50"], s["processing_s"]["p50"]
        if p["concurrency"] > 1 and q is not None and e and q > e:
            add("queue", f"{p['name']}: median queue wait {q}s exceeds median processing {e}s",
                "Jobs wait for the server worker pool (PDFI_API_WORKERS); more workers only help if CPU and "
                "Ollama have headroom - compare the resource figures first.")
        if s["failed"]:
            add(f"fail_{p['name']}", f"{p['name']}: {s['failed']} failed request(s), codes {s['http_status_codes']}",
                "Inspect results.csv errors and the isolated server logs before increasing load.")
        pl = s["pipeline"]
        if pl["cache_read_errors"] or pl["cache_write_errors"]:
            add("redis_err", f"{p['name']}: Redis read errors {pl['cache_read_errors']}, write errors {pl['cache_write_errors']}",
                "Correlate with CPU peaks; consider a larger Redis socket timeout (PDFI_REDIS_SOCKET_TIMEOUT_SECONDS).")
    conc = sorted((p for p in phases if p["scenario"] == "concurrent"), key=lambda p: p["concurrency"])
    if len(conc) >= 2:
        a, b = conc[0]["summary"], conc[-1]["summary"]
        ta, tb = a["throughput_docs_per_min"], b["throughput_docs_per_min"]
        if ta and tb and tb < ta * 1.2:
            add("scaling", f"throughput barely changes from concurrency {conc[0]['concurrency']} ({ta}/min) "
                f"to {conc[-1]['concurrency']} ({tb}/min)",
                "Work is serialised (single worker, CPU-bound OCR or a single Ollama runner); extra concurrency "
                "only adds waiting time.")
    for name, r in (report.get("resources") or {}).items():
        if (r.get("system_cpu_pct", {}).get("peak") or 0) >= 90:
            add("cpu", f"{name}: system CPU peaked at {r['system_cpu_pct']['peak']}%",
                "CPU-bound: avoid raising concurrency; reduce OCR area / LLM calls instead.")
        if (r.get("system_ram_pct", {}).get("peak") or 0) >= report["config"]["ram_soft_pct"]:
            add("ram", f"{name}: RAM peaked at {r['system_ram_pct']['peak']}%",
                "Memory-bound: keep concurrency low; check Ollama and server RSS.")
    llm = report.get("llm_benchmark")
    if llm and llm.get("levels"):
        lv = llm["levels"]
        if len(lv) >= 2 and lv[-1]["throughput_rps"] and lv[0]["throughput_rps"] \
                and lv[-1]["throughput_rps"] < lv[0]["throughput_rps"] * 1.2:
            add("ollama_serial", "Ollama throughput does not grow with parallel requests",
                "Ollama serves requests one at a time on this machine (CPU); parallel LLM calls will not help.")
    rb = report.get("redis_benchmark")
    if rb and rb.get("phases"):
        p99 = max((ph["latency_ms"]["p99"] or 0) for ph in rb["phases"].values())
        if p99 > 50:
            add("redis_lat", f"Redis p99 latency {p99} ms", "Check host contention (Docker/WSL) during runs.")
    if not found:
        found.append({"key": "none", "finding": "no bottleneck rule fired for the measured phases",
                      "recommendation": "Collect more phases (larger batches / higher levels) before tuning."})
    return found


def build_report(config: dict[str, Any], phases: list[Phase], resources: dict[str, Any],
                 events: list[dict[str, Any]], llm: dict[str, Any] | None = None,
                 redis: dict[str, Any] | None = None) -> dict[str, Any]:
    truth = {d.path.name: d.truth for p in phases for d in p.docs}
    rows, per_phase = [], []
    all_scores = []
    for p in phases:
        scores = [score_document(o.document, truth.get(o.file)) for o in p.outcomes
                  if o.e2e_s is not None and not o.expected_rejection]
        all_scores += scores
        per_phase.append({**phase_meta(p), "summary": phase_summary(p), "accuracy": aggregate(scores)})
        rows += [o.row() for o in p.outcomes]
    report = {
        "config": config,
        "inputs": [d.to_dict() | {"truth": None} for p in phases for d in p.docs],
        "phases": per_phase,
        "accuracy_overall": aggregate(all_scores) if all_scores else None,
        "resources": resources,
        "resource_events": events,
        "llm_benchmark": llm,
        "redis_benchmark": redis,
        "documents": rows,
    }
    report["bottlenecks"] = bottlenecks(report)
    return report


def _fmt(v: Any) -> str:
    return "n/a" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))


def to_markdown(r: dict[str, Any]) -> str:
    c = r["config"]
    md = [f"# Stress test report - {c['scenario']} ({c['run_id']})", "",
          "## 1. Test configuration", ""]
    md += [f"- **{k}**: {_fmt(v)}" for k, v in c.items()]
    inputs = r.get("inputs", [])
    md += ["", "## 2-3. Documents and pages", "",
           f"- PDFs: {len(inputs)} | pages: {sum(i['pages'] or 0 for i in inputs)} | "
           f"size: {sum(i['size_bytes'] for i in inputs) / 2**20:.1f} MB", ""]
    if r["phases"]:
        md += ["## 4-9. Phases (concurrency, latency, throughput, failures)", "",
               "| phase | conc | docs | pages | ok | failed | not sent | upload p50 s | e2e mean s | e2e p50 | p90 | p95 | p99 "
               "| queue p50 s | docs/min | pages/s |", "|" + "---|" * 16]
        for p in r["phases"]:
            s = p["summary"]
            u, e, q = s["upload_latency_s"], s["end_to_end_latency_s"], s["queue_wait_s"]
            md.append("| " + " | ".join(_fmt(x) for x in (
                p["name"], p["concurrency"], s["documents"], s["pages"], s["successful"], s["failed"],
                s["not_submitted"], u["p50"], e["mean"], e["p50"], e["p90"], e["p95"], e["p99"], q["p50"],
                s["throughput_docs_per_min"], s["pages_per_s"])) + " |")
        md += ["", "_Upload latency = HTTP upload + validation + storage. End-to-end = upload start until the "
               "job finished (poll resolution ~1 s). Queue wait = end-to-end - upload - pipeline stage time._", ""]
        md += ["## 10-12. OCR, LLM and Redis inside the pipeline", "",
               "| phase | OCR/parsing p50 s | classification p50 s | LLM calls | LLM mean s | cache hit rate "
               "| Redis ops | Redis mean ms | cache read/write errors |", "|" + "---|" * 9]
        for p in r["phases"]:
            s, pl = p["summary"], p["summary"]["pipeline"]
            md.append("| " + " | ".join(_fmt(x) for x in (
                p["name"], s["ocr_parsing_s"]["p50"], s["classification_s"]["p50"], pl["llm_calls"],
                pl["llm_mean_latency_s"], pl["cache_hit_rate"], pl["redis_ops"], pl["redis_mean_latency_ms"],
                f"{pl['cache_read_errors']}/{pl['cache_write_errors']}")) + " |")
        md.append("")
    if r.get("resources"):
        md += ["## 8. CPU and RAM (avg / peak; process CPU as % of the whole machine)", "",
               "| phase | system CPU % | system RAM % | server CPU % | server RSS MB | Ollama CPU % | Ollama RSS MB |",
               "|" + "---|" * 7]
        for name, x in r["resources"].items():
            md.append("| " + " | ".join([name] + [f"{_fmt(x.get(k, {}).get('avg'))} / {_fmt(x.get(k, {}).get('peak'))}" for k in (
                "system_cpu_pct", "system_ram_pct", "server_cpu_pct", "server_rss_mb", "ollama_cpu_pct",
                "ollama_rss_mb")]) + " |")
        md.append("")
    trips = [e for e in r.get("resource_events", []) if e["event"].startswith("ram_")]
    md += [f"- RAM guard events: {trips or 'none'}", ""]
    acc = r.get("accuracy_overall")
    if acc:
        md += ["## Accuracy", ""]
        if acc.get("note"):
            md.append(f"_{acc['note']}_")
        md += [f"- Page detection accuracy: {_fmt(acc['page_detection_accuracy'])}",
               f"- Text extraction (by page type): {acc['text_extraction'] or 'n/a'}",
               f"- Table cell accuracy: {acc['table_cell_accuracy'] or 'n/a'}",
               f"- Classification P/R/F1: {acc['classification'] or 'n/a'}",
               f"- Validation failure rate: {_fmt(acc['validation_failure_rate'])} "
               f"({acc['validation_errors']} errors / {acc['records_checked']} records)",
               f"- Review items: {acc['review_items']}", ""]
    if r.get("llm_benchmark"):
        lb = r["llm_benchmark"]
        md += ["## 11. LLM benchmark (direct Ollama)", "", f"Model: {lb.get('model_id')}", "",
               "| concurrency | requests | ok | failed | mean s | p50 | p95 | p99 | req/s | errors |", "|" + "---|" * 10]
        for lv in lb["levels"]:
            la = lv["latency_s"]
            md.append("| " + " | ".join(_fmt(x) for x in (lv["concurrency"], lv["requests"], lv["successful"],
                      lv["failed"], la["mean"], la["p50"], la["p95"], la["p99"], lv["throughput_rps"],
                      lv["errors"] or "")) + " |")
        md.append("")
    if r.get("redis_benchmark"):
        rb = r["redis_benchmark"]
        md += ["## 12. Redis benchmark", "", f"Tenant `{rb['tenant']}`, TTL {rb['ttl_s']} s (keys expire; nothing deleted).",
               "", "| op | count | outcomes | mean ms | p50 | p95 | p99 | ops/s |", "|" + "---|" * 8]
        for name, ph in rb["phases"].items():
            la = ph["latency_ms"]
            md.append("| " + " | ".join(_fmt(x) for x in (name, ph["ops"], ph["outcomes"], la["mean"], la["p50"],
                                                             la["p95"], la["p99"], ph["ops_per_s"])) + " |")
        md += ["", f"Hits {rb['cache_hits']}, misses {rb['cache_misses']}, read errors {rb['read_errors']}, "
               f"write errors {rb['write_errors']}, hit rate {_fmt(rb['hit_rate'])} ({rb['note']}).", ""]
    md += ["## 13-14. Bottlenecks and recommendations", ""]
    md += [f"- **{b['finding']}** -> {b['recommendation']}" for b in r["bottlenecks"]]
    return "\n".join(md) + "\n"


def _write_x(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8", newline="") as fh:
        fh.write(text)


def write_outputs(run_dir: Path, report: dict[str, Any], samples: list[dict[str, Any]],
                  md_name: str = "report.md") -> list[Path]:
    paths = []
    p = run_dir / "results.json"
    _write_x(p, json.dumps(report, indent=2, default=str))
    paths.append(p)
    if report["documents"]:
        p = run_dir / "results.csv"
        with p.open("x", encoding="utf-8", newline="") as fh:
            keys = [k for k in report["documents"][0] if k != "stages"] + [f"stage_{s}" for s in STAGES_OF_INTEREST]
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for row in report["documents"]:
                w.writerow(row | {f"stage_{s}": (row.get("stages") or {}).get(s) for s in STAGES_OF_INTEREST})
        paths.append(p)
    if report["phases"]:
        p = run_dir / "phases.csv"
        with p.open("x", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["phase", "concurrency", "documents", "pages", "requests", "successful", "failed",
                        "not_submitted", "failure_rate", "upload_p50_s", "e2e_mean_s", "e2e_p50_s", "e2e_p90_s",
                        "e2e_p95_s", "e2e_p99_s", "queue_p50_s", "ocr_p50_s", "classification_p50_s",
                        "docs_per_min", "pages_per_s", "llm_calls", "cache_hit_rate", "wall_s"])
            for ph in report["phases"]:
                s = ph["summary"]
                e = s["end_to_end_latency_s"]
                w.writerow([ph["name"], ph["concurrency"], s["documents"], s["pages"], s["total_requests"],
                            s["successful"], s["failed"], s["not_submitted"], s["failure_rate"],
                            s["upload_latency_s"]["p50"], e["mean"], e["p50"], e["p90"], e["p95"], e["p99"],
                            s["queue_wait_s"]["p50"], s["ocr_parsing_s"]["p50"], s["classification_s"]["p50"],
                            s["throughput_docs_per_min"], s["pages_per_s"], s["pipeline"]["llm_calls"],
                            s["pipeline"]["cache_hit_rate"], s["wall_s"]])
        paths.append(p)
    if samples:
        p = run_dir / "resource_samples.csv"
        with p.open("x", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(samples[0]))
            w.writeheader()
            w.writerows(samples)
        paths.append(p)
    p = run_dir / md_name
    _write_x(p, to_markdown(report))
    paths.append(p)
    return paths
