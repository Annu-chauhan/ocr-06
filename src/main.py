"""Command-line entry point (thin): `python -m src.main <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config.settings import Settings, get_settings
from src.monitoring.logger import setup_logging


def _settings(args: argparse.Namespace) -> Settings:
    s = get_settings()
    updates: dict = {}
    if getattr(args, "no_llm", False):
        updates["llm_model"] = None
    if getattr(args, "no_cache", False):
        updates["cache_enabled"] = False
    return s.model_copy(update=updates) if updates else s


def cmd_ingest(args: argparse.Namespace, s: Settings) -> int:
    from src.ingestion import DocumentRegistry, IngestionService

    results = IngestionService(s, DocumentRegistry(s.metadata_dir, s.failed_dir)).ingest_directory(
        Path(args.input) if args.input else None
    )
    counts: dict[str, int] = {}
    for r in results:
        counts[r.metadata.status.value] = counts.get(r.metadata.status.value, 0) + 1
        print(f"{r.metadata.status.value:10} {r.metadata.document_id:18} {r.metadata.filename}"
              f"{'  (' + r.metadata.error + ')' if r.metadata.error else ''}")
    print(f"found={len(results)} " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 0


def cmd_detect(args: argparse.Namespace, s: Settings) -> int:
    import pymupdf

    from src.detection import PageDetector
    from src.ingestion import compute_sha256, make_document_id

    path = Path(args.file)
    with pymupdf.open(path) as doc:
        det = PageDetector(s).detect(doc, make_document_id(compute_sha256(path)))
    print(json.dumps({"document_id": det.document_id, "pages": [
        {"page_number": p.page_number, "page_type": p.page_type.value, "confidence": p.confidence,
         "reasons": p.reasons} for p in det.pages]}, indent=2))
    return 0


def cmd_process(args: argparse.Namespace, s: Settings) -> int:
    from src.ingestion import discover_files
    from src.pipeline import Pipeline

    target = Path(args.input) if args.input else s.input_dir
    paths = [target] if target.is_file() else discover_files(target)
    results, run = Pipeline(s, overwrite=args.force).process_paths(paths)
    for r in results:
        print(f"{r.status.value:22} {r.document_id:18} {r.filename:32} pages={r.page_types} "
              f"review={r.review_items}{'  ERROR: ' + r.error if r.error else ''}")
        not_run = [st.name for st in r.stages if st.status == "not_executed"]
        if r.status.value == "failed" and not_run:
            print(f"{'':22} not executed: {', '.join(not_run)}")
        if r.report_path:
            print(f"{'':22} report: {r.report_path}")
    c = run.classification
    print(
        f"\ndocuments: found={run.documents_found} completed={run.documents_completed} "
        f"with_review={run.documents_with_review} duplicate={run.documents_duplicate} failed={run.documents_failed}\n"
        f"pages: {run.pages_by_type}\n"
        f"classification: elements={c.total_elements} rule={c.rule_based} ambiguous={c.ambiguous_after_rules} "
        f"llm_calls={c.llm_calls} llm_failures={c.llm_failures} cache_hits={c.cache_hits} "
        f"cache_misses={c.cache_misses} cache_errors={c.cache_errors} hit_rate={c.cache_hit_rate:.0%} "
        f"llm_call_reduction={c.llm_call_reduction:.0%}\n"
        f"total time: {run.total_seconds:.2f}s"
    )
    if run.documents_failed:
        print(f"failures (stage + not-executed steps): {s.logs_dir / 'failures.log'}")
    return 1 if run.documents_failed else 0


def cmd_serve(args: argparse.Namespace, s: Settings) -> int:
    import uvicorn

    from src.api.app import create_app

    from src.api.security import bind_allowed

    host, port = args.host or s.api_host, args.port or s.api_port
    if not bind_allowed(s, host):
        print(f"Refusing to listen on {host}: without PDFI_API_AUTH_TOKEN the server only binds to a loopback "
              "address (127.0.0.1 / ::1). Set a token or use --host 127.0.0.1.")
        return 2
    print(f"PDF Document Intelligence UI: http://{host}:{port}")
    uvicorn.run(create_app(s), host=host, port=port, log_level=s.log_level.lower())
    return 0


def cmd_evaluate(args: argparse.Namespace, s: Settings) -> int:
    from src.evaluation.evaluate import run_evaluation

    report, path = run_evaluation(s)
    print(json.dumps(report["summary"], indent=2))
    print(f"\nfull report: {path}")
    return 0


def cmd_ocr_benchmark(args: argparse.Namespace, s: Settings) -> int:
    from src.evaluation.ocr_benchmark import load_configs, run_ocr_benchmark

    configs = load_configs(Path(args.configs)) if args.configs else None
    payload, root = run_ocr_benchmark(s, configs)
    print(json.dumps({name: by_variant.get("ALL") for name, by_variant in payload["summary"].items()}, indent=2))
    print(f"\nresults: {root / 'summary.md'}")
    return 0


def cmd_semantic_benchmark(args: argparse.Namespace, s: Settings) -> int:
    from src.evaluation.semantic_benchmark import run_semantic_benchmark

    _, root = run_semantic_benchmark(s, label=args.label or "")
    print(f"\nresults: {root / 'summary.md'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.main", description="Hybrid PDF Document Intelligence Pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    i = sub.add_parser("ingest", help="validate PDFs and record metadata only (Phase 1)")
    i.add_argument("--input", help="input directory (default: PDFI_INPUT_DIR)")

    d = sub.add_parser("detect", help="print page-level DIGITAL/SCANNED/MIXED/UNKNOWN detection for one PDF")
    d.add_argument("file")

    pr = sub.add_parser("process", help="run the full pipeline on a file or directory")
    pr.add_argument("--input", help="PDF file or directory (default: PDFI_INPUT_DIR)")
    pr.add_argument("--force", action="store_true", help="overwrite existing outputs for these documents")
    pr.add_argument("--no-llm", action="store_true", help="disable LLM: ambiguous elements go to review")
    pr.add_argument("--no-cache", action="store_true", help="disable Redis cache")

    sv = sub.add_parser("serve", help="start the local upload UI + API (FastAPI)")
    sv.add_argument("--host", help="bind address (default: PDFI_API_HOST, 127.0.0.1)")
    sv.add_argument("--port", type=int, help="port (default: PDFI_API_PORT, 8010)")

    sub.add_parser("evaluate", help="run the evaluation harness on synthetic ground-truth PDFs (testing only)")
    ob = sub.add_parser("ocr-benchmark", help="compare OCR configurations on synthetic/degraded PDFs (testing only; "
                                              "no LLM, no Redis; results in a new evaluation/ocr_run_<ts>/ folder)")
    ob.add_argument("--configs", help='JSON file {"name": {"setting": value}} replacing the default configurations')
    sb = sub.add_parser("semantic-benchmark", help="score element classification against manually labelled synthetic "
                                                   "ground truth (testing only; no LLM, no Redis; results in a new "
                                                   "evaluation/semantic_run_<ts>/ folder)")
    sb.add_argument("--label", help="free-text label stored with the run (e.g. baseline)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    s = _settings(args)
    s.ensure_dirs()
    setup_logging(s.logs_dir, s.log_level)
    handlers = {
        "ingest": cmd_ingest, "detect": cmd_detect, "process": cmd_process,
        "serve": cmd_serve, "evaluate": cmd_evaluate, "ocr-benchmark": cmd_ocr_benchmark,
        "semantic-benchmark": cmd_semantic_benchmark,
    }
    return handlers[args.command](args, s)


if __name__ == "__main__":
    sys.exit(main())
