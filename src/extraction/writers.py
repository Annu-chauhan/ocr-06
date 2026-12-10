"""Output storage: structured -> JSON/CSV/Excel, unstructured -> Markdown/TXT/JSON, review -> JSON.

Never overwrites existing outputs unless `overwrite=True` (CLI --force). Writes are atomic and
retried on OSError (e.g. a CSV/XLSX opened in Excel on Windows).
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.settings import Settings
from src.extraction.unstructured import UNRELIABLE_NOTE, UNRELIABLE_TITLE, to_markdown, to_text
from src.models.document import utc_now
from src.models.records import StructuredOutput, UnstructuredOutput
from src.utils.fileio import atomic_write_bytes, atomic_write_text, with_retries

LONG_COLUMNS = ["document_id", "page_number", "element_id", "source", "record_type",
                "table_index", "row_index", "field", "value"]


def structured_long_rows(out: StructuredOutput) -> list[dict[str, Any]]:
    """Lossless 'long' representation of every structured value with provenance."""
    rows: list[dict[str, Any]] = []
    for t in out.tables:
        p = t.provenance
        for ri, row in enumerate(t.rows):
            for ci, col in enumerate(t.header):
                rows.append({**_prov(p), "record_type": "table_cell", "table_index": t.table_index,
                             "row_index": ri, "field": col, "value": row[ci] if ci < len(row) else None})
    for kv in out.key_values:
        rows.append({**_prov(kv.provenance), "record_type": "key_value", "table_index": None,
                     "row_index": None, "field": kv.key, "value": kv.value})
    for raw in out.raw_records:
        rows.append({**_prov(raw.provenance), "record_type": "raw_record", "table_index": None,
                     "row_index": None, "field": None, "value": raw.text})
    return rows


def _prov(p: Any) -> dict[str, Any]:
    return {"document_id": p.document_id, "page_number": p.page_number, "element_id": p.element_id,
            "source": p.source.value}


def _table_frame(header: list[str], rows: list[list[str | None]]) -> pd.DataFrame:
    width = len(header)
    padded = [(list(r) + [None] * width)[:width] for r in rows]
    return pd.DataFrame(padded, columns=header)


def _txt_table(header: list[Any], rows: list[list[Any]], max_cell: int = 60) -> list[str]:
    def cell(v: Any) -> str:
        s = "" if v is None else " ".join(str(v).split())
        return s if len(s) <= max_cell else s[: max_cell - 1] + "…"

    grid = [[cell(h) for h in header]] + [[cell(v) for v in r] for r in rows]
    width = max(len(r) for r in grid)
    grid = [r + [""] * (width - len(r)) for r in grid]
    widths = [max(len(r[i]) for r in grid) for i in range(width)]
    fmt = lambda r: "  " + " | ".join(v.ljust(widths[i]) for i, v in enumerate(r)).rstrip()  # noqa: E731
    return [fmt(grid[0]), "  " + "-+-".join("-" * w for w in widths), *(fmt(r) for r in grid[1:])]


def report_to_text(report: dict[str, Any]) -> str:
    """Readable version of the document report. Only values present in the report are printed;
    anything a stage did not produce is shown as 'not produced'."""
    out: list[str] = []
    add = out.append

    def section(title: str) -> None:
        add("")
        add(title)
        add("=" * len(title))

    meta = report.get("metadata") or {}
    add(f"Document report: {report.get('filename')} ({report.get('document_id')})")
    add(f"Status:    {str(report.get('status', '')).upper()}")
    add(f"Generated: {report.get('generated_at')}")
    if report.get("error"):
        add(f"Error:     {report['error']}")
    if meta:
        add(f"Pages: {meta.get('page_count')} · size {meta.get('file_size_bytes')} bytes · "
            f"PDF {meta.get('pdf_version') or '?'} · sha256 {meta.get('sha256')}")

    section("Processing stages")
    stages = report.get("stages") or []
    add_rows = [[s["name"], s["status"].replace("_", " "),
                 f"{s['seconds']:.3f}s" if s.get("seconds") is not None else "",
                 s.get("error") or s.get("reason") or ""] for s in stages]
    out.extend(_txt_table(["Stage", "Status", "Time", "Error / reason"], add_rows, max_cell=120))
    failed = next((s for s in stages if s["status"] == "failed"), None)
    not_run = [s["name"] for s in stages if s["status"] == "not_executed"]
    if failed:
        add(f"  FAILED at stage: {failed['name']}")
    if not_run:
        add(f"  Not executed:    {', '.join(not_run)}")

    if meta.get("warnings"):
        section("Ingestion warnings")
        out.extend(f"  - {w}" for w in meta["warnings"])

    section("Pages")
    pages = (report.get("pages") or {}).get("pages") or []
    if pages:
        out.extend(_txt_table(["Page", "Type", "Confidence", "Visible chars", "Image coverage", "Reasons"], [
            [p["page_number"], p["page_type"], p["confidence"], p["signals"].get("visible_text_chars"),
             p["signals"].get("image_area_ratio"), "; ".join(p.get("reasons", []))] for p in pages], max_cell=90))
    else:
        add("  not produced")

    quality = report.get("ocr_quality")
    if quality:
        section("OCR quality")
        out.extend(_txt_table(["Page", "Mean word conf.", "Words", "OCR elements", "Unreliable", "Page warning"], [
            [q["page_number"], q["mean_word_confidence"], q["words"], q["ocr_elements"], q["unreliable_elements"],
             "possible handwriting / illegible scan" if q.get("unreliable_page") else ""] for q in quality],
            max_cell=60))
        for q in quality:
            out.extend(f"  - p.{q['page_number']}: {wn}" for wn in q.get("warnings", []))

    section("Metrics")
    m = report.get("metrics")
    if m:
        add(f"  page types: {m.get('page_types')}")
        add(f"  review items: {m.get('review_items')} · validation: {m.get('validation')}")
        add(f"  stage timings (s): {m.get('timings_seconds')}")
        c = m.get("classification") or {}
        add(f"  classification: elements={c.get('total_elements')} rule={c.get('rule_based')} "
            f"ambiguous={c.get('ambiguous_after_rules')} llm_calls={c.get('llm_calls')} "
            f"llm_failures={c.get('llm_failures')} cache_hits={c.get('cache_hits')} "
            f"cache_misses={c.get('cache_misses')} cache_errors={c.get('cache_errors')} "
            f"cache_bypassed={c.get('cache_bypassed', 0)} cache_recoveries={c.get('cache_recoveries', 0)} "
            f"hit_rate={c.get('cache_hit_rate')} sent_to_review={c.get('sent_to_review')} "
            f"ocr_unreliable={c.get('ocr_unreliable', 0)} llm_skipped_unreliable_ocr={c.get('llm_skipped_unreliable_ocr', 0)}")
    else:
        add("  not produced")

    section("Structured content")
    s = report.get("structured")
    if s is None:
        add("  not produced")
    elif not (s.get("tables") or s.get("key_values") or s.get("raw_records")):
        add("  none detected")
    else:
        for t in s.get("tables", []):
            p = t["provenance"]
            add(f"  Table {t['table_index']} (page {p['page_number']}, {p['element_id']}, {p['source']})")
            out.extend(_txt_table(t["header"], t["rows"]))
            add("")
        if s.get("key_values"):
            add("  Key-value fields")
            out.extend(_txt_table(["Key", "Value", "Page", "Element"], [
                [k["key"], k["value"], k["provenance"]["page_number"], k["provenance"]["element_id"]]
                for k in s["key_values"]]))
        if s.get("raw_records"):
            add("  Unparsed structured records")
            out.extend(f"  - (p.{r['provenance']['page_number']}) {r['text']}" for r in s["raw_records"])

    section("Text")
    u = report.get("unstructured")
    if u is None:
        add("  not produced")
    elif not u.get("sections") and not u.get("unreliable_ocr"):
        add("  none extracted")
    else:
        if u.get("title"):
            add(f"  # {u['title']}")
        for sec in u["sections"]:
            if sec.get("heading") and sec["heading"] != u.get("title"):
                add(f"  ## {sec['heading']}")
            for para in sec.get("paragraphs", []):
                add(f"  {para['text']}")
                add(f"    [p.{para['page_number']} · {para['element_id']}"
                    f"{' · needs review' if para.get('needs_review') else ''}]")
        if u.get("unreliable_ocr"):
            add("")
            add(f"  {UNRELIABLE_TITLE.upper()}")
            add(f"  {UNRELIABLE_NOTE}")
            for x in u["unreliable_ocr"]:
                conf = x.get("ocr_confidence")
                add(f"    [p.{x['page_number']} · {x['element_id']} · OCR confidence "
                    f"{'n/a' if conf is None else f'{conf:.2f}'}]")
                out.extend(f"    | {ln}" for ln in (x.get("text") or "").splitlines())

    section("Classification")
    cls = (report.get("classification") or {}).get("elements")
    if cls:
        out.extend(_txt_table(["Element", "Page", "Layout", "Source", "Category", "Method", "Conf.", "Review", "Content"], [
            [e["element_id"], e["page_number"], e["element_type"], e["source"], e["category"], e["method"],
             e["confidence"], "yes" if e.get("needs_review") else "", e.get("content_preview")] for e in cls], max_cell=50))
    else:
        add("  not produced")

    section("Validation issues")
    v = report.get("validation")
    if v is None:
        add("  not produced")
    elif not v.get("issues"):
        add(f"  none ({v.get('records_checked', 0)} records checked)")
    else:
        out.extend(_txt_table(["Severity", "Code", "Page", "Element", "Message"], [
            [i["severity"], i["code"], i.get("page_number"), i.get("element_id"), i["message"]]
            for i in v["issues"]], max_cell=90))

    section("Review items")
    r = report.get("review")
    items = (r or {}).get("items") or []
    if r is None and report.get("status") == "failed":
        add("  not produced")
    elif not items:
        add("  nothing routed to review")
    else:
        out.extend(_txt_table(["Reason", "Page", "Element", "Detail", "Content"], [
            [i["reason"], i.get("page_number"), i.get("element_id"),
             f"{i['issue']['code']}: {i['issue']['message']}" if i.get("issue") else (i.get("classification") or {}).get("reason"),
             i.get("content")] for i in items], max_cell=60))

    section("Output files")
    files = report.get("outputs") or []
    out.extend(f"  {f}" for f in files) if files else add("  none written")
    return "\n".join(out) + "\n"


class OutputWriter:
    def __init__(self, settings: Settings, overwrite: bool = False) -> None:
        self.settings = settings
        self.overwrite = overwrite

    def _write_text(self, path: Path, text: str) -> Path:
        with_retries(lambda: atomic_write_text(path, text, overwrite=self.overwrite),
                     retries=self.settings.output_write_retries,
                     delay=self.settings.output_write_retry_delay_seconds, what=str(path))
        return path

    def _write_bytes(self, path: Path, data: bytes) -> Path:
        with_retries(lambda: atomic_write_bytes(path, data, overwrite=self.overwrite),
                     retries=self.settings.output_write_retries,
                     delay=self.settings.output_write_retry_delay_seconds, what=str(path))
        return path

    def check_targets_free(self, document_id: str) -> list[Path]:
        """Existing outputs for this document (writing would overwrite them)."""
        candidates = [
            *(self.settings.structured_dir / f"{document_id}.{ext}" for ext in ("json", "csv", "xlsx")),
            *(self.settings.unstructured_dir / f"{document_id}.{ext}" for ext in ("md", "txt", "json")),
            self.settings.review_dir / f"{document_id}_review.json",
        ]
        return [p for p in candidates if p.exists()]

    def archive_existing(self, document_id: str) -> list[Path]:
        """Before a --force rerun: move previous outputs to output/superseded/<ts>/ (never deleted),
        so no stale file (e.g. an old review file) survives next to the new results."""
        # Reports are not "targets" (a failed document may always be retried), but the previous
        # report is archived together with the outputs it describes.
        existing = self.check_targets_free(document_id)
        if not existing:
            return []
        existing += [p for p in self.report_paths(document_id) if p.exists()]
        ts = utc_now().strftime("%Y%m%dT%H%M%S%f")
        moved = []
        for p in existing:
            dest = self.settings.output_dir / "superseded" / ts / p.parent.name / p.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with_retries(lambda p=p, dest=dest: p.replace(dest), retries=self.settings.output_write_retries,
                     delay=self.settings.output_write_retry_delay_seconds, what=str(p))
            moved.append(dest)
        return moved

    def write_structured(self, out: StructuredOutput) -> list[Path]:
        base = self.settings.structured_dir / out.document_id
        long_rows = structured_long_rows(out)
        long_df = pd.DataFrame(long_rows, columns=LONG_COLUMNS).astype(
            {"page_number": "Int64", "table_index": "Int64", "row_index": "Int64"}
        )

        xlsx = io.BytesIO()
        with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
            pd.DataFrame([{
                "document_id": out.document_id, "tables": len(out.tables),
                "key_values": len(out.key_values), "raw_records": len(out.raw_records),
            }]).to_excel(xw, sheet_name="summary", index=False)
            pd.DataFrame(
                [{**_prov(kv.provenance), "key": kv.key, "value": kv.value} for kv in out.key_values],
                columns=["document_id", "page_number", "element_id", "source", "key", "value"],
            ).to_excel(xw, sheet_name="key_values", index=False)
            for t in out.tables:
                sheet = f"table_{t.table_index}_p{t.provenance.page_number}"[:31]
                _table_frame(t.header, t.rows).to_excel(xw, sheet_name=sheet, index=False)
            long_df.to_excel(xw, sheet_name="all_records", index=False)

        return [
            self._write_text(base.with_suffix(".json"), out.model_dump_json(indent=2)),
            self._write_text(base.with_suffix(".csv"), long_df.to_csv(index=False)),
            self._write_bytes(base.with_suffix(".xlsx"), xlsx.getvalue()),
        ]

    def write_unstructured(self, out: UnstructuredOutput) -> list[Path]:
        base = self.settings.unstructured_dir / out.document_id
        return [
            self._write_text(base.with_suffix(".md"), to_markdown(out)),
            self._write_text(base.with_suffix(".txt"), to_text(out)),
            self._write_text(base.with_suffix(".json"), out.model_dump_json(indent=2)),
        ]

    def write_review(self, document_id: str, payload: dict[str, Any]) -> Path:
        path = self.settings.review_dir / f"{document_id}_review.json"
        return self._write_text(path, json.dumps(payload, indent=2, default=str, ensure_ascii=False))

    def report_paths(self, document_id: str) -> tuple[Path, Path]:
        base = self.settings.reports_dir / f"{document_id}_report"
        return base.with_suffix(".json"), base.with_suffix(".txt")

    def write_report(self, document_id: str, report: dict[str, Any]) -> list[Path]:
        """Combined per-document report (JSON + readable TXT). Like metadata it is run state:
        rewritten on every run of the document, so it always describes the latest attempt."""
        json_path, txt_path = self.report_paths(document_id)
        texts = ((json_path, json.dumps(report, indent=2, default=str, ensure_ascii=False)),
                 (txt_path, report_to_text(report)))
        for path, text in texts:
            with_retries(lambda path=path, text=text: atomic_write_text(path, text, overwrite=True),
                         retries=self.settings.output_write_retries,
                     delay=self.settings.output_write_retry_delay_seconds, what=str(path))
        return [json_path, txt_path]

    def write_metadata(self, name: str, payload: Any) -> Path:
        """Intermediate artefacts (detection, normalized extraction, metrics) are run state: updated in place."""
        path = self.settings.metadata_dir / name
        text = payload.model_dump_json(indent=2) if hasattr(payload, "model_dump_json") else json.dumps(
            payload, indent=2, default=str, ensure_ascii=False)
        with_retries(lambda: atomic_write_text(path, text, overwrite=True),
                     retries=self.settings.output_write_retries,
                     delay=self.settings.output_write_retry_delay_seconds, what=str(path))
        return path
