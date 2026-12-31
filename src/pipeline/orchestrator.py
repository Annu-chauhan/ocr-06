"""End-to-end pipeline: ingest -> detect -> parse -> layout -> classify -> extract -> validate -> store.

Each stage is a separate module; this class only wires them together, tracks status/timing,
and guarantees that every failure is recorded (never silently ignored).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pymupdf
from pydantic import BaseModel, Field

from src.classification.service import ClassificationService, build_classification_service
from src.config.settings import Settings
from src.detection import PageDetector
from src.extraction import OutputWriter, extract_structured, extract_unstructured
from src.ingestion import DocumentRegistry, IngestionService, discover_files
from src.layout import LayoutAnalyzer
from src.models.detection import PageType
from src.models.document import ProcessingStatus, utc_now
from src.models.elements import OCR_UNRELIABLE_PAGE
from src.models.records import Severity, ValidationReport
from src.monitoring.audit import get_network_monitor
from src.monitoring.privacy import run_record
from src.monitoring.version import pipeline_fingerprint
from src.monitoring.metrics import ClassificationMetrics, ClassificationProgress, RunMetrics, StageTimer
from src.monitoring.stage_trace import STAGES, StageRecord, StageTrace
from src.parsing import DocumentParser
from src.validation import (
    build_review_items,
    check_preservation,
    review_element_ids,
    validate_extraction,
    validate_structured,
    validate_unstructured,
)

logger = logging.getLogger(__name__)

__all__ = ["STAGES", "DocumentRunResult", "Pipeline", "ProgressCallback", "StageCallback"]
StageCallback = Callable[[str, str], None]  # (stage, "running" | "done" | "failed")
ProgressCallback = Callable[[ClassificationProgress], None]  # element-level classification progress
FAILURES_LOG = "failures.log"
_failures_log_lock = threading.Lock()


class DocumentRunResult(BaseModel):
    document_id: str
    filename: str
    status: ProcessingStatus
    error: str | None = None
    outputs: list[str] = Field(default_factory=list)
    review_items: int = 0
    page_types: dict[str, int] = Field(default_factory=dict)
    timings: dict[str, float] = Field(default_factory=dict)
    classification: ClassificationMetrics = Field(default_factory=ClassificationMetrics)
    validation_errors: int = 0
    validation_warnings: int = 0
    records_checked: int = 0
    stages: list[StageRecord] = Field(default_factory=list)  # completed / failed / not_executed per stage
    report_path: str | None = None
    artifacts: Any = Field(default=None, exclude=True)  # in-memory objects for evaluation


class Pipeline:
    def __init__(
        self, settings: Settings, classifier: ClassificationService | None = None, overwrite: bool = False,
        owner: str | None = None,
    ) -> None:
        settings.ensure_dirs()
        self.settings = settings
        self.registry = DocumentRegistry(settings.metadata_dir, settings.failed_dir)
        self.ingestion = IngestionService(settings, self.registry)
        self.detector = PageDetector(settings)
        self.parser = DocumentParser(settings)
        self.layout = LayoutAnalyzer()
        self.classifier = classifier or build_classification_service(settings)
        self.writer = OutputWriter(settings, overwrite=overwrite)
        self.overwrite = overwrite
        # Recorded on the PROCESSING status so a restarted API server can tell orphaned documents
        # (owner "api:<pid>") from documents a separate CLI run may still be processing ("cli:<pid>").
        self.owner = owner or f"cli:{os.getpid()}"

    @staticmethod
    @contextmanager
    def _stage(
        timer: StageTimer, trace: StageTrace, on_stage: StageCallback | None, name: str
    ) -> Iterator[None]:
        """Time a stage, record it in the trace and report real progress to an optional observer."""
        if on_stage:
            on_stage(name, "running")
        start = time.perf_counter()
        try:
            with timer.time(name):
                yield
        except Exception as exc:
            trace.fail(name, f"{type(exc).__name__}: {exc}", round(time.perf_counter() - start, 4))
            if on_stage:
                on_stage(name, "failed")
            raise
        trace.complete(name, round(time.perf_counter() - start, 4))
        if on_stage:
            on_stage(name, "done")

    def _append_failures_log(self, line: str) -> None:
        path = self.settings.logs_dir / FAILURES_LOG
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with _failures_log_lock, path.open("a", encoding="utf-8") as fh:
                fh.write(f"{utc_now().isoformat()} | {line}\n")
        except OSError as exc:
            logger.error("Could not append to %s: %s", path, exc)

    def _finish(
        self, result: DocumentRunResult, trace: StageTrace, timer: StageTimer, path: Path,
        produced: dict[str, Any], *, write_report: bool = True,
    ) -> DocumentRunResult:
        """Common exit for every outcome: stage trace, summary log line, failures.log, report."""
        result.timings = timer.as_dict()
        result.stages = [s.model_copy() for s in trace.stages]
        failed = result.status == ProcessingStatus.FAILED
        line = trace.summary_line(result.document_id, path.name, result.status.value)
        (logger.error if failed else logger.info)("Stage trace: %s", line)
        if failed:
            self._append_failures_log(line)
        if not write_report or result.document_id == "UNKNOWN":
            return result
        try:
            meta = self.registry.get(result.document_id)
            report = {
                "document_id": result.document_id,
                "filename": path.name,
                "status": result.status.value,
                "error": result.error,
                "generated_at": utc_now().isoformat(),
                "completed_stages": trace.completed,
                "failed_stage": trace.failed.name if trace.failed else None,
                "not_executed_stages": trace.not_executed,
                "stages": [s.model_dump(mode="json") for s in trace.stages],
                "metadata": meta.model_dump(mode="json") if meta else None,
                "pages": produced.get("pages"),
                "ocr_quality": produced.get("ocr_quality"),
                "metrics": produced.get("metrics"),
                "validation": produced.get("validation"),
                "classification": produced.get("classification"),
                "structured": produced.get("structured"),
                "unstructured": produced.get("unstructured"),
                "review": produced.get("review"),
                "outputs": result.outputs,
                "intermediate_files": produced.get("intermediate_files", []),
            }
            result.report_path = str(self.writer.write_report(result.document_id, report)[0])
        except Exception:  # the report must never change the processing outcome
            logger.exception("Could not write the report for %s", result.document_id)
        return result

    def process_file(
        self, path: Path, keep_artifacts: bool = False, on_stage: StageCallback | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> DocumentRunResult:
        timer, trace = StageTimer(), StageTrace()
        produced: dict[str, Any] = {"intermediate_files": []}  # what this run actually produced
        with self._stage(timer, trace, on_stage, "ingestion"):
            ing = self.ingestion.ingest_file(path, reprocess=self.overwrite)
        meta = ing.metadata
        result = DocumentRunResult(document_id=meta.document_id, filename=path.name, status=meta.status, error=meta.error)
        if ing.is_duplicate:
            # The existing report/results of the earlier run stay as they are.
            trace.close(f"duplicate of already-processed {meta.document_id}; existing results kept")
            return self._finish(result, trace, timer, path, produced, write_report=False)
        if meta.status == ProcessingStatus.FAILED:  # ingestion already wrote its failure record
            trace.fail("ingestion", meta.error or "ingestion failed")
            if on_stage:
                on_stage("ingestion", "failed")
            trace.close("not executed: 'ingestion' stage failed")
            return self._finish(result, trace, timer, path, produced)

        doc_id = meta.document_id
        existing = self.writer.check_targets_free(doc_id)
        if existing and not self.overwrite:
            msg = f"outputs already exist ({', '.join(p.name for p in existing)}); use --force to overwrite"
            trace.fail("output", f"output_exists: {msg}")
            trace.close("not executed: outputs already exist for this document (use --force / Reprocess)")
            self.registry.save(meta.with_status(ProcessingStatus.FAILED, f"output_exists: {msg}"))
            self.registry.record_failure(filename=path.name, document_id=doc_id, stage="output", error=msg,
                                         code="output_exists", stages=[s.model_dump(mode="json") for s in trace.stages])
            result = result.model_copy(update={"status": ProcessingStatus.FAILED, "error": msg})
            return self._finish(result, trace, timer, path, produced)

        self.registry.save(meta.with_status(ProcessingStatus.PROCESSING).model_copy(
            update={"processing_owner": self.owner}))

        net_start = get_network_monitor().position  # outbound-connection evidence window for this run

        def write_meta(name: str, payload: Any) -> None:
            produced["intermediate_files"].append(str(self.writer.write_metadata(name, payload)))

        stage = "detection"
        try:
            with self._stage(timer, trace, on_stage, "detection"), pymupdf.open(path) as doc:
                detection = self.detector.detect(doc, doc_id)
                raw_text = {
                    d.page_number: doc[d.page_number - 1].get_text("text")
                    for d in detection.pages if d.page_type in (PageType.DIGITAL, PageType.MIXED)
                }
            result.page_types = detection.summary()
            produced["pages"] = detection.model_dump(mode="json")

            stage = "parsing"
            with self._stage(timer, trace, on_stage, "parsing"):
                extraction = self.parser.parse(path, detection)
            stage = "layout"
            with self._stage(timer, trace, on_stage, "layout"):
                extraction = self.layout.analyze(extraction)
            write_meta(f"{doc_id}_pages.json", detection)
            write_meta(f"{doc_id}_normalized.json", extraction)
            produced["ocr_quality"] = [
                {"page_number": p.page_number, **p.ocr_quality,
                 "warnings": [w for w in p.warnings if w.startswith(OCR_UNRELIABLE_PAGE)]}
                for p in extraction.pages if p.ocr_quality]

            stage = "classification"
            elements = extraction.elements
            with self._stage(timer, trace, on_stage, "classification"):
                results_list, cls_metrics = self.classifier.classify(elements, on_progress=on_progress, label=doc_id)
            results = {r.element_id: r for r in results_list}
            result.classification = cls_metrics
            produced["classification"] = {
                "document_id": doc_id,
                "elements": [
                    {"element_id": e.element_id, "page_number": e.page_number, "element_type": e.element_type.value,
                     "source": e.source.value, "content_preview": e.content[:300],
                     **results[e.element_id].model_dump(mode="json", exclude={"element_id"})}
                    for e in elements
                ],
            }
            write_meta(f"{doc_id}_classification.json", produced["classification"])

            stage = "extraction"
            with self._stage(timer, trace, on_stage, "extraction"):
                figures = extraction.figures  # S3: page-level figure entities (additive output)
                structured = extract_structured(doc_id, elements, results, figures=figures)
                unstructured = extract_unstructured(doc_id, elements, results, title=meta.title, figures=figures)
            produced["structured"] = structured.model_dump(mode="json")
            produced["unstructured"] = unstructured.model_dump(mode="json")

            stage = "validation"
            with self._stage(timer, trace, on_stage, "validation"):
                s_issues, s_checked = validate_structured(structured)
                u_issues, u_checked = validate_unstructured(unstructured, meta.page_count)
                x_issues = validate_extraction(extraction, detection, raw_text, self.settings.ocr_min_confidence)
                issues = s_issues + u_issues + x_issues
                review = build_review_items(extraction, results, issues)
                preservation = check_preservation(extraction, structured, unstructured, review_element_ids(review))
                if preservation:
                    issues += preservation
                    review = build_review_items(extraction, results, issues)
                report = ValidationReport(document_id=doc_id, issues=issues, records_checked=s_checked + u_checked)
            produced["validation"] = report.model_dump(mode="json")

            stage = "output"
            outputs: list[Path] = []
            review_payload = {"document_id": doc_id, "filename": path.name, "created_at": utc_now().isoformat(),
                              "items": review} if review else None
            with self._stage(timer, trace, on_stage, "output"):
                if self.overwrite:
                    for moved in self.writer.archive_existing(doc_id):
                        logger.info("Superseded previous output -> %s", moved)
                if structured.tables or structured.key_values or structured.raw_records or structured.figures:
                    outputs += self.writer.write_structured(structured)
                if unstructured.sections or unstructured.page_furniture or unstructured.unreliable_ocr:
                    outputs += self.writer.write_unstructured(unstructured)
                if review_payload:
                    outputs.append(self.writer.write_review(doc_id, review_payload))
                write_meta(f"{doc_id}_validation.json", report)
            produced["review"] = review_payload

            status = ProcessingStatus.COMPLETED_WITH_REVIEW if review else ProcessingStatus.COMPLETED
            result = result.model_copy(update={
                "status": status, "outputs": [str(p) for p in outputs], "review_items": len(review),
                "validation_errors": len(report.errors), "validation_warnings": len(report.warnings),
                "records_checked": report.records_checked,
            })
            result.timings = timer.as_dict()
            produced["metrics"] = {
                "document_id": doc_id, "status": status.value, "page_count": meta.page_count,
                "page_types": result.page_types, "timings_seconds": result.timings,
                "classification": cls_metrics.report(self.settings.llm_cost_per_call),
                "validation": {"errors": len(report.errors), "warnings": len(report.warnings),
                               "records_checked": report.records_checked},
                "review_items": len(review),
                "pipeline_version": pipeline_fingerprint(self.settings),
                "privacy": run_record(
                    self.settings, llm_calls=cls_metrics.llm_calls, cache_writes=cls_metrics.cache_writes,
                    ocr_pages=sum(1 for p in extraction.pages if "tesseract" in p.sources_used),
                    outputs=outputs, intermediate=produced["intermediate_files"],
                    monitor=get_network_monitor(), net_start=net_start,
                    started_thread=threading.current_thread().name),
            }
            write_meta(f"{doc_id}_metrics.json", produced["metrics"])
            self.registry.save(meta.with_status(status))
            if keep_artifacts:
                result.artifacts = {"detection": detection, "extraction": extraction, "results": results,
                                    "structured": structured, "unstructured": unstructured, "report": report}
            logger.info("%s %s: %d review items, %d errors, %.2fs", doc_id, status.value, len(review),
                        len(report.errors), sum(result.timings.values()))
            return self._finish(result, trace, timer, path, produced)
        except Exception as exc:  # recorded, never swallowed
            logger.exception("%s failed during %s", doc_id, stage)
            err = f"{type(exc).__name__}: {exc}"
            if trace.failed is None:  # failed outside a timed block (e.g. writing that stage's artefacts)
                trace.fail(stage, err)
            trace.close(f"not executed: '{trace.failed.name}' stage failed")
            self.registry.save(meta.with_status(ProcessingStatus.FAILED, f"{stage}: {err}"))
            self.registry.record_failure(filename=path.name, document_id=doc_id, stage=stage, error=err,
                                         code=type(exc).__name__,
                                         stages=[s.model_dump(mode="json") for s in trace.stages])
            result = result.model_copy(update={"status": ProcessingStatus.FAILED, "error": f"{stage}: {err}"})
            return self._finish(result, trace, timer, path, produced)

    def process_paths(self, paths: list[Path]) -> tuple[list[DocumentRunResult], RunMetrics]:
        started = time.perf_counter()
        run = RunMetrics(documents_found=len(paths))
        results = []
        for p in paths:
            r = self.process_file(p)
            results.append(r)
            match r.status:
                case ProcessingStatus.COMPLETED:
                    run.documents_completed += 1
                case ProcessingStatus.COMPLETED_WITH_REVIEW:
                    run.documents_completed += 1
                    run.documents_with_review += 1
                case ProcessingStatus.DUPLICATE:
                    run.documents_duplicate += 1
                case _:
                    run.documents_failed += 1
                    run.failed_documents.append({"filename": r.filename, "error": r.error or "unknown"})
            for k, v in r.page_types.items():
                run.pages_by_type[k] = run.pages_by_type.get(k, 0) + v
            run.classification.merge(r.classification)
        run.total_seconds = round(time.perf_counter() - started, 3)
        self.writer.write_metadata(f"run_{utc_now().strftime('%Y%m%dT%H%M%S')}.json", {
            **run.model_dump(exclude={"classification"}),
            "classification": run.classification.report(self.settings.llm_cost_per_call),
            "documents": [r.model_dump(mode="json", exclude={"classification"}) for r in results],
        })
        return results, run

    def process_directory(self, input_dir: Path | None = None) -> tuple[list[DocumentRunResult], RunMetrics]:
        return self.process_paths(discover_files(input_dir or self.settings.input_dir))
