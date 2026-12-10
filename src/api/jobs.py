"""Background processing jobs with real, stage-level progress from the pipeline."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.models.document import ProcessingStatus, utc_now
from src.monitoring.metrics import ClassificationProgress
from src.monitoring.stage_trace import StageStatus
from src.pipeline import Pipeline
from src.pipeline.orchestrator import STAGES

logger = logging.getLogger(__name__)

PipelineFactory = Callable[[bool], Pipeline]  # reprocess flag -> pipeline
SUCCESS = {ProcessingStatus.COMPLETED, ProcessingStatus.COMPLETED_WITH_REVIEW, ProcessingStatus.DUPLICATE}
TRACE_TO_JOB = {StageStatus.COMPLETED: "done", StageStatus.FAILED: "failed", StageStatus.NOT_EXECUTED: "skipped"}


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class StageState(BaseModel):
    name: str
    status: str = "pending"  # pending | running | done | failed | skipped
    seconds: float | None = None
    detail: str | None = None  # error of a failed stage / why a stage was skipped


class Job(BaseModel):
    job_id: str
    document_id: str
    filename: str
    reprocess: bool
    status: JobStatus = JobStatus.QUEUED
    document_status: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    stages: list[StageState] = Field(default_factory=lambda: [StageState(name=s) for s in STAGES])
    error: str | None = None
    result: dict[str, Any] | None = None
    # Additive: live element-level progress of the classification stage (None until it starts).
    classification_progress: ClassificationProgress | None = None


class JobManager:
    # Compatibility default only: production passes settings.api_workers (PDFI_API_WORKERS). Keep in sync with src/config/settings.py.
    def __init__(self, pipeline_factory: PipelineFactory, workers: int = 1) -> None:
        self._factory = pipeline_factory
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pdf-job")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, document_id: str, filename: str, path: Path, reprocess: bool) -> Job:
        job = Job(job_id=uuid.uuid4().hex, document_id=document_id, filename=filename, reprocess=reprocess)
        with self._lock:
            self._jobs[job.job_id] = job
        self._executor.submit(self._run, job.job_id, path, reprocess)
        return job.model_copy(deep=True)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job else None

    def _update(self, job_id: str, fn: Callable[[Job], None]) -> None:
        with self._lock:
            job = self._jobs[job_id]
            fn(job)
            job.updated_at = utc_now()

    def _run(self, job_id: str, path: Path, reprocess: bool) -> None:
        started: dict[str, float] = {}

        def on_stage(stage: str, event: str) -> None:
            def apply(job: Job) -> None:
                st = next((s for s in job.stages if s.name == stage), None)
                if st is None:
                    return
                if event == "running":
                    started[stage] = time.perf_counter()
                    st.status = "running"
                else:
                    st.status = "failed" if event == "failed" else "done"
                    st.seconds = round(time.perf_counter() - started.get(stage, time.perf_counter()), 3)
            self._update(job_id, apply)

        def on_progress(progress: ClassificationProgress) -> None:
            self._update(job_id, lambda j: setattr(j, "classification_progress", progress))

        self._update(job_id, lambda j: setattr(j, "status", JobStatus.RUNNING))
        try:
            result = self._factory(reprocess).process_file(path, on_stage=on_stage, on_progress=on_progress)
        except Exception as exc:  # pipeline records its own failures; this is a last-resort guard
            logger.exception("Job %s crashed", job_id)
            result = None
            err = f"{type(exc).__name__}: {exc}"

        def finish(job: Job) -> None:
            if result is None:
                job.status, job.error = JobStatus.FAILED, err
            else:
                job.document_status = result.status.value
                job.result = result.model_dump(mode="json")
                job.status = JobStatus.COMPLETED if result.status in SUCCESS else JobStatus.FAILED
                job.error = result.error
                # The pipeline's own stage trace is authoritative (e.g. ingestion that ran but rejected the file).
                trace = {s.name: s for s in result.stages}
                for st in job.stages:
                    rec = trace.get(st.name)
                    if rec is not None:
                        st.status = TRACE_TO_JOB[rec.status]
                        st.seconds = rec.seconds if rec.seconds is not None else st.seconds
                        st.detail = rec.error or rec.reason
            for st in job.stages:
                if st.status == "running":
                    st.status = "failed"
                elif st.status == "pending":
                    st.status = "skipped"
        self._update(job_id, finish)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
