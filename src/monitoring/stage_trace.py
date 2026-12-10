"""Per-document stage trace: which pipeline stages completed, which one failed, and which were
never executed (and why). Written to the document report, the failure record and the logs."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

STAGES = ("ingestion", "detection", "parsing", "layout", "classification", "extraction", "validation", "output")


class StageStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    NOT_EXECUTED = "not_executed"


class StageRecord(BaseModel):
    name: str
    status: StageStatus = StageStatus.NOT_EXECUTED
    seconds: float | None = None
    error: str | None = None
    reason: str | None = None  # why a stage was not executed


class StageTrace(BaseModel):
    stages: list[StageRecord] = Field(default_factory=lambda: [StageRecord(name=s) for s in STAGES])

    def _get(self, name: str) -> StageRecord:
        rec = next((s for s in self.stages if s.name == name), None)
        if rec is None:
            raise KeyError(f"unknown stage {name!r}")
        return rec

    def complete(self, name: str, seconds: float | None = None) -> None:
        rec = self._get(name)
        rec.status, rec.seconds, rec.error, rec.reason = StageStatus.COMPLETED, seconds, None, None

    def fail(self, name: str, error: str, seconds: float | None = None) -> None:
        rec = self._get(name)
        rec.status, rec.error, rec.reason = StageStatus.FAILED, error, None
        if seconds is not None:
            rec.seconds = seconds

    def close(self, reason: str) -> None:
        """Give every stage that never ran the reason it was not executed."""
        for rec in self.stages:
            if rec.status == StageStatus.NOT_EXECUTED and rec.reason is None:
                rec.reason = reason

    @property
    def completed(self) -> list[str]:
        return [s.name for s in self.stages if s.status == StageStatus.COMPLETED]

    @property
    def failed(self) -> StageRecord | None:
        return next((s for s in self.stages if s.status == StageStatus.FAILED), None)

    @property
    def not_executed(self) -> list[str]:
        return [s.name for s in self.stages if s.status == StageStatus.NOT_EXECUTED]

    def summary_line(self, document_id: str, filename: str, status: str) -> str:
        failed = self.failed
        head = f"{document_id} ({filename}) {status.upper()}"
        if failed:
            head += f" at {failed.name}: {failed.error}"
        return (f"{head} | completed: {', '.join(self.completed) or '-'}"
                f" | not executed: {', '.join(self.not_executed) or '-'}")
