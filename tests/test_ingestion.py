from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src.config.settings import Settings
from src.evaluation import synthetic
from src.ingestion import DocumentRegistry, IngestionService, make_document_id
from src.ingestion.exceptions import (
    CorruptedPDFError,
    EmptyFileError,
    EncryptedPDFError,
    NotAPDFError,
    UnsupportedFileTypeError,
)
from src.ingestion.validator import validate_pdf
from src.models.document import ProcessingStatus

MAX = 10 * 1024 * 1024


def _service(settings: Settings) -> IngestionService:
    return IngestionService(settings, DocumentRegistry(settings.metadata_dir, settings.failed_dir))


# ---------- validator ----------

def test_validate_digital_pdf(digital_pdf):
    info = validate_pdf(digital_pdf[0], MAX)
    assert info.page_count == 2
    assert info.title == "Service Agreement"


def test_validate_wrong_extension(tmp_path: Path):
    p = tmp_path / "notes.txt"
    p.write_text("hello")
    with pytest.raises(UnsupportedFileTypeError):
        validate_pdf(p, MAX)


def test_validate_empty_file(tmp_path: Path):
    p = tmp_path / "empty.pdf"
    p.write_bytes(b"")
    with pytest.raises(EmptyFileError):
        validate_pdf(p, MAX)


def test_validate_renamed_non_pdf(tmp_path: Path):
    p = tmp_path / "image.pdf"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
    with pytest.raises(NotAPDFError):
        validate_pdf(p, MAX)


def test_validate_corrupted_pdf(tmp_path: Path):
    p = tmp_path / "corrupt.pdf"
    synthetic.make_corrupted(p)
    with pytest.raises(CorruptedPDFError):
        validate_pdf(p, MAX)


def test_validate_encrypted_pdf(tmp_path: Path):
    p = tmp_path / "enc.pdf"
    synthetic.make_encrypted(p)
    with pytest.raises(EncryptedPDFError):
        validate_pdf(p, MAX)


def test_truncated_pdf_is_failed_or_flagged_as_repaired(tmp_path: Path):
    """MuPDF may repair a truncated file; it must then carry a warning, never pass silently."""
    p = tmp_path / "truncated.pdf"
    synthetic.make_truncated(p)
    try:
        info = validate_pdf(p, MAX)
    except CorruptedPDFError:
        return
    assert info.warnings, "repaired PDF must be flagged"


# ---------- ingestion service ----------

def test_ingest_valid_and_multipage(settings: Settings, multipage_pdf):
    res = _service(settings).ingest_file(multipage_pdf[0])
    assert res.ok
    m = res.metadata
    assert m.page_count == 6
    assert m.document_id == make_document_id(m.sha256)
    saved = json.loads((settings.metadata_dir / f"{m.document_id}.json").read_text())
    assert saved["status"] == "validated"


def test_document_id_is_content_based(settings: Settings, digital_pdf, tmp_path: Path):
    copy = tmp_path / "renamed_copy.pdf"
    shutil.copy(digital_pdf[0], copy)
    svc = _service(settings)
    assert svc.ingest_file(digital_pdf[0]).metadata.document_id == svc.ingest_file(copy).metadata.document_id


def test_duplicate_after_processing(settings: Settings, digital_pdf):
    svc = _service(settings)
    first = svc.ingest_file(digital_pdf[0])
    svc.registry.save(first.metadata.with_status(ProcessingStatus.COMPLETED))
    second = svc.ingest_file(digital_pdf[0])
    assert second.is_duplicate
    assert second.metadata.status == ProcessingStatus.DUPLICATE
    # registry still shows COMPLETED (not overwritten by the duplicate)
    assert svc.registry.get(first.metadata.document_id).status == ProcessingStatus.COMPLETED


def test_corrupted_file_is_tracked_not_silently_skipped(settings: Settings, tmp_path: Path):
    p = tmp_path / "bad.pdf"
    synthetic.make_corrupted(p)
    res = _service(settings).ingest_file(p)
    assert res.metadata.status == ProcessingStatus.FAILED
    assert "corrupted_pdf" in res.metadata.error
    failures = list(settings.failed_dir.glob("*.json"))
    assert len(failures) == 1
    assert json.loads(failures[0].read_text())["code"] == "corrupted_pdf"


def test_ingest_directory_mixed_inputs(settings: Settings, digital_pdf):
    shutil.copy(digital_pdf[0], settings.input_dir / "a.pdf")
    (settings.input_dir / "readme.txt").write_text("not a pdf")
    (settings.input_dir / ".gitkeep").write_text("")
    results = _service(settings).ingest_directory()
    statuses = sorted(r.metadata.status.value for r in results)
    assert statuses == ["failed", "validated"]
