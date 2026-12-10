from __future__ import annotations

from pathlib import Path

import pytest

from src.config.settings import Settings
from src.evaluation import synthetic


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    s = Settings(
        _env_file=None,
        input_dir=tmp_path / "input",
        output_dir=tmp_path / "output",
        logs_dir=tmp_path / "logs",
        uploads_dir=tmp_path / "uploads",
        ground_truth_dir=tmp_path / "ground_truth",  # never the project's data/ground_truth
        llm_model=None,
        cache_enabled=False,
        api_allowed_hosts="127.0.0.1,localhost,::1,testserver",  # FastAPI TestClient sends Host: testserver
    )
    s.ensure_dirs()
    return s


@pytest.fixture(scope="session")
def pdf_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("pdfs")


@pytest.fixture(scope="session")
def digital_pdf(pdf_dir: Path) -> tuple[Path, synthetic.GroundTruth]:
    p = pdf_dir / "digital_report.pdf"
    return p, synthetic.make_digital_report(p)


@pytest.fixture(scope="session")
def table_pdf(pdf_dir: Path) -> tuple[Path, synthetic.GroundTruth]:
    p = pdf_dir / "table.pdf"
    return p, synthetic.make_digital_table(p)


@pytest.fixture(scope="session")
def scanned_pdf(pdf_dir: Path) -> tuple[Path, synthetic.GroundTruth]:
    p = pdf_dir / "scanned.pdf"
    return p, synthetic.make_scanned(p)


@pytest.fixture(scope="session")
def mixed_pdf(pdf_dir: Path) -> tuple[Path, synthetic.GroundTruth]:
    p = pdf_dir / "mixed.pdf"
    return p, synthetic.make_mixed(p)


@pytest.fixture(scope="session")
def multipage_pdf(pdf_dir: Path) -> tuple[Path, synthetic.GroundTruth]:
    p = pdf_dir / "multipage.pdf"
    return p, synthetic.make_multipage(p)


def tesseract_available() -> bool:
    return Settings(_env_file=None).resolve_tesseract_cmd() is not None


requires_tesseract = pytest.mark.skipif(not tesseract_available(), reason="Tesseract binary not installed")
