"""Test-document generation and safe copying of real PDFs."""

from __future__ import annotations

import pymupdf
import pytest

from src.ingestion import compute_sha256
from tests.stress import pdf_factory as F
from tests.stress.config import SafetyError


def test_synthetic_documents_are_unique_with_ground_truth(tmp_path):
    docs = F.generate_synthetic(tmp_path / "in", 3, seed=11)
    assert [d.kind for d in docs] == ["digital", "scanned", "mixed"]
    assert len({d.sha256 for d in docs}) == 3
    for d in docs:
        assert d.truth is not None and d.pages == len(d.truth.page_types) and d.size_bytes > 0
        assert d.truth.tables and d.truth.labeled
    with pymupdf.open(docs[0].path) as pdf:
        assert "Invoice Number: INV-" in pdf[0].get_text()
    assert [d.truth.page_types for d in docs] == [["DIGITAL", "DIGITAL"], ["SCANNED", "SCANNED"],
                                                  ["DIGITAL", "SCANNED", "MIXED"]]


def test_same_seed_still_gives_a_unique_file_and_different_content_per_seed(tmp_path):
    a = F.make_varied(tmp_path / "a.pdf", "digital", 5)
    b = F.make_varied(tmp_path / "b.pdf", "digital", 5)
    c = F.make_varied(tmp_path / "c.pdf", "digital", 6)
    assert compute_sha256(tmp_path / "a.pdf") != compute_sha256(tmp_path / "b.pdf")
    assert a.page_texts[0] != c.page_texts[0]  # varied text: later documents cannot be served from the cache
    assert a.tables[0][1:] != c.tables[0][1:]


def test_duplicate_detection(tmp_path):
    docs = F.generate_synthetic(tmp_path / "in", 2, kinds=("digital",), seed=3)
    with pytest.raises(SafetyError, match="duplicate"):
        F.assert_unique([docs[0], docs[0]])


def test_generation_never_overwrites(tmp_path):
    F.generate_synthetic(tmp_path / "in", 1, kinds=("digital",), seed=9)
    with pytest.raises(SafetyError, match="overwrite"):
        F.generate_synthetic(tmp_path / "in", 1, kinds=("digital",), seed=9)


def test_large_document_stays_below_target_and_limit(tmp_path):
    target, limit = 700 * 1024, 1024 * 1024
    d = F.make_large(tmp_path / "large.pdf", target, limit, dpi=110, max_pages=12)
    assert d.size_bytes <= target < limit
    assert d.size_bytes > target * 0.5  # actually large, not a token file
    assert d.pages == len(d.truth.page_types) and set(d.truth.page_types) == {"SCANNED"}


def test_over_limit_document_is_a_valid_pdf_above_the_limit(tmp_path):
    d = F.make_over_limit(tmp_path / "big.pdf", 300 * 1024, extra_bytes=64 * 1024)
    assert d.size_bytes > 300 * 1024 and d.expect_rejection and d.pages == 1


def _sources(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    F.make_varied(src / "one.pdf", "digital", 1)
    F.make_varied(src / "two.pdf", "mixed", 2)
    (src / "notes.txt").write_text("not a pdf")
    return src


def test_real_pdfs_are_copied_verified_and_originals_untouched(tmp_path):
    src = _sources(tmp_path)
    before = {p.name: (compute_sha256(p), p.stat().st_mtime_ns) for p in src.glob("*.pdf")}
    docs, skipped = F.copy_sources(src, tmp_path / "run" / "inputs" / "real", limit_bytes=50 * 2**20)
    assert [d.kind for d in docs] == ["real", "real"] and skipped == []
    assert [d.pages for d in docs] == [2, 3] and all(d.size_bytes > 0 and d.truth is None for d in docs)
    for d in docs:
        assert d.path.parent == tmp_path / "run" / "inputs" / "real" and d.original
    after = {p.name: (compute_sha256(p), p.stat().st_mtime_ns) for p in src.glob("*.pdf")}
    assert after == before and sorted(p.name for p in src.iterdir()) == ["notes.txt", "one.pdf", "two.pdf"]


def test_duplicate_real_pdfs_are_refused_before_copying(tmp_path):
    src = _sources(tmp_path)
    (src / "copy_of_one.pdf").write_bytes((src / "one.pdf").read_bytes())
    dest = tmp_path / "run" / "real"
    with pytest.raises(SafetyError, match="duplicate"):
        F.copy_sources(src, dest, limit_bytes=50 * 2**20)
    assert not dest.exists()


def test_real_pdfs_above_the_limit_are_skipped_not_copied(tmp_path):
    src = _sources(tmp_path)
    limit = (src / "one.pdf").stat().st_size + 10
    docs, skipped = F.copy_sources(src, tmp_path / "run" / "real", limit_bytes=limit)
    big = {s["file"] for s in skipped}
    assert all(d.size_bytes <= limit for d in docs)
    assert big == {p.name for p in src.glob("*.pdf") if p.stat().st_size > limit}
