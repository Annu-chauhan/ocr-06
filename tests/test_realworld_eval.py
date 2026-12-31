"""Real-world evaluation (Phase A): human verification records and metrics computed only from them.

Synthetic fixtures only: hand-written _normalized.json / _classification.json files in a temporary output folder.
No PDF is parsed or processed, no LLM is called, and the project's data/ folders are never touched (the `settings`
fixture points every directory at tmp_path).

Safeguards covered (approval of 2026-12-16):
  1. screen-level blind review   test_api_screen_blind_*, test_frontend_blind_card_*, test_frontend_disclosure_*
  2. reprocessing / identity      test_reprocess_*
  3. prediction sources separate  test_prediction_sources_are_reported_separately, test_frontend_dashboard_*
  4. extracted-element detection  test_detection_metrics_are_extracted_element_scoped
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config.settings import Settings
from src.evaluation import realworld as rw
from src.evaluation import semantic_benchmark as sb
from src.evaluation.dashboard import build_dashboard
from src.evaluation.ground_truth import read_ground_truth
from src.evaluation.semantic_dataset import CLASSES as SYNTHETIC_CLASSES

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "api" / "static"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

DOC_A, DOC_B, DOC_C = "DOC_aaaa00000001", "DOC_bbbb00000002", "DOC_cccc00000003"


# ---------------- fixtures ----------------

def el(eid: str, page: int, text: str, etype: str = "PARAGRAPH", label: str | None = None,
       box: tuple[float, float, float, float] = (50.0, 100.0, 500.0, 120.0)) -> dict:
    return {"element_id": eid, "document_id": "x", "page_number": page, "element_type": etype, "content": text,
            "source": "pymupdf", "coordinates": dict(zip(("x0", "y0", "x1", "y1"), box, strict=True)),
            "confidence": None, "attributes": {"semantic_label": label} if label else {}}


def write_doc(settings: Settings, doc: str, pages: list[tuple[int, str, list[dict]]], upload: bool = True) -> None:
    md = settings.metadata_dir
    md.mkdir(parents=True, exist_ok=True)
    for _, _, els in pages:
        for e in els:
            e["document_id"] = doc
    normalized = {"document_id": doc, "pages": [
        {"document_id": doc, "page_number": n, "page_type": pt, "width": 595, "height": 842, "elements": els,
         "sources_used": ["pymupdf"], "warnings": []} for n, pt, els in pages]}
    classification = {"document_id": doc, "elements": [
        {"element_id": e["element_id"], "category": "STRUCTURED" if e["element_type"] in ("TABLE", "KEY_VALUE")
         else "UNSTRUCTURED", "confidence": 0.9, "method": "rule", "reason": "r", "needs_review": False}
        for _, _, els in pages for e in els]}
    (md / f"{doc}_normalized.json").write_text(json.dumps(normalized), encoding="utf-8")
    (md / f"{doc}_classification.json").write_text(json.dumps(classification), encoding="utf-8")
    if upload:
        (settings.uploads_dir / doc).mkdir(parents=True, exist_ok=True)


@pytest.fixture()
def store(settings: Settings) -> rw.AnnotationStore:
    return rw.AnnotationStore(settings.realworld_annotations_dir)


def ann(settings: Settings, store: rw.AnnotationStore, doc: str, mode: str = "visible") -> dict:
    return rw.document_annotations(store, settings.metadata_dir, doc, mode)


def verify(settings, store, doc, eid, cls=None, status=None, reviewer="Reviewer A", mode="visible",
           based_on="auto", sha=None, note=None):
    a = {x["element_id"]: x for x in ann(settings, store, doc)["elements"]}[eid]
    payload = {"verified_class": cls, "status": status, "reviewer": reviewer, "review_mode": mode,
               "element_sha256": sha or a["element_sha256"], "note": note,
               "based_on": (a["state"] or {}).get("record_id") if based_on == "auto" else based_on}
    return rw.submit_verification(store, settings.metadata_dir, doc, eid, payload)


def metrics(settings, store) -> dict:
    return rw.compute_metrics(store, settings.metadata_dir, settings.uploads_dir)


def lines(settings, doc) -> list[str]:
    p = settings.realworld_annotations_dir / f"{doc}.jsonl"
    return p.read_text(encoding="utf-8").splitlines() if p.exists() else []


def semantic_doc(settings, doc=DOC_A, page_type="DIGITAL"):
    write_doc(settings, doc, [(1, page_type, [
        el(f"{doc}_P001_E000", 1, "Results of the study", "HEADING", "HEADING_1", (50, 60, 300, 75)),
        el(f"{doc}_P001_E001", 1, "First body paragraph.", "PARAGRAPH", "PARAGRAPH", (50, 100, 500, 120)),
        el(f"{doc}_P001_E002", 1, "E = mc2", "PARAGRAPH", "PARAGRAPH", (200, 130, 300, 145)),
        el(f"{doc}_P001_E003", 1, "a | b\n1 | 2", "TABLE", "TABLE", (50, 150, 500, 200)),
    ])])


# ---------------- taxonomy and statuses ----------------

def test_taxonomy_is_a_frozen_copy_of_the_approved_classes_and_mapping():
    assert rw.CLASSES == SYNTHETIC_CLASSES
    assert rw.SEMANTIC_TO_CLASS == sb.SEMANTIC_TO_CLASS
    assert rw.TYPE_TO_CLASS == {k.value: v for k, v in sb.TYPE_TO_CLASS.items()}
    assert rw.taxonomy()["taxonomy_version"] == "rw-tax-v1" and "screen_blind" in rw.REVIEW_MODES
    assert "blind" not in rw.REVIEW_MODES  # never a claim of a fully blind review


def test_confirmed_and_corrected_are_decided_by_the_server(settings, store):
    semantic_doc(settings)
    r1, dup = verify(settings, store, DOC_A, f"{DOC_A}_P001_E001", cls="PARAGRAPH")
    r2, _ = verify(settings, store, DOC_A, f"{DOC_A}_P001_E002", cls="EQUATION")
    assert (r1["status"], r2["status"], dup) == ("confirmed", "corrected", False)
    assert r2["prediction_snapshot"]["predicted_class"] == "PARAGRAPH" and r2["verified_class"] == "EQUATION"
    with pytest.raises(rw.RealWorldError, match="decided by the server"):
        verify(settings, store, DOC_A, f"{DOC_A}_P001_E000", status="confirmed")
    rec = json.loads(lines(settings, DOC_A)[0])
    assert rec["schema"] == "rw-record-v1" and rec["taxonomy_version"] == "rw-tax-v1"
    assert rec["annotator_version"] == "rw-annot-v1" and re.fullmatch(r"rw_[0-9a-f]{32}", rec["record_id"])
    assert rec["element"]["sha256"] == hashlib.sha256(b"First body paragraph.").hexdigest()


def test_original_outputs_are_never_modified(settings, store):
    semantic_doc(settings)
    files = sorted(settings.metadata_dir.iterdir())
    before = {p.name: p.read_bytes() for p in files}
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E001", cls="PARAGRAPH")
    metrics(settings, store)
    assert {p.name: p.read_bytes() for p in sorted(settings.metadata_dir.iterdir())} == before


def test_pending_uncertain_and_unreviewable_are_never_scored(settings, store):
    semantic_doc(settings)
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E001", cls="PARAGRAPH")
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E002", status="uncertain")
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E003", status="unreviewable")
    m = metrics(settings, store)
    c = m["counts"]
    assert (c["verified_elements"], c["uncertain"], c["unreviewable"], c["pending"]) == (1, 1, 1, 1)
    cls = m["by_prediction_source"]["semantic_label"]["classification"]
    assert cls["n"] == 1 and cls["correct"] == 1 and cls["status"] == "insufficient"
    assert cls["message"].startswith("Insufficient data")


def test_empty_ground_truth_reports_not_enough_data_never_zero(settings, store):
    semantic_doc(settings)
    m = metrics(settings, store)
    assert m["counts"]["verified_elements"] == 0 and m["counts"]["pending"] == 4
    for src in rw.SOURCES:
        c = m["by_prediction_source"][src]["classification"]
        assert c["n"] == 0 and c["message"] == "Not enough verified data"
        assert all(c[k] is None for k in ("accuracy", "accuracy_ci95", "macro_precision", "macro_recall", "macro_f1",
                                          "weighted_f1"))
        for t in m["by_prediction_source"][src]["extracted_element_detection"]["targets"].values():
            assert t["precision"] is None and t["recall"] is None and t["f1"] is None
    assert m["optional_combined"]["classification"]["accuracy"] is None
    empty = rw.compute_metrics(store, settings.metadata_dir, settings.uploads_dir / "missing")
    assert empty["counts"]["uploaded_documents"] == 0


# ---------------- history, duplicates, conflicts ----------------

def test_reviewer_correction_latest_wins_and_history_is_kept(settings, store):
    semantic_doc(settings)
    eid = f"{DOC_A}_P001_E002"
    first, _ = verify(settings, store, DOC_A, eid, cls="PARAGRAPH", reviewer="Reviewer A")
    second, _ = verify(settings, store, DOC_A, eid, cls="EQUATION", reviewer="Reviewer B")
    assert second["supersedes"] == first["record_id"] and second["status"] == "corrected"
    m = metrics(settings, store)
    cls = m["by_prediction_source"]["semantic_label"]["classification"]
    assert (cls["n"], cls["correct"], cls["incorrect"]) == (1, 0, 1)
    assert m["counts"]["elements_with_reviewer_disagreement"] == 1
    hist = rw.document_history(store, settings.metadata_dir, DOC_A, eid)["records"]
    assert [h["resolution"] for h in hist] == ["superseded", "current"]
    assert [h["reviewer"] for h in hist] == ["Reviewer A", "Reviewer B"]


def test_same_reviewer_changing_their_mind_is_a_revision_not_a_disagreement(settings, store):
    semantic_doc(settings)
    eid = f"{DOC_A}_P001_E002"
    verify(settings, store, DOC_A, eid, cls="PARAGRAPH")
    verify(settings, store, DOC_A, eid, cls="EQUATION")
    assert metrics(settings, store)["counts"]["elements_with_reviewer_disagreement"] == 0
    assert len(lines(settings, DOC_A)) == 2


def test_duplicate_submissions_write_nothing(settings, store):
    semantic_doc(settings)
    eid = f"{DOC_A}_P001_E001"
    r1, d1 = verify(settings, store, DOC_A, eid, cls="PARAGRAPH")
    r2, d2 = verify(settings, store, DOC_A, eid, cls="PARAGRAPH")                 # reloaded state
    r3, d3 = verify(settings, store, DOC_A, eid, cls="PARAGRAPH", based_on=None)  # double click, stale view
    assert (d1, d2, d3) == (False, True, True) and r1 == r2 == r3
    assert len(lines(settings, DOC_A)) == 1
    _, d4 = verify(settings, store, DOC_A, eid, cls="PARAGRAPH", mode="screen_blind")
    assert d4 is False and len(lines(settings, DOC_A)) == 2  # a different review mode is a new record


def test_conflicting_reviewers_get_409_and_nothing_is_written(settings, store):
    semantic_doc(settings)
    eid = f"{DOC_A}_P001_E002"
    verify(settings, store, DOC_A, eid, cls="PARAGRAPH", reviewer="Reviewer A")
    with pytest.raises(rw.Conflict) as exc:
        verify(settings, store, DOC_A, eid, cls="EQUATION", reviewer="Reviewer B", based_on=None)
    assert exc.value.status == 409 and exc.value.current["reviewer"] == "Reviewer A"
    assert len(lines(settings, DOC_A)) == 1


def test_changed_element_text_is_rejected(settings, store):
    semantic_doc(settings)
    with pytest.raises(rw.ElementChanged):
        verify(settings, store, DOC_A, f"{DOC_A}_P001_E001", cls="PARAGRAPH", sha="0" * 64)
    assert lines(settings, DOC_A) == []


@pytest.mark.parametrize("kwargs, message", [
    ({"cls": "PARAGRAPH", "reviewer": "A"}, "reviewer"),
    ({"cls": "NOT_A_CLASS"}, "rw-tax-v1"),
    ({"cls": "PARAGRAPH", "status": "uncertain"}, "either"),
    ({}, "either"),
    ({"cls": "PARAGRAPH", "mode": "blind"}, "review_mode"),
    ({"cls": "PARAGRAPH", "note": "x" * 301}, "note"),
    ({"cls": "PARAGRAPH", "based_on": "not-a-record"}, "based_on"),
])
def test_invalid_verifications_are_rejected(settings, store, kwargs, message):
    semantic_doc(settings)
    with pytest.raises(rw.RealWorldError, match=message):
        verify(settings, store, DOC_A, f"{DOC_A}_P001_E001", **kwargs)
    assert lines(settings, DOC_A) == []


def test_unknown_element_or_document(settings, store):
    semantic_doc(settings)
    with pytest.raises(rw.NotFound):
        rw.submit_verification(store, settings.metadata_dir, DOC_A, f"{DOC_A}_P009_E009",
                               {"verified_class": "PARAGRAPH", "reviewer": "Reviewer A", "review_mode": "visible",
                                "element_sha256": "0" * 64})
    with pytest.raises(rw.NotFound):
        rw.document_annotations(store, settings.metadata_dir, DOC_B, "visible")


# ---------------- metric calculations ----------------

def test_classification_metrics_match_hand_computed_values():
    pairs = ([("PARAGRAPH", "PARAGRAPH")] * 3 + [("PARAGRAPH", "HEADING")] + [("HEADING", "HEADING")] * 2
             + [("EQUATION", "PARAGRAPH")] + [("TABLE", "TABLE")])
    m = rw.classification_metrics(pairs)
    assert (m["n"], m["correct"], m["incorrect"], m["accuracy"]) == (8, 6, 2, 0.75)
    assert m["accuracy_ci95"] == pytest.approx([0.409275, 0.928525], abs=1e-4)  # Wilson 95% for 6/8
    pc = {r["class"]: r for r in m["per_class"]}
    assert [r["class"] for r in m["per_class"]] == ["HEADING", "PARAGRAPH", "TABLE", "EQUATION"]  # taxonomy order
    assert (pc["HEADING"]["precision"], pc["HEADING"]["recall"], pc["HEADING"]["f1"]) == pytest.approx((2 / 3, 1.0, 0.8))
    assert (pc["PARAGRAPH"]["precision"], pc["PARAGRAPH"]["recall"], pc["PARAGRAPH"]["f1"]) == (0.75, 0.75, 0.75)
    assert pc["EQUATION"]["precision"] is None and pc["EQUATION"]["precision_note"] == "never predicted"
    assert (pc["EQUATION"]["recall"], pc["EQUATION"]["f1"], pc["EQUATION"]["support"]) == (0.0, 0.0, 1)
    assert m["macro_precision"] == pytest.approx((2 / 3 + 0.75 + 1 + 0) / 4, abs=1e-6)
    assert m["macro_recall"] == pytest.approx((1 + 0.75 + 1 + 0) / 4)
    assert m["macro_f1"] == pytest.approx((0.8 + 0.75 + 1 + 0) / 4)
    assert m["weighted_f1"] == pytest.approx((2 * 0.8 + 4 * 0.75 + 1 * 1 + 1 * 0) / 8)
    assert all(r["insufficient_data"] for r in m["per_class"]) and m["status"] == "insufficient"


def test_confusion_matrix_rows_are_verified_columns_are_predicted():
    pairs = [("PARAGRAPH", "PARAGRAPH")] * 3 + [("PARAGRAPH", "HEADING"), ("EQUATION", "PARAGRAPH")]
    cm = rw.classification_metrics(pairs)["confusion"]
    assert cm["labels"] == ["HEADING", "PARAGRAPH", "EQUATION"]
    assert cm["matrix"] == [[0, 0, 0], [1, 3, 0], [0, 1, 0]]
    assert sum(map(sum, cm["matrix"])) == len(pairs)


def test_predicted_class_without_verified_example_has_undefined_recall():
    m = rw.classification_metrics([("PARAGRAPH", "HEADING")])
    pc = {r["class"]: r for r in m["per_class"]}
    assert pc["HEADING"]["recall"] is None and pc["HEADING"]["recall_note"] == "no verified examples"
    assert pc["HEADING"]["precision"] == 0.0 and m["accuracy"] == 0.0  # a measured 0, not missing data


def test_wilson_interval_edges():
    assert rw.wilson(0, 0) is None
    assert rw.wilson(5, 5)[1] == 1.0 and rw.wilson(0, 5)[0] == 0.0
    lo, hi = rw.wilson(30, 40)
    assert lo < 0.75 < hi


def test_multiple_documents_page_types_and_document_types(settings, store):
    write_doc(settings, DOC_A, [
        (1, "DIGITAL", [el(f"{DOC_A}_P001_E000", 1, "Body one.", "PARAGRAPH", "PARAGRAPH")]),
        (2, "SCANNED", [el(f"{DOC_A}_P002_E000", 2, "Scanned body.", "PARAGRAPH", "PARAGRAPH")])])
    write_doc(settings, DOC_B, [(1, "MIXED", [el(f"{DOC_B}_P001_E000", 1, "Mixed body.", "PARAGRAPH", "PARAGRAPH"),
                                              el(f"{DOC_B}_P001_E001", 1, "Caption text", "PARAGRAPH", "PARAGRAPH",
                                                 (50, 300, 400, 315))])])
    write_doc(settings, DOC_C, [(1, "DIGITAL", [el(f"{DOC_C}_P001_E000", 1, "x", "PARAGRAPH")])], upload=False)
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E000", cls="PARAGRAPH")
    verify(settings, store, DOC_A, f"{DOC_A}_P002_E000", cls="HEADING")
    verify(settings, store, DOC_B, f"{DOC_B}_P001_E000", cls="PARAGRAPH")
    verify(settings, store, DOC_B, f"{DOC_B}_P001_E001", cls="CAPTION")
    rw.submit_document_type(store, settings.metadata_dir, DOC_A, {"document_type": "report", "reviewer": "Reviewer A"})
    m = metrics(settings, store)
    assert m["counts"]["uploaded_documents"] == 2  # DOC_C has outputs but no upload: not counted
    sem = m["by_prediction_source"]["semantic_label"]
    by_pt = {g["group"]: (g["n"], g["correct"], g["accuracy"]) for g in sem["by_page_type"]}
    assert by_pt == {"DIGITAL": (1, 1, 1.0), "SCANNED": (1, 0, 0.0), "MIXED": (2, 1, 0.5)}
    by_dt = {g["group"]: (g["n"], g["correct"]) for g in sem["by_document_type"]}
    assert by_dt == {"report": (2, 1), "unassigned": (2, 1)}
    by_doc = {g["group"]: g["accuracy"] for g in sem["by_document"]}
    assert by_doc == {DOC_A: 0.5, DOC_B: 0.5}
    assert sem["classification"]["accuracy"] == 0.5 and sem["classification"]["n"] == 4


def test_document_type_duplicates_and_conflicts(settings, store):
    semantic_doc(settings)
    r1, d1 = rw.submit_document_type(store, settings.metadata_dir, DOC_A, {"document_type": "report", "reviewer": "Rev A"})
    _, d2 = rw.submit_document_type(store, settings.metadata_dir, DOC_A, {"document_type": "report", "reviewer": "Rev A"})
    assert (d1, d2) == (False, True)
    with pytest.raises(rw.Conflict):
        rw.submit_document_type(store, settings.metadata_dir, DOC_A, {"document_type": "form", "reviewer": "Rev B"})
    r3, _ = rw.submit_document_type(store, settings.metadata_dir, DOC_A,
                                    {"document_type": "form", "reviewer": "Rev B", "based_on": r1["record_id"]})
    assert r3["supersedes"] == r1["record_id"] and ann(settings, store, DOC_A)["document_type"] == "form"
    with pytest.raises(rw.RealWorldError):
        rw.submit_document_type(store, settings.metadata_dir, DOC_A, {"document_type": "novel", "reviewer": "Rev B"})


# ---------------- safeguard 3: prediction sources ----------------

def test_prediction_sources_are_reported_separately(settings, store):
    semantic_doc(settings, DOC_A)
    write_doc(settings, DOC_B, [(1, "DIGITAL", [el(f"{DOC_B}_P001_E000", 1, "Old body.", "PARAGRAPH"),
                                                el(f"{DOC_B}_P001_E001", 1, "Old heading", "HEADING", None, (50, 30, 300, 45))])])
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E001", cls="PARAGRAPH")
    verify(settings, store, DOC_B, f"{DOC_B}_P001_E000", cls="PARAGRAPH")
    verify(settings, store, DOC_B, f"{DOC_B}_P001_E001", cls="SUBHEADING")
    m = metrics(settings, store)
    assert not {"accuracy", "classification", "macro_f1"} & set(m)  # no combined headline at the top level
    sem, typ = m["by_prediction_source"]["semantic_label"], m["by_prediction_source"]["element_type"]
    assert (sem["classification"]["n"], sem["classification"]["accuracy"]) == (1, 1.0)
    assert (typ["classification"]["n"], typ["classification"]["accuracy"]) == (2, 0.5)
    assert sem["counts"]["extracted"] == 4 and typ["counts"]["extracted"] == 2
    comb = m["optional_combined"]
    assert "Not comparable" in comb["warning"] and comb["sources_present"] == ["semantic_label", "element_type"]
    assert comb["classification"]["n"] == 3


# ---------------- safeguard 4: extracted-element detection ----------------

def test_detection_metrics_are_extracted_element_scoped(settings, store):
    semantic_doc(settings)
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E002", cls="EQUATION")   # predicted PARAGRAPH: missed equation
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E003", cls="TABLE")      # predicted TABLE: found
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E001", cls="PARAGRAPH")
    det = metrics(settings, store)["by_prediction_source"]["semantic_label"]["extracted_element_detection"]
    assert "Extracted-element detection only" in det["scope"] and "not document-level recall" in det["scope"]
    assert "Phase B" in det["scope"]
    eq, tab, fig = det["targets"]["EQUATION"], det["targets"]["TABLE"], det["targets"]["FIGURE"]
    assert (eq["tp"], eq["fn"], eq["recall"], eq["precision"]) == (0, 1, 0.0, None)
    assert (tab["tp"], tab["precision"], tab["recall"], tab["f1"]) == (1, 1.0, 1.0, 1.0)
    assert fig["classes"] == ["FIGURE", "CHART", "IMAGE"] and fig["message"] == "Not enough verified data"
    assert "document_detection" not in det and "recall_document" not in json.dumps(det)


# ---------------- safeguard 2: reprocessing and identity ----------------

def _reprocess(settings, doc, pages):
    write_doc(settings, doc, pages)


def test_reprocess_same_output_is_current(settings, store):
    semantic_doc(settings)
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E001", cls="PARAGRAPH")
    state = {e["element_id"]: e["state"] for e in ann(settings, store, DOC_A)["elements"]}
    assert state[f"{DOC_A}_P001_E001"]["match"] == "current"


def test_reprocess_identical_element_with_new_id_and_same_prediction_is_carried_forward(settings, store):
    semantic_doc(settings)
    old_id = f"{DOC_A}_P001_E001"
    rec, _ = verify(settings, store, DOC_A, old_id, cls="PARAGRAPH")
    _reprocess(settings, DOC_A, [(1, "DIGITAL", [  # a new element is inserted first: every index shifts
        el(f"{DOC_A}_P001_E000", 1, "Running header", "HEADER", "HEADER", (50, 10, 300, 20)),
        el(f"{DOC_A}_P001_E001", 1, "Results of the study", "HEADING", "HEADING_1", (50, 60, 300, 75)),
        el(f"{DOC_A}_P001_E002", 1, "First body paragraph.", "PARAGRAPH", "PARAGRAPH", (50, 100, 500, 120))])])
    a = {e["element_id"]: e for e in ann(settings, store, DOC_A)["elements"]}
    st = a[f"{DOC_A}_P001_E002"]["state"]
    assert st["match"] == "carried_forward" and st["original_element_id"] == old_id and st["record_id"] == rec["record_id"]
    assert a[old_id]["state"] is None  # the element now at the old ID is a different element
    m = metrics(settings, store)
    assert m["counts"]["carried_forward"] == 1
    sem = m["by_prediction_source"]["semantic_label"]
    assert sem["classification"]["n"] == 1 and sem["counts"]["scored_carried_forward"] == 1
    assert lines(settings, DOC_A) and len(lines(settings, DOC_A)) == 1  # nothing rewritten
    # verifying again on the new output records a new, current record (not a duplicate of the carried one)
    rec2, dup = verify(settings, store, DOC_A, f"{DOC_A}_P001_E002", cls="PARAGRAPH")
    assert dup is False and rec2["supersedes"] == rec["record_id"]
    assert {e["element_id"]: e for e in ann(settings, store, DOC_A)["elements"]}[f"{DOC_A}_P001_E002"]["state"]["match"] == "current"


def test_reprocess_with_changed_prediction_is_not_counted_and_asks_for_reverification(settings, store):
    semantic_doc(settings)
    eid = f"{DOC_A}_P001_E002"
    rec, _ = verify(settings, store, DOC_A, eid, cls="EQUATION")
    _reprocess(settings, DOC_A, [(1, "DIGITAL", [
        el(f"{DOC_A}_P001_E000", 1, "Results of the study", "HEADING", "HEADING_1", (50, 60, 300, 75)),
        el(f"{DOC_A}_P001_E001", 1, "First body paragraph.", "PARAGRAPH", "PARAGRAPH", (50, 100, 500, 120)),
        el(eid, 1, "E = mc2", "PARAGRAPH", "EQUATION", (200, 130, 300, 145)),  # the pipeline now says EQUATION
        el(f"{DOC_A}_P001_E003", 1, "a | b\n1 | 2", "TABLE", "TABLE", (50, 150, 500, 200))])])
    st = {e["element_id"]: e["state"] for e in ann(settings, store, DOC_A)["elements"]}[eid]
    assert st["match"] == "prediction_changed"
    m = metrics(settings, store)
    assert m["counts"]["needs_reverification"] == 1 and m["counts"]["verified_elements"] == 0
    assert m["by_prediction_source"]["semantic_label"]["classification"]["n"] == 0
    hist = rw.document_history(store, settings.metadata_dir, DOC_A, eid)["records"]
    assert [h["resolution"] for h in hist] == ["prediction_changed"] and hist[0]["record_id"] == rec["record_id"]


@pytest.mark.parametrize("change", ["text", "coordinates", "page"])
def test_reprocess_changed_element_makes_the_record_stale(settings, store, change):
    semantic_doc(settings)
    eid = f"{DOC_A}_P001_E001"
    verify(settings, store, DOC_A, eid, cls="PARAGRAPH")
    text, box, page = "First body paragraph.", (50, 100, 500, 120), 1
    if change == "text":
        text = "First body paragraph!"
    elif change == "coordinates":
        box = (50, 100, 500, 120.5)
    else:
        page = 2
    _reprocess(settings, DOC_A, [(page, "DIGITAL", [el(f"{DOC_A}_P00{page}_E000", page, text, "PARAGRAPH", "PARAGRAPH", box)])])
    a = ann(settings, store, DOC_A)
    assert all(e["state"] is None for e in a["elements"]) and a["progress"]["stale_records"] == 1
    assert a["stale"][0]["reason"] == "element changed or removed since verification"
    m = metrics(settings, store)
    assert m["counts"]["stale_records"] == 1 and m["counts"]["verified_elements"] == 0
    assert rw.document_history(store, settings.metadata_dir, DOC_A)["records"][0]["resolution"] == "stale"


def test_reprocess_ambiguous_identical_elements_are_stale(settings, store):
    semantic_doc(settings)
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E001", cls="PARAGRAPH")
    dup = el(f"{DOC_A}_P001_E001", 1, "First body paragraph.", "PARAGRAPH", "PARAGRAPH", (50, 100, 500, 120))
    _reprocess(settings, DOC_A, [(1, "DIGITAL", [dup, {**dup, "element_id": f"{DOC_A}_P001_E002"}])])
    a = ann(settings, store, DOC_A)
    assert a["stale"][0]["reason"].startswith("ambiguous") and a["progress"]["verified"] == 0


# ---------------- storage robustness ----------------

def test_unreadable_lines_are_skipped_and_never_rewritten(settings, store):
    semantic_doc(settings)
    path = settings.realworld_annotations_dir / f"{DOC_A}.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(b'not json\n{"schema": "other"}\n{"truncated": ')  # damaged, no final newline
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E001", cls="PARAGRAPH")
    raw = path.read_bytes()
    assert raw.startswith(b'not json\n{"schema": "other"}\n{"truncated": \n')  # earlier bytes kept, line closed
    records, bad = store.read(DOC_A)
    assert len(records) == 1 and bad == 3
    m = metrics(settings, store)
    assert m["counts"]["unreadable_records"] == 3 and m["counts"]["verified_elements"] == 1
    assert path.read_bytes() == raw


# ---------------- snapshots and history ----------------

def test_runs_are_new_folders_and_reproducible(settings, store):
    semantic_doc(settings)
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E001", cls="PARAGRAPH")
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E002", cls="EQUATION")
    ev = settings.evaluation_dir
    existing = ev / "semantic_run_20261216T000000000000"
    existing.mkdir(parents=True)
    (existing / "results.json").write_text('{"keep": true}', encoding="utf-8")
    run1 = rw.save_run(ev, metrics(settings, store))
    run2 = rw.save_run(ev, metrics(settings, store))
    assert run1["run_id"] != run2["run_id"]
    strip = lambda r: {k: v for k, v in r.items() if k not in ("run_id", "generated_at")}  # noqa: E731
    assert strip(rw.get_run(ev, run1["run_id"])) == strip(rw.get_run(ev, run2["run_id"]))  # same inputs, same result
    assert run1["manifest"][DOC_A]["annotation_file_sha256"] == store.file_sha256(DOC_A)
    assert len(run1["manifest"][DOC_A]["counted_record_ids"]) == 2
    hist = rw.list_runs(ev)
    assert [h["run_id"] for h in hist] == sorted([run1["run_id"], run2["run_id"]])
    assert hist[0]["sources"]["semantic_label"]["accuracy"] == 0.5
    assert (existing / "results.json").read_text(encoding="utf-8") == '{"keep": true}'
    with pytest.raises(FileExistsError):  # a run folder is never reused
        (ev / run1["run_id"]).mkdir(exist_ok=False)
    # the existing S7 dashboard does not pick real-world runs up as synthetic runs
    dash = build_dashboard(ev, settings.metadata_dir, settings.uploads_dir, None)
    assert "realworld_run" not in json.dumps(dash.get("synthetic"))
    assert rw.get_run(ev, "../etc") is None


def test_historical_results_stay_fixed_after_new_verifications(settings, store):
    semantic_doc(settings)
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E001", cls="PARAGRAPH")
    run = rw.save_run(settings.evaluation_dir, metrics(settings, store))
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E002", cls="EQUATION")
    stored = rw.get_run(settings.evaluation_dir, run["run_id"])
    assert stored["by_prediction_source"]["semantic_label"]["classification"]["n"] == 1
    assert metrics(settings, store)["by_prediction_source"]["semantic_label"]["classification"]["n"] == 2


# ---------------- isolation from the legacy reference files ----------------

def test_legacy_reference_files_never_enter_real_world_metrics(settings, store):
    semantic_doc(settings)
    gt = settings.ground_truth_dir
    gt.mkdir(parents=True, exist_ok=True)
    (gt / f"{DOC_A}.json").write_text(json.dumps({  # a verified legacy file AND prefilled items
        "document_id": DOC_A, "verified": True, "verified_by": "someone", "content_sha256": None,
        "labels": [{"snippet": "First body paragraph.", "category": "UNSTRUCTURED", "page_number": 1,
                    "origin": "prefilled_from_extraction", "confirmed": False}]}), encoding="utf-8")
    m = metrics(settings, store)
    assert m["counts"]["verified_elements"] == 0
    assert all(s["classification"]["n"] == 0 for s in m["by_prediction_source"].values())
    # the legacy reader is unaffected by the new subfolder
    verify(settings, store, DOC_A, f"{DOC_A}_P001_E001", cls="PARAGRAPH")
    legacy, _ = read_ground_truth(gt, DOC_A)
    assert legacy["labels"][0]["origin"] == "prefilled_from_extraction"


def test_realworld_module_imports_nothing_from_legacy_or_processing_code():
    src = (ROOT / "src" / "evaluation" / "realworld.py").read_text(encoding="utf-8")
    imports = [ln for ln in src.splitlines() if ln.startswith(("import ", "from "))]
    banned = ("ground_truth", "benchmark", "pipeline", "parsing", "classification", "llm", "cache", "pymupdf", "redis")
    assert not any(b in ln for ln in imports for b in banned)
    assert 'f"{document_id}.json"' not in src and "prefill" not in src.split('"""', 2)[2]
    api_src = (ROOT / "src" / "api" / "realworld.py").read_text(encoding="utf-8")
    assert "ground_truth import" not in api_src and "benchmark import" not in api_src


# ---------------- API ----------------

def _no_pipeline(_reprocess):
    raise AssertionError("real-world evaluation must never start document processing")


@pytest.fixture()
def client(settings):
    semantic_doc(settings)
    with TestClient(create_app(settings, pipeline_factory=_no_pipeline)) as c:
        yield c


def _post_verify(client, eid, **body):
    a = {x["element_id"]: x for x in client.get(f"/api/realworld/documents/{DOC_A}/annotations").json()["elements"]}[eid]
    payload = {"reviewer": "Reviewer A", "review_mode": "visible", "element_sha256": a["element_sha256"],
               "based_on": (a["state"] or {}).get("record_id"), **body}
    return client.post(f"/api/realworld/documents/{DOC_A}/elements/{eid}/verify", json=payload)


def test_api_screen_blind_mode_hides_predictions(client):
    eid = f"{DOC_A}_P001_E002"
    visible = client.get(f"/api/realworld/documents/{DOC_A}/annotations?mode=visible").json()
    assert {x["predicted_class"] for x in visible["elements"]} >= {"PARAGRAPH", "TABLE"}
    r = _post_verify(client, eid, verified_class="EQUATION", review_mode="screen_blind")
    assert r.status_code == 201 and r.json()["record"]["review_mode"] == "screen_blind"
    blind = client.get(f"/api/realworld/documents/{DOC_A}/annotations?mode=screen_blind").json()
    assert all("predicted_class" not in x and "prediction_source" not in x for x in blind["elements"])
    st = {x["element_id"]: x["state"] for x in blind["elements"]}[eid]
    assert st["status"] == "verified" and st["verified_class"] == "EQUATION"  # "corrected" would leak the prediction
    assert client.get(f"/api/realworld/documents/{DOC_A}/annotations?mode=blind").status_code == 422


def test_api_verify_duplicate_conflict_and_validation(client):
    eid = f"{DOC_A}_P001_E001"
    assert _post_verify(client, eid, verified_class="PARAGRAPH").status_code == 201
    dup = _post_verify(client, eid, verified_class="PARAGRAPH")
    assert dup.status_code == 200 and dup.json()["duplicate"] is True
    conflict = _post_verify(client, eid, verified_class="HEADING", reviewer="Reviewer B", based_on=None)
    assert conflict.status_code == 409 and conflict.json()["detail"]["error"] == "conflict"
    assert _post_verify(client, eid, verified_class="NOPE").status_code == 422
    assert _post_verify(client, eid, verified_class="PARAGRAPH", status="confirmed").status_code == 422
    assert _post_verify(client, eid, verified_class="PARAGRAPH", extra="x").status_code == 422  # unknown fields
    changed = _post_verify(client, eid, verified_class="HEADING", element_sha256="0" * 64)
    assert changed.status_code == 409 and changed.json()["detail"]["error"] == "element_changed"
    assert client.post("/api/realworld/documents/DOC_ffff00000009/elements/x/verify", json={}).status_code in (404, 422)
    assert client.get("/api/realworld/documents/DOC_ffff00000009/annotations").status_code == 404
    hist = client.get(f"/api/realworld/documents/{DOC_A}/history").json()
    assert len(hist["records"]) == 1


def test_api_cross_origin_post_is_rejected(client):
    r = client.post(f"/api/realworld/documents/{DOC_A}/elements/{DOC_A}_P001_E001/verify",
                    json={}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403


def test_api_has_no_bulk_import_or_prefill_routes(settings):
    paths = {p: set(m) for p, m in create_app(settings).openapi()["paths"].items() if p.startswith("/api/realworld")}
    assert paths == {
        "/api/realworld/taxonomy": {"get"}, "/api/realworld/documents/{document_id}/annotations": {"get"},
        "/api/realworld/documents/{document_id}/history": {"get"},
        "/api/realworld/documents/{document_id}/elements/{element_id}/verify": {"post"},
        "/api/realworld/documents/{document_id}/document-type": {"post"},
        "/api/realworld/metrics": {"get"}, "/api/realworld/runs": {"get", "post"},
        "/api/realworld/runs/{run_id}": {"get"}}
    assert not any(w in p for p in paths for w in ("bulk", "import", "prefill", "all"))


def test_api_metrics_are_read_only_and_runs_create_new_folders(client, settings):
    def tree():
        return {p: p.read_bytes() for p in sorted(settings.output_dir.rglob("*")) if p.is_file()}
    before = tree()
    m = client.get("/api/realworld/metrics").json()
    assert tree() == before and m["counts"]["pending"] == 4
    assert m["evaluator_version"] == "rw-eval-v1" and m["taxonomy_version"] == "rw-tax-v1"
    r = client.post("/api/realworld/runs")
    assert r.status_code == 201 and r.json()["run_id"].startswith("realworld_run_")
    assert client.get(f"/api/realworld/runs/{r.json()['run_id']}").json()["counts"]["pending"] == 4
    assert [x["run_id"] for x in client.get("/api/realworld/runs").json()["runs"]] == [r.json()["run_id"]]
    assert client.get("/api/realworld/runs/realworld_run_19990101T000000").status_code == 404


# ---------------- frontend (Node, fake DOM) ----------------

HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const anything = new Proxy(function () {}, {
  get(t, k) { if (k === Symbol.toPrimitive) return () => 0; if (k === "then") return undefined; return anything; },
  set() { return true; }, apply() { return anything; } });
function h(tag, attrs = {}, ...children) {
  const n = { tag, attrs: {}, children: [], className: "", listeners: {}, hidden: false, style: {}, dataset: {},
    append(...c) { for (const x of c.flat()) if (x !== null && x !== undefined && x !== false) this.children.push(typeof x === "object" ? x : String(x)); },
    replaceChildren(...c) { this.children = []; this.append(...c); }, after() {}, scrollIntoView() {},
    setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return this.attrs[k]; },
    classList: { toggle() {}, contains() { return false; }, add() {}, remove() {} } };
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v; else if (k.startsWith("on")) n.listeners[k.slice(2)] = v; else n.attrs[k] = String(v);
  }
  n.append(...children);
  return n;
}
const text = (n) => (typeof n === "string" ? n : n.children.map(text).join(""));
const find = (n, pred) => { if (typeof n !== "object") return null; if (pred(n)) return n;
  for (const c of n.children) { const r = find(c, pred); if (r) return r; } return null; };
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const responses = input.responses;
const api = async (path) => { for (const [k, v] of Object.entries(responses)) if (path.includes(k)) return v;
  throw new Error("no fake response for " + path); };
const pill = (t, cls) => h("span", { class: `pill ${cls || ""}` }, t);
const noop = () => {};
const ctx = { h, pill, api, fmtNum: (v) => (typeof v === "number" ? String(v) : "—"), console, CustomEvent: class {},
  reviewHref: () => "#/", location: { hash: "" }, history: { replaceState: noop },
  sessionStorage: { getItem: (k) => (k === "pdfi.rw.mode" ? input.mode : k === "pdfi.rw.reviewer" ? "Reviewer A" : null), setItem: noop },
  window: { addEventListener: noop, scrollTo: noop, devicePixelRatio: 1 },
  document: { addEventListener: noop, dispatchEvent: noop, querySelector: () => anything, querySelectorAll: () => [],
              getElementById: () => null },
  getComputedStyle: () => ({ fontSize: "12" }), CSS: { escape: (s) => s }, fetch: async () => ({ ok: false }) };
vm.createContext(ctx);
for (const f of process.argv.slice(2)) vm.runInContext(fs.readFileSync(f, "utf8"), ctx);
vm.runInContext("globalThis.__R = Review; globalThis.__RW = RealWorld;", ctx);
(async () => {
  const out = {};
  if (input.card) {
    await ctx.__R.show(input.doc, 1);
    const card = ctx.__R._ui.elementCard(input.card);
    const header = find(card, (n) => n.tag === "header"), footer = find(card, (n) => n.tag === "footer");
    const controls = find(card, (n) => n.className.split(" ").includes("rw-controls"));
    const buttons = []; (function walk(n) { if (typeof n !== "object") return; if (n.tag === "button") buttons.push(text(n)); n.children.forEach(walk); })(controls);
    out.card = { header: text(header), footer: text(footer), controls: text(controls), buttons };
  }
  if (input.metrics) {
    const nodes = ctx.__RW._ui.dashboardContent(input.metrics, input.runs || [], h("div"));
    out.dashboard = nodes.map(text).join("\n");
  }
  out.notice = ctx.__RW._ui.SCREEN_BLIND_NOTICE;
  process.stdout.write(JSON.stringify(out));
})().catch((e) => { console.error(e.stack || e); process.exit(1); });
"""


def run_node(tmp_path: Path, payload: dict) -> dict:
    harness = tmp_path / "harness.js"
    harness.write_text(HARNESS, encoding="utf-8")
    proc = subprocess.run([NODE, str(harness), str(STATIC / "realworld.js"), str(STATIC / "review.js")],
                          input=json.dumps(payload), capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _card_payload(settings, store, mode: str) -> dict:
    semantic_doc(settings)
    eid = f"{DOC_A}_P001_E001"
    annotations = ann(settings, store, DOC_A, mode)
    card = {"element_id": eid, "element_type": "PARAGRAPH", "text": "First body paragraph.", "page_number": 1,
            "review_status": "needs_review", "semantic_label": "PARAGRAPH", "semantic_reason": "body",
            "category": "UNSTRUCTURED", "extraction_source": "pymupdf", "extraction_confidence": None,
            "classification_method": "rule", "classification_confidence": 0.9, "flags": ["image_text"],
            "box": [0, 0, 1, 1], "box_reason": None, "review_reasons": ["ambiguous"]}
    info = {"document_id": DOC_A, "page_count": 1, "pages": [{"page_number": 1, "width": 595, "height": 842,
            "rotation": 0, "cropped": False, "detection": None, "ocr_quality": None, "element_count": 4}]}
    return {"mode": mode, "doc": DOC_A, "card": card, "responses": {
        "/viewer": info, "/elements": {"elements": [card]}, "/taxonomy": rw.taxonomy(), "/annotations": annotations}}


@needs_node
def test_frontend_blind_card_hides_every_prediction(tmp_path, settings, store):
    out = run_node(tmp_path, _card_payload(settings, store, "screen_blind"))["card"]
    assert "prediction hidden (screen-level blind review)" in out["header"]
    for leak in ("PARAGRAPH", "UNSTRUCTURED", "needs review"):
        assert leak not in out["header"]
    assert "class." not in out["footer"] and "image_text" not in out["footer"] and "review:" not in out["footer"]
    assert not any(b.startswith("Confirm") for b in out["buttons"])
    assert out["buttons"] == ["Save label", "Uncertain", "Unreviewable"]


@needs_node
def test_frontend_visible_card_offers_confirm_and_correct(tmp_path, settings, store):
    out = run_node(tmp_path, _card_payload(settings, store, "visible"))["card"]
    assert "PARAGRAPH" in out["header"] and "UNSTRUCTURED" in out["header"]
    assert out["buttons"] == ["Confirm PARAGRAPH", "Save correction", "Uncertain", "Unreviewable"]
    assert "pending review" in out["controls"]


def test_frontend_disclosure_names_where_predictions_stay_visible():
    js = (STATIC / "realworld.js").read_text(encoding="utf-8")
    notice = re.search(r'SCREEN_BLIND_NOTICE = ("[^;]+);', js, re.S).group(1)
    assert "Documents → Classification" in notice and "not a fully" in notice and "Table and key-value" in notice
    # "fully blind" appears only in the negated disclosure; nothing claims a fully blind review
    assert js.count("fully") == 1
    review = (STATIC / "review.js").read_text(encoding="utf-8")
    assert "screen-level blind review" in review and "fully blind" not in review


def test_frontend_has_no_hardcoded_metric_values():
    raw = (STATIC / "realworld.js").read_text(encoding="utf-8")
    js = "\n".join(ln for ln in raw.splitlines() if not ln.lstrip().startswith("//"))  # code only, not comments
    assert not re.search(r"\b\d+(?:\.\d+)?\s*%", js.replace("95% CI", "CI"))  # no literal percentage values
    assert not re.search(r"(accuracy|f1|precision|recall)\s*[:=]\s*0?\.\d", js, re.I)  # no literal scores
    assert "Not enough verified data" in js


@needs_node
def test_frontend_dashboard_empty_shows_not_enough_data_never_zero_percent(tmp_path, settings, store):
    semantic_doc(settings)
    out = run_node(tmp_path, {"mode": "visible", "metrics": metrics(settings, store), "responses": {}})
    text = out["dashboard"]
    assert text.count("Not enough verified data") >= 3
    assert not re.search(r"\d+\.\d%", text)  # no percentage value at all (the "95% interval" label is not a value)


@needs_node
def test_frontend_dashboard_shows_sources_separately_and_detection_scope(tmp_path, settings, store):
    semantic_doc(settings, DOC_A)
    write_doc(settings, DOC_B, [(1, "SCANNED", [el(f"{DOC_B}_P001_E000", 1, "Old body.", "PARAGRAPH")])])
    for eid, cls in ((f"{DOC_A}_P001_E001", "PARAGRAPH"), (f"{DOC_A}_P001_E002", "EQUATION"),
                     (f"{DOC_A}_P001_E003", "TABLE"), (f"{DOC_A}_P001_E000", "HEADING")):
        verify(settings, store, DOC_A, eid, cls=cls)
    verify(settings, store, DOC_B, f"{DOC_B}_P001_E000", cls="PARAGRAPH")
    m = metrics(settings, store)
    text = run_node(tmp_path, {"mode": "visible", "metrics": m, "responses": {}})["dashboard"]
    assert m["by_prediction_source"]["semantic_label"]["classification"]["accuracy"] == 0.75
    assert rw.SOURCE_TITLES["semantic_label"] in text and rw.SOURCE_TITLES["element_type"] in text
    assert text.index(rw.SOURCE_TITLES["semantic_label"]) < text.index("Optional combined view")
    assert "75.0%" in text and "100.0%" in text                      # per-source accuracies, from the metrics
    assert "insufficient data · n = 4" in text and "insufficient data · n = 1" in text
    assert "Not comparable" in text and "Extracted-element detection only" in text
    assert "Confusion matrix" in text and "Accuracy by page type" in text
