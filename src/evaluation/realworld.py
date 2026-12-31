"""Real-world evaluation (Phase A): human verification of extracted elements on uploaded PDFs, and classification
metrics computed only from those verifications.

Ground truth
  * One append-only JSON-lines file per document: <ground_truth_dir>/realworld/<document_id>.jsonl. Lines are only
    ever appended; nothing here rewrites, edits or deletes a line. Each line is one reviewer action.
  * A record is created only by an explicit reviewer action (one element at a time, reviewer name required). No code
    path creates a record from the pipeline's prediction, and there is no bulk, import or prefill function.
  * The legacy reference files <ground_truth_dir>/<document_id>.json (src/evaluation/ground_truth.py, benchmark.py)
    are never read here, and this module imports nothing from them.
  * Whether a label is "confirmed" or "corrected" is decided here by comparing the reviewer's class with the
    prediction; the client never sends it.

Identity and reprocessing
  A record belongs to the element's content, not to its index-based element ID: (page number, SHA-256 of the exact
  text, exactly equal stored coordinates). Against the document's current outputs a record is
    * current             same element key and the same output fingerprint as when it was recorded;
    * carried_forward     same element key, different output fingerprint, same predicted class and prediction source
                          (counted, and always reported as carried forward);
    * prediction_changed  same element key, different output fingerprint, different prediction: kept in history,
                          NOT counted, shown as "re-verify";
    * stale               no current element, or more than one, has the key: kept in history, NOT counted.
  An element's state is its last non-stale record in file order (latest wins); earlier records stay as history.

Metrics (rw-eval-v1)
  Only the current `confirmed` / `corrected` labels whose match is current or carried_forward are scored, against
  the CURRENT output's prediction. Pending, uncertain, unreviewable, prediction_changed and stale are counted and
  reported, never scored. Metrics are computed separately per prediction source (`semantic_label`: documents
  processed with the semantic pass; `element_type`: older documents, layout type only); a combined view exists only
  as an optional breakdown with a comparability warning. Equation / table / figure scores are
  extracted-element detection metrics: regions the pipeline never extracted are not annotated in Phase A.
  A value with no data is None ("Not enough verified data"), never 0.

Nothing here parses a PDF, calls an LLM or Redis, or writes outside the annotation files and new
realworld_run_<ts>/ evaluation folders.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

TAXONOMY_VERSION = "rw-tax-v1"
ANNOTATOR_VERSION = "rw-annot-v1"
EVALUATOR_VERSION = "rw-eval-v1"
RECORD_SCHEMA = "rw-record-v1"
RUN_SCHEMA = "rw-run-v1"

# rw-tax-v1: the display classes approved for evaluation (frozen copy; tests check it still equals the synthetic
# benchmark's class list, so a change there cannot silently change the real-world taxonomy).
CLASSES = (
    "DOCUMENT_TITLE", "TITLE", "HEADING", "SUBHEADING", "PARAGRAPH", "ABSTRACT", "FIGURE", "CHART", "IMAGE",
    "CAPTION", "TABLE", "EQUATION", "HEADER", "FOOTER", "LIST", "KEY_VALUE", "DOCUMENT_METADATA", "PAGE_NUMBER",
    "FOOTNOTE", "SIGNATURE", "STAMP", "FIGURE_TEXT",
)
# Prediction -> class: the semantic label (mapped) when the element has one, else its layout type.
SEMANTIC_TO_CLASS = {
    "TITLE": "DOCUMENT_TITLE", "PAGE_TITLE": "TITLE",
    "HEADING_1": "HEADING", "HEADING_2": "SUBHEADING", "HEADING_3": "SUBHEADING",
    "AUTHOR": "DOCUMENT_METADATA", "AFFILIATION": "DOCUMENT_METADATA", "EMAIL": "DOCUMENT_METADATA",
    "METADATA": "DOCUMENT_METADATA",
}
TYPE_TO_CLASS = {
    "PARAGRAPH": "PARAGRAPH", "TEXT_BLOCK": "PARAGRAPH", "HEADING": "HEADING", "LIST": "LIST", "TABLE": "TABLE",
    "KEY_VALUE": "KEY_VALUE", "HEADER": "HEADER", "FOOTER": "FOOTER", "IMAGE": "IMAGE",
}
DOCUMENT_TYPES = ("research_paper", "report", "form", "invoice", "letter", "contract", "presentation", "manual",
                  "book", "statement", "other")
UNASSIGNED = "unassigned"
STATUSES = ("confirmed", "corrected", "uncertain", "unreviewable")
LABELLED = {"confirmed", "corrected"}
NO_LABEL_STATUSES = ("uncertain", "unreviewable")
# "screen_blind": predictions hidden on the review screen only (they stay visible elsewhere); never "fully blind".
REVIEW_MODES = ("visible", "screen_blind")
SOURCES = ("semantic_label", "element_type")
SOURCE_TITLES = {"semantic_label": "Semantic labels (documents processed with the semantic pass)",
                 "element_type": "Layout element types (documents processed before the semantic pass)"}

CURRENT, CARRIED, PRED_CHANGED, STALE = "current", "carried_forward", "prediction_changed", "stale"
COUNTED_MATCHES = {CURRENT, CARRIED}

MIN_VERIFIED = 30  # below this many scored labels a result is flagged "insufficient data"
MIN_CLASS_SUPPORT = 5
Z95 = 1.959963984540054
NOT_ENOUGH = "Not enough verified data"
FIGURE_FAMILY = ("FIGURE", "CHART", "IMAGE")
DETECTION_TARGETS = {"EQUATION": ("EQUATION",), "TABLE": ("TABLE",), "FIGURE": FIGURE_FAMILY}
DETECTION_SCOPE = ("Extracted-element detection only: precision and recall over elements the pipeline extracted and a "
                   "person verified. Regions the pipeline missed entirely are not annotated in Phase A, so this is not "
                   "document-level recall (deferred to Phase B).")
COMBINED_WARNING = ("Mixes prediction sources from different pipeline versions (semantic labels vs layout element "
                    "types). Not comparable; shown only as an optional breakdown, never as the headline.")
NOT_MEASURED = {
    "layout_detection": "requires verified region / segmentation annotations (Phase B)",
    "reading_order": "requires verified reading-order annotations (Phase B)",
    "paragraph_continuity": "requires verified continuation annotations (Phase B)",
    "extraction_completeness": "requires independently verified reference text (Phase C)",
    "ocr_cer_wer": "requires independently verified reference text, never the pipeline's own text (Phase C)",
}

DOC_ID_RE = re.compile(r"^DOC_[0-9a-f]+$")
ELEMENT_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,100}$")
RECORD_ID_RE = re.compile(r"^rw_[0-9a-f]{32}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
RUN_RE = re.compile(r"^realworld_run_\d{8}T\d+$")
REVIEWER_MIN, REVIEWER_MAX, NOTE_MAX = 2, 80, 300

_LOCK = threading.Lock()  # one writer at a time within this process (the server runs a single worker)


class RealWorldError(ValueError):
    status = 422
    code = "invalid"

    def __init__(self, message: str, current: Any = None) -> None:
        super().__init__(message)
        self.current = current


class NotFound(RealWorldError):
    status, code = 404, "not_found"


class Conflict(RealWorldError):
    status, code = 409, "conflict"


class ElementChanged(Conflict):
    code = "element_changed"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def element_sha256(text: str | None) -> str:
    return _sha((text or "").encode("utf-8"))


def _coords_key(coords: Any) -> str:
    return json.dumps(coords, sort_keys=True)


def predicted_class(element: dict[str, Any]) -> tuple[str, str]:
    """(predicted class, prediction source) of a stored element."""
    attrs = element.get("attributes") or {}
    label = attrs.get("semantic_class") or attrs.get("semantic_label")
    if label:
        return SEMANTIC_TO_CLASS.get(label, label), "semantic_label"
    et = element.get("element_type") or ""
    return TYPE_TO_CLASS.get(et, et), "element_type"


# ---------------- pipeline outputs (read-only) ----------------

def load_outputs(metadata_dir: Path, document_id: str) -> dict[str, Any] | None:
    """The document's current extraction + classification outputs, with their fingerprint. None when the document
    has no readable extraction output."""
    norm_path = metadata_dir / f"{document_id}_normalized.json"
    if not norm_path.is_file():
        return None
    try:
        nb = norm_path.read_bytes()
        normalized = json.loads(nb)
        cls_path = metadata_dir / f"{document_id}_classification.json"
        cb = cls_path.read_bytes() if cls_path.is_file() else None
        classification = json.loads(cb) if cb else {}
    except (OSError, ValueError):
        return None
    cats = {c.get("element_id"): c for c in (classification or {}).get("elements", []) if isinstance(c, dict)}
    elements = []
    for page in normalized.get("pages", []):
        for e in page.get("elements", []):
            cls, src = predicted_class(e)
            c = cats.get(e.get("element_id"), {})
            elements.append({
                "element_id": e.get("element_id"), "page_number": e.get("page_number", page.get("page_number")),
                "sha256": element_sha256(e.get("content")), "coordinates": e.get("coordinates"),
                "page_type": page.get("page_type") or "UNKNOWN",
                "predicted_class": cls, "prediction_source": src,
                "semantic_label": (e.get("attributes") or {}).get("semantic_label"),
                "element_type": e.get("element_type"), "category": c.get("category"),
                "classification_method": c.get("method"),
            })
    return {"fingerprint": f"{_sha(nb)}:{_sha(cb) if cb is not None else '-'}", "elements": elements}


def _element_key(page_number: Any, sha: str, coords: Any) -> tuple[Any, str, str]:
    return (page_number, sha, _coords_key(coords))


# ---------------- append-only store ----------------

class AnnotationStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, document_id: str) -> Path:
        if not DOC_ID_RE.match(document_id or ""):
            raise NotFound("Unknown document")
        return self.root / f"{document_id}.jsonl"

    def read(self, document_id: str) -> tuple[list[dict[str, Any]], int]:
        """(records in file order, number of unreadable lines). Unreadable lines are skipped, never rewritten."""
        path = self.path(document_id)
        if not path.is_file():
            return [], 0
        records, bad = [], 0
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if (not isinstance(r, dict) or r.get("schema") != RECORD_SCHEMA or r.get("document_id") != document_id
                    or r.get("kind") not in ("element", "document_type")):
                bad += 1
                continue
            records.append(r)
        return records, bad

    def file_sha256(self, document_id: str) -> str | None:
        path = self.path(document_id)
        return _sha(path.read_bytes()) if path.is_file() else None

    def append(self, document_id: str, record: dict[str, Any]) -> None:
        path = self.path(document_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        with path.open("ab") as fh:
            if fh.tell() > 0:  # a line cut short by a crash must not swallow the next record
                with path.open("rb") as rf:
                    rf.seek(-1, os.SEEK_END)
                    if rf.read(1) != b"\n":
                        fh.write(b"\n")
            fh.write(line.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())


# ---------------- resolution ----------------

def resolve(records: list[dict[str, Any]], outputs: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Element records against the current outputs -> ({element_id: {"record", "match"}}, stale record list)."""
    by_key: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for e in outputs["elements"]:
        by_key[_element_key(e["page_number"], e["sha256"], e["coordinates"])].append(e)
    state: dict[str, dict[str, Any]] = {}
    stale: list[dict[str, Any]] = []
    for r in records:
        if r.get("kind") != "element":
            continue
        el = r.get("element") or {}
        matches = by_key.get(_element_key(r.get("page_number"), el.get("sha256"), el.get("coordinates")), [])
        if len(matches) != 1:
            stale.append({"record_id": r.get("record_id"), "element_id": r.get("element_id"),
                          "reason": "ambiguous: several identical elements" if matches
                          else "element changed or removed since verification"})
            continue
        e = matches[0]
        snap = r.get("prediction_snapshot") or {}
        if r.get("output_fingerprint") == outputs["fingerprint"]:
            match = CURRENT
        elif r.get("status") in LABELLED and (snap.get("predicted_class"), snap.get("prediction_source")) != (
                e["predicted_class"], e["prediction_source"]):
            match = PRED_CHANGED
        else:
            match = CARRIED
        state[e["element_id"]] = {"record": r, "match": match}
    return state, stale


def document_type_state(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    latest = None
    for r in records:
        if r.get("kind") == "document_type":
            latest = r
    return latest


def _disagreements(records: list[dict[str, Any]], outputs: dict[str, Any]) -> int:
    """Elements whose non-stale history holds different verdicts from different reviewers."""
    by_key: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for e in outputs["elements"]:
        by_key[_element_key(e["page_number"], e["sha256"], e["coordinates"])].append(e)
    verdicts: dict[str, set] = defaultdict(set)
    reviewers: dict[str, set] = defaultdict(set)
    for r in records:
        if r.get("kind") != "element":
            continue
        el = r.get("element") or {}
        m = by_key.get(_element_key(r.get("page_number"), el.get("sha256"), el.get("coordinates")), [])
        if len(m) != 1:
            continue
        eid = m[0]["element_id"]
        verdicts[eid].add(r.get("verified_class") if r.get("status") in LABELLED else r.get("status"))
        reviewers[eid].add(r.get("reviewer"))
    return sum(1 for eid in verdicts if len(verdicts[eid]) > 1 and len(reviewers[eid]) > 1)


# ---------------- writing (explicit reviewer actions only) ----------------

def _reviewer(value: Any) -> str:
    who = (value or "").strip() if isinstance(value, str) else ""
    if not REVIEWER_MIN <= len(who) <= REVIEWER_MAX:
        raise RealWorldError(f"enter the reviewer's name ({REVIEWER_MIN}-{REVIEWER_MAX} characters)")
    return who


def _based_on(value: Any) -> str | None:
    if value in (None, ""):
        return None
    if not isinstance(value, str) or not RECORD_ID_RE.match(value):
        raise RealWorldError("based_on must be a record id or null")
    return value


def state_view(entry: dict[str, Any] | None, blind: bool = False) -> dict[str, Any] | None:
    if not entry:
        return None
    r = entry["record"]
    status = r.get("status")
    return {
        "record_id": r.get("record_id"),
        # in screen-level blind review "confirmed"/"corrected" would reveal the prediction: shown as "verified"
        "status": "verified" if blind and status in LABELLED else status,
        "verified_class": r.get("verified_class"), "reviewer": r.get("reviewer"),
        "recorded_at": r.get("recorded_at"), "review_mode": r.get("review_mode"),
        "match": entry["match"], "supersedes": r.get("supersedes"),
        "original_element_id": r.get("element_id"),
    }


def submit_verification(store: AnnotationStore, metadata_dir: Path, document_id: str, element_id: str,
                        payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Record one reviewer verdict for one element -> (record, duplicate). Raises RealWorldError subclasses."""
    if not ELEMENT_ID_RE.match(element_id or ""):
        raise NotFound("Unknown element")
    who = _reviewer(payload.get("reviewer"))
    mode = payload.get("review_mode")
    if mode not in REVIEW_MODES:
        raise RealWorldError(f"review_mode must be one of {', '.join(REVIEW_MODES)}")
    vclass, status = payload.get("verified_class"), payload.get("status")
    if (vclass is None) == (status is None):
        raise RealWorldError("send either verified_class or status (uncertain / unreviewable), not both")
    if vclass is not None and vclass not in CLASSES:
        raise RealWorldError(f"verified_class must be one of the {TAXONOMY_VERSION} classes")
    if status is not None and status not in NO_LABEL_STATUSES:
        raise RealWorldError("status must be 'uncertain' or 'unreviewable' (confirmed / corrected are decided by "
                             "the server)")
    note = payload.get("note")
    if note is not None and (not isinstance(note, str) or len(note) > NOTE_MAX):
        raise RealWorldError(f"note must be text of at most {NOTE_MAX} characters")
    seen_sha = payload.get("element_sha256")
    if not isinstance(seen_sha, str) or not SHA_RE.match(seen_sha):
        raise RealWorldError("element_sha256 (the text hash shown to the reviewer) is required")
    based_on = _based_on(payload.get("based_on"))
    with _LOCK:
        outputs = load_outputs(metadata_dir, document_id)
        if outputs is None:
            raise NotFound("No extraction results for this document")
        e = next((x for x in outputs["elements"] if x["element_id"] == element_id), None)
        if e is None:
            raise NotFound("Unknown element")
        if seen_sha != e["sha256"]:
            raise ElementChanged("this element's text changed since it was loaded (document reprocessed?); reload")
        records, _ = store.read(document_id)
        state, _ = resolve(records, outputs)
        cur = state.get(element_id)
        cur_id = cur["record"]["record_id"] if cur else None
        new_status = ("confirmed" if vclass == e["predicted_class"] else "corrected") if vclass else status
        if cur and cur["match"] == CURRENT:
            r = cur["record"]
            if (r.get("status"), r.get("verified_class"), r.get("review_mode"), r.get("reviewer")) == (
                    new_status, vclass, mode, who):
                return r, True  # same verdict again: nothing written
        if based_on != cur_id:
            raise Conflict("this element was reviewed since you loaded it; reload before changing it",
                           current=state_view(cur))
        record = {
            "schema": RECORD_SCHEMA, "kind": "element", "record_id": f"rw_{uuid.uuid4().hex}",
            "document_id": document_id, "page_number": e["page_number"], "element_id": element_id,
            "element": {"sha256": e["sha256"], "coordinates": e["coordinates"]},
            "status": new_status, "verified_class": vclass, "review_mode": mode, "reviewer": who, "note": note,
            "recorded_at": _now(), "supersedes": cur_id,
            "prediction_snapshot": {k: e[k] for k in ("predicted_class", "prediction_source", "semantic_label",
                                                       "element_type", "category", "classification_method",
                                                       "page_type")},
            "output_fingerprint": outputs["fingerprint"],
            "taxonomy_version": TAXONOMY_VERSION, "annotator_version": ANNOTATOR_VERSION,
        }
        store.append(document_id, record)
        return record, False


def submit_document_type(store: AnnotationStore, metadata_dir: Path, document_id: str, payload: dict[str, Any]
                         ) -> tuple[dict[str, Any], bool]:
    who = _reviewer(payload.get("reviewer"))
    dtype = payload.get("document_type")
    if dtype not in DOCUMENT_TYPES:
        raise RealWorldError(f"document_type must be one of {', '.join(DOCUMENT_TYPES)}")
    based_on = _based_on(payload.get("based_on"))
    with _LOCK:
        if load_outputs(metadata_dir, document_id) is None:
            raise NotFound("No extraction results for this document")
        records, _ = store.read(document_id)
        cur = document_type_state(records)
        if cur and (cur.get("document_type"), cur.get("reviewer")) == (dtype, who):
            return cur, True
        cur_id = cur.get("record_id") if cur else None
        if based_on != cur_id:
            raise Conflict("the document type was changed since you loaded it; reload", current=cur)
        record = {"schema": RECORD_SCHEMA, "kind": "document_type", "record_id": f"rw_{uuid.uuid4().hex}",
                  "document_id": document_id, "document_type": dtype, "reviewer": who, "recorded_at": _now(),
                  "supersedes": cur_id, "taxonomy_version": TAXONOMY_VERSION, "annotator_version": ANNOTATOR_VERSION}
        store.append(document_id, record)
        return record, False


# ---------------- reading for the review screen ----------------

def _progress(outputs: dict[str, Any], state: dict[str, dict[str, Any]], stale: list, unreadable: int,
              elements: list[dict[str, Any]] | None = None) -> dict[str, int]:
    c = Counter()
    for e in (elements if elements is not None else outputs["elements"]):
        s = state.get(e["element_id"])
        c["extracted"] += 1
        if s is None:
            c["pending"] += 1
        elif s["match"] == PRED_CHANGED:
            c["needs_reverification"] += 1
        elif s["record"].get("status") in LABELLED:
            c["verified"] += 1
            c["carried_forward"] += s["match"] == CARRIED
        else:
            c[s["record"]["status"]] += 1
            c["carried_forward"] += s["match"] == CARRIED
    out = {k: c.get(k, 0) for k in ("extracted", "verified", "carried_forward", "needs_reverification", "uncertain",
                                    "unreviewable", "pending")}
    out["stale_records"] = len(stale)
    out["unreadable_records"] = unreadable
    return out


def document_annotations(store: AnnotationStore, metadata_dir: Path, document_id: str, mode: str) -> dict[str, Any]:
    if mode not in REVIEW_MODES:
        raise RealWorldError(f"mode must be one of {', '.join(REVIEW_MODES)}")
    outputs = load_outputs(metadata_dir, document_id)
    if outputs is None:
        raise NotFound("No extraction results for this document")
    records, unreadable = store.read(document_id)
    state, stale = resolve(records, outputs)
    blind = mode == "screen_blind"
    elements = []
    for e in outputs["elements"]:
        item = {"element_id": e["element_id"], "page_number": e["page_number"], "element_sha256": e["sha256"],
                "state": state_view(state.get(e["element_id"]), blind)}
        if not blind:
            item.update(predicted_class=e["predicted_class"], prediction_source=e["prediction_source"])
        elements.append(item)
    dt = document_type_state(records)
    return {
        "document_id": document_id, "mode": mode, "taxonomy_version": TAXONOMY_VERSION,
        "output_fingerprint": outputs["fingerprint"],
        "document_type": dt.get("document_type") if dt else None,
        "document_type_record_id": dt.get("record_id") if dt else None,
        "progress": _progress(outputs, state, stale, unreadable),
        "stale": stale, "elements": elements,
    }


def document_history(store: AnnotationStore, metadata_dir: Path, document_id: str,
                     element_id: str | None = None) -> dict[str, Any]:
    records, unreadable = store.read(document_id)
    outputs = load_outputs(metadata_dir, document_id)
    active, stale_ids = {}, set()
    if outputs is not None:
        state, stale = resolve(records, outputs)
        active = {v["record"]["record_id"]: v["match"] for v in state.values()}
        stale_ids = {s["record_id"] for s in stale}
    out = []
    for r in records:
        if element_id and r.get("element_id") != element_id:
            continue
        rid = r.get("record_id")
        resolution = (STALE if rid in stale_ids else active[rid] if rid in active
                      else "superseded" if r.get("kind") == "element" else "document_type")
        out.append({**r, "resolution": resolution})
    return {"document_id": document_id, "records": out, "unreadable_records": unreadable}


# ---------------- metrics ----------------

def wilson(k: int, n: int) -> list[float] | None:
    """Wilson score 95% interval for k successes out of n."""
    if n <= 0:
        return None
    p = k / n
    denom = 1 + Z95 ** 2 / n
    centre = (p + Z95 ** 2 / (2 * n)) / denom
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)]


def _r(v: float | None) -> float | None:
    return None if v is None else round(v, 6)


def _ordered_labels(labels: set[str]) -> list[str]:
    known = [c for c in CLASSES if c in labels]
    return known + sorted(labels - set(CLASSES))


def classification_metrics(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """(verified class, predicted class) pairs -> accuracy, macro / weighted scores, per-class scores, confusion."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "status": "no_data", "message": NOT_ENOUGH, "correct": 0, "incorrect": 0,
                "accuracy": None, "accuracy_ci95": None, "macro_precision": None, "macro_recall": None,
                "macro_f1": None, "weighted_f1": None, "per_class": [], "confusion": {"labels": [], "matrix": []}}
    correct = sum(1 for t, p in pairs if t == p)
    labels = _ordered_labels({t for t, _ in pairs} | {p for _, p in pairs})
    per_class = []
    for c in labels:
        tp = sum(1 for t, p in pairs if t == c and p == c)
        fp = sum(1 for t, p in pairs if t != c and p == c)
        fn = sum(1 for t, p in pairs if t == c and p != c)
        support, predicted = tp + fn, tp + fp
        precision = tp / predicted if predicted else None
        recall = tp / support if support else None
        if precision is None or recall is None:
            f1 = 0.0  # never predicted, or predicted with no verified example: a real error, not missing data
        else:
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({
            "class": c, "support": support, "predicted": predicted, "tp": tp, "fp": fp, "fn": fn,
            "precision": _r(precision), "recall": _r(recall), "f1": _r(f1),
            "precision_note": None if predicted else "never predicted",
            "recall_note": None if support else "no verified examples",
            "insufficient_data": support < MIN_CLASS_SUPPORT,
        })
    k = len(per_class)
    macro_p = sum(c["precision"] or 0.0 for c in per_class) / k
    macro_r = sum(c["recall"] or 0.0 for c in per_class) / k
    macro_f1 = sum(c["f1"] for c in per_class) / k
    weighted_f1 = sum(c["f1"] * c["support"] for c in per_class) / n
    index = {c: i for i, c in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for t, p in pairs:
        matrix[index[t]][index[p]] += 1
    return {
        "n": n, "status": "insufficient" if n < MIN_VERIFIED else "ok",
        "message": f"Insufficient data: fewer than {MIN_VERIFIED} verified labels" if n < MIN_VERIFIED else None,
        "correct": correct, "incorrect": n - correct,
        "accuracy": _r(correct / n), "accuracy_ci95": wilson(correct, n),
        "macro_precision": _r(macro_p), "macro_recall": _r(macro_r), "macro_f1": _r(macro_f1),
        "weighted_f1": _r(weighted_f1),
        "per_class": per_class,
        "confusion": {"rows": "verified class", "columns": "predicted class", "labels": labels, "matrix": matrix},
    }


def grouped_accuracy(items: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        groups[str(it[key])].append(it)
    out = []
    for g in sorted(groups):
        n = len(groups[g])
        k = sum(1 for it in groups[g] if it["verified_class"] == it["predicted_class"])
        out.append({"group": g, "n": n, "correct": k, "accuracy": _r(k / n), "accuracy_ci95": wilson(k, n),
                    "insufficient_data": n < MIN_VERIFIED})
    return out


def detection_metrics(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    out: dict[str, Any] = {"scope": DETECTION_SCOPE, "targets": {}}
    for name, family in DETECTION_TARGETS.items():
        fam = set(family)
        tp = sum(1 for t, p in pairs if t in fam and p in fam)
        fp = sum(1 for t, p in pairs if t not in fam and p in fam)
        fn = sum(1 for t, p in pairs if t in fam and p not in fam)
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (2 * precision * recall / (precision + recall) if precision and recall else
              (0.0 if precision is not None and recall is not None else None))
        out["targets"][name] = {
            "classes": list(family), "support": tp + fn, "predicted": tp + fp, "tp": tp, "fp": fp, "fn": fn,
            "precision": _r(precision), "recall": _r(recall), "f1": _r(f1),
            "message": NOT_ENOUGH if tp + fn + fp == 0 else None,
            "insufficient_data": tp + fn < MIN_CLASS_SUPPORT,
        }
    return out


def _source_metrics(items: list[dict[str, Any]], counts: dict[str, int]) -> dict[str, Any]:
    pairs = [(it["verified_class"], it["predicted_class"]) for it in items]
    return {
        "counts": counts,
        "classification": classification_metrics(pairs),
        "by_page_type": grouped_accuracy(items, "page_type"),
        "by_document_type": grouped_accuracy(items, "document_type"),
        "by_document": grouped_accuracy(items, "document_id"),
        "extracted_element_detection": detection_metrics(pairs),
    }


def uploaded_document_ids(uploads_dir: Path) -> list[str]:
    if not uploads_dir.is_dir():
        return []
    return sorted(d.name for d in uploads_dir.iterdir() if d.is_dir() and DOC_ID_RE.match(d.name))


def compute_metrics(store: AnnotationStore, metadata_dir: Path, uploads_dir: Path,
                    filenames: dict[str, str | None] | None = None) -> dict[str, Any]:
    """All real-world metrics, computed now from the stored verification records and current outputs."""
    uploaded = uploaded_document_ids(uploads_dir)
    items: list[dict[str, Any]] = []
    totals = Counter()
    source_counts = {s: Counter() for s in SOURCES}
    documents, manifest = [], {}
    disagreements = 0
    for doc in uploaded:
        outputs = load_outputs(metadata_dir, doc)
        records, unreadable = store.read(doc)
        if outputs is None:
            documents.append({"document_id": doc, "filename": (filenames or {}).get(doc), "processed": False,
                              "records": len(records)})
            continue
        state, stale = resolve(records, outputs)
        dt = document_type_state(records)
        dtype = dt.get("document_type") if dt else UNASSIGNED
        progress = _progress(outputs, state, stale, unreadable)
        for k, v in progress.items():
            totals[k] += v
        for src in SOURCES:
            sub = [e for e in outputs["elements"] if e["prediction_source"] == src]
            for k, v in _progress(outputs, state, [], 0, sub).items():
                if k not in ("stale_records", "unreadable_records"):
                    source_counts[src][k] += v
        disagreements += _disagreements(records, outputs)
        counted = []
        for e in outputs["elements"]:
            s = state.get(e["element_id"])
            if s and s["match"] in COUNTED_MATCHES and s["record"].get("status") in LABELLED:
                r = s["record"]
                items.append({"document_id": doc, "element_id": e["element_id"], "page_number": e["page_number"],
                              "page_type": e["page_type"], "document_type": dtype,
                              "prediction_source": e["prediction_source"], "predicted_class": e["predicted_class"],
                              "verified_class": r["verified_class"], "carried_forward": s["match"] == CARRIED,
                              "record_id": r["record_id"]})
                counted.append(r["record_id"])
        documents.append({"document_id": doc, "filename": (filenames or {}).get(doc), "processed": True,
                          "document_type": dtype, "progress": progress,
                          "prediction_sources": sorted({e["prediction_source"] for e in outputs["elements"]})})
        manifest[doc] = {"annotation_file_sha256": store.file_sha256(doc), "annotation_records": len(records),
                         "output_fingerprint": outputs["fingerprint"], "counted_record_ids": sorted(counted)}
    by_source = {}
    for src in SOURCES:
        sub = [it for it in items if it["prediction_source"] == src]
        c = dict(source_counts[src])
        c["correct"] = sum(1 for it in sub if it["verified_class"] == it["predicted_class"])
        c["incorrect"] = len(sub) - c["correct"]
        c["scored_carried_forward"] = sum(1 for it in sub if it["carried_forward"])
        by_source[src] = {"title": SOURCE_TITLES[src], **_source_metrics(sub, c)}
    present = [s for s in SOURCES if any(it["prediction_source"] == s for it in items)]
    combined_pairs = [(it["verified_class"], it["predicted_class"]) for it in items]
    return {
        "evaluator_version": EVALUATOR_VERSION, "taxonomy_version": TAXONOMY_VERSION,
        "generated_at": _now(),
        "ground_truth": "human verification records only (data/ground_truth/realworld/*.jsonl)",
        "thresholds": {"min_verified": MIN_VERIFIED, "min_class_support": MIN_CLASS_SUPPORT,
                       "confidence_interval": "Wilson score, 95%"},
        "counts": {
            "uploaded_documents": len(uploaded),
            "processed_documents": sum(1 for d in documents if d["processed"]),
            "documents_with_verifications": sum(1 for d in documents if d["processed"]
                                                and d["progress"]["extracted"] != d["progress"]["pending"]),
            "extracted_elements": totals["extracted"], "verified_elements": totals["verified"],
            "carried_forward": totals["carried_forward"], "needs_reverification": totals["needs_reverification"],
            "uncertain": totals["uncertain"], "unreviewable": totals["unreviewable"], "pending": totals["pending"],
            "stale_records": totals["stale_records"], "unreadable_records": totals["unreadable_records"],
            "elements_with_reviewer_disagreement": disagreements,
        },
        "by_prediction_source": by_source,
        "optional_combined": {"warning": COMBINED_WARNING, "sources_present": present,
                              "classification": classification_metrics(combined_pairs)},
        "not_measured": NOT_MEASURED,
        "documents": documents,
        "manifest": manifest,
    }


# ---------------- evaluation snapshots ----------------

def save_run(evaluation_dir: Path, metrics: dict[str, Any]) -> dict[str, Any]:
    """Store the metrics as a NEW realworld_run_<ts>/results.json (never overwrites)."""
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC)
    for _ in range(1000):  # the clock can repeat within a microsecond (Windows): take the next free name
        run_id = f"realworld_run_{stamp.strftime('%Y%m%dT%H%M%S%f')}"
        run_dir = evaluation_dir / run_id
        try:
            run_dir.mkdir(exist_ok=False)
            break
        except FileExistsError:
            stamp += timedelta(microseconds=1)
    else:
        raise RealWorldError("could not allocate a new evaluation run folder")
    run = {"schema": RUN_SCHEMA, "run_id": run_id, **metrics}
    with (run_dir / "results.json").open("x", encoding="utf-8") as fh:
        json.dump(run, fh, indent=2, ensure_ascii=False)
    return run


def _run_headline(run: dict[str, Any]) -> dict[str, Any]:
    out = {"run_id": run.get("run_id"), "generated_at": run.get("generated_at"),
           "evaluator_version": run.get("evaluator_version"), "taxonomy_version": run.get("taxonomy_version"),
           "verified_elements": (run.get("counts") or {}).get("verified_elements"), "sources": {}}
    for src, m in (run.get("by_prediction_source") or {}).items():
        c = m.get("classification") or {}
        out["sources"][src] = {k: c.get(k) for k in ("n", "status", "accuracy", "accuracy_ci95", "macro_f1",
                                                      "weighted_f1")}
    return out


def list_runs(evaluation_dir: Path) -> list[dict[str, Any]]:
    if not evaluation_dir.is_dir():
        return []
    out = []
    for d in sorted(evaluation_dir.iterdir()):
        if d.is_dir() and RUN_RE.match(d.name):
            run = get_run(evaluation_dir, d.name)
            out.append(_run_headline(run) if run else {"run_id": d.name, "readable": False})
    return out


def get_run(evaluation_dir: Path, run_id: str) -> dict[str, Any] | None:
    if not RUN_RE.match(run_id or ""):
        return None
    path = evaluation_dir / run_id / "results.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        return None


def taxonomy() -> dict[str, Any]:
    return {"taxonomy_version": TAXONOMY_VERSION, "annotator_version": ANNOTATOR_VERSION,
            "evaluator_version": EVALUATOR_VERSION, "classes": list(CLASSES), "document_types": list(DOCUMENT_TYPES),
            "statuses": list(STATUSES), "review_modes": list(REVIEW_MODES), "prediction_sources": list(SOURCES),
            "source_titles": SOURCE_TITLES}
