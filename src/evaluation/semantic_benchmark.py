"""Semantic classification benchmark against manually labelled synthetic ground truth (testing only).

Runs detection -> parsing (real OCR for the scanned document) -> layout + semantic labels on the PDFs from
src/evaluation/semantic_dataset.py and compares the predicted class of every labelled item with its label.
No LLM, no Redis, no network: the STRUCTURED / UNSTRUCTURED part is measured on the rule classifier, and AMBIGUOUS
elements are counted as the LLM calls the pipeline would make (unique per document, as the service de-duplicates).

Matching
  text item   -> the element on the same page with the highest share of the item's tokens (>= MATCH_MIN_SHARE)
  region item -> the TABLE / IMAGE element (or page-level figure entity, when present) with IoU >= REGION_MIN_IOU
  no match    -> predicted "MISSING"

Figures (v2, S3): predicted figures are the page-level figure entities (page.figures) plus IMAGE elements that no
entity covers (older outputs: IMAGE elements only). Ground-truth FIGURE / CHART / IMAGE regions are matched one-to-one
(greedy, highest IoU first, IoU >= REGION_MIN_IOU): detection precision / recall / F1, mean IoU, kind accuracy, false
positives / negatives. Caption association: for every ground-truth region with a caption (figures and tables), the
caption linked to the matched prediction must be that caption. Text roles: FIGURE_TEXT items with a role.

Structure (v5, S9): reading order = pairwise / adjacent order of matched reading-flow items on a page (documents
labelled ordered); column count per labelled page; continuation links (precision / recall against the labelled pairs,
every link in an ordered document that is not labelled is a false positive); equation fragment groups; math_text
(sub/superscripts marked, compared without whitespace and equation numbers); inline maths (expected spans found,
spans predicted in maths-free paragraphs); text preservation (labelled text missing from the elements, and on pages
with a text layer, text-layer tokens missing from or duplicated in the elements).

Results go to a new <evaluation_dir>/semantic_run_<ts>/ (dataset/, results.json, summary.md); nothing is overwritten.
Metrics are only as representative as the dataset: small per-class supports are reported next to every score.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import pymupdf

from src.classification.prompts import PROMPT_VERSION
from src.classification.rules import RuleBasedClassifier
from src.config.settings import Settings
from src.detection import PageDetector
from src.evaluation.evaluate import _norm
from src.evaluation.semantic_dataset import (CLASSES, DATASET_VERSION, FORM_REPORT_DOCUMENTS, MULTI_COLUMN_DOCUMENTS,
                                             STRUCTURED_CLASSES, V1_DOCUMENTS, V2_DOCUMENTS, V3_DOCUMENTS,
                                             V4_DOCUMENTS, GTDocument, GTItem, build_dataset)
from src.layout import LayoutAnalyzer
from src.models.classification import Category
from src.models.document import utc_now
from src.models.elements import BoundingBox, DocumentExtraction, Element, ElementType, ExtractionSource
from src.parsing import DocumentParser
from src.utils.fileio import atomic_write_text

EVAL_VERSION = "sem-eval-v5"  # v2: figures; v3: special elements (S4); v4: tables (S5); v5: structure, maths (S9)
MATCH_MIN_SHARE = 0.5
REUSE_MAX_TOKENS, REUSE_MAX_RATIO = 4, 4  # v3: reuse of an already matched element (see match_document)
REGION_MIN_IOU = 0.5
REGION_MEMBER_INSIDE = 0.6
MISSING = "MISSING"

# Existing semantic labels -> evaluation classes (the approved taxonomy). Labels not listed map to themselves.
SEMANTIC_TO_CLASS = {
    "TITLE": "DOCUMENT_TITLE", "PAGE_TITLE": "TITLE",
    "HEADING_1": "HEADING", "HEADING_2": "SUBHEADING", "HEADING_3": "SUBHEADING",
    "AUTHOR": "DOCUMENT_METADATA", "AFFILIATION": "DOCUMENT_METADATA", "EMAIL": "DOCUMENT_METADATA",
    "METADATA": "DOCUMENT_METADATA",
}
TYPE_TO_CLASS = {
    ElementType.PARAGRAPH: "PARAGRAPH", ElementType.TEXT_BLOCK: "PARAGRAPH", ElementType.HEADING: "HEADING",
    ElementType.LIST: "LIST", ElementType.TABLE: "TABLE", ElementType.KEY_VALUE: "KEY_VALUE",
    ElementType.HEADER: "HEADER", ElementType.FOOTER: "FOOTER", ElementType.IMAGE: "IMAGE",
}
# Source files whose content defines the classification behaviour measured here (fingerprinted per run).
FINGERPRINT_FILES = ("src/parsing/digital.py", "src/parsing/ocr.py", "src/parsing/page_parser.py",
                     "src/parsing/figures.py", "src/layout/analyzer.py", "src/layout/semantic.py",
                     "src/layout/structure.py", "src/layout/figures.py", "src/classification/rules.py",
                     "src/parsing/marks.py", "src/parsing/text_tables.py")
FIGURE_CLASSES = {"FIGURE", "CHART", "IMAGE"}
FIGURE_KIND_TO_CLASS = {"chart": "CHART", "diagram": "FIGURE", "figure": "FIGURE", "image": "IMAGE"}


def predicted_class(e: Element) -> str:
    """The evaluation class of an element: its semantic label (mapped), else its layout type."""
    label = e.attributes.get("semantic_class") or e.attributes.get("semantic_label")
    if label:
        return SEMANTIC_TO_CLASS.get(label, label)
    return TYPE_TO_CLASS.get(e.element_type, e.element_type.value)


def _tokens(text: str) -> Counter:
    return Counter(_norm(text).split())


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    inter = a.intersection_area(b)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def figure_predictions(page: Any) -> list[dict[str, Any]]:
    """Predicted figures of a page: figure entities (page.figures) and IMAGE elements no entity covers (decorative
    full-page backgrounds excluded). Each: {id, box, class, caption_element_id, text_roles}."""
    if page is None:
        return []
    figures = list(getattr(page, "figures", None) or [])
    covered = {i for f in figures for i in f.image_element_ids}
    out = [{"id": f.figure_id, "box": f.bbox, "class": FIGURE_KIND_TO_CLASS.get(f.kind, "FIGURE"),
            "caption_element_id": f.caption_element_id, "text_roles": dict(f.text_roles)} for f in figures]
    out += [{"id": e.element_id, "box": e.coordinates, "class": "IMAGE", "caption_element_id": None, "text_roles": {}}
            for e in page.elements if e.element_type == ElementType.IMAGE and e.coordinates
            and e.element_id not in covered and not e.attributes.get("decorative_background")
            and not e.attributes.get("signature_ink")]  # S4: a signature picture is not a figure
    return out


def _region_candidates(page_elements: list[Element], page: Any) -> list[tuple[BoundingBox, str, str]]:
    """(box, predicted class, id) of region-like predictions: TABLE elements, signature pictures (S4) and predicted
    figures."""
    out = [(e.coordinates, predicted_class(e), e.element_id) for e in page_elements
           if e.coordinates and (e.element_type == ElementType.TABLE or e.attributes.get("signature_ink"))]
    return out + [(f["box"], f["class"], f["id"]) for f in figure_predictions(page)]


def _greedy_match(gt: list[tuple[int, BoundingBox]], pred: list[tuple[int, BoundingBox]]) -> list[tuple[int, int, float]]:
    """One-to-one (gt index, prediction index, IoU) pairs, highest IoU first, IoU >= REGION_MIN_IOU."""
    pairs = sorted(((_iou(g, p), gi, pi) for gi, g in gt for pi, p in pred), reverse=True)
    used_g: set[int] = set()
    used_p: set[int] = set()
    out = []
    for iou, gi, pi in pairs:
        if iou < REGION_MIN_IOU:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        out.append((gi, pi, iou))
    return out


def figure_document_rows(gt: GTDocument, extraction: DocumentExtraction) -> dict[str, list[dict[str, Any]]]:
    """Figure detection, caption association and text-role rows for one document (see the module docstring)."""
    pages = {p.page_number: p for p in extraction.pages}
    by_id = {e.element_id: e for e in extraction.elements}
    detection: list[dict[str, Any]] = []
    captions: list[dict[str, Any]] = []
    roles: list[dict[str, Any]] = []
    for number in sorted({i.page for i in gt.items} | set(pages)):
        page = pages.get(number)
        preds = figure_predictions(page)
        regions = [i for i in gt.items if i.page == number and i.bbox is not None and i.cls in FIGURE_CLASSES]
        matches = _greedy_match([(k, BoundingBox.from_tuple(i.bbox)) for k, i in enumerate(regions)],
                                [(k, f["box"]) for k, f in enumerate(preds)])
        matched_g = {gi: (pi, iou) for gi, pi, iou in matches}
        matched_p = {pi for _, pi, _ in matches}
        for k, item in enumerate(regions):
            pi, iou = matched_g.get(k, (None, 0.0))
            pred = preds[pi] if pi is not None else None
            detection.append({"document": gt.name, "page": number, "kind": "gt", "class": item.cls,
                              "predicted": pred["class"] if pred else MISSING, "prediction_id": pred and pred["id"],
                              "iou": round(iou, 3), "scenario": item.scenario})
            if item.caption:
                linked = by_id.get(pred["caption_element_id"]) if pred and pred["caption_element_id"] else None
                captions.append({"document": gt.name, "page": number, "class": item.cls, "caption": item.caption,
                                 "detected": pred is not None, "linked": linked.content if linked else None,
                                 "correct": bool(linked and _norm(linked.content) == _norm(item.caption))})
        for k, f in enumerate(preds):
            if k not in matched_p:
                detection.append({"document": gt.name, "page": number, "kind": "false_positive", "class": None,
                                  "predicted": f["class"], "prediction_id": f["id"], "iou": 0.0,
                                  "box": [round(v, 1) for v in (f["box"].x0, f["box"].y0, f["box"].x1, f["box"].y1)]})
        # table captions: the TABLE element matched to a ground-truth table region carries caption_element_id
        tables = [e for e in (page.elements if page else []) if e.element_type == ElementType.TABLE and e.coordinates]
        for item in (i for i in gt.items if i.page == number and i.cls == "TABLE" and i.bbox and i.caption):
            box = BoundingBox.from_tuple(item.bbox)
            best = max(tables, key=lambda e: _iou(box, e.coordinates), default=None)
            table = best if best is not None and _iou(box, best.coordinates) >= REGION_MIN_IOU else None
            cap_id = table.attributes.get("caption_element_id") if table else None
            linked = by_id.get(cap_id) if cap_id else None
            captions.append({"document": gt.name, "page": number, "class": "TABLE", "caption": item.caption,
                             "detected": table is not None, "linked": linked.content if linked else None,
                             "correct": bool(linked and _norm(linked.content) == _norm(item.caption))})
        roles_on_page = {eid: role for f in preds for eid, role in f["text_roles"].items()}
        for item in (i for i in gt.items if i.page == number and i.role and i.text):
            want = _tokens(item.text)
            total = sum(want.values()) or 1
            scored = [(sum((want & _tokens(e.content)).values()) / total, -len(e.content), e)
                      for e in (page.elements if page else []) if e.element_type != ElementType.IMAGE]
            best = max(scored, default=None, key=lambda t: (t[0], t[1]))
            e = best[2] if best and best[0] >= MATCH_MIN_SHARE else None
            roles.append({"document": gt.name, "page": number, "text": item.text, "role": item.role,
                          "predicted": roles_on_page.get(e.element_id, "none") if e else MISSING})
    return {"detection": detection, "captions": captions, "roles": roles}


def figure_metrics(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    det = rows["detection"]
    gt = [r for r in det if r["kind"] == "gt"]
    tp = [r for r in gt if r["predicted"] != MISSING]
    fp = [r for r in det if r["kind"] == "false_positive"]
    fn = [r for r in gt if r["predicted"] == MISSING]
    precision = len(tp) / (len(tp) + len(fp)) if tp or fp else 0.0
    recall = len(tp) / len(gt) if gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    per_class = {}
    for cls in sorted({r["class"] for r in gt}):
        g = [r for r in gt if r["class"] == cls]
        per_class[cls] = {"support": len(g), "detected": sum(r["predicted"] != MISSING for r in g),
                          "kind_correct": sum(r["predicted"] == cls for r in g)}
    caps = rows["captions"]
    roles = rows["roles"]
    return {
        "gt_regions": len(gt), "predicted": len(tp) + len(fp), "true_positives": len(tp),
        "false_positives": len(fp), "false_negatives": len(fn),
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "mean_iou": round(sum(r["iou"] for r in tp) / len(tp), 4) if tp else 0.0,
        "kind_accuracy": round(sum(r["predicted"] == r["class"] for r in tp) / len(tp), 4) if tp else 0.0,
        "per_class": per_class,
        "caption_links": len(caps), "caption_correct": sum(c["correct"] for c in caps),
        "caption_accuracy": round(sum(c["correct"] for c in caps) / len(caps), 4) if caps else 0.0,
        "caption_accuracy_detected": round(sum(c["correct"] for c in caps if c["detected"])
                                           / max(1, sum(c["detected"] for c in caps)), 4),
        "role_items": len(roles), "role_correct": sum(r["role"] == r["predicted"] for r in roles),
        "role_accuracy": round(sum(r["role"] == r["predicted"] for r in roles) / len(roles), 4) if roles else 0.0,
        "false_positive_list": fp, "false_negative_list": fn,
        "caption_errors": [c for c in caps if not c["correct"]],
        "role_errors": [r for r in roles if r["role"] != r["predicted"]],
    }


def match_document(gt: GTDocument, extraction: DocumentExtraction,
                   rules: RuleBasedClassifier) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """(item rows, unlabelled elements, estimated LLM calls) for one document."""
    pages = {p.page_number: p for p in extraction.pages}
    rule_results = {e.element_id: rules.classify(e) for e in extraction.elements}
    rows: list[dict[str, Any]] = []
    used: set[str] = set()
    for item in gt.items:
        page = pages.get(item.page)
        elements = page.elements if page else []
        row: dict[str, Any] = {"document": gt.name, "source": gt.source, "page": item.page, "class": item.cls,
                               "text": item.text, "bbox": item.bbox, "scenario": item.scenario,
                               "predicted": MISSING, "element_id": None, "match": 0.0}
        if item.bbox is not None:
            region = BoundingBox.from_tuple(item.bbox)
            best = max(((_iou(region, box), cls, rid) for box, cls, rid in _region_candidates(elements, page)),
                       default=None, key=lambda t: t[0])
            if best and best[0] >= REGION_MIN_IOU:
                row.update(predicted=best[1], element_id=best[2] or None, match=round(best[0], 3))
            for e in elements:  # text drawn inside the region belongs to it (not "unlabelled")
                if e.coordinates and e.coordinates.overlap_fraction(region) >= REGION_MEMBER_INSIDE:
                    used.add(e.element_id)
        else:
            want = _tokens(item.text or "")
            total = sum(want.values()) or 1
            # v3: an element already matched to another item is reused only when it is label-sized for this item
            # (merged labels such as "2023 2024 2025" stay shared), so a missing "1" does not take a ten-word footnote
            # that starts with "1".
            scored = [(sum((want & _tokens(e.content)).values()) / total, -len(e.content), e) for e in elements
                      if e.element_type != ElementType.IMAGE and (e.element_id not in used or sum(
                          _tokens(e.content).values()) <= max(REUSE_MAX_TOKENS, REUSE_MAX_RATIO * total))]
            best = max(scored, default=None, key=lambda t: (t[0], t[1]))
            if best and best[0] >= MATCH_MIN_SHARE:
                e = best[2]
                r = rule_results[e.element_id]
                used.add(e.element_id)
                row.update(predicted=predicted_class(e), element_id=e.element_id, match=round(best[0], 3),
                           element_type=e.element_type.value, layout_reason=e.attributes.get("layout_reason"),
                           semantic_reason=e.attributes.get("semantic_reason"),
                           rule_category=r.category.value, rule_confidence=r.confidence)
        if row.get("element_id") and "rule_category" not in row:
            e = next((x for x in elements if x.element_id == row["element_id"]), None)
            if e is not None:
                r = rule_results[e.element_id]
                row.update(rule_category=r.category.value, rule_confidence=r.confidence)
        rows.append(row)
    unlabelled = [{"document": gt.name, "page": e.page_number, "element_id": e.element_id,
                   "element_type": e.element_type.value, "predicted": predicted_class(e), "content": e.content[:80]}
                  for e in extraction.elements if e.element_id not in used]
    ambiguous_keys = {(_norm(e.content), e.element_type.value) for e in extraction.elements
                      if rule_results[e.element_id].category == Category.AMBIGUOUS}
    return rows, unlabelled, len(ambiguous_keys)


def _prf(confusion: Counter, label: str) -> dict[str, float]:
    tp = confusion[(label, label)]
    fp = sum(v for (t, p), v in confusion.items() if p == label and t != label)
    fn = sum(v for (t, p), v in confusion.items() if t == label and p != label)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn, "predicted": tp + fp}


def classification_metrics(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Per-class precision / recall / F1, macro-F1 and weighted-F1 over the classes present in the ground truth,
    accuracy and the confusion matrix (rows = true class, columns = predicted class, MISSING = not found)."""
    confusion = Counter(pairs)
    order = {c: i for i, c in enumerate((*CLASSES, MISSING))}
    labels = sorted({t for t, _ in pairs}, key=lambda c: order.get(c, len(order)))
    per_class = {c: _prf(confusion, c) for c in labels}
    total = len(pairs)
    macro = sum(m["f1"] for m in per_class.values()) / len(per_class) if per_class else 0.0
    weighted = sum(m["f1"] * m["support"] for m in per_class.values()) / total if total else 0.0
    columns = sorted({p for _, p in pairs}, key=lambda c: order.get(c, len(order)))
    return {
        "items": total,
        "accuracy": round(sum(confusion[(c, c)] for c in labels) / total, 4) if total else 0.0,
        "macro_f1": round(macro, 4),
        "weighted_f1": round(weighted, 4),
        "per_class": {c: {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}
                      for c, m in per_class.items()},
        "confusion": {"rows": labels, "columns": columns,
                      "counts": [[confusion[(t, p)] for p in columns] for t in labels]},
    }


def category_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Rule classifier vs the expected category (TABLE / KEY_VALUE structured, everything else unstructured), on
    matched items. AMBIGUOUS = would go to the LLM; wrong = decided by rules with the wrong category."""
    matched = [r for r in rows if r.get("rule_category")]
    decided = [r for r in matched if r["rule_category"] != Category.AMBIGUOUS.value]
    expected = {id(r): ("STRUCTURED" if r["class"] in STRUCTURED_CLASSES else "UNSTRUCTURED") for r in matched}
    wrong = [r for r in decided if r["rule_category"] != expected[id(r)]]
    ambiguous = Counter(r["class"] for r in matched if r["rule_category"] == Category.AMBIGUOUS.value)
    return {
        "matched_items": len(matched),
        "rule_decided": len(decided),
        "rule_decided_correct": len(decided) - len(wrong),
        "rule_decided_accuracy": round((len(decided) - len(wrong)) / len(decided), 4) if decided else 0.0,
        "ambiguous_items": sum(ambiguous.values()),
        "ambiguous_by_class": dict(sorted(ambiguous.items())),
        "wrong": [{k: r[k] for k in ("document", "page", "class", "text", "rule_category", "rule_confidence")}
                  for r in wrong],
    }


FURNITURE_CLASSES = {"HEADER", "FOOTER", "PAGE_NUMBER"}
FLOW_CLASSES = {"DOCUMENT_TITLE", "TITLE", "HEADING", "SUBHEADING", "PARAGRAPH", "ABSTRACT", "CAPTION", "EQUATION",
                "LIST", "KEY_VALUE", "DOCUMENT_METADATA"}
FURNITURE_TYPES = {ElementType.HEADER.value, ElementType.FOOTER.value}


def routing_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Whether matched text items land in the right place: page furniture (HEADER / FOOTER element types, kept out
    of the Markdown/TXT reading flow) for HEADER / FOOTER / PAGE_NUMBER, the reading flow for content classes.
    A correct semantic label does not help if the element is routed as furniture (or vice versa)."""
    checked = [r for r in rows if r.get("element_type") and r["class"] in FURNITURE_CLASSES | FLOW_CLASSES]
    wrong = [r for r in checked
             if (r["class"] in FURNITURE_CLASSES) != (r["element_type"] in FURNITURE_TYPES)]
    return {"checked_items": len(checked), "correct": len(checked) - len(wrong),
            "accuracy": round((len(checked) - len(wrong)) / len(checked), 4) if checked else 0.0,
            "wrong": [{k: r[k] for k in ("document", "page", "class", "element_type", "text")} for r in wrong]}


# --- v5 (S9): reading structure, mathematics and text preservation ------------------------------------------------
ORDER_CLASSES = FLOW_CLASSES  # reading order is scored on reading-flow items (furniture, figure text, footnotes out)
EQUATION_NUMBER_RE = re.compile(r"\(\d{1,3}\)")


def _nospace(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


def _ptokens(text: str) -> Counter:
    """Text-preservation tokens: NFKC, lower case, words (any script) and single symbol characters, so Greek letters
    and maths symbols count (unlike the ASCII-only matching tokens)."""
    return Counter(re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFKC", text).lower()))


def _element_ptokens(e: Element) -> Counter:
    if e.element_type == ElementType.IMAGE:
        return Counter()
    rows = e.attributes.get("rows") if e.element_type == ElementType.TABLE else None
    if rows:  # table content joins cells with " | "; count the cells themselves
        return sum((_ptokens(str(c)) for r in rows for c in r if c), Counter())
    return _ptokens(e.content)


def _columns_predicted(page: Any) -> int:
    els = page.elements if page else []
    if not any(e.attributes.get("reading_order_method") == "columns" for e in els):
        return 1
    return len({e.attributes.get("reading_column") for e in els} - {None, "full"}) or 1


def structure_document_rows(path: Path, gt: GTDocument, extraction: DocumentExtraction,
                            rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """v5 rows for one document: reading order (ordered documents), column counts, continuation links, equation
    groups, math_text, inline maths and text preservation. rows = match_document rows (same order as gt.items)."""
    pages = {p.page_number: p for p in extraction.pages}
    by_id = {e.element_id: e for e in extraction.elements}
    pairs = list(zip(gt.items, rows))
    out: dict[str, list[dict[str, Any]]] = {k: [] for k in ("order", "columns", "continuation", "groups",
                                                             "math_text", "inline", "preservation")}
    # reading order: pairwise and adjacent order of matched flow items on the same page
    if gt.ordered:
        for number in sorted({i.page for i in gt.items}):
            seq = [(i, by_id[r["element_id"]]) for i, r in pairs if i.page == number and i.text and not i.group
                   and i.cls in ORDER_CLASSES and r.get("element_id") in by_id]
            ri = [e.attributes.get("reading_index") for _, e in seq]
            total = correct = adjacent = adjacent_ok = 0
            wrong: list[str] = []
            for a in range(len(seq)):
                for b in range(a + 1, len(seq)):
                    if seq[a][1] is seq[b][1] or ri[a] is None or ri[b] is None:
                        continue
                    total += 1
                    ok = ri[a] < ri[b]
                    correct += ok
                    if b == a + 1:
                        adjacent += 1
                        adjacent_ok += ok
                        if not ok:
                            wrong.append(f"{(seq[a][0].text or '')[:30]!r} before {(seq[b][0].text or '')[:30]!r}")
            out["order"].append({"document": gt.name, "page": number, "items": len(seq), "pairs": total,
                                 "pairs_correct": correct, "adjacent": adjacent, "adjacent_correct": adjacent_ok,
                                 "method": next((e.attributes.get("reading_order_method") for _, e in seq), None),
                                 "unordered": sum(x is None for x in ri), "adjacent_errors": wrong})
        # continuation links: labelled pairs vs every link the pipeline made in this document
        text_row = {i.text: r for i, r in pairs if i.text}
        expected = set()
        for i, r in pairs:
            if not i.continues:
                continue
            a, b = text_row.get(i.continues, {}).get("element_id"), r.get("element_id")
            same = a is not None and a == b
            linked = bool(a and b and not same and by_id[b].attributes.get("continues_from") == a)
            expected.add((a, b))
            out["continuation"].append({"document": gt.name, "page": i.page, "kind": "gt", "from": a, "to": b,
                                        "correct": linked or same, "joined_by_parser": same,
                                        "reason": by_id[b].attributes.get("continuation_reason") if b else None,
                                        "text": (i.text or "")[:50]})
        for e in extraction.elements:
            src = e.attributes.get("continues_from")
            if src and (src, e.element_id) not in expected:
                out["continuation"].append({"document": gt.name, "page": e.page_number, "kind": "false_positive",
                                            "from": src, "to": e.element_id,
                                            "reason": e.attributes.get("continuation_reason"),
                                            "text": e.content[:50]})
    for number, want in sorted(gt.columns.items()):
        got = _columns_predicted(pages.get(number))
        out["columns"].append({"document": gt.name, "page": number, "expected": want, "predicted": got,
                               "correct": got == want})
    # equations: fragment groups, math_text (scripts marked), inline maths
    groups: dict[str, list[tuple[GTItem, dict[str, Any]]]] = {}
    for i, r in pairs:
        if i.group:
            groups.setdefault(i.group, []).append((i, r))
    for name, members in groups.items():
        ids = [r.get("element_id") for _, r in members]
        found = [x for x in ids if x in by_id]
        tags = {by_id[x].attributes.get("equation_group") for x in found}
        single = len(set(found)) == 1
        tag = next(iter(tags)) if len(tags) == 1 else None
        outside = [e.element_id for e in extraction.elements if tag and e.element_id not in found
                   and e.attributes.get("equation_group") == tag]
        ok = len(found) == len(ids) and (single or (tag is not None and not outside))
        out["groups"].append({"document": gt.name, "group": name, "fragments": len(ids), "matched": len(found),
                              "elements": sorted(set(found)), "predicted_groups": sorted(str(t) for t in tags),
                              "correct": ok})
    for i, r in pairs:
        e = by_id.get(r.get("element_id") or "")
        if i.math_text is not None:
            pred = (e.attributes.get("math_text") or e.content) if e else None
            norm = lambda s: _nospace(EQUATION_NUMBER_RE.sub("", s))  # noqa: E731
            out["math_text"].append({"document": gt.name, "page": i.page, "expected": i.math_text, "predicted": pred,
                                     "scripts": "_{" in i.math_text or "^{" in i.math_text,
                                     "correct": pred is not None and norm(pred) == norm(i.math_text)})
        if i.math is not None:
            spans = [str(s.get("text", "")) for s in (e.attributes.get("math_spans") or [])] if e else []
            found = [m for m in i.math if any(_nospace(m) in _nospace(s)
                                              and len(_nospace(s)) <= 3 * len(_nospace(m)) + 4 for s in spans)]
            out["inline"].append({"document": gt.name, "page": i.page, "text": (i.text or "")[:50],
                                  "expected": i.math, "predicted": spans, "found": found,
                                  "false_positives": len(spans) if not i.math else 0})
    # text preservation: labelled text missing from the extraction; extracted tokens beyond the PDF's own text
    with pymupdf.open(path) as doc:
        layer = {n + 1: _ptokens(doc[n].get_text()) for n in range(doc.page_count)}
    for number in sorted(set(layer) | set(pages)):
        page = pages.get(number)
        got = sum((_element_ptokens(e) for e in (page.elements if page else [])), Counter())
        # OCR'd text (scanned pages, image regions) is not in the text layer: it is never counted as duplicated
        ocr = sum((_element_ptokens(e) for e in (page.elements if page else [])
                   if e.source == ExtractionSource.TESSERACT), Counter())
        ref_gt = sum((_ptokens(i.text) for i in gt.items if i.page == number and i.text), Counter())
        text_layer = layer.get(number, Counter())
        missing_gt = ref_gt - got
        row = {"document": gt.name, "source": gt.source, "page": number, "gt_tokens": sum(ref_gt.values()),
               "extracted_tokens": sum(got.values()), "missing_gt": sum(missing_gt.values()),
               "missing_gt_examples": sorted(missing_gt)[:15],
               "text_layer_tokens": sum(text_layer.values()), "ocr_tokens": sum(ocr.values()),
               "missing_text_layer": None, "duplicated": None}
        if text_layer:  # digital / mixed pages: the text layer is the reference for loss and duplication
            missing_tl = text_layer - got
            dup = (got - ocr) - (text_layer | ref_gt)
            row.update(missing_text_layer=sum(missing_tl.values()), missing_text_layer_examples=sorted(missing_tl)[:15],
                       duplicated=sum(dup.values()), duplicated_examples=sorted(dup)[:15])
        out["preservation"].append(row)
    return out


def _ratio(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def structure_metrics(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    order, cols, cont = rows["order"], rows["columns"], rows["continuation"]
    gt_links = [r for r in cont if r["kind"] == "gt"]
    fp_links = [r for r in cont if r["kind"] == "false_positive"]
    tp = sum(r["correct"] for r in gt_links)
    predicted = sum(1 for r in gt_links if r["correct"]) + len(fp_links)
    p, rc = _ratio(tp, predicted), _ratio(tp, len(gt_links))
    inline = rows["inline"]
    expected_spans = sum(len(r["expected"]) for r in inline)
    mt = rows["math_text"]
    pres = rows["preservation"]
    digital_pres = [r for r in pres if r["duplicated"] is not None]
    return {
        "reading_order": {
            "pages": len(order), "pairs": sum(r["pairs"] for r in order),
            "pairwise_accuracy": _ratio(sum(r["pairs_correct"] for r in order), sum(r["pairs"] for r in order)),
            "adjacent_accuracy": _ratio(sum(r["adjacent_correct"] for r in order), sum(r["adjacent"] for r in order)),
            "pages_fully_correct": sum(r["pairs"] == r["pairs_correct"] for r in order),
            "unordered_items": sum(r["unordered"] for r in order),
        },
        "columns": {"pages": len(cols), "correct": sum(r["correct"] for r in cols),
                    "accuracy": _ratio(sum(r["correct"] for r in cols), len(cols)),
                    "errors": [r for r in cols if not r["correct"]]},
        "continuation": {"gt_links": len(gt_links), "true_positives": tp, "false_positives": len(fp_links),
                         "false_negatives": len(gt_links) - tp, "precision": p, "recall": rc,
                         "f1": round(2 * p * rc / (p + rc), 4) if p and rc else 0.0,
                         "missed": [r for r in gt_links if not r["correct"]], "false_positive_list": fp_links},
        "equations": {
            "groups": len(rows["groups"]), "groups_correct": sum(r["correct"] for r in rows["groups"]),
            "group_accuracy": _ratio(sum(r["correct"] for r in rows["groups"]), len(rows["groups"])),
            "math_text_items": len(mt), "math_text_correct": sum(r["correct"] for r in mt),
            "math_text_accuracy": _ratio(sum(r["correct"] for r in mt), len(mt)),
            "script_items": sum(r["scripts"] for r in mt),
            "script_items_correct": sum(r["correct"] for r in mt if r["scripts"]),
            "inline_expected": expected_spans, "inline_found": sum(len(r["found"]) for r in inline),
            "inline_recall": _ratio(sum(len(r["found"]) for r in inline), expected_spans),
            "inline_false_positives": sum(r["false_positives"] for r in inline),
            "group_errors": [r for r in rows["groups"] if not r["correct"]],
            "math_text_errors": [r for r in mt if not r["correct"]],
        },
        "text_preservation": {
            "pages": len(pres), "gt_tokens": sum(r["gt_tokens"] for r in pres),
            "missing_gt_tokens": sum(r["missing_gt"] for r in pres),
            "text_layer_pages": len(digital_pres),
            "text_layer_tokens": sum(r["text_layer_tokens"] for r in digital_pres),
            "missing_text_layer_tokens": sum(r["missing_text_layer"] for r in digital_pres),
            "duplicated_tokens": sum(r["duplicated"] for r in digital_pres),
            "by_source": {s: {"missing_gt_tokens": sum(r["missing_gt"] for r in pres if r["source"] == s),
                              "gt_tokens": sum(r["gt_tokens"] for r in pres if r["source"] == s)}
                          for s in sorted({r["source"] for r in pres})},
            "problems": [r for r in pres if r["missing_gt"] or r["missing_text_layer"] or r["duplicated"]],
        },
    }


def code_fingerprint(root: Path = Path(".")) -> dict[str, str]:
    out = {}
    for f in FINGERPRINT_FILES:
        p = root / f
        out[f] = hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else "missing"
    return out


def analyze_document(settings: Settings, path: Path, document_id: str) -> DocumentExtraction:
    with pymupdf.open(path) as doc:
        detection = PageDetector(settings).detect(doc, document_id)
    return LayoutAnalyzer().analyze(DocumentParser(settings).parse(path, detection))


def _cell_norm(c: Any) -> str:
    return " ".join(str(c).split()) if c else ""


def table_document_rows(gt: GTDocument, extraction: DocumentExtraction) -> list[dict[str, Any]]:
    """S5: one row per GT TABLE region (matched or missed) and per unmatched predicted TABLE (false positive)."""
    out: list[dict[str, Any]] = []
    by_id = {e.element_id: e for e in extraction.elements}
    for page in extraction.pages:
        gts = [(k, i) for k, i in enumerate(gt.items) if i.page == page.page_number and i.cls == "TABLE" and i.bbox]
        preds = [e for e in page.elements if e.element_type == ElementType.TABLE and e.coordinates]
        pairs = _greedy_match([(k, BoundingBox.from_tuple(i.bbox)) for k, i in gts],
                              [(n, e.coordinates) for n, e in enumerate(preds)])
        matched = {gk: (pn, iou) for gk, pn, iou in pairs}
        for k, item in gts:
            row: dict[str, Any] = {"document": gt.name, "page": page.page_number, "kind": "gt",
                                   "scenario": item.scenario, "detected": k in matched}
            if k in matched:
                pn, iou = matched[k]
                e = preds[pn]
                rows = e.attributes.get("rows") or []
                cap = by_id.get(e.attributes.get("caption_element_id") or "")
                row.update(element_id=e.element_id, iou=round(iou, 3), method=e.attributes.get("table_method", "pdfplumber"),
                           predicted_shape=[len(rows), max((len(r) for r in rows), default=0)])
                if item.cells:
                    want = item.cells
                    row["gt_shape"] = [len(want), max(len(r) for r in want)]
                    row["rows_ok"] = row["predicted_shape"][0] == row["gt_shape"][0]
                    row["cols_ok"] = row["predicted_shape"][1] == row["gt_shape"][1]
                    filled = [(r, c, v) for r, wr in enumerate(want) for c, v in enumerate(wr) if v]
                    exact = sum(1 for r, c, v in filled if r < len(rows) and c < len(rows[r])
                                and _cell_norm(rows[r][c]) == _cell_norm(v))
                    found = " ".join(_cell_norm(c) for r in rows for c in r)
                    row["cells"] = len(filled)
                    row["cells_exact"] = exact  # same text at the same row / column
                    row["cells_text_found"] = sum(1 for _, _, v in filled if _cell_norm(v) in found)
                if item.caption:
                    row["caption"] = item.caption
                    row["caption_linked"] = cap.content.strip() if cap else None
                    row["caption_correct"] = bool(cap) and _norm(cap.content) == _norm(item.caption)
            else:
                row.update(iou=0.0, caption=item.caption, caption_correct=False if item.caption else None)
                if item.cells:
                    row["gt_shape"] = [len(item.cells), max(len(r) for r in item.cells)]
            out.append(row)
        used = {pn for _, pn, _ in pairs}
        for n, e in enumerate(preds):
            if n not in used:
                c = e.coordinates
                out.append({"document": gt.name, "page": page.page_number, "kind": "false_positive",
                            "element_id": e.element_id, "method": e.attributes.get("table_method", "pdfplumber"),
                            "box": [round(v, 1) for v in (c.x0, c.y0, c.x1, c.y1)], "content": e.content[:80]})
    return out


def table_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gt = [r for r in rows if r["kind"] == "gt"]
    tp = [r for r in gt if r["detected"]]
    fp = [r for r in rows if r["kind"] == "false_positive"]
    p = len(tp) / (len(tp) + len(fp)) if tp or fp else 0.0
    rc = len(tp) / len(gt) if gt else 0.0
    shaped = [r for r in tp if "rows_ok" in r]
    cells = sum(r["cells"] for r in shaped)
    caps = [r for r in gt if r.get("caption")]
    return {
        "gt_tables": len(gt), "true_positives": len(tp), "false_positives": len(fp), "false_negatives": len(gt) - len(tp),
        "precision": round(p, 4), "recall": round(rc, 4), "f1": round(2 * p * rc / (p + rc), 4) if p + rc else 0.0,
        "mean_iou": round(sum(r["iou"] for r in tp) / len(tp), 4) if tp else 0.0,
        "row_count_accuracy": round(sum(r["rows_ok"] for r in shaped) / len(shaped), 4) if shaped else 0.0,
        "column_count_accuracy": round(sum(r["cols_ok"] for r in shaped) / len(shaped), 4) if shaped else 0.0,
        "cells": cells,
        "cell_exact_accuracy": round(sum(r["cells_exact"] for r in shaped) / cells, 4) if cells else 0.0,
        "cell_text_preserved": round(sum(r["cells_text_found"] for r in shaped) / cells, 4) if cells else 0.0,
        "caption_links": len(caps), "caption_correct": sum(1 for r in caps if r.get("caption_correct")),
        "caption_accuracy": round(sum(1 for r in caps if r.get("caption_correct")) / len(caps), 4) if caps else 0.0,
        "by_method": dict(Counter(r["method"] for r in tp)),
        "false_negative_list": [{k: r.get(k) for k in ("document", "page", "scenario")} for r in gt if not r["detected"]],
        "false_positive_list": fp,
    }


SPECIAL_CLASSES = ("FOOTNOTE", "DOCUMENT_METADATA", "SIGNATURE", "STAMP")


def special_metrics(rows: list[dict[str, Any]], unlabelled: list[dict[str, Any]]) -> dict[str, Any]:
    """S4 classes: precision / recall / F1 per class with the false positives (labelled items of another class, and
    elements without a label, predicted as the class) and false negatives listed."""
    out: dict[str, Any] = {}
    for cls in SPECIAL_CLASSES:
        tp = [r for r in rows if r["class"] == cls and r["predicted"] == cls]
        fn = [r for r in rows if r["class"] == cls and r["predicted"] != cls]
        fp = [r for r in rows if r["class"] != cls and r["predicted"] == cls]
        fp_unlabelled = [u for u in unlabelled if u["predicted"] == cls]
        n_fp = len(fp) + len(fp_unlabelled)
        p = len(tp) / (len(tp) + n_fp) if tp or n_fp else 0.0
        r_ = len(tp) / (len(tp) + len(fn)) if tp or fn else 0.0
        out[cls] = {
            "support": len(tp) + len(fn), "true_positives": len(tp), "false_positives": n_fp,
            "false_negatives": len(fn), "precision": round(p, 4), "recall": round(r_, 4),
            "f1": round(2 * p * r_ / (p + r_), 4) if p + r_ else 0.0,
            "false_positive_list": [{k: r.get(k) for k in ("document", "page", "class", "text", "scenario")} for r in fp]
            + [{"document": u["document"], "page": u["page"], "class": None, "text": u["content"],
                "scenario": "unlabelled element"} for u in fp_unlabelled],
            "false_negative_list": [{k: r.get(k) for k in ("document", "page", "predicted", "text", "scenario")}
                                    for r in fn],
        }
    return out


def evaluate(settings: Settings, dataset: list[tuple[Path, GTDocument]]) -> dict[str, Any]:
    rules = RuleBasedClassifier(settings.rule_confidence_threshold)
    rows: list[dict[str, Any]] = []
    unlabelled: list[dict[str, Any]] = []
    fig_rows: dict[str, list[dict[str, Any]]] = {"detection": [], "captions": [], "roles": []}
    tab_rows: list[dict[str, Any]] = []
    struct_rows: dict[str, list[dict[str, Any]]] = {k: [] for k in ("order", "columns", "continuation", "groups",
                                                                     "math_text", "inline", "preservation")}
    llm_calls: dict[str, int] = {}
    elements: dict[str, int] = {}
    for path, gt in dataset:
        extraction = analyze_document(settings, path, f"SEM_{gt.name}")
        r, u, calls = match_document(gt, extraction, rules)
        for key, value in figure_document_rows(gt, extraction).items():
            fig_rows[key] += value
        tab_rows += table_document_rows(gt, extraction)
        for key, value in structure_document_rows(path, gt, extraction, r).items():
            struct_rows[key].extend(value)
        rows += r
        unlabelled += u
        llm_calls[gt.name] = calls
        elements[gt.name] = len(extraction.elements)
    subsets = {"all": rows, **{s: [r for r in rows if r["source"] == s] for s in sorted({r["source"] for r in rows})},
               "v1_documents": [r for r in rows if r["document"] in V1_DOCUMENTS],
               "v2_documents": [r for r in rows if r["document"] in V2_DOCUMENTS],
               "v3_documents": [r for r in rows if r["document"] in V3_DOCUMENTS],
               "v4_documents": [r for r in rows if r["document"] in V4_DOCUMENTS],
               "multi_column": [r for r in rows if r["document"] in MULTI_COLUMN_DOCUMENTS],
               "forms_reports": [r for r in rows if r["document"] in FORM_REPORT_DOCUMENTS],
               "v5_new_documents": [r for r in rows if r["document"] not in V4_DOCUMENTS]}
    metrics = {name: classification_metrics([(r["class"], r["predicted"]) for r in sub])
               for name, sub in subsets.items() if sub}
    errors = [{k: r.get(k) for k in ("document", "page", "class", "predicted", "text", "bbox", "scenario",
                                     "element_id", "element_type", "layout_reason", "semantic_reason")}
              for r in rows if r["predicted"] != r["class"]]
    return {
        "metrics": metrics,
        "category": category_metrics(rows),
        "routing": routing_metrics(rows),
        "figures": figure_metrics(fig_rows),
        "figure_rows": fig_rows,
        "special": special_metrics(rows, unlabelled),
        "tables": table_metrics(tab_rows),
        "table_rows": tab_rows,
        "structure": structure_metrics(struct_rows),
        "structure_rows": struct_rows,
        "llm_calls_estimate": {"total": sum(llm_calls.values()), "per_document": llm_calls,
                               "elements": sum(elements.values()), "elements_per_document": elements},
        "errors": errors,
        "unlabelled_elements": unlabelled,
        "items": rows,
    }


def run_semantic_benchmark(settings: Settings, log: Callable[[str], None] = print,
                           names: list[str] | None = None, label: str = "") -> tuple[dict[str, Any], Path]:
    ts = utc_now().strftime("%Y%m%dT%H%M%S%f")
    root = settings.evaluation_dir / f"semantic_run_{ts}"
    root.mkdir(parents=True, exist_ok=False)  # new directory every run: nothing is overwritten
    dataset = build_dataset(root / "dataset", names)
    atomic_write_text(root / "dataset" / "ground_truth.json",
                      json.dumps({"dataset_version": DATASET_VERSION, "documents": [gt.to_dict() for _, gt in dataset]},
                                 indent=2, ensure_ascii=False), overwrite=False)
    log(f"dataset {DATASET_VERSION}: {len(dataset)} PDFs, {sum(len(gt.items) for _, gt in dataset)} labelled items "
        f"-> {root}")
    result = evaluate(settings, dataset)
    payload = {
        "run_id": root.name, "label": label, "generated_at": utc_now().isoformat(),
        "dataset_version": DATASET_VERSION, "eval_version": EVAL_VERSION, "prompt_version": PROMPT_VERSION,
        "rule_confidence_threshold": settings.rule_confidence_threshold, "code_fingerprint": code_fingerprint(),
        "llm_used": False, "synthetic": True, **result,
    }
    atomic_write_text(root / "results.json", json.dumps(payload, indent=2, ensure_ascii=False), overwrite=False)
    atomic_write_text(root / "summary.md", summary_markdown(payload), overwrite=False)
    m = payload["metrics"]["all"]
    log(f"items {m['items']}: accuracy {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f}, "
        f"weighted-F1 {m['weighted_f1']:.3f}; LLM calls (estimate) {payload['llm_calls_estimate']['total']}")
    return payload, root


def summary_markdown(p: dict[str, Any]) -> str:
    lines = [f"# Semantic classification benchmark: {p['run_id']}", "",
             f"Dataset `{p['dataset_version']}` (synthetic, manually labelled); evaluator `{p['eval_version']}`; "
             "no LLM calls (rule classifier only). Scores are ground-truth accuracy on this dataset, not runtime "
             "confidence; classes with small support are noisy.", ""]
    for name, m in p["metrics"].items():
        lines += [f"## {name}: {m['items']} items", "",
                  f"accuracy {m['accuracy']:.3f} | macro-F1 {m['macro_f1']:.3f} | weighted-F1 {m['weighted_f1']:.3f}",
                  "", "| class | support | precision | recall | F1 |", "|---|---|---|---|---|"]
        lines += [f"| {c} | {v['support']} | {v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} |"
                  for c, v in m["per_class"].items()]
        if name == "all":
            cm = m["confusion"]
            lines += ["", "Confusion matrix (rows = true, columns = predicted):", "",
                      "| true \\ predicted | " + " | ".join(cm["columns"]) + " |",
                      "|---|" + "---|" * len(cm["columns"])]
            lines += [f"| {t} | " + " | ".join(str(n) if n else "." for n in row) + " |"
                      for t, row in zip(cm["rows"], cm["counts"])]
        lines.append("")
    c = p["category"]
    lines += ["## STRUCTURED / UNSTRUCTURED (rule classifier)", "",
              f"matched items {c['matched_items']}; rule-decided {c['rule_decided']} "
              f"(accuracy {c['rule_decided_accuracy']:.3f}); ambiguous -> LLM {c['ambiguous_items']} "
              f"{c['ambiguous_by_class']}", "",
              f"Estimated LLM calls (unique ambiguous elements per document): {p['llm_calls_estimate']['total']} of "
              f"{p['llm_calls_estimate']['elements']} elements", ""]
    lines += [f"- wrong category (rule-decided): {w['document']} p.{w['page']} {w['class']} -> {w['rule_category']} "
              f"({w['rule_confidence']}): {(w['text'] or '')[:60]}" for w in c["wrong"]]
    fm = p.get("figures")
    if fm:
        lines += ["", "## Figures (detection, captions, text roles)", "",
                  f"GT regions {fm['gt_regions']}; predicted {fm['predicted']}; TP {fm['true_positives']}, "
                  f"FP {fm['false_positives']}, FN {fm['false_negatives']}; precision {fm['precision']:.3f}, "
                  f"recall {fm['recall']:.3f}, F1 {fm['f1']:.3f}; mean IoU {fm['mean_iou']:.3f}; "
                  f"kind accuracy {fm['kind_accuracy']:.3f}", "",
                  f"Caption association {fm['caption_correct']}/{fm['caption_links']} ({fm['caption_accuracy']:.3f}); "
                  f"text roles {fm['role_correct']}/{fm['role_items']} ({fm['role_accuracy']:.3f})", ""]
        lines += [f"- missed: {r['document']} p.{r['page']} {r['class']} ({r['scenario']})"
                  for r in fm["false_negative_list"]]
        lines += [f"- false positive: {r['document']} p.{r['page']} {r['predicted']} {r['box']}"
                  for r in fm["false_positive_list"]]
        lines += [f"- caption: {c['document']} p.{c['page']} {c['class']} expected {c['caption']!r}, linked "
                  f"{(c['linked'] or '')[:50]!r}" for c in fm["caption_errors"]]
    tm = p.get("tables")
    if tm:
        lines += ["", "## Tables (S5)", "",
                  f"GT tables {tm['gt_tables']}; TP {tm['true_positives']}, FP {tm['false_positives']}, FN "
                  f"{tm['false_negatives']}; precision {tm['precision']:.3f}, recall {tm['recall']:.3f}, F1 "
                  f"{tm['f1']:.3f}; mean IoU {tm['mean_iou']:.3f}; found by {tm['by_method']}", "",
                  f"rows {tm['row_count_accuracy']:.3f}, columns {tm['column_count_accuracy']:.3f}; cells exact "
                  f"{tm['cell_exact_accuracy']:.3f}, cell text preserved {tm['cell_text_preserved']:.3f} "
                  f"({tm['cells']} cells); captions {tm['caption_correct']}/{tm['caption_links']}", ""]
        lines += [f"- missed table: {r['document']} p.{r['page']} ({r['scenario']})" for r in tm["false_negative_list"]]
        lines += [f"- false positive table: {r['document']} p.{r['page']} {r['method']} {r['box']}"
                  for r in tm["false_positive_list"]]
    sp = p.get("special")
    if sp:
        lines += ["", "## Special elements (S4)", "", "| class | support | TP | FP | FN | precision | recall | F1 |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {c} | {v['support']} | {v['true_positives']} | {v['false_positives']} | {v['false_negatives']} | "
                  f"{v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} |" for c, v in sp.items()]
        lines += [""] + [f"- {c} false positive: {f['document']} p.{f['page']} {f['class']}: {(f['text'] or '')[:50]}"
                         for c, v in sp.items() for f in v["false_positive_list"]]
        lines += [f"- {c} missed: {f['document']} p.{f['page']} -> {f['predicted']}: {(f['text'] or '')[:50]}"
                  for c, v in sp.items() for f in v["false_negative_list"]]
    st = p.get("structure")
    if st:
        ro, co, cn, eq, tp = (st["reading_order"], st["columns"], st["continuation"], st["equations"],
                              st["text_preservation"])
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
        lines += ["", "## Reading structure (v5)", "",
                  f"Reading order ({ro['pages']} labelled pages, {ro['pairs']} item pairs): pairwise "
                  f"{fmt(ro['pairwise_accuracy'])}, adjacent {fmt(ro['adjacent_accuracy'])}, pages fully correct "
                  f"{ro['pages_fully_correct']}/{ro['pages']}, items without a reading index {ro['unordered_items']}",
                  "", f"Column count: {co['correct']}/{co['pages']} pages ({fmt(co['accuracy'])})", "",
                  f"Continuation links: GT {cn['gt_links']}, TP {cn['true_positives']}, FP {cn['false_positives']}, "
                  f"FN {cn['false_negatives']}; precision {fmt(cn['precision'])}, recall {fmt(cn['recall'])}", ""]
        lines += [f"- columns: {r['document']} p.{r['page']} expected {r['expected']}, predicted {r['predicted']}"
                  for r in co["errors"]]
        lines += [f"- missed link: {r['document']} p.{r['page']} -> {r['text']!r}" for r in cn["missed"]]
        lines += [f"- false link ({r['reason']}): {r['document']} p.{r['page']} -> {r['text']!r}"
                  for r in cn["false_positive_list"]]
        lines += ["", "## Mathematics (v5)", "",
                  f"Equation groups {eq['groups_correct']}/{eq['groups']}; math_text {eq['math_text_correct']}/"
                  f"{eq['math_text_items']} (with sub/superscripts {eq['script_items_correct']}/{eq['script_items']}); "
                  f"inline maths found {eq['inline_found']}/{eq['inline_expected']}, false positives in maths-free "
                  f"paragraphs {eq['inline_false_positives']}", ""]
        lines += [f"- math_text: expected {r['expected']!r}, got {(r['predicted'] or '')[:60]!r}"
                  for r in eq["math_text_errors"]]
        lines += ["", "## Text preservation (v5)", "",
                  f"Labelled tokens {tp['gt_tokens']}, missing {tp['missing_gt_tokens']}; text-layer pages "
                  f"{tp['text_layer_pages']}: text-layer tokens {tp['text_layer_tokens']}, missing "
                  f"{tp['missing_text_layer_tokens']}, duplicated {tp['duplicated_tokens']}", ""]
        lines += [f"- {r['document']} p.{r['page']}: missing (labelled) {r['missing_gt']} "
                  f"{r['missing_gt_examples'][:6]}; missing (text layer) {r['missing_text_layer']}; duplicated "
                  f"{r['duplicated']} {r.get('duplicated_examples', [])[:6]}" for r in tp["problems"]]
    rt = p["routing"]
    lines += ["", "## Routing (page furniture vs reading flow)", "",
              f"checked {rt['checked_items']}; correct {rt['correct']} (accuracy {rt['accuracy']:.3f})", ""]
    lines += [f"- {w['document']} p.{w['page']} {w['class']} routed as {w['element_type']}: {(w['text'] or '')[:60]}"
              for w in rt["wrong"]]
    lines += ["", "## Errors", "",
              "| document | page | true | predicted | text / region | scenario |", "|---|---|---|---|---|---|"]
    for e in p["errors"]:
        what = (e["text"] or "")[:50].replace("|", "/").replace("\n", " ") or f"region {e['bbox']}"
        lines.append(f"| {e['document']} | {e['page']} | {e['class']} | {e['predicted']} | {what} | {e['scenario']} |")
    lines += ["", f"Unlabelled extracted elements: {len(p['unlabelled_elements'])}", ""]
    return "\n".join(lines)
