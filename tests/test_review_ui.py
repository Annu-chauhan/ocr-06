"""Review UI presentation tests (frontend only): full paragraph visibility and page-information labels.

The behaviour tests run src/api/static/review.js under Node with a minimal fake DOM (no browser, no server,
no PDF processing). They are skipped when Node.js is not installed. The source checks always run.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[1] / "src" / "api" / "static"
REVIEW_JS = STATIC / "review.js"
STYLES_CSS = STATIC / "styles.css"

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

# Loads review.js in a sandbox with a fake h()/pill()/document, then runs the scenario passed on stdin.
HARNESS = r"""
const fs = require("fs"), vm = require("vm");
class ClassList {
  constructor(n) { this.n = n; }
  get set() { return new Set(this.n.className.split(/\s+/).filter(Boolean)); }
  contains(c) { return this.set.has(c); }
  toggle(c, on) { const s = this.set; if (on === undefined) on = !s.has(c); if (on) s.add(c); else s.delete(c);
    this.n.className = [...s].join(" "); return on; }
}
function h(tag, attrs = {}, ...children) {
  const n = { tag, attrs: {}, children: [], className: "", textContent: "", listeners: {}, hidden: false,
    setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return this.attrs[k]; } };
  n.classList = new ClassList(n);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.listeners[k.slice(2)] = v;
    else { n.attrs[k] = String(v); if (k === "id") n.id = v; }
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    if (typeof c === "object") n.children.push(c); else { n.children.push(String(c)); n.textContent += String(c); }
  }
  return n;
}
const pill = (t, cls) => h("span", { class: `pill ${cls || ""}` }, t);
const noop = () => {};
const ctx = { h, pill, api: noop, fmtNum: String, console,
  window: { addEventListener: noop, scrollTo: noop },
  document: { addEventListener: noop, querySelector: () => null, querySelectorAll: () => [] },
  CSS: { escape: (s) => s } };
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8") + "\n;globalThis.__Review = Review;", ctx);
const ui = ctx.__Review._ui;
const find = (n, pred) => { if (typeof n !== "object") return null; if (pred(n)) return n;
  for (const c of n.children) { const r = find(c, pred); if (r) return r; } return null; };
const textNode = (card) => find(card, (n) => n.className.split(" ").includes("el-text"));
const toggle = (card) => find(card, (n) => n.className.split(" ").includes("el-more"));
const view = (card) => { const t = textNode(card), b = toggle(card);
  return { tag: t && t.tag, text: t && t.textContent, expanded: !!t && t.classList.contains("expanded"), id: t && t.id,
           button: b && { label: b.textContent, aria_expanded: b.attrs["aria-expanded"],
                          aria_controls: b.attrs["aria-controls"], type: b.attrs.type } }; };
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const out = {};
for (const [name, spec] of Object.entries(input)) {
  if (spec.ocr) { out[name] = ui.ocrConfidenceText(spec.ocr.page_type, spec.ocr.q); continue; }
  const card = ui.elementCard(spec.element);
  const steps = [view(card)];
  for (let i = 0; i < (spec.clicks || 0); i++) { toggle(card).listeners.click(); steps.push(view(card)); }
  out[name] = steps;
}
process.stdout.write(JSON.stringify(out));
"""


def element(text: str, element_type: str = "PARAGRAPH", element_id: str = "DOC_t_P001_E001") -> dict:
    return {"element_id": element_id, "element_type": element_type, "text": text, "page_number": 1,
            "review_status": "ok", "semantic_label": "body", "semantic_reason": "", "category": "UNSTRUCTURED",
            "extraction_source": "digital_text", "extraction_confidence": None, "classification_method": "rules",
            "classification_confidence": 0.9, "flags": [], "box": [0, 0, 1, 1], "box_reason": None,
            "review_reasons": []}


def run_ui(tmp_path: Path, scenarios: dict) -> dict:
    harness = tmp_path / "harness.js"
    harness.write_text(HARNESS, encoding="utf-8")
    proc = subprocess.run([NODE, str(harness), str(REVIEW_JS)], input=json.dumps(scenarios),
                          capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


# A synthetic 16-line paragraph (~800 characters) like a long body paragraph of a two-column paper.
LONG_TEXT = "\n".join(f"Line {i:02d} of a synthetic paragraph with enough words to wrap in the panel." for i in range(16))


# 1. Long paragraph visibility ------------------------------------------------------------------------------
@needs_node
def test_long_paragraph_full_text_is_in_the_card_unmodified(tmp_path):
    out = run_ui(tmp_path, {"long": {"element": element(LONG_TEXT)},
                            "unicode": {"element": element("Ünïcode ∗ text — " * 40)}})
    first = out["long"][0]
    assert first["tag"] == "p"
    assert first["text"] == LONG_TEXT          # nothing cut, nothing rewritten
    assert len(first["text"]) > 700
    assert first["button"] is not None         # the clamp can be lifted
    assert out["unicode"][0]["text"] == "Ünïcode ∗ text — " * 40


def test_css_keeps_the_clamp_and_adds_an_expanded_state():
    css = STYLES_CSS.read_text(encoding="utf-8")
    assert re.search(r"\.el-card \.el-text \{[^}]*max-height: 12em;[^}]*\}", css)
    assert re.search(r"\.el-card \.el-text\.expanded \{\s*max-height: none;\s*\}", css)


def test_selecting_an_element_expands_its_text():
    js = REVIEW_JS.read_text(encoding="utf-8")
    body = js[js.index("function select(id, navigate)"):]
    body = body[:body.index("\n  }\n")]
    assert re.search(r"setExpanded\(id, text, [^)]*\.el-more\"\), true\)", body)


# 2. Show more / Show less ---------------------------------------------------------------------------------
@needs_node
def test_show_more_and_show_less_toggle(tmp_path):
    steps = run_ui(tmp_path, {"long": {"element": element(LONG_TEXT), "clicks": 2}})["long"]
    collapsed, expanded, collapsed_again = steps
    assert collapsed["expanded"] is False
    assert collapsed["button"] == {"label": "Show more", "aria_expanded": "false",
                                   "aria_controls": collapsed["id"], "type": "button"}
    assert expanded["expanded"] is True
    assert expanded["button"]["label"] == "Show less" and expanded["button"]["aria_expanded"] == "true"
    assert collapsed_again["expanded"] is False and collapsed_again["button"]["label"] == "Show more"
    assert {s["text"] for s in steps} == {LONG_TEXT}   # toggling never changes the text


@needs_node
def test_short_text_and_headings_have_no_toggle(tmp_path):
    out = run_ui(tmp_path, {"short": {"element": element("A short paragraph.")},
                            "heading": {"element": element("A heading " * 30, element_type="HEADING")}})
    assert out["short"][0]["button"] is None and out["short"][0]["text"] == "A short paragraph."
    assert out["heading"][0]["tag"] == "strong" and out["heading"][0]["button"] is None


def test_toggle_does_not_select_the_card():
    js = REVIEW_JS.read_text(encoding="utf-8")
    assert 'onclick: (ev) => { if (!ev.target.closest("button")) select(e.element_id, true); }' in js
    assert 'if (ev.key === "Enter" && !ev.target.closest("button")) select(e.element_id, true);' in js


# 3-5. OCR confidence labels ---------------------------------------------------------------------------------
Q = {"mean_word_confidence": 79.1, "words": 236, "unreliable_page": False}


@needs_node
def test_digital_page_ocr_label(tmp_path):
    out = run_ui(tmp_path, {"none": {"ocr": {"page_type": "DIGITAL", "q": None}},
                            "with_q": {"ocr": {"page_type": "DIGITAL", "q": Q}}})
    assert out["none"] == "Not applicable (text read from PDF text layer)"
    assert out["with_q"] == "Not applicable (text read from PDF text layer)"


@needs_node
def test_mixed_page_ocr_label_and_word_count(tmp_path):
    out = run_ui(tmp_path, {
        "mixed": {"ocr": {"page_type": "MIXED", "q": Q}},
        "one": {"ocr": {"page_type": "MIXED", "q": {"mean_word_confidence": 50.0, "words": 1, "unreliable_page": True}}},
        "none": {"ocr": {"page_type": "MIXED", "q": None}}})
    assert out["mixed"].startswith("Image regions only (236 words)")
    assert "79.1 / 100" in out["mixed"] and "estimate, not accuracy" in out["mixed"]
    assert out["one"].startswith("Image regions only (1 word)") and "unreliable page" in out["one"]
    assert out["none"] == "Image regions only (no OCR words recorded)"


@needs_node
def test_scanned_page_ocr_label_is_an_estimate(tmp_path):
    out = run_ui(tmp_path, {"scanned": {"ocr": {"page_type": "SCANNED", "q": Q}},
                            "none": {"ocr": {"page_type": "SCANNED", "q": None}}})
    assert out["scanned"] == "79.1 / 100 over 236 words (Tesseract estimate, not accuracy)"
    assert "accuracy" not in out["none"].replace("not accuracy", "") and out["none"].startswith("not available")


# 6. Page-type confidence label -----------------------------------------------------------------------------
def test_page_type_confidence_label():
    js = REVIEW_JS.read_text(encoding="utf-8")
    assert 'row("Page-type confidence", typeof d.confidence === "number"' in js
    assert 'row("Confidence"' not in js
    assert 'row("OCR confidence", ocrConfidenceText(d.page_type, q))' in js
