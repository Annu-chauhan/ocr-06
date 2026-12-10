"use strict";
// Operational KPI dashboard: measured processing facts only. Extraction accuracy (which needs verified ground
// truth) is on the Model Evaluation & Benchmarking page. Missing data is shown as N/A, never estimated.

const Dashboard = (() => {
  const NA = "N/A";
  const pctOr = (v, dash = NA) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : dash);
  const numOr = (v) => (typeof v === "number" ? fmtNum(v) : NA);

  function tile(label, value, note, status, formula) {
    return h("div", { class: "stat kpi" },
      h("div", { class: "k" }, label),
      h("div", { class: "v" }, value),
      status ? pill(status.text, status.cls) : null,
      note ? h("div", { class: "kpi-note" }, note) : null,
      formula ? h("details", { class: "kpi-formula" }, h("summary", {}, "How it's calculated"), h("p", {}, formula)) : null);
  }

  async function show() {
    const root = $("#view-dashboard");
    root.replaceChildren(h("p", { class: "note" }, "Loading…"));
    let k;
    try { k = await api("/api/kpis"); } catch (e) {
      root.replaceChildren(h("div", { class: "card" }, h("p", { class: "error" }, e.message)));
      return;
    }
    // `|| {}`: a server still running the previous version has no success rate / definitions -> N/A, not a crash
    const ocr = k.ocr_confidence, sr = k.processing_success_rate || {}, def = k.definitions || {};
    const notCounted = Object.entries(sr.not_counted || {}).map(([s, n]) => `${n} ${s.replaceAll("_", " ")}`).join(", ");
    root.replaceChildren(h("div", { class: "page" },
      h("section", { class: "card" },
        h("div", { class: "card-head" }, h("h2", {}, "Processing KPIs"),
          h("span", { class: "muted" }, `${k.processed} of ${k.documents} uploaded document(s) processed`)),
        h("div", { class: "stats" },
          tile("OCR confidence", pctOr(ocr.value),
            ocr.value != null ? `${ocr.documents_with_ocr} document(s) with OCR · OCR engine's estimate, not accuracy`
              : "no OCR'd pages", null, def.ocr_confidence),
          tile("Total pages processed", numOr(k.total_pages), null, null, def.total_pages),
          tile("Successfully extracted elements", numOr(k.elements_extracted), null, null, def.elements_extracted),
          tile("Elements requiring review", numOr(k.elements_needing_review), null,
            k.elements_needing_review ? { text: "needs attention", cls: "warn" } : null, def.elements_needing_review),
          tile("Processing time", typeof k.processing_seconds === "number" ? dur(k.processing_seconds) : NA,
            null, null, def.processing_seconds),
          tile("Processing success rate", pctOr(sr.value),
            sr.finished ? `${sr.succeeded} of ${sr.finished} finished document(s) succeeded` +
              (notCounted ? ` · not counted: ${notCounted}` : "") : "no document has finished processing",
            sr.failed ? { text: `${sr.failed} failed`, cls: "bad" } : null, def.processing_success_rate)),
        h("p", { class: "note" }, "Extraction accuracy needs verified reference data and is reported under ",
          h("a", { href: "#/evaluation" }, "Model Evaluation & Benchmarking"), ".")),
      h("section", { class: "card" },
        h("h2", {}, "Per document"),
        k.per_document.length ? table(
          ["Document", "Status", "Pages", "Extracted", "Need review", "OCR confidence", "Time", ""],
          k.per_document.map((d) => [
            h("span", { title: d.document_id }, d.filename || d.document_id),
            pill(d.status),
            numOr(d.total_pages),
            d.processed ? numOr(d.elements_extracted) : NA,
            d.processed ? numOr(d.elements_needing_review) : NA,
            d.processed ? h("span", { title: d.ocr_confidence.method || d.ocr_confidence.note },
              pctOr(d.ocr_confidence.value)) : NA,
            d.processed && typeof d.processing_seconds === "number" ? dur(d.processing_seconds) : NA,
            d.processed ? h("a", { href: `#/review/${encodeURIComponent(d.document_id)}`, class: "btn small" }, "Review") : null,
          ])) : none("No uploaded documents yet."),
        h("p", { class: "note" }, "N/A = the data does not exist for that document (for example no OCR'd pages, or "
          + "processing has not finished). OCR confidence is the OCR engine's own estimate and is not accuracy."))));
  }

  return { show };
})();
