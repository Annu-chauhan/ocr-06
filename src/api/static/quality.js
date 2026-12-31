"use strict";
// Evaluation & quality dashboard (S7). Read-only: GET /api/quality/dashboard gives the uploaded documents' processing
// facts; GET /api/evaluation/summary (existing) gives the real-document benchmark status. Only real-document data is
// shown here (synthetic benchmark artifacts stay on disk and in the API response, not in this view). Loading this view
// never processes a PDF or calls the LLM. Missing values are shown as "unavailable", never as 0.

const Quality = (() => {
  const UNAV = "unavailable";
  const isNum = (v) => typeof v === "number" && Number.isFinite(v);
  const unav = (why) => h("span", { class: "q-unav", title: why || "this artifact does not contain the value" }, UNAV);
  const n = (v, why) => (isNum(v) ? fmtNum(v) : unav(why));
  const secs = (v, why) => (isNum(v) ? (v < 60 ? `${v.toFixed(v < 10 ? 2 : 1)} s` : dur(v)) : unav(why));

  function tile(label, value, note) {
    return h("div", { class: "stat kpi" }, h("div", { class: "k" }, label), h("div", { class: "v" }, value),
      note ? h("div", { class: "kpi-note" }, note) : null);
  }
  const card = (title, badge, ...body) => h("section", { class: "card" },
    h("div", { class: "card-head" }, h("h2", {}, title), badge), ...body);
  const real = () => pill("real documents", "q-real");

  function realSection(r, ev) {
    const g = r.status_groups || {}, llm = r.llm_calls || {}, t = r.processing_time || {};
    const count = (k) => n(g[k] ?? 0);  // a group with no documents is a real count of 0
    const sum = (x) => (x && x.documents_reporting ? n(x.value) : unav("no processed document records this counter"));
    const rep = (x) => (x && x.documents_reporting ? `${x.documents_reporting} of ${r.documents} document(s) report it` : null);
    const benchmark = ev ? (ev.available
      ? `${ev.benchmark_documents} document(s) with verified ground truth · overall accuracy ${isNum(ev.overall_accuracy) ? (ev.overall_accuracy * 100).toFixed(1) + "%" : UNAV}`
      : ev.message || "No verified benchmark available") : "evaluation summary could not be loaded";
    return h("div", { class: "q-stack" },
      card("Real documents — processing", real(),
        h("p", { class: "note" }, "Measured facts from the uploaded documents' stored outputs. No accuracy is computed here."),
        h("div", { class: "stats" },
          tile("Uploaded documents", n(r.documents)), tile("Completed", count("completed")),
          tile("Review required", count("review_required"), "completed with review"),
          tile("Failed", count("failed")), tile("Skipped", count("skipped"), "duplicate uploads"),
          tile("Interrupted", count("interrupted")), tile("In progress", count("in_progress")),
          tile("Review items", sum(r.review_items), rep(r.review_items))),
        h("h3", {}, "Processing time"),
        h("div", { class: "stats" },
          tile("Total", secs(t.total_seconds, "no document has stage timings"), `${t.documents_timed} document(s) timed`),
          tile("Median per document", secs(t.median_seconds_per_document)),
          tile("Per page", secs(t.seconds_per_page))),
        h("p", { class: "note" }, t.note),
        h("h3", {}, "LLM calls: candidates vs actual"),
        h("div", { class: "stats" },
          tile("Candidates after rules", sum(llm.candidates_after_rules), "upper bound: ambiguous elements"),
          tile("Actual LLM calls", sum(llm.actual), rep(llm.actual)),
          tile("Cache hits", sum(llm.cache_hits)), tile("LLM failures", sum(llm.failures)),
          tile("Skipped: unreliable OCR", sum(llm.skipped_unreliable_ocr), rep(llm.skipped_unreliable_ocr)),
          tile("Skipped: budget", sum(llm.budget_skipped), rep(llm.budget_skipped))),
        h("p", { class: "note" }, llm.note),
        h("h3", {}, "Structured vs unstructured (classified elements)"),
        r.categories ? table(["Category", "Elements"], Object.entries(r.categories).map(([k, v]) => [k, n(v)]))
          : none("No classification output (unavailable)."),
        h("h3", {}, "Legacy reference-file benchmark (STRUCTURED / UNSTRUCTURED snippets)"),
        h("p", { class: "note" }, "Separate from the human-verified real-world evaluation above; its files are never used there."),
        h("p", {}, benchmark, " · ", h("a", { href: "#/evaluation" }, "Model Evaluation & Benchmarking"))),
      card("Documents needing attention", real(),
        r.attention.length ? table(["Document", "Status", "Review items", "Pages", "Time", "Actual LLM calls", "Error", ""],
          r.attention.map((d) => [h("span", { title: d.document_id }, d.filename || d.document_id), pill(d.status),
            n(d.review_items), n(d.pages), secs(d.processing_seconds), n(d.llm_calls_actual),
            d.error ? h("span", { class: "q-err" }, d.error) : "",
            d.has_metrics ? h("a", { href: `#/review/${encodeURIComponent(d.document_id)}`, class: "btn small" }, "Review") : null]))
          : none("No failed, skipped, interrupted or review-required documents.")));
  }

  async function show() {
    const root = $("#view-quality");
    root.replaceChildren(h("p", { class: "note page" }, "Loading…"));
    let d, ev = null;
    try {
      [d, ev] = await Promise.all([api("/api/quality/dashboard"), api("/api/evaluation/summary").catch(() => null)]);
    } catch (e) {
      root.replaceChildren(h("div", { class: "page" }, h("div", { class: "card" }, h("p", { class: "error" }, e.message))));
      return;
    }
    root.replaceChildren(h("div", { class: "page" },
      h("section", { class: "card" },
        h("div", { class: "card-head" }, h("h2", {}, "Evaluation & quality dashboard"),
          h("span", { class: "muted" }, `read-only · generated ${new Date(d.generated_at).toLocaleString()}`)),
        h("p", { class: "note" }, real(), " accuracy comes only from human-verified labels on uploaded PDFs.",
          ` “${UNAV}” = the stored output does not contain the value (never shown as 0).`)),
      h("h2", { class: "q-group" }, "REAL-WORLD EVALUATION — human-verified labels on uploaded PDFs"),
      typeof RealWorld !== "undefined" ? RealWorld.dashboardSection() : none("Real-world evaluation module not loaded."),
      realSection(d.real_documents, ev)));
  }

  return { show };
})();
