"use strict";
// Model Evaluation & Benchmarking. Accuracy only from verified reference data (ground truth); never from OCR
// confidence. Reference data is created / imported as an unverified draft and becomes usable only through an
// explicit Verify. Prefilled items (copied from the pipeline's own output) must each be confirmed first.

const Evaluation = (() => {
  const NA = "N/A";
  const pctOr = (v) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : NA);
  const COMP = { text: "Text", tables: "Tables", key_values: "Key-value pairs", classification: "Classification" };
  const PREFILLED = "prefilled_from_extraction";
  const JSONH = { "Content-Type": "application/json" };
  let S = null;   // last summary
  let ed = null;  // editor: { doc, gt, sha, dirty, tab, page }

  const el = (sel) => document.querySelector(sel);

  function tile(label, value, note, status) {
    return h("div", { class: "stat kpi" }, h("div", { class: "k" }, label), h("div", { class: "v" }, value),
      status ? pill(status.text, status.cls) : null, note ? h("div", { class: "kpi-note" }, note) : null);
  }

  // correct vs incorrect, as a labelled two-part bar (identity is in the text, colour only reinforces it)
  function ciBar(correct, incorrect) {
    const total = correct + incorrect;
    if (!total) return h("span", { class: "muted" }, NA);
    return h("div", { class: "ci" },
      h("div", { class: "ci-bar", role: "img", "aria-label": `${correct} correct, ${incorrect} incorrect` },
        h("span", { class: "ci-ok", style: `width:${(100 * correct) / total}%` }),
        h("span", { class: "ci-bad", style: `width:${(100 * incorrect) / total}%` })),
      h("span", { class: "ci-text" }, `✓ ${correct} correct · ✗ ${incorrect} incorrect`));
  }

  async function show(docId) {
    const root = el("#view-evaluation");
    root.replaceChildren(h("p", { class: "note" }, "Loading…"));
    try { S = await api("/api/evaluation/summary"); } catch (e) {
      const old = /not found|\(404\)/i.test(e.message);  // server still running the previous version
      root.replaceChildren(h("div", { class: "page" }, h("div", { class: "card" }, h("h2", {}, "Model Evaluation & Benchmarking"),
        h("p", { class: "error" }, old ? "This server is running an older version without the evaluation API. Restart the server to enable this page." : e.message))));
      return;
    }
    const c = S.components;
    root.replaceChildren(h("div", { class: "page" },
      h("section", { class: "card" },
        h("div", { class: "card-head" }, h("h2", {}, "Model Evaluation & Benchmarking"),
          h("span", { class: "muted" }, `${S.benchmark_documents} benchmark document(s) with verified reference data`)),
        S.available ? null : h("p", { class: "banner", role: "status" }, S.message),
        h("div", { class: "stats" },
          tile("Overall extraction accuracy", pctOr(S.overall_accuracy), "mean of text, table and key-value scores"),
          tile("Text extraction", pctOr(c.text.value), c.text.documents ? `${c.text.documents} doc(s), word-level F1` : null),
          tile("Table extraction", pctOr(c.tables.value), c.tables.evaluated ? `${c.tables.evaluated} cells` : null),
          tile("Key-value extraction", pctOr(c.key_values.value), c.key_values.evaluated ? `${c.key_values.evaluated} pairs` : null),
          tile("Classification", pctOr(c.classification.value), c.classification.evaluated ? `${c.classification.evaluated} labels` : null),
          tile("OCR confidence", pctOr(S.ocr_confidence.value), "OCR engine's estimate on the benchmark documents; context only, not accuracy"),
          tile("Benchmark documents", String(S.benchmark_documents)),
          tile("Evaluated items", S.available ? String(S.totals.evaluated_items) : NA, "pages + cells + pairs + labels"),
          tile("Correct / incorrect", S.available ? `${S.totals.correct} / ${S.totals.incorrect}` : NA,
            "text counted in words, others in items")),
        methodology()),
      h("section", { class: "card" }, h("h2", {}, "Accuracy by extraction type"),
        table(["Type", "Accuracy", "Documents", "Evaluated", "Correct vs incorrect"],
          Object.entries(COMP).map(([k, label]) => [label, pctOr(c[k].value), String(c[k].documents),
            c[k].evaluated ? `${c[k].evaluated} ${c[k].unit}` : NA, ciBar(c[k].correct, c[k].incorrect)]))),
      h("section", { class: "card" }, h("h2", {}, "Documents"),
        S.documents.length ? table(["Document", "Reference data", "Latest evaluation", "Accuracy", "Runs", ""],
          S.documents.map((d) => [
            h("span", { title: d.document_id }, d.filename || d.document_id),
            gtPill(d.ground_truth),
            d.latest_run ? `${fmtTime(d.latest_run.evaluated_at)}${d.latest_run_uses_current_ground_truth ? "" : " (older reference)"}` : "—",
            d.latest_run ? pctOr(d.latest_run.accuracy) : NA,
            String(d.runs),
            h("button", { class: "btn small", onclick: () => manage(d.document_id) }, "Manage benchmark")]))
          : none("No uploaded documents yet.")),
      h("section", { class: "card", id: "ev-manage" }, h("h2", {}, "Benchmark management"),
        h("p", { class: "note" }, "Select a document above to create, import, review and verify its reference data and run evaluations."))));
    if (docId) await manage(docId);
  }

  const fmtTime = (iso) => (iso ? new Date(iso).toLocaleString() : "—");

  function gtPill(g) {
    if (g.state === "verified") return h("span", {}, pill("verified", "ok"), h("span", { class: "kpi-note" }, ` by ${g.verified_by}`));
    if (g.state === "draft") {
      return h("span", {}, pill("draft", "warn"),
        g.prefilled_unconfirmed ? h("span", { class: "kpi-note" }, ` ${g.prefilled_unconfirmed} prefilled item(s) unconfirmed`) : null);
    }
    return pill("none", "muted");
  }

  function methodology() {
    const m = S.method;
    return h("details", { class: "kpi-formula" }, h("summary", {}, "Evaluation methodology"),
      h("dl", { class: "kv" }, ...["overall", "text", "tables", "key_values", "classification", "aggregation"].flatMap((k) =>
        [h("dt", {}, k.replace("_", "-")), h("dd", {}, m[k])])),
      h("p", { class: "kpi-note" }, "Only reference data marked verified is evaluated. Reference items copied from the "
        + "pipeline's own output (prefill) must be confirmed one by one, and evaluations show how many there were: they "
        + "can bias results upward."));
  }

  // ---------------- benchmark management for one document ----------------
  async function manage(docId) {
    const box = el("#ev-manage");
    box.replaceChildren(h("h2", {}, "Benchmark management"), h("p", { class: "note" }, "Loading…"));
    box.scrollIntoView({ block: "start" });
    const d = S.documents.find((x) => x.document_id === docId);
    let g, runs;
    try {
      [g, runs] = await Promise.all([api(`/api/evaluation/documents/${docId}/ground-truth`),
        api(`/api/evaluation/documents/${docId}/runs`)]);
    } catch (e) { box.replaceChildren(h("h2", {}, "Benchmark management"), h("p", { class: "error" }, e.message)); return; }
    ed = { doc: docId, gt: g.ground_truth ? structuredClone(g.ground_truth) : null, sha: g.status.content_sha256,
           dirty: false, tab: "pages", page: null, status: g.status, runs };
    renderManage(d);
  }

  function msg(text, cls = "note") {
    const m = el("#ev-msg");
    m.className = cls; m.hidden = false; m.textContent = text;
  }

  async function act(fn, okText) {
    try { await fn(); if (okText) msg(okText, "ok-text"); } catch (e) { msg(e.message, "error"); return false; }
    return true;
  }

  function renderManage(d) {
    const st = ed.status, has = !!ed.gt;
    const post = (path, body) => api(`/api/evaluation/documents/${ed.doc}/${path}`,
      { method: "POST", headers: JSONH, body: JSON.stringify(body ?? {}) });
    el("#ev-manage").replaceChildren(
      h("div", { class: "card-head" }, h("h2", {}, "Benchmark management"),
        h("span", { class: "mono" }, d ? (d.filename || d.document_id) : ed.doc)),
      h("p", {}, "Reference data: ", gtPill(st), " ",
        st.counts ? h("span", { class: "muted" }, `${st.counts.pages} page text(s), ${st.counts.tables} table(s), `
          + `${st.counts.key_values} key-value pair(s), ${st.counts.labels} label(s)`) : null,
        st.state === "draft" && st.reason ? h("span", { class: "kpi-note" }, ` · ${st.reason}`) : null),
      h("div", { class: "toolbar" },
        has ? null : h("button", { class: "btn small", onclick: async () => {
          if (await act(() => api(`/api/evaluation/documents/${ed.doc}/ground-truth`, { method: "PUT", headers: JSONH, body: "{}" })))
            manage(ed.doc);
        } }, "New empty reference"),
        has || !d?.has_output ? null : h("button", { class: "btn small", onclick: async () => {
          if (!confirm("Copy the pipeline's current extraction into a draft?\n\nEvery copied item starts UNCONFIRMED and "
            + "must be checked against the PDF and confirmed or corrected before the reference can be verified. "
            + "Copied values bias results toward the model.")) return;
          if (await act(() => post("ground-truth/prefill"))) manage(ed.doc);
        } }, "Start from extraction output"),
        h("label", { class: "btn small" }, "Import JSON…", h("input", { type: "file", accept: "application/json,.json", hidden: true,
          onchange: async (e) => {
            const f = e.target.files[0]; if (!f) return;
            let data; try { data = JSON.parse(await f.text()); } catch { msg("That file is not valid JSON.", "error"); return; }
            if (has && !confirm("Replace the current reference data with the imported file? It will be saved as an unverified draft.")) return;
            if (await act(() => post("ground-truth/import", data))) manage(ed.doc);
          } })),
        has ? h("button", { class: "btn small", onclick: exportJson }, "Export JSON") : null,
        has ? h("button", { class: "btn small", id: "ev-save", onclick: save }, "Save draft") : null,
        has ? h("button", { class: "btn small", id: "ev-verify", onclick: async () => {
          if (ed.dirty) { msg("Save your changes first; only saved content can be verified.", "error"); return; }
          const who = prompt("Verify this reference data.\n\nConfirm that you checked every item against the original "
            + "PDF. Your name or role is recorded with the verification:");
          if (who == null) return;
          if (await act(() => post("ground-truth/verify", { verified_by: who, content_sha256: ed.sha }), "Verified.")) manage(ed.doc);
        } }, "Verify…") : null,
        h("button", { class: "btn small primary", id: "ev-run", disabled: st.state !== "verified", title: st.state === "verified"
          ? "Evaluate the current saved output against the verified reference" : "Needs verified reference data", onclick: async () => {
          let run;
          if (await act(async () => { run = await post("evaluate"); }, "Evaluation saved.")) { await show(ed.doc); showRun(run); }
        } }, "Run evaluation")),
      h("p", { id: "ev-msg", hidden: true }),
      has ? editor() : h("p", { class: "note" }, "No reference data yet for this document. Create it empty, start from the extraction output (each item then needs confirmation), or import a JSON file."),
      history(),
      h("div", { id: "ev-run-detail" }));
  }

  function exportJson() {
    const blob = new Blob([JSON.stringify(ed.gt, null, 2)], { type: "application/json" });
    const a = h("a", { href: URL.createObjectURL(blob), download: `${ed.doc}_ground_truth.json` });
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  async function save() {
    const body = { notes: ed.gt.notes ?? null, pages: ed.gt.pages || {}, tables: ed.gt.tables || [],
                   key_values: ed.gt.key_values || [], labels: ed.gt.labels || [] };
    if (await act(() => api(`/api/evaluation/documents/${ed.doc}/ground-truth`, { method: "PUT", headers: JSONH, body: JSON.stringify(body) }),
      "Draft saved (any earlier verification is cleared).")) manage(ed.doc);
  }

  function touch() {
    ed.dirty = true;
    const b = el("#ev-save"); if (b) b.textContent = "Save draft •";
  }

  // ---------------- editor ----------------
  const pageEntry = (v) => (typeof v === "string" ? { text: v, origin: "manual", confirmed: true } : v);

  function confirmBox(item, onChange) {
    if (item.origin !== PREFILLED) return h("span", { class: "kpi-note" }, item.origin === "imported" ? "imported" : "");
    const text = document.createTextNode(item.confirmed ? " confirmed" : " confirm (prefilled)");
    return h("label", { class: `confirm ${item.confirmed ? "" : "pending"}` },
      h("input", { type: "checkbox", ...(item.confirmed ? { checked: true } : {}), onchange: (e) => {
        item.confirmed = e.target.checked; touch();
        // reflect the state in place (label + its row / table block), then let the caller re-render if it wants
        const label = e.target.closest("label");
        label.classList.toggle("pending", !item.confirmed);
        text.textContent = item.confirmed ? " confirmed" : " confirm (prefilled)";
        label.closest("tr, .ev-table")?.classList.toggle("pending", !item.confirmed);
        onChange?.();
      } }), text);
  }

  function editor() {
    const tabs = [["pages", "Page text"], ["tables", "Tables"], ["key_values", "Key-values"], ["labels", "Labels"]];
    const count = (k) => (k === "pages" ? Object.keys(ed.gt.pages || {}).length : (ed.gt[k] || []).length);
    const body = h("div", { id: "ev-editor-body" });
    const wrap = h("div", { class: "ev-editor" },
      h("nav", { class: "tabs" }, ...tabs.map(([k, label]) => h("button", { class: ed.tab === k ? "active" : "",
        onclick: () => { ed.tab = k; el("#ev-manage .ev-editor").replaceWith(editor()); } }, `${label} (${count(k)})`))),
      body);
    body.append(...{ pages: editPages, tables: editTables, key_values: editKV, labels: editLabels }[ed.tab]());
    return wrap;
  }

  function rerenderEditor() { el("#ev-manage .ev-editor").replaceWith(editor()); }

  function editPages() {
    ed.gt.pages ||= {};
    const nums = Object.keys(ed.gt.pages).map(Number).sort((a, b) => a - b);
    if (ed.page == null || !ed.gt.pages[ed.page]) ed.page = nums[0] ?? null;
    const add = h("form", { class: "inline", onsubmit: (e) => {
      e.preventDefault(); const n = +e.target.n.value;
      if (n >= 1 && !ed.gt.pages[n]) { ed.gt.pages[n] = { text: "", origin: "manual", confirmed: true }; ed.page = n; touch(); rerenderEditor(); }
    } }, h("input", { name: "n", type: "number", min: 1, class: "num", placeholder: "page", "aria-label": "Page number to add" }),
      h("button", { class: "btn small" }, "Add page text"));
    if (ed.page == null) return [h("p", { class: "note" }, "No reference page text."), add];
    const entry = pageEntry(ed.gt.pages[ed.page]); ed.gt.pages[ed.page] = entry;
    return [
      h("div", { class: "toolbar" },
        h("select", { "aria-label": "Reference page", onchange: (e) => { ed.page = +e.target.value; rerenderEditor(); } },
          ...nums.map((n) => { const e = pageEntry(ed.gt.pages[n]);
            return h("option", { value: n, ...(n === ed.page ? { selected: true } : {}) },
              `Page ${n}${e.origin === PREFILLED && !e.confirmed ? " · unconfirmed" : ""}`); })),
        h("a", { href: reviewHref(ed.doc, ed.page, "page"), class: "btn small" }, "Open page in PDF viewer"),
        confirmBox(entry, rerenderEditor),
        h("button", { class: "btn small ghost", onclick: () => { delete ed.gt.pages[ed.page]; ed.page = null; touch(); rerenderEditor(); } }, "Remove"),
        add),
      h("textarea", { class: "ev-text", rows: 12, "aria-label": `Reference text of page ${ed.page}`,
        oninput: (e) => { entry.text = e.target.value; touch(); } }, entry.text)];
  }

  function itemRow(sec, item, i, fields) {
    return h("tr", { class: item.origin === PREFILLED && !item.confirmed ? "pending" : "" },
      ...fields.map((f) => h("td", {}, f(item))),
      h("td", {}, confirmBox(item)),
      h("td", {}, item.page_number ? h("a", { href: reviewHref(ed.doc, item.page_number, "page"), class: "pagelink" }, `p.${item.page_number}`) : ""),
      h("td", {}, h("button", { class: "btn small ghost", "aria-label": "Remove", onclick: () => { ed.gt[sec].splice(i, 1); touch(); rerenderEditor(); } }, "✕")));
  }

  const inp = (item, key, attrs = {}) => h("input", { value: item[key] ?? "", ...attrs,
    oninput: (e) => { item[key] = attrs.type === "number" ? (e.target.value ? +e.target.value : null) : e.target.value; touch(); } });

  function editKV() {
    ed.gt.key_values ||= [];
    return [h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, ...["Page", "Key", "Expected value", "", "", ""].map((x) => h("th", {}, x)))),
      h("tbody", {}, ...ed.gt.key_values.map((kv, i) => itemRow("key_values", kv, i, [
        (x) => inp(x, "page_number", { type: "number", min: 1, class: "num", "aria-label": "Page" }),
        (x) => inp(x, "key", { "aria-label": "Key" }), (x) => inp(x, "value", { "aria-label": "Expected value" })]))))),
      h("button", { class: "btn small", onclick: () => { ed.gt.key_values.push({ page_number: null, key: "", value: "", origin: "manual", confirmed: true }); touch(); rerenderEditor(); } }, "Add key-value pair")];
  }

  function editLabels() {
    ed.gt.labels ||= [];
    const cat = (x) => h("select", { "aria-label": "Category", onchange: (e) => { x.category = e.target.value; touch(); } },
      ...["STRUCTURED", "UNSTRUCTURED"].map((c) => h("option", { value: c, ...(x.category === c ? { selected: true } : {}) }, c)));
    return [h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, ...["Page", "Snippet (text inside the element)", "Expected category", "", "", ""].map((x) => h("th", {}, x)))),
      h("tbody", {}, ...ed.gt.labels.map((l, i) => itemRow("labels", l, i, [
        (x) => inp(x, "page_number", { type: "number", min: 1, class: "num", "aria-label": "Page" }),
        (x) => inp(x, "snippet", { "aria-label": "Snippet", class: "wide" }), cat]))))),
      h("button", { class: "btn small", onclick: () => { ed.gt.labels.push({ page_number: null, snippet: "", category: "STRUCTURED", origin: "manual", confirmed: true }); touch(); rerenderEditor(); } }, "Add label")];
  }

  function editTables() {
    ed.gt.tables ||= [];
    const tsv = (rows) => rows.map((r) => r.map((c) => c ?? "").join("\t")).join("\n");
    return [h("p", { class: "note" }, "One row per line, cells separated by a tab (paste from a spreadsheet)."),
      ...ed.gt.tables.map((t, i) => h("div", { class: `ev-table ${t.origin === PREFILLED && !t.confirmed ? "pending" : ""}` },
        h("div", { class: "toolbar" }, h("strong", {}, `Table ${i + 1}`), " page ",
          inp(t, "page_number", { type: "number", min: 1, class: "num", "aria-label": "Page" }),
          h("a", { href: reviewHref(ed.doc, t.page_number || 1, "page"), class: "pagelink" }, "open page"),
          confirmBox(t, rerenderEditor),
          h("button", { class: "btn small ghost", onclick: () => { ed.gt.tables.splice(i, 1); touch(); rerenderEditor(); } }, "Remove")),
        h("textarea", { class: "ev-text mono", rows: Math.min(12, t.rows.length + 1), "aria-label": `Rows of table ${i + 1}`,
          oninput: (e) => { t.rows = e.target.value.split("\n").filter((l) => l.length).map((l) => l.split("\t")); touch(); } }, tsv(t.rows)))),
      h("button", { class: "btn small", onclick: () => { ed.gt.tables.push({ page_number: 1, rows: [["", ""]], origin: "manual", confirmed: true }); touch(); rerenderEditor(); } }, "Add table")];
  }

  // ---------------- history, comparison, run detail ----------------
  function history() {
    if (!ed.runs.length) return h("div", {}, h("h3", {}, "Evaluation history"), none("No evaluation runs for this document yet."));
    return h("div", {}, h("h3", {}, "Evaluation history"),
      h("div", { class: "table-wrap" }, h("table", {},
        h("thead", {}, h("tr", {}, ...["", "Evaluated", "Pipeline version", "Output produced", "Overall", "Text", "Tables", "Key-values", "Classification", "Reference", ""].map((x) => h("th", {}, x)))),
        h("tbody", {}, ...ed.runs.map((r) => h("tr", {},
          h("td", {}, h("input", { type: "checkbox", class: "ev-cmp", value: r.run_id, "aria-label": `Select run ${r.run_id} for comparison` })),
          h("td", {}, fmtTime(r.evaluated_at)), h("td", { class: "mono" }, r.pipeline_version),
          h("td", {}, fmtTime(r.output_generated_at)), h("td", {}, pctOr(r.accuracy)),
          ...["text", "tables", "key_values", "classification"].map((k) => h("td", {}, pctOr(r.components[k]))),
          h("td", { class: "mono", title: r.ground_truth_sha256 }, r.ground_truth_sha256.slice(0, 8) + (r.prefilled_items ? ` · ${r.prefilled_items} prefilled` : "")),
          h("td", {}, h("button", { class: "btn small", onclick: async () => showRun(await api(`/api/evaluation/documents/${ed.doc}/runs/${r.run_id}`)) }, "Inspect errors"))))))),
      h("button", { class: "btn small", onclick: compare }, "Compare 2 selected runs"));
  }

  async function compare() {
    const ids = [...document.querySelectorAll(".ev-cmp:checked")].map((x) => x.value);
    if (ids.length !== 2) { msg("Select exactly two runs to compare.", "error"); return; }
    const [b, a] = ids;  // list is newest first: a = older, b = newer
    const r = await api(`/api/evaluation/documents/${ed.doc}/compare?a=${a}&b=${b}`);
    const delta = (v) => (typeof v === "number" ? `${v > 0 ? "+" : ""}${(v * 100).toFixed(1)} pt` : NA);
    el("#ev-run-detail").replaceChildren(h("div", { class: "ev-detail" },
      h("h3", {}, "Comparison (newer vs older run)"),
      r.same_ground_truth ? null : h("p", { class: "banner" }, "The two runs used different reference data; differences are not only due to the pipeline."),
      table(["", "Older run", "Newer run", "Change"], [
        ["Pipeline version", r.a.pipeline_version, r.b.pipeline_version, ""],
        ["Overall extraction accuracy", pctOr(r.overall.a), pctOr(r.overall.b), delta(r.overall.delta)],
        ...Object.entries(r.components).map(([k, c]) => [COMP[k] || k, pctOr(c.a), pctOr(c.b), delta(c.delta)])]),
      r.changed_items.length ? table(["Type", "Item", "Page", "Now"], r.changed_items.map((x) => [COMP[x.component], x.item,
        x.page_number ? h("a", { href: reviewHref(ed.doc, x.page_number, "page"), class: "pagelink" }, `p.${x.page_number}`) : "—",
        pill(x.now, x.now === "correct" ? "ok" : "bad")])) : none("No key-value or classification item changed between correct and incorrect.")));
    el("#ev-run-detail").scrollIntoView({ block: "start" });
  }

  // Page-level error inspection: every incorrect item, grouped by page, linked to the PDF viewer.
  function showRun(run) {
    const res = run.result, comps = res.components || {};
    const errors = [];
    for (const it of comps.text?.items || []) if (it.f1 < 1) errors.push({ page: it.page_number, type: "Text",
      what: `F1 ${pctOr(it.f1)} (precision ${pctOr(it.precision)}, recall ${pctOr(it.recall)})${it.missing_page ? " · page has no extracted text" : ""}`,
      detail: [it.missing_words.length ? `missing: ${it.missing_words.join(" ")}` : null, it.extra_words.length ? `extra: ${it.extra_words.join(" ")}` : null].filter(Boolean).join(" · ") });
    for (const t of comps.tables?.items || []) for (const m of t.mismatches) errors.push({ page: t.page_number, type: "Table",
      what: `table ${t.table}, row ${m.row} col ${m.col}`, detail: `expected "${m.expected}" · extracted ${m.extracted == null ? "nothing" : `"${m.extracted}"`}` });
    for (const k of comps.key_values?.items || []) if (!k.correct) errors.push({ page: k.page_number, type: "Key-value",
      what: k.key, detail: `expected "${k.expected}" · ${k.extracted == null ? k.problem : `extracted "${k.extracted}"`}` });
    for (const l of comps.classification?.items || []) if (!l.correct) errors.push({ page: l.page_number, type: "Classification",
      what: l.snippet, detail: l.problem || `expected ${l.expected} · predicted ${l.predicted ?? "none"}` });
    errors.sort((a, b) => (a.page ?? 1e9) - (b.page ?? 1e9));
    el("#ev-run-detail").replaceChildren(h("div", { class: "ev-detail" },
      h("h3", {}, `Run ${fmtTime(run.evaluated_at)} · ${run.pipeline_version.label}`),
      h("p", { class: "note" }, `Reference verified by ${run.ground_truth.verified_by ?? "—"} · ${run.ground_truth.items} item(s), `
        + `${run.ground_truth.prefilled_from_extraction} started from the extraction output`),
      table(["Type", "Accuracy", "Evaluated", "Correct vs incorrect"], Object.entries(comps).map(([k, c]) =>
        [COMP[k] || k, pctOr(c.score), `${c.evaluated} ${c.unit}`, ciBar(c.correct, c.incorrect)])),
      h("h3", {}, `Page-level errors (${errors.length})`),
      errors.length ? table(["Page", "Type", "Item", "Details"], errors.slice(0, 500).map((e) => [
        e.page ? h("a", { href: reviewHref(run.document_id, e.page, "page"), class: "pagelink", title: "Open this page in the PDF viewer" }, `p.${e.page}`) : "—",
        e.type, e.what, e.detail])) : none("No incorrect items in this run."),
      errors.length > 500 ? h("p", { class: "note" }, `First 500 of ${errors.length} shown.`) : null));
    el("#ev-run-detail").scrollIntoView({ block: "start" });
  }

  return { show, _ed: () => ed };
})();
