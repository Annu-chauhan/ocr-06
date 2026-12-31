"use strict";
// Real-world evaluation (Phase A): human verification in the side-by-side review, and the REAL-WORLD EVALUATION
// section of the quality dashboard. Uses helpers from app.js (h, api, pill, fmtNum).
// Every number shown comes from /api/realworld/* (computed on the server from stored human verification records);
// nothing is hardcoded here. Missing data is shown as "Not enough verified data" or "—", never as 0%.
// Verdicts are sent one element at a time; there is deliberately no bulk confirm.

const RealWorld = (() => {
  const MODE_KEY = "pdfi.rw.mode", REVIEWER_KEY = "pdfi.rw.reviewer";
  const NOT_ENOUGH = "Not enough verified data";
  const SCREEN_BLIND_NOTICE = "Screen-level blind review: predictions are hidden on this review screen only. They " +
    "remain visible in Documents → Classification, in the downloads and through the API, so this is not a fully " +
    "blind review. Table and key-value layouts on this screen can also hint at the category.";
  const SOURCE_ORDER = ["semantic_label", "element_type"];
  let taxonomy = null;

  const session = {
    get(k) { try { return sessionStorage.getItem(k); } catch { return null; } },
    set(k, v) { try { sessionStorage.setItem(k, v); } catch { /* storage unavailable */ } },
  };
  const isNum = (v) => typeof v === "number" && Number.isFinite(v);
  const pctv = (v) => (isNum(v) ? `${(v * 100).toFixed(1)}%` : "—");
  const f3 = (v, why) => (isNum(v) ? v.toFixed(3) : h("span", { class: "q-unav", title: why || "no data" }, "—"));
  const ci = (c) => (Array.isArray(c) ? `95% CI ${pctv(c[0])} – ${pctv(c[1])}` : "");
  const enc = encodeURIComponent;

  async function post(path, body) {
    const res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body) });
    let data = null;
    try { data = await res.json(); } catch { /* non-JSON */ }
    return { status: res.status, ok: res.ok, data };
  }
  function errText(r) {
    const d = r.data?.detail;
    if (typeof d === "string") return d;
    if (Array.isArray(d)) return d.map((x) => x.msg).join("; ");
    return d?.message || `Request failed (${r.status})`;
  }

  // ---------------- review screen ----------------
  function applyData(rw, data) {
    rw.data = data;
    rw.byId = new Map(data.elements.map((a) => [a.element_id, a]));
  }
  const annotationsUrl = (rw) => `/api/realworld/documents/${enc(rw.id)}/annotations?mode=${rw.mode}`;

  async function load(id) {
    const mode = session.get(MODE_KEY) === "screen_blind" ? "screen_blind" : "visible";
    const rw = { id, mode, blind: mode === "screen_blind", data: null, byId: new Map(), error: null, msg: null,
                 toolbar: null, rerender: null };
    try {
      taxonomy = taxonomy || await api("/api/realworld/taxonomy");
      applyData(rw, await api(annotationsUrl(rw)));
    } catch (e) { rw.error = e.message; }
    return rw;
  }

  async function refresh(rw) {
    try { applyData(rw, await api(annotationsUrl(rw))); rw.error = null; } catch (e) { rw.error = e.message; }
    renderToolbar(rw);
    if (rw.rerender) rw.rerender();
  }

  function mountToolbar(root, rw, rerender) {
    rw.toolbar = root;
    rw.rerender = rerender;
    renderToolbar(rw);
  }

  const reviewer = () => (session.get(REVIEWER_KEY) || "").trim();

  function progressText(p) {
    return `${p.verified} verified (${p.carried_forward} carried forward) · ${p.needs_reverification} need ` +
      `re-verification · ${p.uncertain} uncertain · ${p.unreviewable} unreviewable · ${p.pending} pending review` +
      ` · of ${p.extracted} extracted elements` +
      (p.stale_records ? ` · ${p.stale_records} stale record(s) kept in history, not counted` : "") +
      (p.unreadable_records ? ` · ${p.unreadable_records} unreadable record line(s) skipped` : "");
  }

  function docTypeControl(rw) {
    const cur = rw.data?.document_type || "";
    const sel = h("select", { id: "rw-doctype", "aria-label": "Document type (reviewer-assigned)" },
      h("option", { value: "" }, "Document type: not set"),
      ...(taxonomy?.document_types || []).map((t) => h("option", { value: t, selected: t === cur }, t.replaceAll("_", " "))));
    const save = async () => {
      if (!sel.value) return;
      const who = reviewer();
      if (who.length < 2) { rw.msg = { error: true, text: "Enter the reviewer's name first." }; renderToolbar(rw); return; }
      const r = await post(`/api/realworld/documents/${enc(rw.id)}/document-type`,
        { document_type: sel.value, reviewer: who, based_on: rw.data?.document_type_record_id ?? null });
      rw.msg = r.ok ? { text: r.data.duplicate ? "Document type unchanged." : "Document type saved." }
        : { error: true, text: errText(r) };
      await refresh(rw);
    };
    return h("span", { class: "rw-doctype" }, sel, h("button", { class: "btn small", onclick: save }, "Save type"));
  }

  function renderToolbar(rw) {
    const root = rw.toolbar;
    if (!root) return;
    const setMode = async (mode) => {
      session.set(MODE_KEY, mode);
      rw.mode = mode;
      rw.blind = mode === "screen_blind";
      rw.msg = null;
      await refresh(rw);
    };
    const p = rw.data?.progress;
    root.replaceChildren(h("details", { open: true },
      h("summary", {}, h("strong", {}, "Human verification"), " ", pill("real-world evaluation", "q-real")),
      rw.error ? h("p", { class: "error" }, `Verification not available: ${rw.error}`) : null,
      h("div", { class: "rw-toolbar" },
        h("label", {}, "Reviewer ", h("input", { id: "rw-reviewer", maxlength: 80, value: reviewer(), placeholder: "your name",
          oninput: (e) => session.set(REVIEWER_KEY, e.target.value.trim()) })),
        h("span", { class: "rw-modes", role: "radiogroup", "aria-label": "Review mode" },
          h("label", {}, h("input", { type: "radio", name: "rw-mode", checked: !rw.blind, onchange: () => setMode("visible") }),
            " Show predictions"),
          h("label", {}, h("input", { type: "radio", name: "rw-mode", checked: rw.blind, onchange: () => setMode("screen_blind") }),
            " Screen-level blind review")),
        rw.data ? docTypeControl(rw) : null),
      rw.blind ? h("p", { class: "rw-notice", role: "note" }, SCREEN_BLIND_NOTICE) : null,
      p ? h("p", { class: "note" }, progressText(p)) : null,
      rw.msg ? h("p", { class: rw.msg.error ? "error" : "ok-text", role: "status" }, rw.msg.text) : null,
      h("p", { class: "kpi-note" }, "Each verdict is saved as a new record; earlier ones stay in the history. Only " +
        "confirmed or corrected labels are scored. Pending, uncertain and unreviewable elements never count " +
        "towards accuracy.")));
  }

  function stateBadge(s) {
    if (!s) return h("span", { class: "rw-statebox" }, h("span", { class: "rw-state pending" }, "pending review"));
    const parts = [h("span", { class: `rw-state ${s.status}` }, s.verified_class ? `${s.status}: ${s.verified_class}` : s.status)];
    if (s.match === "carried_forward") {
      parts.push(h("span", { class: "rw-state carried",
        title: `Verified on an earlier output (as ${s.original_element_id}). Same text, page, coordinates and prediction.` },
      "carried forward"));
    }
    if (s.match === "prediction_changed") {
      parts.push(h("span", { class: "rw-state stale" }, "prediction changed since verification: re-verify (not counted)"));
    }
    parts.push(h("span", { class: "muted" }, ` ${s.reviewer} · ${new Date(s.recorded_at).toLocaleString()}`));
    return h("span", { class: "rw-statebox" }, ...parts);
  }

  async function submit(rw, e, a, body) {
    const who = reviewer();
    if (who.length < 2) {
      rw.msg = { error: true, text: "Enter the reviewer's name (2-80 characters) before verifying." };
      renderToolbar(rw);
      return;
    }
    const r = await post(`/api/realworld/documents/${enc(rw.id)}/elements/${enc(e.element_id)}/verify`,
      { ...body, reviewer: who, review_mode: rw.mode, element_sha256: a.element_sha256, based_on: a.state?.record_id ?? null });
    if (r.ok) {
      const st = r.data.record.status;
      const shown = rw.blind && (st === "confirmed" || st === "corrected") ? "verified" : st;  // blind: no hint
      rw.msg = { text: r.data.duplicate ? `${e.element_id}: same verdict already recorded (nothing written)`
        : `${e.element_id}: saved (${shown})` };
    } else {
      rw.msg = { error: true, text: `${e.element_id}: ${errText(r)}${r.status === 409 ? " (current state reloaded)" : ""}` };
    }
    await refresh(rw);
  }

  function cardControls(e, rw) {
    const wrap = h("div", { class: "rw-controls", onclick: (ev) => ev.stopPropagation(),
                            onkeydown: (ev) => ev.stopPropagation() });
    const a = rw.byId.get(e.element_id);
    if (!a) {
      wrap.append(h("span", { class: "muted" }, rw.error ? "verification unavailable" : "not available for verification (reload)"));
      return wrap;
    }
    const select = h("select", { "aria-label": `Verified category for ${e.element_id}` },
      h("option", { value: "" }, rw.blind ? "Choose category…" : "Correct to…"),
      ...(taxonomy?.classes || []).map((c) => h("option", { value: c }, c)));
    const send = (body) => submit(rw, e, a, body);
    wrap.append(stateBadge(a.state));
    if (!rw.blind && a.predicted_class) {
      wrap.append(h("button", { class: "btn small", onclick: () => send({ verified_class: a.predicted_class }) },
        `Confirm ${a.predicted_class}`));
    }
    wrap.append(select,
      h("button", { class: "btn small", onclick: () => { if (select.value) send({ verified_class: select.value }); } },
        rw.blind ? "Save label" : "Save correction"),
      h("button", { class: "btn small ghost", onclick: () => send({ status: "uncertain" }) }, "Uncertain"),
      h("button", { class: "btn small ghost", onclick: () => send({ status: "unreviewable" }) }, "Unreviewable"));
    return wrap;
  }

  // ---------------- dashboard section ----------------
  function table(head, rows, cls) {
    return h("div", { class: "table-wrap" }, h("table", { class: cls || "" },
      h("thead", {}, h("tr", {}, ...head.map((x) => h("th", {}, x)))),
      h("tbody", {}, ...rows.map((r) => h("tr", {}, ...r.map((c) => h("td", {}, c ?? "")))))));
  }
  const tile = (label, value, note) => h("div", { class: "stat kpi" }, h("div", { class: "k" }, label),
    h("div", { class: "v" }, value), note ? h("div", { class: "kpi-note" }, note) : null);
  const card = (title, badge, ...body) => h("section", { class: "card" },
    h("div", { class: "card-head" }, h("h2", {}, title), badge), ...body);

  function statusPill(c) {
    if (!c || !c.n) return pill(NOT_ENOUGH, "muted");
    return c.status === "insufficient" ? pill(`insufficient data · n = ${c.n}`, "warn") : pill(`verified · n = ${c.n}`, "ok");
  }

  function groupTable(rows, label) {
    if (!rows.length) return h("p", { class: "note" }, NOT_ENOUGH);
    return table([label, "Verified n", "Correct", "Accuracy", "95% CI", ""], rows.map((g) => [
      g.group.replaceAll("_", " "), String(g.n), String(g.correct), pctv(g.accuracy), ci(g.accuracy_ci95),
      g.insufficient_data ? pill("insufficient data", "warn") : ""]));
  }

  function confusionTable(cm) {
    if (!cm.labels.length) return h("p", { class: "note" }, NOT_ENOUGH);
    const head = h("tr", {}, h("th", {}, "verified ↓ / predicted →"), ...cm.labels.map((l) => h("th", { class: "rw-cm-col" }, l)));
    const body = cm.matrix.map((row, i) => {
      const total = row.reduce((x, y) => x + y, 0) || 1;
      return h("tr", {}, h("th", {}, cm.labels[i]), ...row.map((v, j) => {
        const share = v / total;  // row-normalised shading on one blue ramp; the count is always written
        return h("td", { class: `rw-cm-cell${i === j ? " diag" : ""}${share > 0.55 ? " dark" : ""}`,
          style: v ? `background: rgba(37, 125, 224, ${(0.12 + 0.78 * share).toFixed(3)})` : "",
          title: `${v} element(s) verified as ${cm.labels[i]} were predicted as ${cm.labels[j]}` }, v ? String(v) : "·");
      }));
    });
    return h("div", { class: "table-wrap" }, h("table", { class: "rw-cm" }, h("thead", {}, head), h("tbody", {}, ...body)));
  }

  function classificationCard(src, m) {
    const c = m.classification, k = m.counts;
    const counts = h("div", { class: "stats" },
      tile("Extracted elements", fmtNum(k.extracted)), tile("Scored (verified)", fmtNum(c.n),
        k.scored_carried_forward ? `${k.scored_carried_forward} carried forward` : null),
      tile("Pending review", fmtNum(k.pending)), tile("Needs re-verification", fmtNum(k.needs_reverification)),
      tile("Uncertain", fmtNum(k.uncertain)), tile("Unreviewable", fmtNum(k.unreviewable)));
    if (!c.n) {
      return card(m.title, statusPill(c), counts, h("p", { class: "rw-empty" }, `${NOT_ENOUGH} for this prediction source.`));
    }
    return card(m.title, statusPill(c), counts,
      c.message ? h("p", { class: "q-warnnote" }, c.message, "; treat every score below as provisional.") : null,
      h("div", { class: "stats" },
        tile("Correct", fmtNum(c.correct)), tile("Incorrect", fmtNum(c.incorrect)),
        tile("Accuracy", pctv(c.accuracy), ci(c.accuracy_ci95)),
        tile("Macro precision", f3(c.macro_precision)), tile("Macro recall", f3(c.macro_recall)),
        tile("Macro-F1", f3(c.macro_f1)), tile("Weighted-F1", f3(c.weighted_f1))),
      h("h3", {}, "Per-class metrics"),
      table(["Class", "Support", "Predicted", "Precision", "Recall", "F1", ""], c.per_class.map((r) => [
        r.class, String(r.support), String(r.predicted), f3(r.precision, r.precision_note), f3(r.recall, r.recall_note),
        f3(r.f1), [r.precision_note, r.recall_note, r.insufficient_data ? "insufficient data" : null].filter(Boolean).join(" · ")])),
      h("h3", {}, "Confusion matrix"), confusionTable(c.confusion),
      h("h3", {}, "Accuracy by page type (as detected by the pipeline)"), groupTable(m.by_page_type, "Page type"),
      h("h3", {}, "Accuracy by document type (assigned by the reviewer)"), groupTable(m.by_document_type, "Document type"),
      h("h3", {}, "Accuracy by document"), groupTable(m.by_document, "Document"),
      h("h3", {}, "Extracted-element detection: equations, tables, figures"),
      h("p", { class: "note" }, m.extracted_element_detection.scope),
      table(["Target", "Classes", "Verified support", "Predicted", "Precision", "Recall", "F1", ""],
        Object.entries(m.extracted_element_detection.targets).map(([name, t]) => [
          name, t.classes.join(", "), String(t.support), String(t.predicted), f3(t.precision), f3(t.recall), f3(t.f1),
          t.message || (t.insufficient_data ? "insufficient data" : "")])));
  }

  function historyCard(runs, root) {
    const save = async (ev) => {
      ev.target.disabled = true;
      const r = await post("/api/realworld/runs");
      if (!r.ok) { ev.target.disabled = false; ev.target.after(h("span", { class: "error" }, ` ${errText(r)}`)); return; }
      renderDashboard(root);
    };
    const cell = (s) => (s && s.n ? `${pctv(s.accuracy)} (n = ${s.n}) · macro-F1 ${isNum(s.macro_f1) ? s.macro_f1.toFixed(3) : "—"} · `
      + `weighted-F1 ${isNum(s.weighted_f1) ? s.weighted_f1.toFixed(3) : "—"}` : NOT_ENOUGH);
    return card("Historical accuracy (saved evaluation snapshots)", pill("real documents", "q-real"),
      h("p", { class: "note" }, "Each snapshot is stored as a new data/output/evaluation/realworld_run_<timestamp>/ folder ",
        "with the record IDs and output fingerprints it used, so it can be reproduced. Snapshots are never overwritten."),
      h("button", { class: "btn small", onclick: save }, "Save evaluation snapshot"),
      runs.length ? table(["Snapshot", "Saved", "Evaluator", "Verified", "Semantic labels", "Layout element types"],
        runs.map((r) => [r.run_id, r.generated_at ? new Date(r.generated_at).toLocaleString() : "—",
          `${r.evaluator_version || "—"} / ${r.taxonomy_version || "—"}`, fmtNum(r.verified_elements),
          cell(r.sources?.semantic_label), cell(r.sources?.element_type)]))
        : h("p", { class: "note" }, "No snapshot saved yet."));
  }

  function dashboardContent(m, runs, root) {
    const k = m.counts;
    const combined = m.optional_combined;
    return [
      card("Verification status (all uploaded documents)", pill("real documents", "q-real"),
        h("p", { class: "note" }, "Accuracy here comes only from human verification records ",
          h("span", { class: "mono" }, "(data/ground_truth/realworld/*.jsonl)"),
          ". The pipeline's own predictions are never used as ground truth, and the legacy reference files are not read."),
        h("div", { class: "stats" },
          tile("Uploaded documents", fmtNum(k.uploaded_documents)), tile("Processed documents", fmtNum(k.processed_documents)),
          tile("Extracted elements", fmtNum(k.extracted_elements)),
          tile("Verified", fmtNum(k.verified_elements), k.carried_forward ? `${k.carried_forward} carried forward` : null),
          tile("Pending review", fmtNum(k.pending)), tile("Needs re-verification", fmtNum(k.needs_reverification)),
          tile("Uncertain", fmtNum(k.uncertain)), tile("Unreviewable", fmtNum(k.unreviewable)),
          tile("Stale records", fmtNum(k.stale_records), "kept in history, not counted"),
          tile("Reviewer disagreements", fmtNum(k.elements_with_reviewer_disagreement))),
        h("ul", { class: "plain rw-legend" },
          h("li", {}, h("strong", {}, "Verified"), ": confirmed or corrected by a person; the only labels that are scored."),
          h("li", {}, h("strong", {}, "Pending review"), ": no verdict yet; never counted."),
          h("li", {}, h("strong", {}, "Unreviewable / uncertain"), ": counted separately, never scored as correct or incorrect."),
          h("li", {}, h("strong", {}, "Insufficient data"), `: fewer than ${m.thresholds.min_verified} verified labels `
            + `(or ${m.thresholds.min_class_support} for one class); values are shown with n and a ${m.thresholds.confidence_interval} interval.`))),
      ...SOURCE_ORDER.filter((s) => m.by_prediction_source[s]).map((s) => classificationCard(s, m.by_prediction_source[s])),
      h("section", { class: "card" }, h("details", {},
        h("summary", {}, h("strong", {}, "Optional combined view"), " ", pill("not comparable", "warn")),
        h("p", { class: "q-warnnote" }, combined.warning),
        combined.classification.n
          ? h("div", { class: "stats" }, tile("Scored", fmtNum(combined.classification.n)),
            tile("Accuracy", pctv(combined.classification.accuracy), ci(combined.classification.accuracy_ci95)),
            tile("Macro-F1", f3(combined.classification.macro_f1)), tile("Weighted-F1", f3(combined.classification.weighted_f1)))
          : h("p", { class: "note" }, NOT_ENOUGH))),
      card("Not measured yet", pill("needs annotations", "muted"),
        h("p", { class: "note" }, "Separate quality dimensions; never combined with classification accuracy."),
        table(["Metric", "What is needed"], Object.entries(m.not_measured).map(([name, why]) => [name.replaceAll("_", " "), why]))),
      historyCard(runs, root),
    ];
  }

  async function renderDashboard(root) {
    let m, runs;
    try {
      [m, runs] = await Promise.all([api("/api/realworld/metrics"),
        api("/api/realworld/runs").then((r) => r.runs).catch(() => [])]);
    } catch (e) {
      root.replaceChildren(h("div", { class: "card" }, h("p", { class: "error" }, `Real-world evaluation could not be loaded: ${e.message}`)));
      return;
    }
    root.replaceChildren(...dashboardContent(m, runs, root));
  }

  function dashboardSection() {
    const root = h("div", { class: "q-stack rw-dash" }, h("p", { class: "note" }, "Loading real-world evaluation…"));
    renderDashboard(root);
    return root;
  }

  // _ui: presentation helpers exposed for the frontend tests only.
  return { load, mountToolbar, cardControls, dashboardSection,
           _ui: { stateBadge, progressText, classificationCard, dashboardContent, SCREEN_BLIND_NOTICE, NOT_ENOUGH } };
})();
