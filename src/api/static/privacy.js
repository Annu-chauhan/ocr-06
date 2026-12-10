"use strict";
// Data Privacy & Security view. Every value shows its evidence level (verified / configured / not measured);
// nothing here claims that no data can leave the machine.

const Privacy = (() => {
  const EVIDENCE = {
    verified: ["verified", "ok"], configured: ["configured", ""], not_measured: ["not measured", "muted"],
    not_tested: ["not tested", "warn"],
  };
  const ev = (k) => pill(...(EVIDENCE[k] || [k, "muted"]));
  const yesNo = (v, yes = "Yes", no = "No") => (v ? yes : no);

  function detailList(obj) {
    if (obj == null) return null;
    if (typeof obj !== "object") return h("span", {}, String(obj));
    const rows = Array.isArray(obj) ? obj.map((v, i) => [String(i + 1), v]) : Object.entries(obj);
    return h("dl", { class: "kv" }, ...rows.flatMap(([k, v]) => [
      h("dt", {}, k.replaceAll("_", " ")),
      h("dd", {}, v == null ? "—" : typeof v === "object" ? (Object.keys(v).length ? detailList(v) : "—") : String(v)),
    ]));
  }

  function systemCard(item) {
    return h("div", { class: "stat priv-item" },
      h("div", { class: "k" }, item.title),
      h("div", { class: "v small" }, item.value),
      ev(item.evidence),
      item.note ? h("div", { class: "kpi-note" }, item.note) : null,
      h("details", {}, h("summary", {}, "Details"), detailList(item.detail)));
  }

  function docRow(d) {
    if (!d.recorded) {
      return [h("span", { title: d.document_id }, d.filename || d.document_id), pill(d.status),
        h("span", { class: "muted" }, d.reason), "", "", "", "", ""];
    }
    const net = d.network;
    return [
      h("span", { title: d.document_id }, d.filename || d.document_id),
      pill(d.status),
      d.processed_locally ? pill("Yes", "ok") : pill("No: external LLM", "warn"),
      h("span", { title: d.content_sent_detail }, d.content_sent_externally ? pill("Yes", "warn") : "No"),
      d.external_hosts_contacted.length ? d.external_hosts_contacted.join(", ") : "None observed",
      d.redis.results_written ? `${d.redis.results_written} classification result(s); PDF not stored` : "No",
      h("details", {}, h("summary", {}, `${d.outputs.length} file(s)`),
        h("ul", { class: "plain" }, ...d.outputs.map((o) => h("li", { class: "mono" }, o)))),
      h("span", {}, d.temporary_files.ocr_pages ? `Yes (OCR on ${d.temporary_files.ocr_pages} page(s), upload staging)`
        : "Upload staging only",
        h("div", { class: "kpi-note" }, net.monitored
          ? `monitor: ${net.external_connections} external connection(s) in run window`
          : "network not monitored for this run")),
    ];
  }

  async function show() {
    const root = $("#view-privacy");
    root.replaceChildren(h("p", { class: "note" }, "Loading…"));
    let p, r;
    try { [p, r] = await Promise.all([api("/api/privacy"), api("/api/privacy/report")]); } catch (e) {
      root.replaceChildren(h("div", { class: "card" }, h("p", { class: "error" }, e.message)));
      return;
    }
    root.replaceChildren(h("div", { class: "page" },
      h("section", { class: "card" },
        h("div", { class: "card-head" }, h("h2", {}, "Data Privacy & Security"),
          h("button", { class: "btn small", onclick: save }, "Save verification report")),
        h("p", { id: "priv-saved", class: "note", hidden: true }),
        h("div", { class: "stats priv-grid" }, ...p.system.map(systemCard)),
        h("p", { class: "note" }, r.statement)),
      h("section", { class: "card" },
        h("h2", {}, "Per-document processing privacy"),
        p.documents.length ? table(
          ["Document", "Status", "Processed locally", "Sent to external API", "External hosts contacted",
           "Stored in Redis", "Outputs saved", "Temporary files"], p.documents.map(docRow))
          : none("No uploaded documents yet.")),
      h("section", { class: "card" },
        h("h2", {}, "Verification"),
        h("h3", {}, "Verified controls (automated tests / runtime measurement)"),
        table(["Control", "Status", "Evidence"], r.verified_controls.map((c) => [c.control, ev(c.status), h("span", { class: "mono" }, c.evidence)])),
        h("h3", {}, "Not tested"),
        table(["Control", "Status", "Why"], r.untested_controls.map((c) => [c.control, ev(c.status), c.why])),
        h("h3", {}, "Recent audit events"),
        r.audit_events.length ? table(["Time", "Event", "Document", "Details"], r.audit_events.map((e) => {
          const { ts, event, document_id, ...rest } = e;
          return [ts, event, document_id || "", Object.entries(rest).map(([k, v]) => `${k}=${v}`).join(" ")];
        })) : none("No audit events yet."))));
  }

  async function save() {
    const out = $("#priv-saved");
    try {
      const r = await api("/api/privacy/report", { method: "POST" });
      out.hidden = false; out.textContent = `Saved to ${r.saved_to}`;
    } catch (e) { out.hidden = false; out.textContent = e.message; }
  }

  return { show };
})();
