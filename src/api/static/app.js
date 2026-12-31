"use strict";
// All document-derived text is inserted with textContent (never innerHTML) to prevent HTML injection.

const $ = (sel) => document.querySelector(sel);
const POLL_MS = 1000;
let maxBytes = 50 * 1024 * 1024;
let selectedFile = null;
let currentDoc = null;

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

const STATUS_CLASS = {
  completed: "ok", completed_with_review: "warn", failed: "bad", duplicate: "muted",
  queued: "muted", running: "", processing: "", validated: "", uploaded: "", interrupted: "warn",
};
const pill = (text, cls) => h("span", { class: `pill ${cls ?? STATUS_CLASS[text] ?? ""}` }, String(text).replaceAll("_", " "));
const fmtNum = (v, d = 2) => (typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(d)) : "—");
const pct = (v) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "—");
const dur = (s) => (typeof s !== "number" ? "?" : s >= 3600 ? `${Math.floor(s / 3600)}h${String(Math.round((s % 3600) / 60)).padStart(2, "0")}m`
  : s >= 60 ? `${Math.floor(s / 60)}m${String(Math.round(s % 60)).padStart(2, "0")}s` : `${Math.round(s)}s`);
// Live element-level progress of the classification stage (job.classification_progress, additive field).
function classificationProgress(p) {
  if (!p) return "running";
  if (p.phase === "rules") return `rules ${p.processed_elements}/${p.total_elements}`;
  const eta = p.phase === "done" ? "" : ` · ETA ${p.estimated_remaining_seconds == null ? "estimating…" : dur(p.estimated_remaining_seconds)}`;
  return `${p.processed_elements}/${p.total_elements} elements · LLM ${p.llm_calls} · cache ${p.cache_hits}`
    + ` · dup ${p.duplicates_skipped}${p.failures ? ` · failed ${p.failures}` : ""}${eta}`;
}
const bytes = (n) => (n >= 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);

async function api(path, opts) {
  const res = await fetch(path, opts);
  let body = null;
  try { body = await res.json(); } catch { /* non-JSON */ }
  if (!res.ok) {
    if (res.status === 401) showLogin();
    const msg = body?.message || body?.detail || `Request failed (${res.status})`;
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return body;
}

// ---------------- health ----------------
async function loadHealth() {
  const box = $("#health");
  try {
    const hl = await api("/api/health");
    maxBytes = hl.limits.max_file_size_mb * 1024 * 1024;
    $("#dz-limit").textContent = `PDF only · max ${hl.limits.max_file_size_mb} MB`;
    const o = hl.ollama;
    box.replaceChildren(
      pill(`OCR ${hl.tesseract.available ? "ready" : "missing"}`, hl.tesseract.available ? "ok" : "bad"),
      pill(o.configured_model ? `LLM ${o.configured_model} ${o.model_available ? "ready" : "unavailable"}` : "LLM disabled",
        o.model_available ? "ok" : "warn"),
      pill(`Redis ${hl.redis.reachable ? "ready" : hl.redis.enabled ? "unreachable" : "disabled"}`, hl.redis.reachable ? "ok" : "warn"),
    );
  } catch (e) {
    box.replaceChildren(pill("health check failed", "bad"));
  }
}

// ---------------- upload ----------------
function selectFile(file) {
  const err = $("#upload-error");
  err.hidden = true;
  selectedFile = null;
  $("#upload-btn").disabled = true;
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".pdf")) return showUploadError("Only .pdf files are accepted.");
  if (file.size > maxBytes) return showUploadError(`File is ${bytes(file.size)}; limit is ${bytes(maxBytes)}.`);
  selectedFile = file;
  $("#dz-text").textContent = `${file.name} (${bytes(file.size)})`;
  $("#upload-btn").disabled = false;
}

function showUploadError(msg) {
  const err = $("#upload-error");
  err.textContent = msg;
  err.hidden = false;
}

async function upload(ev) {
  ev.preventDefault();
  if (!selectedFile) return;
  const btn = $("#upload-btn");
  btn.disabled = true;
  btn.textContent = "Uploading…";
  const form = new FormData();
  form.append("file", selectedFile);
  form.append("reprocess", $("#reprocess").checked ? "true" : "false");
  try {
    const res = await api("/api/documents", { method: "POST", body: form });
    startProgress(res);
  } catch (e) {
    showUploadError(e.message);
  } finally {
    btn.textContent = "Upload & process";
    btn.disabled = !selectedFile;
  }
}

// ---------------- progress ----------------
function startProgress(res) {
  $("#progress-card").hidden = false;
  $("#progress-file").textContent = `· ${res.filename} (${res.page_count} pages)`;
  $("#job-error").hidden = true;
  pollJob(res.job_id);
}

async function pollJob(jobId) {
  let job;
  try {
    job = await api(`/api/jobs/${jobId}`);
  } catch (e) {
    $("#job-error").textContent = e.message;
    $("#job-error").hidden = false;
    return;
  }
  $("#job-status").replaceWith(Object.assign(pill(job.status), { id: "job-status" }));
  $("#stages").replaceChildren(...job.stages.map((s) =>
    h("li", { class: `stage ${s.status}`, title: s.detail || null },
      h("span", { class: "name" }, s.name),
      h("span", { class: "muted" }, s.status === "done" ? `${fmtNum(s.seconds)}s`
        : s.status === "running" && s.name === "classification" ? classificationProgress(job.classification_progress)
        : s.status.replace("skipped", "not executed")))));
  if (job.status === "queued" || job.status === "running") {
    setTimeout(() => pollJob(jobId), POLL_MS);
    return;
  }
  if (job.error) {
    $("#job-error").textContent = job.error;
    $("#job-error").hidden = false;
  }
  if (job.document_status === "duplicate") {
    $("#job-error").textContent = "This exact file was already processed — showing the existing results. Tick “Reprocess” to run it again.";
    $("#job-error").hidden = false;
  }
  await loadDocuments();
  await loadDocument(job.document_id);
}

// ---------------- documents ----------------
async function loadDocuments() {
  const list = $("#doc-list");
  try {
    const docs = await api("/api/documents");
    if (!docs.length) { list.replaceChildren(h("li", { class: "hint" }, "No uploads yet.")); return; }
    list.replaceChildren(...docs.map((d) =>
      h("li", { class: `doc ${d.document_id === currentDoc ? "active" : ""}`, onclick: () => loadDocument(d.document_id) },
        h("span", { class: "doc-name", title: d.filename || d.document_id }, d.filename || d.document_id),
        pill(d.status))));
  } catch (e) {
    list.replaceChildren(h("li", { class: "error" }, e.message));
  }
}

async function loadDocument(id) {
  currentDoc = id;
  let doc;
  try { doc = await api(`/api/documents/${id}`); } catch (e) { showUploadError(e.message); return; }
  $("#empty-state").hidden = true;
  $("#results").hidden = false;
  const m = doc.metadata;
  $("#res-title").textContent = m?.filename || id;
  $("#res-sub").textContent = `${id}${m?.page_count ? ` · ${m.page_count} pages` : ""}`;
  $("#res-status").replaceWith(Object.assign(pill(m?.status || "unknown"), { id: "res-status" }));
  const rv = $("#open-review");
  rv.href = `#/review/${encodeURIComponent(id)}`;
  rv.hidden = !doc.downloads?.normalized;  // the review page needs the normalized extraction output
  renderOverview(doc); renderPages(doc); renderStructured(doc); renderText(doc);
  renderElements(doc); renderReview(doc); renderDownloads(doc);
  document.querySelectorAll(".doc-list li.doc").forEach((li) => li.classList.remove("active"));
  loadDocuments();
}

const stat = (k, v) => h("div", { class: "stat" }, h("div", { class: "v" }, v), h("div", { class: "k" }, k));
const table = (headers, rows) => h("div", { class: "table-wrap" }, h("table", {},
  h("thead", {}, h("tr", {}, headers.map((x) => h("th", {}, x)))),
  h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c) => h("td", {}, c ?? "")))))));
const none = (msg) => h("p", { class: "note" }, msg);

const STAGE_CLASS = { completed: "ok", failed: "bad", not_executed: "muted" };
function stageTrace(doc) {
  const st = doc.stages || [];
  if (!st.length) return null;
  const failed = st.find((s) => s.status === "failed");
  const notRun = st.filter((s) => s.status === "not_executed").map((s) => s.name);
  return h("div", {},
    h("h3", {}, "Processing stages (latest run)"),
    failed ? h("p", { class: "error" }, `Failed at stage “${failed.name}”: ${failed.error}`) : null,
    notRun.length ? h("p", { class: "note" }, `Not executed: ${notRun.join(", ")}`) : null,
    table(["Stage", "Status", "Seconds", "Error / reason"], st.map((s) =>
      [s.name, pill(s.status.replace("_", " "), STAGE_CLASS[s.status]),
        s.seconds == null ? "—" : fmtNum(s.seconds, 3), s.error || s.reason || ""])));
}

function renderOverview(doc) {
  const m = doc.metadata, x = doc.metrics, box = $("#tab-overview");
  if (!x) {
    box.replaceChildren(stageTrace(doc) || "",
      none(m?.error ? `Processing did not complete: ${m.error}` : "No processing metrics recorded for this document."));
    return;
  }
  const c = x.classification;
  box.replaceChildren(
    stageTrace(doc) || "",
    h("h3", {}, "Document"),
    h("div", { class: "stats" },
      stat("Pages", x.page_count), ...Object.entries(x.page_types).filter(([, n]) => n).map(([t, n]) => stat(`${t} pages`, n)),
      stat("Review items", x.review_items), stat("Validation errors", x.validation.errors),
      stat("Validation warnings", x.validation.warnings), stat("Records checked", x.validation.records_checked)),
    h("h3", {}, "Classification (measured)"),
    h("div", { class: "stats" },
      stat("Elements", c.total_elements), stat("Decided by rules", c.rule_based), stat("Ambiguous", c.ambiguous_after_rules),
      stat("LLM calls", c.llm_calls), stat("LLM failures", c.llm_failures), stat("Cache hits", c.cache_hits),
      stat("Cache misses", c.cache_misses), stat("Cache hit rate", pct(c.cache_hit_rate)),
      stat("LLM call reduction", pct(c.llm_call_reduction)), stat("Sent to review", c.sent_to_review)),
    h("h3", {}, "Stage timings (seconds)"),
    table(Object.keys(x.timings_seconds), [Object.values(x.timings_seconds).map((v) => fmtNum(v, 3))]),
    m?.warnings?.length ? h("div", {}, h("h3", {}, "Ingestion warnings"), ...m.warnings.map((w) => h("p", { class: "note" }, w))) : null,
  );
}

// Page / element links into the side-by-side review (only when the extraction output exists).
const pageLink = (doc, page, elementId) => (doc.downloads?.normalized && page
  ? h("a", { href: reviewHref(doc.document_id, page, elementId), class: "pagelink", title: "Open in the PDF review" },
      elementId ? elementId.split("_").slice(-2).join("_") : `p.${page}`)
  : (elementId ? elementId.split("_").slice(-2).join("_") : page ?? ""));

// Pages table: every row opens that page in the side-by-side viewer (page details + that page's elements).
// The viewer only needs the stored PDF, so this works even when extraction output is missing.
const selectedPage = {};  // document_id -> page last opened / viewed

function markPageRow(docId, page) {
  selectedPage[docId] = page;
  if (currentDoc !== docId) return;
  document.querySelectorAll("#tab-pages tr.page-row").forEach((tr) => {
    const on = +tr.dataset.page === page;
    tr.classList.toggle("selected", on);
    if (on) tr.setAttribute("aria-selected", "true"); else tr.removeAttribute("aria-selected");
  });
}
document.addEventListener("review:page", (e) => markPageRow(e.detail.id, e.detail.page));

function renderPages(doc) {
  const pages = doc.pages?.pages || [];
  if (!pages.length) { $("#tab-pages").replaceChildren(none("No page detection recorded.")); return; }
  const open = (n) => { markPageRow(doc.document_id, n); location.hash = reviewHref(doc.document_id, n, "page"); };
  $("#tab-pages").replaceChildren(
    h("p", { class: "note" }, "Click a row to open that page in the PDF viewer with its classification details and extracted elements."),
    h("div", { class: "table-wrap" }, h("table", { class: "clickable" },
      h("thead", {}, h("tr", {}, ...["Page", "Type", "Confidence", "Visible chars", "Image coverage", "Reasons"].map((x) => h("th", {}, x)))),
      h("tbody", {}, ...pages.map((p) => h("tr", {
        class: "page-row", "data-page": p.page_number, tabindex: 0, title: `Open page ${p.page_number} in the PDF viewer`,
        onclick: (ev) => { if (!ev.target.closest("a")) open(p.page_number); },
        onkeydown: (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); open(p.page_number); } },
      },
        h("td", {}, h("a", { href: reviewHref(doc.document_id, p.page_number, "page"), class: "pagelink",
          onclick: () => markPageRow(doc.document_id, p.page_number) }, `p.${p.page_number}`)),
        h("td", {}, pill(p.page_type, { DIGITAL: "ok", SCANNED: "", MIXED: "warn", UNKNOWN: "bad" }[p.page_type])),
        h("td", {}, fmtNum(p.confidence)), h("td", {}, String(p.signals.visible_text_chars ?? "")),
        h("td", {}, pct(p.signals.image_area_ratio)), h("td", {}, p.reasons.join("; "))))))));
  if (selectedPage[doc.document_id]) markPageRow(doc.document_id, selectedPage[doc.document_id]);
}

function renderStructured(doc) {
  const s = doc.structured, box = $("#tab-structured");
  if (!s || (!s.tables.length && !s.key_values.length && !s.raw_records.length)) {
    box.replaceChildren(none("No structured content was detected in this document."));
    return;
  }
  const parts = [];
  s.tables.forEach((t) => {
    const p = t.provenance;
    parts.push(h("h3", {}, `Table ${t.table_index}`),
      h("p", { class: "ref" }, `page ${p.page_number} · ${p.element_id} · ${p.source}${t.header_inferred ? "" : " · header generated"}`),
      table(t.header, t.rows));
  });
  if (s.key_values.length) {
    parts.push(h("h3", {}, "Key-value fields"),
      table(["Key", "Value", "Page", "Source", "Element"], s.key_values.map((k) =>
        [k.key, k.value, k.provenance.page_number, k.provenance.source, k.provenance.element_id])));
  }
  if (s.raw_records.length) {
    parts.push(h("h3", {}, "Unparsed structured records (kept as text)"),
      table(["Text", "Page", "Element"], s.raw_records.map((r) => [r.text, r.provenance.page_number, r.provenance.element_id])));
  }
  box.replaceChildren(...parts);
}

function renderText(doc) {
  const u = doc.unstructured, box = $("#tab-text");
  const unreliable = u?.unreliable_ocr || [];
  if (!u || (!u.sections.length && !unreliable.length)) { box.replaceChildren(none("No unstructured text was extracted.")); return; }
  box.replaceChildren(
    u.title ? h("h3", {}, u.title) : null,
    ...u.sections.map((s) => h("div", { class: "section" },
      s.heading && s.heading !== u.title ? h("h3", {}, s.heading) : null,
      ...s.paragraphs.map((p) => h("div", {},
        h("p", { class: "para" }, p.text),
        h("p", { class: "ref" }, `p.${p.page_number} · ${p.element_id}${p.needs_review ? " · needs review" : ""}`))))),
    unreliable.length ? h("div", { class: "section" },
      h("h3", {}, "Unreliable OCR (needs review)"),
      h("p", { class: "note" }, "OCR confidence is too low to trust this text (for example handwriting or an illegible scan). It is shown verbatim and listed for manual review."),
      ...unreliable.map((x) => h("div", {},
        h("pre", { class: "para" }, x.text),
        h("p", { class: "ref" }, `p.${x.page_number} · ${x.element_id} · OCR confidence ${x.ocr_confidence == null ? "n/a" : x.ocr_confidence.toFixed(2)} · needs review`)))) : null,
  );
}

function renderElements(doc) {
  const els = doc.classification?.elements || [];
  $("#tab-elements").replaceChildren(els.length ? h("div", {},
    h("p", { class: "note" }, "Method: rule = deterministic rules, llm = Ollama call, cache = Redis hit, fallback = LLM unavailable/failed. LLM confidence is a model estimate, not a calibrated probability."),
    table(["Element", "Page", "Layout type", "Source", "Category", "Method", "Confidence", "Reason", "Content"],
      els.map((e) => [pageLink(doc, e.page_number, e.element_id), pageLink(doc, e.page_number), e.element_type, e.source,
        pill(e.category, { STRUCTURED: "", UNSTRUCTURED: "muted", AMBIGUOUS: "bad" }[e.category]),
        e.method + (e.needs_review ? " ⚑" : ""), fmtNum(e.confidence), e.reason, e.content_preview]))) :
    none("No classification results recorded."));
}

function renderReview(doc) {
  const items = doc.review?.items || [];
  $("#tab-review").replaceChildren(items.length ? table(["Reason", "Page", "Element", "Detail", "Content"],
    items.map((i) => [i.reason.replaceAll("_", " "), pageLink(doc, i.page_number),
      i.element_id ? pageLink(doc, i.page_number, i.element_id) : "",
      i.issue ? `${i.issue.code}: ${i.issue.message}` : i.classification?.reason, i.content])) :
    none("Nothing was routed to manual review."));
}

const DL_LABELS = {
  json: "Structured JSON", csv: "Structured CSV", xlsx: "Excel workbook", md: "Markdown",
  txt: "Plain text", "text-json": "Text JSON", review: "Review items JSON", normalized: "Normalized extraction JSON",
  report: "Full report JSON", "report-txt": "Full report (text)",
};
function renderDownloads(doc) {
  const entries = Object.entries(doc.downloads || {});
  $("#tab-downloads").replaceChildren(entries.length ? h("div", {}, entries.map(([fmt, url]) =>
    h("a", { class: "btn link", href: url, download: true }, `⬇ ${DL_LABELS[fmt] || fmt}`))) :
    none("No output files are available for this document."));
}

// ---------------- wiring ----------------
function initTabs() {
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".tab").forEach((t) => { t.hidden = t.id !== `tab-${b.dataset.tab}`; });
  }));
}

function initDropzone() {
  const dz = $("#dropzone");
  $("#file-input").addEventListener("change", (e) => selectFile(e.target.files[0]));
  ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", (e) => selectFile(e.dataTransfer.files[0]));
}

// ---------------- auth (only used when the server has PDFI_API_AUTH_TOKEN set) ----------------
function showLogin() {
  const d = $("#login-dialog");
  if (!d || d.open) return;
  $("#login-error").hidden = true;
  d.showModal();
}

async function login(ev) {
  ev.preventDefault();
  const input = $("#login-token");
  try {
    await api("/api/auth/login", { method: "POST", headers: { "Content-Type": "application/json" },
                                   body: JSON.stringify({ token: input.value }) });
    input.value = "";
    $("#login-dialog").close();
    loadHealth(); loadDocuments(); route();
  } catch (e) {
    input.value = "";
    $("#login-error").hidden = false;
    $("#login-error").textContent = e.message;
  }
}

// ---------------- views ----------------
// Hash routes: #/  ·  #/dashboard  ·  #/evaluation[/<document_id>]  ·  #/quality  ·  #/privacy  ·  #/review/<document_id>[/<page>[/<element_id> | /page]]
const reviewHref = (id, page, elementId) =>
  `#/review/${encodeURIComponent(id)}/${page || 1}${elementId ? `/${encodeURIComponent(elementId)}` : ""}`;

function route() {
  const parts = location.hash.replace(/^#\/?/, "").split("/").map((p) => { try { return decodeURIComponent(p); } catch { return p; } });
  const view = parts[0] === "review" && parts[1] ? "review"
    : ["dashboard", "privacy", "evaluation", "quality"].includes(parts[0]) ? parts[0] : "home";
  document.querySelectorAll(".view").forEach((v) => { v.hidden = v.id !== `view-${view}`; });
  document.querySelectorAll(".topnav a").forEach((a) => {
    a.classList.toggle("active", a.dataset.view === view);
    if (a.dataset.view === view) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  try {
    if (view !== "review" && typeof Review !== "undefined") Review.reset();
    if (view === "review") {
      const pageMode = parts[3] === "page";  // #/review/<id>/<n>/page: opened from the Pages table
      Review.show(parts[1], parseInt(parts[2], 10) || null, pageMode ? null : parts[3] || null, pageMode ? "page" : null);
    }
    if (view === "dashboard") Dashboard.show();
    if (view === "privacy") Privacy.show();
    if (view === "evaluation") Evaluation.show(parts[1] || null);
    if (view === "quality") Quality.show();
  } catch (e) {  // e.g. a view script failed to load: say so instead of silently doing nothing
    console.error(e);
    $(`#view-${view}`).replaceChildren(h("div", { class: "page" }, h("div", { class: "card" },
      h("p", { class: "error" }, `This view could not start (${e.message}). Reload the page (Ctrl+F5).`))));
  }
}

initTabs();
initDropzone();
$("#login-form").addEventListener("submit", login);
$("#upload-form").addEventListener("submit", upload);
$("#refresh-docs").addEventListener("click", loadDocuments);
loadHealth();
loadDocuments();
window.addEventListener("hashchange", route);  // browser back/forward and every in-app link
document.addEventListener("DOMContentLoaded", route);  // after all view scripts (dashboard/privacy/review) have loaded
