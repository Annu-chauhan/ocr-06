"use strict";
// Side-by-side review: original PDF (server-rendered pages) left, extracted elements right.
// Uses helpers from app.js (h, api, pill, fmtNum). Document text is inserted with textContent only.
// Boxes are drawn only when the server returns one (verified coordinate mapping); otherwise the element says why.

const Review = (() => {
  const ZOOMS = [0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3];
  const MIN_ZOOM = 0.25, MAX_ZOOM = 4;  // same limits as the page-image API
  let st = null;  // { id, info, elements, page, zoom, fit, pageMode, filterPage, selected, hits, byId, expanded }

  const el = (sel) => document.querySelector(sel);

  // Called by the router for #/review/<id>[/<page>[/<element_id> | /page]].
  // mode "page" (from the Pages table): the right panel shows that page's details and only its elements.
  async function show(id, page, elementId, mode) {
    if (st && st.id === id && el("#view-review .review")) {  // same document already open: navigate only
      if (mode === "page") setPageMode(true);
      if (elementId && st.byId.has(elementId)) select(elementId, true);
      else if (page && page !== st.page) gotoPage(page);
      return;
    }
    const root = el("#view-review");
    root.replaceChildren(h("p", { class: "note" }, "Loading…"));
    let info, data;
    try {
      [info, data] = await Promise.all([api(`/api/documents/${id}/viewer`),
        // A document without extraction output can still be viewed page by page.
        api(`/api/documents/${id}/elements`).catch((e) => ({ elements: [], unavailable: e.message }))]);
    } catch (e) {
      root.replaceChildren(h("div", { class: "card" }, h("p", { class: "error" }, e.message),
        h("a", { href: "#/", class: "btn small" }, "Back")));
      return;
    }
    // Human verification for real-world evaluation (realworld.js). Optional: the review works without it.
    const rw = typeof RealWorld !== "undefined" ? await RealWorld.load(id) : null;
    const byId = new Map(data.elements.map((e) => [e.element_id, e]));
    st = { id, info, elements: data.elements, page: clampPage(page || byId.get(elementId)?.page_number || 1, info),
           zoom: 1, fit: null, pageMode: false, filterPage: null, selected: null, hits: [], byId, expanded: new Set(),
           elementsUnavailable: data.unavailable || null };
    st.rw = rw;
    root.replaceChildren(layout());
    if (st.rw) RealWorld.mountToolbar(el("#rv-verify"), st.rw, renderElements);
    window.scrollTo(0, 0);
    renderThumbs();
    if (mode === "page") setPageMode(true); else renderElements();
    gotoPage(st.page);
    if (elementId && byId.has(elementId)) select(elementId, true);
  }

  function setPageMode(on) {
    st.pageMode = on;
    el("#rv-only-page").checked = on;
    st.filterPage = on ? st.page : null;
    renderElements();
  }

  // Leaving the review view: the next visit reloads the document (results may have been reprocessed).
  function reset() { el(".pdf-panel.maximized")?.classList.remove("maximized"); st = null; }

  const clampPage = (p, info) => Math.min(Math.max(1, p | 0), info.page_count);

  function layout() {
    return h("div", { class: "review" },
      h("div", { class: "review-head card" },
        h("a", { href: "#/", class: "btn small ghost" }, "← Documents"),
        h("strong", { class: "mono" }, st.id),
        h("span", { class: "muted" }, `${st.elements.length} extracted elements · ${st.info.page_count} pages`)),
      h("div", { class: "review-panels" },
        h("section", { class: "card pdf-panel", "aria-label": "Original PDF" },
          h("div", { class: "toolbar" },
            h("button", { class: "btn small", id: "rv-prev", onclick: () => gotoPage(st.page - 1), "aria-label": "Previous page" }, "‹ Prev"),
            h("span", { id: "rv-pageind", class: "mono", "aria-live": "polite" }),
            h("button", { class: "btn small", id: "rv-next", onclick: () => gotoPage(st.page + 1), "aria-label": "Next page" }, "Next ›"),
            h("input", { id: "rv-goto", type: "number", min: 1, max: st.info.page_count, class: "num", "aria-label": "Go to page",
              onchange: (e) => gotoPage(+e.target.value) }),
            h("span", { class: "sep" }),
            h("button", { class: "btn small", id: "rv-zoom-out", onclick: () => zoom(-1), "aria-label": "Zoom out" }, "−"),
            h("span", { id: "rv-zoom", class: "mono" }),
            h("button", { class: "btn small", id: "rv-zoom-in", onclick: () => zoom(1), "aria-label": "Zoom in" }, "+"),
            h("button", { class: "btn small", id: "rv-fit-width", onclick: () => fit("width"), title: "Fit to width" }, "Fit width"),
            h("button", { class: "btn small", id: "rv-fit-page", onclick: () => fit("page"), title: "Fit whole page" }, "Fit page"),
            h("button", { class: "btn small", id: "rv-fullscreen", onclick: toggleFullscreen, title: "Full screen (Esc to leave)" }, "⛶ Full screen"),
            h("span", { class: "sep" }),
            h("form", { class: "search", onsubmit: (e) => { e.preventDefault(); search(e.target.q.value); } },
              h("input", { name: "q", type: "search", maxlength: 100, placeholder: "Search PDF text", "aria-label": "Search PDF text" }),
              h("button", { class: "btn small" }, "Search"))),
          h("p", { id: "rv-search-info", class: "note", hidden: true }),
          h("p", { id: "rv-locmsg", class: "locmsg", role: "status", hidden: true }),
          h("div", { class: "pdf-body" },
            h("nav", { id: "rv-thumbs", class: "thumbs", "aria-label": "Page thumbnails" }),
            h("div", { class: "page-scroll" },
              h("div", { id: "rv-page", class: "page-wrap", onclick: pageClick },
                h("span", { id: "rv-page-badge", class: "page-badge" }),
                h("img", { id: "rv-img", alt: "" }),
                h("div", { id: "rv-overlay", class: "overlay" }))))),
        h("section", { class: "card el-panel", "aria-label": "Extracted results" },
          h("section", { id: "rv-pagedetails", class: "page-details", "aria-label": "Page classification details" }),
          h("section", { id: "rv-verify", class: "rv-verify", "aria-label": "Human verification" }),
          h("div", { class: "toolbar" },
            h("label", {}, h("input", { type: "checkbox", id: "rv-only-page", onchange: (e) => {
              st.pageMode = e.target.checked; st.filterPage = e.target.checked ? st.page : null; renderElements(); } }),
              " Only current page"),
            h("select", { id: "rv-filter", "aria-label": "Filter", onchange: renderElements },
              h("option", { value: "" }, "All elements"),
              h("option", { value: "needs_review" }, "Needs review"),
              h("option", { value: "STRUCTURED" }, "Structured"),
              h("option", { value: "UNSTRUCTURED" }, "Unstructured"),
              h("option", { value: "HEADING" }, "Headings"),
              h("option", { value: "TABLE" }, "Tables"),
              h("option", { value: "KEY_VALUE" }, "Key-value"))),
          h("p", { id: "rv-el-count", class: "note" }),
          h("div", { id: "rv-elements", class: "el-list" }))));
  }

  // ---------------- PDF side ----------------
  function pageInfo(n) { return st.info.pages[n - 1]; }

  function gotoPage(n) {
    n = clampPage(n, st.info);
    const changed = st.page !== n;
    st.page = n;
    if (st.fit) st.zoom = fitZoom(st.fit, n);
    const z = st.zoom;
    el("#rv-pageind").textContent = `Page ${n} of ${st.info.page_count}`;
    el("#rv-page-badge").textContent = `Page ${n}`;
    // keep the URL on the current page (reload / back return here)
    const href = reviewHref(st.id, n, st.pageMode ? "page" : null);
    if (location.hash !== href) history.replaceState(null, "", href);
    document.dispatchEvent(new CustomEvent("review:page", { detail: { id: st.id, page: n } }));
    if (changed) { el(".page-scroll").scrollTo(0, 0); el("#rv-locmsg").hidden = true; }
    renderPageDetails();
    el("#rv-goto").value = n;
    el("#rv-zoom").textContent = `${Math.round(z * 100)}%`;
    el("#rv-zoom-out").disabled = z <= MIN_ZOOM;
    el("#rv-zoom-in").disabled = z >= MAX_ZOOM;
    el("#rv-fit-width").classList.toggle("on", st.fit === "width");
    el("#rv-fit-page").classList.toggle("on", st.fit === "page");
    el("#rv-prev").disabled = n <= 1;
    el("#rv-next").disabled = n >= st.info.page_count;
    const img = el("#rv-img");
    const pi = pageInfo(n);
    img.style.width = `${pi.width * z}px`;
    img.style.height = `${pi.height * z}px`;  // reserve the space before the image arrives (no layout jump)
    img.alt = `Page ${n} of ${st.info.page_count}`;
    img.src = `/api/documents/${st.id}/pages/${n}/image?zoom=${z * (window.devicePixelRatio || 1)}`;
    document.querySelectorAll("#rv-thumbs .thumb").forEach((t) => t.classList.toggle("active", +t.dataset.page === n));
    el(`#rv-thumbs .thumb[data-page="${n}"]`)?.scrollIntoView({ block: "nearest" });
    if (el("#rv-only-page").checked && st.filterPage !== n) { st.filterPage = n; renderElements(); }
    drawOverlay();
    markPageElements();
  }

  function zoom(d) {  // step to the next preset above / below the current zoom (which may come from a fit)
    const z = st.zoom;
    const next = d > 0 ? ZOOMS.find((v) => v > z + 1e-6) ?? MAX_ZOOM : [...ZOOMS].reverse().find((v) => v < z - 1e-6) ?? MIN_ZOOM;
    st.fit = null;
    st.zoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, next));
    gotoPage(st.page);
  }

  // Zoom that fits the displayed page (rotation and crop already applied in its width/height) into the scroll area.
  function fitZoom(mode, n) {
    const box = el(".page-scroll");
    const pi = pageInfo(n);
    const availW = box.clientWidth - 24 - 2, availH = box.clientHeight - 24 - 2;  // padding + shadow
    const z = mode === "width" ? availW / pi.width : Math.min(availW / pi.width, availH / pi.height);
    return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, Math.floor(z * 1000) / 1000));
  }

  function fit(mode) { st.fit = mode; gotoPage(st.page); }

  // Full screen: the browser Fullscreen API where allowed; otherwise (refused, e.g. inside an embedded browser
  // frame) the PDF panel is expanded to fill the window. Esc or the same button restores it.
  function toggleFullscreen() {
    const panel = el(".pdf-panel");
    if (document.fullscreenElement) { document.exitFullscreen(); return; }
    if (panel.classList.contains("maximized")) { setMaximized(false); return; }
    if (!panel.requestFullscreen) { setMaximized(true); return; }
    panel.requestFullscreen().catch(() => setMaximized(true));
  }

  function setMaximized(on) {
    el(".pdf-panel")?.classList.toggle("maximized", on);
    refit();
  }

  function refit() {  // window resized or full screen toggled
    if (!st || !el("#view-review .review")) return;
    const full = !!document.fullscreenElement || el(".pdf-panel").classList.contains("maximized");
    el("#rv-fullscreen").textContent = full ? "Exit full screen" : "⛶ Full screen";
    if (st.fit) gotoPage(st.page);
    fitToggles();
  }

  // Text of the "OCR confidence" row. Presentation only: DIGITAL pages are read from the PDF text layer and
  // are never OCR'd; MIXED pages OCR their image regions only; SCANNED pages are OCR'd in full.
  // The number is Tesseract's own per-word estimate, not measured accuracy.
  function ocrConfidenceText(pageType, q) {
    const words = (n) => `${n} word${n === 1 ? "" : "s"}`;
    const mean = (q && typeof q.mean_word_confidence === "number") ? `${q.mean_word_confidence.toFixed(1)} / 100` : null;
    const unreliable = q?.unreliable_page ? " · unreliable page" : "";
    if (pageType === "DIGITAL") return "Not applicable (text read from PDF text layer)";
    if (pageType === "MIXED") {
      if (!q) return "Image regions only (no OCR words recorded)";
      return `Image regions only (${words(q.words)})` +
        (mean ? ` · mean ${mean} (Tesseract estimate, not accuracy)` : "") + unreliable;
    }
    if (pageType === "SCANNED") {
      if (!q || !mean) return "not available (no OCR result recorded for this page)";
      return `${mean} over ${words(q.words)} (Tesseract estimate, not accuracy)` + unreliable;
    }
    return q && mean ? `${mean} over ${words(q.words)} (Tesseract estimate, not accuracy)` + unreliable
      : "not available (no OCR on this page)";
  }

  function renderPageDetails() {
    const pi = pageInfo(st.page), d = pi.detection, q = pi.ocr_quality;
    const TYPE_CLASS = { DIGITAL: "ok", SCANNED: "", MIXED: "warn", UNKNOWN: "bad" };
    const row = (k, v) => [h("dt", {}, k), h("dd", {}, v ?? "—")];
    const pct1 = (v) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "—");
    const geometry = [pi.rotation ? `rotated ${pi.rotation}°` : null, pi.cropped ? "cropped" : null].filter(Boolean).join(", ");
    el("#rv-pagedetails").replaceChildren(
      h("details", { open: true },
        h("summary", {}, h("strong", {}, `Page ${st.page} of ${st.info.page_count}`), " ",
          d ? pill(d.page_type, TYPE_CLASS[d.page_type]) : pill("not classified", "muted")),
        d ? h("dl", { class: "kv" },
          ...row("Page type", d.page_type),
          ...row("Page-type confidence", typeof d.confidence === "number" ? d.confidence.toFixed(2) : null),
          ...row("Visible characters", d.visible_text_chars != null ? String(d.visible_text_chars) : null),
          ...row("Image coverage", pct1(d.image_area_ratio)),
          ...row("OCR confidence", ocrConfidenceText(d.page_type, q)),
          ...row("Extracted elements", pi.element_count != null ? String(pi.element_count) : "extraction output not available"),
          ...(geometry ? row("Page geometry", geometry) : []),
          ...row("Reasons", d.reasons.length ? h("ul", { class: "plain" }, ...d.reasons.map((r) => h("li", {}, r))) : "—"))
          : h("p", { class: "note" }, "No page classification recorded for this page."),
        q ? h("p", { class: "kpi-note" }, "OCR confidence is Tesseract's own estimate, not accuracy.") : null));
  }

  function renderThumbs() {
    el("#rv-thumbs").replaceChildren(...st.info.pages.map((p) =>
      h("button", { class: "thumb", "data-page": p.page_number, onclick: () => gotoPage(p.page_number),
                    "aria-label": `Page ${p.page_number}` },
        // aspect-ratio reserves the real height, so only thumbnails near the visible area are requested
        h("img", { loading: "lazy", alt: "", style: `aspect-ratio: ${p.width} / ${p.height}`,
                   src: `/api/documents/${st.id}/pages/${p.page_number}/thumbnail` }),
        h("span", {}, String(p.page_number)))));
  }

  function boxDiv(box, cls, title) {
    const z = st.zoom;
    const [x0, y0, x1, y1] = box;
    const d = h("div", { class: `box ${cls}`, title: title || "" });
    Object.assign(d.style, { left: `${x0 * z}px`, top: `${y0 * z}px`, width: `${(x1 - x0) * z}px`, height: `${(y1 - y0) * z}px` });
    return d;
  }

  function drawOverlay() {
    const ov = el("#rv-overlay");
    const items = [];
    for (const e of st.elements) {
      if (e.page_number !== st.page || !e.box) continue;
      const b = boxDiv(e.box, `el ${e.element_id === st.selected ? "selected" : ""} ${st.rw?.blind ? "" : e.review_status}`, e.element_id);
      b.dataset.id = e.element_id;
      items.push(b);
    }
    for (const hit of st.hits) if (hit.page_number === st.page) items.push(boxDiv(hit.box, "hit"));
    ov.replaceChildren(...items);
  }

  function pageClick(ev) {
    const target = ev.target.closest(".box.el");
    if (target) { select(target.dataset.id, false); return; }
    // Click on the page itself: show this page's elements.
    el("#rv-only-page").checked = true;
    st.filterPage = st.page;
    renderElements();
  }

  async function search(q) {
    const info = el("#rv-search-info");
    q = (q || "").trim();
    if (!q) { st.hits = []; info.hidden = true; drawOverlay(); return; }
    try {
      const r = await api(`/api/documents/${st.id}/search?q=${encodeURIComponent(q)}`);
      st.hits = r.hits;
      const pages = [...new Set(r.hits.map((x) => x.page_number))];
      info.hidden = false;
      info.replaceChildren(r.hits.length
        ? `${r.hits.length}${r.truncated ? "+" : ""} match(es) on ${pages.length} page(s): `
        : "No matches in the PDF text layer. ", ...pages.slice(0, 40).map((p) =>
          h("button", { class: "linkish", onclick: () => gotoPage(p) }, `p.${p}`)),
        h("span", { class: "muted" }, ` (${r.scope})`));
      if (pages.length) gotoPage(pages[0]);
    } catch (e) { info.hidden = false; info.textContent = e.message; }
  }

  // ---------------- elements side ----------------
  function matches(e, f) {
    if (!f) return true;
    if (f === "needs_review") return e.review_status === "needs_review";
    if (f === "STRUCTURED" || f === "UNSTRUCTURED") return e.category === f;
    return e.element_type === f;
  }

  // Long element text: the card shows about 8 lines (styles.css .el-text max-height 12em) until expanded.
  // needsToggle is a cheap first pass; fitToggles() then hides the control where the text fits anyway.
  const TOGGLE_MIN_CHARS = 120, TOGGLE_MIN_LINES = 7;
  function needsToggle(text) {
    if (typeof text !== "string") return false;
    return text.length > TOGGLE_MIN_CHARS || text.split("\n").length >= TOGGLE_MIN_LINES;
  }

  function setExpanded(id, text, more, on) {
    text.classList.toggle("expanded", on);
    if (more) { more.textContent = on ? "Show less" : "Show more"; more.setAttribute("aria-expanded", String(on)); }
    if (st?.expanded) { if (on) st.expanded.add(id); else st.expanded.delete(id); }
  }

  // Hide the toggle where the whole text already fits in the clamp (depends on the panel width).
  function fitToggles() {
    const items = [...document.querySelectorAll("#rv-elements .el-more")].map((b) => {
      const t = document.getElementById(b.getAttribute("aria-controls"));
      const clampPx = t ? parseFloat(getComputedStyle(t).fontSize) * 12 : 0;
      return [b, !t || t.scrollHeight > clampPx + 1];  // read every size first, then write
    });
    for (const [b, needed] of items) b.hidden = !needed;
  }

  function elementCard(e) {
    const conf = (v) => (typeof v === "number" ? v.toFixed(2) : "—");
    const blind = !!st?.rw?.blind;  // screen-level blind review: the prediction is not shown on this screen
    const body = [];
    if (e.table_rows?.length) {
      body.push(h("div", { class: "table-wrap" }, h("table", {}, h("tbody", {},
        ...e.table_rows.slice(0, 50).map((r) => h("tr", {}, ...r.map((c) => h("td", {}, c ?? "")))))),
        e.table_rows.length > 50 ? h("p", { class: "note" }, `${e.table_rows.length - 50} more rows in the downloads`) : null));
    } else if (e.key_values?.length) {
      body.push(h("dl", { class: "kv" }, ...e.key_values.flatMap((kv) => [h("dt", {}, kv.key ?? ""), h("dd", {}, kv.value ?? "")])));
    } else if (e.element_type === "HEADING") {
      body.push(h("strong", { class: "el-text" }, e.text));
    } else {
      // The full text is always in the card; long text is clamped until expanded (Show more, or selecting it).
      const expanded = !!st?.expanded?.has(e.element_id);
      const text = h("p", { class: `el-text${expanded ? " expanded" : ""}`, id: `rv-text-${e.element_id}` }, e.text);
      body.push(text);
      if (needsToggle(e.text)) {
        const more = h("button", { type: "button", class: "linkish el-more", "aria-controls": text.id,
          "aria-expanded": String(expanded),
          onclick: () => setExpanded(e.element_id, text, more, !text.classList.contains("expanded")) },
        expanded ? "Show less" : "Show more");
        body.push(more);
      }
    }
    return h("article", {
      class: `el-card ${e.review_status} ${e.element_id === st?.selected ? "selected" : ""}`,
      "data-id": e.element_id, tabindex: 0,
      onclick: (ev) => { if (!ev.target.closest("button")) select(e.element_id, true); },
      onkeydown: (ev) => { if (ev.key === "Enter" && !ev.target.closest("button")) select(e.element_id, true); },
    },
      h("header", {},
        ...(blind ? [pill("prediction hidden (screen-level blind review)", "muted")] : [
          h("span", { class: "tag" }, e.element_type),
          e.semantic_label
            ? h("span", { class: "tag", title: `Semantic label: ${e.semantic_reason ?? ""}` }, e.semantic_label)
            : pill("label not recorded", "muted"),
          e.category ? pill(e.category, e.category === "STRUCTURED" ? "" : "muted") : null,
          pill(e.review_status === "needs_review" ? "needs review" : "ok", e.review_status === "needs_review" ? "warn" : "ok")]),
        h("button", { class: "linkish", title: "Open this page in the PDF", onclick: () => gotoPage(e.page_number) },
          `p.${e.page_number}`)),
      ...body,
      h("footer", { class: "mono" },
        `${e.element_id} · ${e.extraction_source}` +
        `${e.extraction_confidence != null ? ` (OCR ${conf(e.extraction_confidence)})` : ""}` +
        (blind ? "" : ` · class. ${e.classification_method ?? "—"} ${conf(e.classification_confidence)}` +
          (e.flags.length ? ` · ${e.flags.join(", ")}` : "")) +
        (e.box ? "" : ` · Location not available (${e.box_reason})`),
        !blind && e.review_reasons.length ? h("div", { class: "warn-text" }, `review: ${e.review_reasons.join(", ")}`) : null),
      st?.rw ? RealWorld.cardControls(e, st.rw) : null);
  }

  function renderElements() {
    const fsel = el("#rv-filter");  // the filter uses predicted types/categories: disabled in blind review
    if (fsel) { fsel.disabled = !!st.rw?.blind; if (st.rw?.blind) fsel.value = ""; }
    const f = el("#rv-filter")?.value || "";
    const list = st.elements.filter((e) => (st.filterPage == null || e.page_number === st.filterPage) && matches(e, f));
    const shown = list.slice(0, 1500);
    el("#rv-el-count").textContent = st.elementsUnavailable
      ? `Extracted elements not available: ${st.elementsUnavailable}`
      : (list.length || !st.filterPage ? `${list.length} element(s)${st.filterPage ? ` on page ${st.filterPage}` : ""}`
        : `No extracted elements on page ${st.filterPage}`) +
        (list.length > shown.length ? ` · first ${shown.length} shown, filter by page to see the rest` : "");
    el("#rv-elements").replaceChildren(...shown.map(elementCard));
    fitToggles();
    markPageElements();
  }

  function markPageElements() {
    document.querySelectorAll("#rv-elements .el-card").forEach((c) => {
      const e = st.byId.get(c.dataset.id);
      c.classList.toggle("on-page", e?.page_number === st.page);
    });
  }

  function select(id, navigate) {
    const e = st.byId.get(id);
    if (!e) return;
    st.selected = id;
    if (navigate && e.page_number !== st.page) gotoPage(e.page_number);
    else drawOverlay();
    document.querySelectorAll("#rv-elements .el-card").forEach((c) => c.classList.toggle("selected", c.dataset.id === id));
    const card = el(`#rv-elements .el-card[data-id="${CSS.escape(id)}"]`);
    if (!card && st.filterPage != null && st.filterPage !== e.page_number) { st.filterPage = e.page_number; renderElements(); }
    const shownCard = card || el(`#rv-elements .el-card[data-id="${CSS.escape(id)}"]`);
    const text = shownCard?.querySelector("p.el-text");  // the selected element's full text is shown
    if (text) setExpanded(id, text, shownCard.querySelector(".el-more"), true);
    shownCard?.scrollIntoView({ block: "nearest" });
    const sel = el("#rv-overlay .box.selected");
    sel?.scrollIntoView({ block: "center", inline: "nearest" });
    const msg = el("#rv-locmsg");  // never approximate: say so when there is no verified location
    msg.hidden = !!e.box;
    if (!e.box) msg.textContent = `Location not available for ${e.element_id}: ${e.box_reason}`;
  }

  window.addEventListener("resize", refit);
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && el(".pdf-panel.maximized")) setMaximized(false);
  });
  document.addEventListener("fullscreenchange", refit);

  // _ui: pure presentation helpers, exposed for the frontend tests only.
  return { show, reset, _state: () => st, _ui: { ocrConfidenceText, needsToggle, elementCard } };
})();
