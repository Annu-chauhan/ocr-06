# Hybrid PDF Document Intelligence Pipeline (local)

Processes digital, scanned and mixed PDFs **page by page**. It extracts text, tables and key-value fields,
classifies content as structured or unstructured (rules first, a local LLM only for ambiguous content,
with Redis caching), validates the results, and writes JSON / CSV / Excel / Markdown / TXT outputs.
Failed and low-confidence items go to a review folder. Nothing is silently dropped.

Everything runs locally. There are no cloud services.

## Architecture

```
data/input/*.pdf
   │
   ▼
ingestion      validate (ext, header, open, encryption, pages) · SHA-256 doc ID · status registry
   │
   ▼
detection      per page: DIGITAL | SCANNED | MIXED | UNKNOWN (text/image coverage, invisible text, vectors;
               decorative full-page backgrounds such as slide templates are excluded from image coverage)
   │
   ├─ DIGITAL ──► PyMuPDF text blocks (+font, bbox) + pdfplumber tables
   ├─ SCANNED ──► render (PyMuPDF) → thin-rule detection → Tesseract → blocks + grid tables (quality-gated)
   ├─ MIXED ────► digital extraction + OCR of merged content-image regions (de-duplicated)
   └─ UNKNOWN ──► digital, OCR fallback if no text
   │
   ▼
normalized extraction   Element{element_id, page, type, content, source, coordinates, confidence}
   │
   ▼
layout         HEADING · PARAGRAPH · LIST · KEY_VALUE · TABLE · HEADER · FOOTER · IMAGE
               + figures/charts, column-aware reading order, text tables (no ruling lines)
               + semantic labels (separate pass; never changes type, ID or coordinates): TITLE, PAGE_TITLE,
                 HEADING_1–3, AUTHOR, AFFILIATION, EMAIL, ABSTRACT, CAPTION, EQUATION, PAGE_NUMBER,
                 FIGURE_TEXT, FOOTNOTE, METADATA, SIGNATURE, STAMP
   │
   ▼
classification rules ──clear──────────────────────────────┐
                 └─AMBIGUOUS→ SHA-256 key → Redis ─hit────┤
                                     └─miss→ Ollama → validate → cache
   │                                                       │
   ▼                                                       ▼
STRUCTURED → tables/records/key-values      UNSTRUCTURED → cleaned sections
   → JSON · CSV · XLSX                         → Markdown · TXT · JSON
   │
   ▼
validation  (Pydantic schemas, numbers, dates, missing, duplicates, encoding, page refs,
             completeness, element preservation) ──► review/ for errors and low confidence
```

| Module | Responsibility |
|---|---|
| `src/config` | Typed settings from `.env` / environment (`PDFI_*`) |
| `src/models` | Pydantic contracts passed between stages |
| `src/ingestion` | Validation, hashing, document IDs, status registry, failure records |
| `src/detection` | Page-level type detection with confidence and reasons |
| `src/parsing` | Digital parser, OCR parser, ruled-table reconstruction, page routing |
| `src/layout` | Element typing, figures, reading order and columns, semantic labels |
| `src/classification` | Rule classifier, versioned prompt, Ollama backend, orchestration service |
| `src/cache` | Redis cache-aside for validated LLM results |
| `src/extraction` | Structured/unstructured extraction and output writers |
| `src/validation` | Structured, text and preservation validation; review routing |
| `src/monitoring` | Logging, stage timings, classification/cache metrics |
| `src/pipeline` | Orchestrator that wires the stages together |
| `src/evaluation` | Synthetic benchmarks (evaluation, OCR, semantic), verified-reference scoring, real-world evaluation, Quality dashboard data |

## Installation (Windows)

1. **Python 3.12 virtual environment** (already present as `.venv`):
   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   > Windows **Smart App Control** blocks some recent native wheels. `requirements.txt` pins builds that
   > load on this machine (`pymupdf==1.24.14`, `pandas==2.2.3`, `numpy==2.1.3`). See Troubleshooting.
2. **Tesseract OCR**: `winget install --id UB-Mannheim.TesseractOCR -e`. Auto-detected in `C:\Program Files\Tesseract-OCR`.
3. **Redis**, in Docker:
   ```powershell
   docker run -d --name pdf-intel-redis -p 6379:6379 --restart unless-stopped redis:7-alpine
   ```
4. **Ollama** model:
   ```powershell
   ollama pull qwen2.5:3b
   ```
5. Copy `.env.example` to `.env` and adjust it.

## Configuration

All settings use the `PDFI_` prefix. **`.env.example` documents every supported setting** (a test fails if one is
missing). Precedence: real environment variables > `.env` > defaults in `src/config/settings.py`, the single source
of defaults. Detection, layout, parsing and validation thresholds are named, documented module constants (not yet
settings). The most important settings:

| Variable | Default | Meaning |
|---|---|---|
| `PDFI_LLM_MODEL` | *(empty)* | Ollama model. Empty disables the LLM, and ambiguous elements go to review |
| `PDFI_LLM_CONFIDENCE_THRESHOLD` | 0.7 | LLM results below this are flagged for review |
| `PDFI_RULE_CONFIDENCE_THRESHOLD` | 0.75 | Rule results below this become AMBIGUOUS |
| `PDFI_LLM_TIMEOUT_SECONDS` / `PDFI_LLM_MAX_RETRIES` | 60 / 2 | LLM timeout and retry limits |
| `PDFI_REDIS_URL` / `PDFI_CACHE_TTL_SECONDS` | `redis://127.0.0.1:6379/0` / 7 days | Cache location and TTL |
| `PDFI_REDIS_SOCKET_TIMEOUT_SECONDS` / `PDFI_REDIS_CONNECT_TIMEOUT_SECONDS` | 1.0 / 1.0 | One PING per document decides whether the cache is used. A *read* timeout is retried once; a *connection* failure (refused or connect timeout) is never retried. Any failure disables the cache for the rest of that document |
| `PDFI_LLM_CONCURRENCY` | 1 | Max LLM calls in flight per document (1–8). 1 = sequential. Never raised automatically; measure before changing (a local CPU model gains little) |
| `PDFI_CLASSIFICATION_PROGRESS_LOG_SECONDS` / `..._CALLBACK_SECONDS` | 15 / 1 | How often classification progress (counts and ETA) is logged / pushed to the job status |
| `PDFI_REDIS_OUTAGE_COOLDOWN_SECONDS` | 30 | Outside a per-document session, how long a Redis failure bypasses the cache |
| `PDFI_REDIS_DOCUMENT_RETRY_SECONDS` / `..._MAX_SECONDS` | 0 / 600 | Within a document. 0 = a Redis failure turns the cache off for the rest of the document. Above 0 = pause the cache that long, then re-check with one PING; each failed re-check doubles the pause, up to the max |
| `PDFI_OLLAMA_HEALTH_TIMEOUT_SECONDS` / `PDFI_OLLAMA_TAGS_TIMEOUT_SECONDS` | 3 / 5 | Ollama version check / model-list lookup timeouts |
| `PDFI_LLM_RETRY_BACKOFF_SECONDS` / `..._MAX_SECONDS` | 0.5 / 2 | Wait between LLM retries: min(max, back-off × attempt) |
| `PDFI_OCR_RETRY_BACKOFF_SECONDS` / `PDFI_OUTPUT_WRITE_RETRY_DELAY_SECONDS` | 0.2 / 0.5 | Wait between OCR / file-write retries (× attempt) |
| `PDFI_OCR_GRID_MIN_OCCUPANCY` | 0.5 | A ruled OCR grid becomes a table only if at least this share of cells has text (and OCR confidence ≥ `PDFI_OCR_MIN_CONFIDENCE`); otherwise its text is kept as paragraphs |
| `PDFI_TENANT_ID` | `default` | Cache scope (part of the key) |
| `PDFI_OCR_DPI` / `PDFI_OCR_MIN_CONFIDENCE` | 300 / 60 | OCR resolution and low-confidence threshold |
| `PDFI_OCR_UNRELIABLE_ELEMENT_CONFIDENCE` | 0.5 | OCR elements below this confidence (0–1) are *unreliable*: kept, never headings, always reviewed, listed separately |
| `PDFI_OCR_UNRELIABLE_PAGE_CONFIDENCE` | 50 | Pages whose word-weighted mean OCR confidence (0–100) is below this get the warning "possible handwriting or illegible scan" |
| `PDFI_OCR_UNRELIABLE_SKIP_LLM` | true | Unreliable OCR elements are not sent to the cache/LLM (they go to review) |
| `PDFI_OCR_PSM` / `PDFI_OCR_OEM` / `PDFI_OCR_EXTRA_CONFIG` | 3 / *(empty)* / *(empty)* | Tesseract options; the defaults give exactly the original `--psm 3` |
| `PDFI_OCR_ADAPTIVE_DPI` / `PDFI_OCR_MIN_DPI` / `PDFI_OCR_MAX_DPI` | false / 150 / 400 | Render at the embedded image's own resolution, clamped to [min, max] |
| `PDFI_OCR_REMOVE_RULE_LINES`, `PDFI_OCR_DENOISE` (+`_KERNEL` 3), `PDFI_OCR_DESKEW` (+`_MAX_ANGLE` 5, `_STEP` 0.25), `PDFI_OCR_ADAPTIVE_THRESHOLD` (+`_WINDOW` 41, `_K` 0.2) | all false | Experimental preprocessing, applied in that order after table-grid detection. Measure with `ocr-benchmark` before enabling |
| `PDFI_TESSERACT_CMD` | auto | Path to `tesseract.exe` if it isn't auto-detected |
| `PDFI_LLM_TEMPERATURE` / `PDFI_LLM_SEED` | 0.0 / 7 | Sampling. The defaults reproduce the original request exactly |
| `PDFI_LLM_TOP_P` / `PDFI_LLM_TOP_K` / `PDFI_LLM_REPEAT_PENALTY` | *(empty)* | Empty = not sent (Ollama's own default applies) |
| `PDFI_LLM_MAX_OUTPUT_TOKENS` / `PDFI_LLM_CONTEXT_WINDOW` | *(empty)* | Ollama `num_predict` / `num_ctx`. With a context window set, element text is also cut so prompt + text + output fit (tokens estimated as characters ÷ `PDFI_LLM_CHARS_PER_TOKEN`, default 2) |
| `PDFI_LLM_RETRY_ON_INVALID_RESPONSE` | true | Retry a non-JSON/schema-violating answer (with deterministic sampling it usually repeats) |
| `PDFI_LLM_MAX_CALLS_PER_DOCUMENT` | 0 | LLM call cap per document; 0 = unlimited. Beyond it, ambiguous elements go to review |

The cache key is the SHA-256 of normalized content, classification context (element type), prompt version,
model ID (name plus Ollama digest), an inference fingerprint and tenant. Changing the prompt, the model or any
output-affecting inference setting (sampling, output/context limits, input truncation) therefore invalidates old
entries. Timeouts and retries are not part of the key. For the default inference settings the fingerprint is empty,
so keys written before it existed still match.

**LLM inference** is configured only in `Settings` and mapped to Ollama options in
`src/classification/inference.py`; `src/classification/llm.py` is the single client (`make_backend` /
`create_llm_backend`). Answers wrapped in a code fence or surrounded by text are accepted if they contain one valid
JSON object; anything else is `llm_invalid_response`. Timeouts, connection failures and HTTP 408/429/5xx are retried;
other HTTP 4xx (`llm_rejected`) are not. There is no automatic fallback to any other (paid) provider.

**Repeated elements:** ambiguous elements with the same key in one document are classified once, and the result is
reused for every repeat. This works with or without Redis. Repeats keep their own position and element ID, and their
`reason` says `in-document duplicate of <element_id>`. Same text with a different element type is a different key.
The count is `duplicates_skipped` in the metrics.

**Cache metrics:** `cache_errors` / `cache_write_errors` count Redis operations that were attempted and failed.
Operations not attempted because the cache was unavailable (off for the document, paused or cooling down) are
`cache_bypassed` / `cache_write_skipped`; `cache_recoveries` counts in-document re-checks that found Redis back.

**Headings, figure text and tables of contents** (`src/layout/analyzer.py`):
- Text OCR'd from an image region on a MIXED page (figures, screenshots, slide images) is tagged `image_text`
  and never becomes a heading; a line that would have been one keeps `heading_suppressed` and is classified
  UNSTRUCTURED without the LLM. Its text, ID and coordinates are kept, and Markdown marks it `· image text`.
  Digital text and fully scanned pages keep the normal heading rules. **Limitation:** a genuine heading drawn
  inside an image (e.g. a slide title that is part of a picture) stays a paragraph.
- An all-caps line is a heading only if letters are at least half of its non-space characters and it has at
  least 2 words, so `4.1 CUDA……96` or `(C). 9000` no longer qualify.
- Table-of-contents entries (title, leader of dots/ellipsis/middle dots/underscores/dashes, page number or roman
  numeral, optionally preceded by a label line like `4.1`) are detected before heading and key-value checks. They
  need page-level evidence (at least 3 entries on the page), plausible page references and non-decreasing
  numbers. They are classified UNSTRUCTURED without the LLM, never become headings, key-value pairs or structured
  records, and are grouped in Markdown under the document's own "Contents" heading or a dedicated
  "Table of Contents" section. Parsed `label`, `title` and `page_ref` are kept with the original line.

**Invalid cache entries** (stored values that fail schema validation) are never deleted or overwritten: the lookup
returns `INVALID`, a warning names the key, `cache_invalid` is incremented, the element is classified normally (LLM,
or review if the LLM fails) without writing to that key, and its `reason` says `cache entry invalid: ignored and left unchanged`.

## Upload UI (recommended)

```powershell
docker start pdf-intel-redis            # if not running
.venv\Scripts\python.exe -m src.main serve
# open http://127.0.0.1:8010
```

1. Drop any PDF into the upload box (or browse). Only `.pdf` files up to `PDFI_MAX_FILE_SIZE_MB` are accepted.
2. The file is checked as it uploads: extension, size (enforced while streaming), `%PDF-` header, whether it opens,
   encryption, and page count. These are the same checks the pipeline runs, and failures are recorded in `output/failed/`.
3. The stage tracker shows the real pipeline stages as they run, polled every second: ingestion → detection →
   parsing → layout → classification → extraction → validation → output.
4. The results tabs show only values read from the pipeline's own output files:
   **Overview** (page types, measured LLM calls / cache hits / hit rate, validation counts, stage timings) ·
   **Pages** (type, confidence, signals, reasons) · **Structured** (tables, key-value fields) · **Text** (sections
   with page references) · **Classification** (every element: category, rule/llm/cache/fallback, confidence, reason) ·
   **Review** · **Downloads** (JSON, CSV, Excel, Markdown, TXT, text JSON, review JSON, normalized JSON, each when produced).
5. Uploading the exact same file again shows the existing results. Tick **Reprocess** to run it again; previous
   outputs are moved to `output/superseded/`.

The server binds to `127.0.0.1` only. Jobs run in a background worker (`PDFI_API_WORKERS`, default 1, because OCR and
the local LLM are CPU-bound). Job status lives in memory, while document results persist on disk and survive restarts.

### Side-by-side review, KPI dashboard, privacy & security

The top bar switches between **Documents**, **KPI dashboard** (`#/dashboard`), **Model Evaluation &
Benchmarking** (`#/evaluation`), **Quality dashboard** (`#/quality`) and **Privacy & security** (`#/privacy`). The **Side-by-side review** button on a processed document opens `#/review/<document_id>`.

- **Review:** the original PDF on the left, rendered page by page by the server (prev/next, "Page n of N", go-to,
  zoom, lazy thumbnails, text-layer search with hit boxes). The extracted elements are on the right, each with
  type, category, classification method and confidence, extraction source and OCR confidence, source page,
  element ID and review status (filters: needs review, category, type, current page). Clicking an element opens
  its page and highlights it. Clicking a page number opens that page. Clicking the page shows only that page's
  elements. Boxes are drawn only where the coordinate mapping is verified by tests (`tests/test_review_api.py`):
  PyMuPDF text on any rotation/crop, OCR on unrotated pages, pdfplumber tables on unrotated and uncropped pages.
  Otherwise the element shows `location: <reason>`, and no box is invented.
- **KPI dashboard** (operational only, no accuracy): OCR confidence (Tesseract's own word-weighted estimate,
  labelled as such), total pages processed, successfully extracted elements, elements requiring review,
  processing time (sum of stage times) and **processing success rate** = succeeded (completed +
  completed_with_review) ÷ finished (succeeded + failed); interrupted and queued documents are not counted. Each
  card has a "How it's calculated" note, and missing data is shown as N/A.
- **Model Evaluation & Benchmarking** (`#/evaluation`): accuracy is measured only against a **verified**
  benchmark reference, never from OCR confidence (shown for context only). KPI cards for overall, text, table,
  key-value and classification accuracy; benchmark document count, evaluated items, correct/incorrect counts;
  methodology; a breakdown by extraction type; run history with comparison between pipeline versions; and
  page-level errors linked to the page in the viewer. With no verified reference it shows "No verified
  benchmark available".
  - **Reference lifecycle** (`data/ground_truth/<document_id>.json`, `PDFI_GROUND_TRUTH_DIR`): create an empty
    reference, import JSON, or start from the extraction output (every prefilled item is marked
    `prefilled_from_extraction` and must be confirmed individually). Everything is saved as a **draft**.
    **Verify** (with a free-text reviewer name) is the only way to make it verified; it records `verified_by`,
    `verified_at` and a SHA-256 of the content. An imported file claiming `"verified": true` is still a draft,
    and any later edit turns the reference back into a draft. Corrected output is therefore never auto-verified.
  - Format: `"pages": {"1": "expected text"}`, `"tables": [{"page_number": 2, "rows": [[...]]}]`,
    `"key_values": [{"page_number": 1, "key": "...", "value": "..."}]`,
    `"labels": [{"snippet": "...", "category": "STRUCTURED"}]`.
  - Scoring (`src/evaluation/ground_truth.py`): text = word-level F1 per page; tables = exact cell match against
    the best extracted table on the same page; key-values = normalised key and value on the same page;
    classification = snippet found in an element with that category. Overall = unweighted mean of text, tables
    and key-values; classification is reported separately.
  - Runs are stored, never overwritten, at `data/output/evaluation/benchmarks/<document_id>/<run_id>.json` with
    the pipeline version (`pipeline_version` in `<id>_metrics.json`: app version, prompt version, LLM model and
    a hash of output-affecting settings) and the reference hash. Documents processed before this feature show
    "not recorded" until reprocessed.
- **Privacy & security:** eight system items (processing mode, document storage, Redis, external API usage,
  outbound network activity, retention, audit log, authentication), each tagged *verified*, *configured* or
  *not measured*. Below them is a per-document table: processed locally? content sent to an external API? hosts
  contacted, Redis writes, output files, temporary files. The verification report lists tested controls separately
  from untested ones. **Save verification report** writes it to `data/output/privacy/privacy_report_<UTC>.json`.
  The per-document record is written to `<id>_metrics.json` (`"privacy"`) by every run. Documents processed before
  this feature existed show "no privacy record".
  - **Local vs external:** with `PDFI_OLLAMA_BASE_URL` on a loopback address, inference is local. Any other host
    is reported as **external** (element text, cut to `PDFI_LLM_MAX_INPUT_CHARS`, is sent there). Ollama is the
    only provider in the code, and no paid API is implemented.
  - **Outbound monitor:** `sys.addaudithook` on `socket.connect` / `getaddrinfo` records host and port only. It
    covers this Python process only and sees new connections only (not traffic on pooled connections).
    Tesseract, Ollama, Redis, Docker and the browser are not monitored. The report therefore never claims that
    no data leaves the machine.
  - Redis stores per ambiguous element the category, confidence and LLM reason (≤ 500 characters, which can quote
    element text) under SHA-256 keys. The PDF and element text are not stored there.

**Access control.** Every request's `Host` header must be in `PDFI_API_ALLOWED_HOSTS` (DNS-rebinding
protection). State-changing browser requests from another origin are rejected. API responses are `no-store`. With
`PDFI_API_AUTH_TOKEN` set, every `/api/` endpoint except health and login needs the token, either as
`Authorization: Bearer <token>` or through the UI's sign-in, which sets an HttpOnly, SameSite=Strict cookie. Without
a token, `serve` refuses to listen on a non-loopback address. `logs/audit.log` (`PDFI_AUDIT_LOG_ENABLED`) records
uploads, views, downloads, page renders, searches (hit count only, never the query) and denied requests, with
identifiers only and no document text. Invalid LLM responses and cache entries are logged as type, size and hash,
never their content.

| Setting | Default | Meaning |
|---|---|---|
| `PDFI_API_AUTH_TOKEN` | *(empty)* | Shared access token. Empty means no token, so loopback only |
| `PDFI_API_ALLOWED_HOSTS` | `127.0.0.1,localhost,::1` | Accepted `Host` header names |
| `PDFI_AUDIT_LOG_ENABLED` | `true` | Write `logs/audit.log` |
| `PDFI_GROUND_TRUTH_DIR` | `data/ground_truth` | Benchmark references (draft or verified) for Model Evaluation |

### Real-world evaluation (human-verified)
In the side-by-side review, each element has **Confirm / Correct / Uncertain / Unreviewable** controls. Verdicts are
appended to `data/ground_truth/realworld/<document_id>.jsonl` (one record per action; history is never rewritten).
The Quality dashboard's **REAL-WORLD EVALUATION** section computes accuracy, macro/weighted F1, per-class scores,
a confusion matrix and page-type / document-type breakdowns **only** from these records, separately for documents
with semantic labels and for older documents with layout types only. "Screen-level blind review" hides predictions on
the review screen only (they remain visible elsewhere). The Quality dashboard shows real-document data only; synthetic
benchmark runs stay in `data/output/evaluation/` and in the `/api/quality/dashboard` response but are not displayed.

### HTTP API

| Method & path | Purpose |
|---|---|
| `POST /api/documents` (multipart `file`, optional `reprocess=true`) | Validate and store the upload, queue processing → `202 {job_id, document_id, status_url, document_url}` |
| `GET /api/jobs/{job_id}` | Live job status with per-stage state and seconds, plus `classification_progress` (processed/total elements, rule/ambiguous counts, LLM calls, cache hits, duplicates skipped, failures, ETA) while classification runs |
| `GET /api/documents` | Uploaded documents only (CLI or sample documents are never listed) |
| `GET /api/documents/{document_id}` | Metadata, stage trace, page detection, metrics, validation, classification, structured, text, review, download links |
| `GET /api/documents/{document_id}/download/{fmt}` | `json` · `csv` · `xlsx` · `md` · `txt` · `text-json` · `review` · `normalized` · `report` · `report-txt` |
| `GET /api/health` | Real checks of Tesseract, Ollama (model present) and Redis, plus upload limits |
| `GET /api/documents/{id}/viewer` · `/pages/{n}/image?zoom=` · `/pages/{n}/thumbnail` · `/search?q=` | Review page: page geometry, PNG page renders (zoom 0.25–4, max 5000 px side), thumbnails, text-layer search |
| `GET /api/documents/{id}/elements[?page=n]` | Elements joined with classification and review status, with verified highlight box or `box_reason` |
| `GET /api/kpis` · `GET /api/documents/{id}/kpis` | Portfolio and per-document operational KPIs with formula definitions (no accuracy) |
| `GET /api/evaluation/summary` | Benchmark KPIs from the latest run per verified reference, methodology, per-document status |
| `GET`/`PUT /api/evaluation/documents/{id}/ground-truth` · `POST …/ground-truth/import` · `…/prefill` · `…/verify` | Read, save (draft), import (draft), prefill from extraction, verify a reference |
| `POST /api/evaluation/documents/{id}/evaluate` · `GET …/runs` · `…/runs/{run_id}` · `…/compare?a=&b=` | Run an evaluation (verified reference only), run history, run details, comparison |
| `GET /api/privacy` · `GET /api/documents/{id}/privacy` · `GET`/`POST /api/privacy/report` | Privacy items, per-document privacy, verification report (POST also saves it) |
| `GET /api/quality/dashboard` | Quality dashboard data: real-document processing facts and stored evaluation runs (read-only) |
| `GET /api/realworld/taxonomy` · `…/documents/{id}/annotations` · `…/history` · `POST …/elements/{element_id}/verify` · `POST …/document-type` · `GET /api/realworld/metrics` · `GET`/`POST /api/realworld/runs` · `GET …/runs/{run_id}` | Real-world evaluation: label set, review verdicts and history, metrics, saved snapshots |
| `POST /api/auth/login` · `POST /api/auth/logout` · `GET /api/auth/status` | Token sign-in (cookie), sign-out, whether a token is required |

Errors return `{"error": code, "message": ...}`: 415 for a wrong extension or a non-PDF file, 400 for an empty file,
413 for a file that's too large, 422 for a corrupted, encrypted or page-less PDF, and 404 for an unknown or invalid document ID.

## Deployment (Docker, Vercel)

- **Docker:** `docker compose up -d --build` starts the API and its own Redis. It refuses to start without
  `PDFI_API_AUTH_TOKEN`, listens on `127.0.0.1:8020` (`PDFI_DOCKER_PORT`), reaches Ollama on the host through
  `host.docker.internal` (`PDFI_DOCKER_OLLAMA_URL`) and keeps data, logs and the cache in Docker volumes.
  `.dockerignore` keeps `.env`, documents and outputs out of the image.
- **Vercel:** `index.py` exposes the same app (`create_app()`). `PDFI_API_AUTH_TOKEN` is required, and
  `PDFI_API_ALLOWED_HOSTS` must include the deployment's domain. Data and logs default to `/tmp`, which is temporary:
  uploads and outputs do not persist. Tesseract, Ollama and Redis are not part of the deployment; point
  `PDFI_OLLAMA_BASE_URL` / `PDFI_REDIS_URL` at reachable services and check `GET /api/health` for what is available.

## Command line

```powershell
# Phase 1 only: validate + register PDFs
.venv\Scripts\python.exe -m src.main ingest

# page-level detection report for one file
.venv\Scripts\python.exe -m src.main detect data\input\mixed\mixed_document.pdf

# full pipeline on data/input (or --input <file|dir>)
.venv\Scripts\python.exe -m src.main process
.venv\Scripts\python.exe -m src.main process --force      # reprocess; previous outputs moved to output/superseded/
.venv\Scripts\python.exe -m src.main process --no-llm     # rules only; ambiguous elements go to review
.venv\Scripts\python.exe -m src.main process --no-cache

# evaluation on synthetic ground truth: testing only, isolated under data/output/evaluation/
.venv\Scripts\python.exe -m src.main evaluate

# OCR configuration benchmark: synthetic + degraded PDFs only (no LLM, no Redis); every run writes a new
# data/output/evaluation/ocr_run_<timestamp>/ (corpus/, results.json, summary.json, summary.md)
.venv\Scripts\python.exe -m src.main ocr-benchmark [--configs my_configs.json]

# semantic classification benchmark: synthetic labelled PDFs only (no LLM, no Redis); writes a new
# data/output/evaluation/semantic_run_<timestamp>/
.venv\Scripts\python.exe -m src.main semantic-benchmark [--label baseline]
```

Synthetic sample PDFs (`src/evaluation/synthetic.py`) are used **only** by the automated tests and `evaluate`.
They are never part of the upload workflow.

`process` exits with code 1 if any document failed (for example a corrupted PDF), and 0 otherwise.

### Where to see what happened to a document

- `data/output/reports/DOC_<id>_report.txt` (readable) / `.json` (full): everything the UI shows, plus a stage table.
  Each stage is `completed`, `failed` (with the error) or `not executed` (with the reason). The report is rewritten on
  every run, so it describes the latest attempt.
- `logs/failures.log`: one line per failed document, for example
  `DOC_ab12… (invoice.pdf) FAILED at parsing: RuntimeError: … | completed: ingestion, detection | not executed: layout, classification, extraction, validation, output`
- `data/output/failed/<id>_<ts>.json`: failure record with `stage`, `error`, `completed_stages` and `not_executed_stages`.

## Input / output layout

```
data/uploads/DOC_<id>/<original-name>.pdf   files uploaded through the UI/API (one folder per document ID)
data/input/{digital,scanned,mixed}/   PDFs for CLI batch processing (subfolders are only for your organisation)
data/ground_truth/realworld/DOC_<id>.jsonl   review verdicts (append-only) used by the real-world evaluation
data/output/
  structured/    DOC_<id>.json  .csv (long format: one row per value, with provenance)  .xlsx (summary, key_values, table_N_pP, all_records)
  unstructured/  DOC_<id>.md  .txt  .json (sections with page and element references)
  review/        DOC_<id>_review.json (ambiguous or low-confidence classifications, validation errors, low OCR confidence)
  failed/        <id>_<timestamp>.json (one per failure: stage, code, error)
  metadata/      DOC_<id>.json (status) · _pages.json (detection) · _normalized.json · _classification.json (per element) · _validation.json · _metrics.json · run_<ts>.json
  reports/       DOC_<id>_report.json / .txt: everything the UI shows + which stages completed, failed or were not executed
  superseded/    previous outputs moved aside by --force
  evaluation/    evaluation reports (ocr_run_<ts>/, semantic_run_<ts>/, benchmarks/<id>/<run>.json)
  privacy/       privacy_report_<UTC>.json
logs/pipeline.log    all log output, including one stage-trace summary line per document
logs/failures.log    one line per failed document: failing stage + error, completed stages, stages not executed
```

Document ID = `DOC_` + the first 12 hex characters of the file's SHA-256. The same bytes always give the same ID,
and an already-processed file is reported as `duplicate` and skipped. Element IDs look like `DOC_<id>_P002_E005`
(page 2, element 5 in reading order).

**Unreliable OCR (handwriting, illegible scans).** Tesseract reads printed text only; handwriting comes out as
garbage with low confidence. Every OCR element records `ocr_mean_confidence` (0–100), `ocr_word_count` and
`ocr_unreliable`. An unreliable element (confidence < `PDFI_OCR_UNRELIABLE_ELEMENT_CONFIDENCE`) is:
- kept with its element ID, coordinates and provenance (never discarded);
- never promoted to a heading (`heading_suppressed: unreliable OCR`);
- classified by the rules but not sent to the cache/LLM (`PDFI_OCR_UNRELIABLE_SKIP_LLM`), and always `needs_review`
  (reason `unreliable OCR (confidence 0.31 < 0.50): LLM skipped`; metrics `ocr_unreliable`, `llm_skipped_unreliable_ocr`);
- kept out of the structured records and the normal text sections, and listed verbatim under **Unreliable OCR (needs
  review)** in the Markdown (fenced, so it can never render as headings), TXT, report and dashboard
  (`unreliable_ocr` in the unstructured JSON).

Each OCR page records `ocr_quality` (word-weighted mean confidence, words, unreliable elements). Below
`PDFI_OCR_UNRELIABLE_PAGE_CONFIDENCE` the page gets an `ocr_unreliable_page` warning ("possible handwriting or
illegible scan"), which is a validation warning, a review item and a line in the report's **OCR quality** section.
Reading handwriting needs a handwriting-capable recognizer (deferred, P3).

## Testing

```powershell
.venv\Scripts\python.exe -m pytest -q
```

The 843 tests cover the review API and coordinate mapping, verified by rendering (`tests/test_review_api.py`), operational KPIs (`tests/test_kpis.py`), benchmark lifecycle, scoring, runs and API (`tests/test_benchmark.py`), privacy reporting with local and mocked-external LLM scenarios (`tests/test_privacy.py`), host/origin/token checks, audit log and masking (`tests/test_security.py`), table-rule detection and the grid quality gate (`tests/test_ocr_tables.py`), decorative
backgrounds and OCR region merging/de-duplication (`tests/test_backgrounds.py`), Redis timeouts/retry/error accounting
(`tests/test_redis_resilience.py`), per-document Redis checks, de-duplication, progress, interrupted documents and bounded
LLM concurrency (`tests/test_classification_resilience.py`), settings documentation/precedence, invalid cache entries and
process-alive startup recovery (`tests/test_settings_and_recovery.py`), unreliable-OCR handling and OCR
configurability (`tests/test_ocr_quality.py`), the OCR benchmark harness (`tests/test_ocr_benchmark.py`), LLM inference configuration, payload, parsing,
retries, cache scope, context bounding and call budget (`tests/test_llm_inference.py`), image-text headings, the
all-caps guard and table-of-contents detection (`tests/test_layout_structure.py`), in-document Redis recovery
(`tests/test_redis_recovery.py`), the stage trace, report files and failures.log (`tests/test_stage_trace.py`), plus ingestion, detection, parsing (real Tesseract), layout, rules, LLM/cache (fakes, plus a
live timeout server), extraction, validation, end-to-end pipelines, evaluation metrics, and the upload API
(`tests/test_api.py`: upload → live job → results → every download format, plus all rejection paths). Tests marked
`ocr`, `ollama` and `redis` are skipped automatically when the service isn't available.

The stress framework adds 47 unit tests of its own (`tests/stress/test_*.py`). They use fakes only, with no server,
Ollama or Redis. Run them alone with `.venv\Scripts\python.exe -m pytest tests\stress -q`.

## Stress testing (`tests/stress/`)

A separate performance and stress framework. **Nothing runs automatically.** Each scenario must be started from the
command line, and `--dry-run` prints the full plan without creating, starting or sending anything.

**Isolation**
- Every run starts its **own** server on `127.0.0.1:8020`. Port 8010, and the configured `PDFI_API_PORT`, are refused.
- The run's input, output, upload and log folders are redirected into `data/stress/run_<timestamp>_<scenario>/server/`
  through `PDFI_*` environment variables.
- The Redis cache uses a run-specific tenant (`stress-<timestamp>`), and its entries expire after 1 h. Production
  outputs, the document registry, `logs/` and production cache entries are never touched.
- Redis keys are never deleted or flushed, and Docker containers are never touched.

**Test documents**
- Synthetic PDFs (digital, scanned, mixed) are unique per file and have **varied text**, so the cache can't answer
  later documents from earlier ones. Each carries ground truth.
- `--source-dir` uses **copies** of real PDFs. Duplicates are refused before anything is copied, the originals are
  verified unchanged, and real PDFs are reported without accuracy figures (no ground truth).

**Safety limits**
- At most 5 uploads in flight; level 5 is refused unless `--after-run` points to an earlier run where levels 1–3
  completed cleanly. Levels are never raised automatically, and the levels after an unclean level are skipped.
- Batches of at most 20; isolated server workers 1–3 (default: the production value).
- Large files stay ≥ 512 KB below the upload limit; `--over-limit` sends one file above the limit and expects a 413.
- RAM guard: at 85% RAM no new jobs are submitted; at 92% the isolated server (and only it) is stopped.

```powershell
.venv\Scripts\python.exe -m tests.stress.cli baseline   --dry-run          # A: 1 document (plan only)
.venv\Scripts\python.exe -m tests.stress.cli baseline                      # A: run it
.venv\Scripts\python.exe -m tests.stress.cli batch      --sizes 5 10 20    # B
.venv\Scripts\python.exe -m tests.stress.cli concurrent --levels 1 2 3     # C (add 5 later with --after-run <run dir>)
.venv\Scripts\python.exe -m tests.stress.cli large      --sizes-mb 10 25   # D (49 MB allowed; --over-limit = 413 check)
.venv\Scripts\python.exe -m tests.stress.cli llm        --requests 30 --concurrency 1 2 3   # E: direct Ollama
.venv\Scripts\python.exe -m tests.stress.cli redis      --ops 5000         # F: GET/SET latency, hits, misses
.venv\Scripts\python.exe -m tests.stress.cli report     --run data\stress\<run folder>   # re-render report (new file)
```

Common options: `--source-dir DIR`, `--kinds digital scanned mixed`, `--seed N`, `--server-workers N`,
`--job-timeout S`, `--ram-soft PCT`, `--ram-critical PCT`, `--port N` and `--label TEXT`.

**Results**, in each run folder (never overwritten):
- `results.json`: everything.
- `results.csv`: one row per document.
- `phases.csv`: one row per phase.
- `resource_samples.csv`: sampled every 0.5 s.
- `report.md`: configuration, documents and pages, latency (upload and end-to-end kept separate, plus queue wait,
  with mean/P50/P90/P95/P99), throughput (documents/min, pages/s), failure rate and HTTP codes, CPU/RAM
  (system, the isolated FastAPI server and Ollama, average and peak per phase), OCR/LLM/Redis time and cache hit
  rate, accuracy, bottlenecks and recommendations.
- Accuracy covers page detection, OCR text, tables, classification P/R/F1, validation failure rate and review
  items. It is computed only where ground truth exists; otherwise it is shown as n/a, never as 100%.

Stop the production app (8010) during stress runs for clean numbers: it shares the CPU, Ollama and Redis.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `DLL load failed ... An Application Control policy has blocked this file` | Smart App Control blocked a new native wheel. Install the pinned versions from `requirements.txt`. |
| `llm_calls=0` and everything ambiguous goes to review | `PDFI_LLM_MODEL` isn't set (check that `.env` isn't empty) or Ollama isn't running (`ollama list`). |
| `cache_errors` > 0 | Redis lookups failed (`cache_write_errors`: results that could not be stored). Run `docker start pdf-intel-redis`. The pipeline still works, calling the LLM directly; results are never discarded. The log says whether GET or SET failed and after how many ms. |
| `cache_skipped` > 0 / "caching disabled for this document" | Redis failed the one PING at the start of the document's LLM phase, so that document made no further Redis attempts. Start Docker Desktop and `pdf-intel-redis`; the next document checks again. |
| A document shows `interrupted` | The process that was processing it (API server or CLI run) is no longer running, or none was recorded. Checked at the next server start, read-only per process; a document whose owner is still running is left alone. Metadata and outputs are kept. Upload it again (tick Reprocess if outputs exist). |
| `cache_invalid` > 0 | A stored cache value failed schema validation. It was ignored and left unchanged (never deleted or overwritten); the element was classified normally. The log names the key. |
| `ocr_failed` in review / page warnings | Tesseract isn't found. Set `PDFI_TESSERACT_CMD`. |
| Garbled text, `ocr_unreliable_page` / "Unreliable OCR (needs review)" | The page is handwritten or illegible; Tesseract cannot read handwriting and no OCR setting fixes that. The text is kept and listed for manual review. Check the report's **OCR quality** section. |
| `output_exists ... use --force` | Outputs exist for this content, but the status record was removed. Rerun with `--force`. |
| Each LLM call or cache lookup is ~2 s slower than expected | `PDFI_OLLAMA_BASE_URL` uses `localhost`. On Windows that resolves to IPv6 first. Use `http://127.0.0.1:11434`. |
| `serve` fails with "address already in use" | Another app is on that port (port 8000 is taken on this machine). Set `PDFI_API_PORT` or pass `--port`. |
| `Write failed ... retry` warnings | An output file is open in Excel. Close it. Writes are retried `PDFI_OUTPUT_WRITE_RETRIES` times. |
