"""Typed application settings loaded from environment variables / .env (prefix PDFI_)."""

from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_DEFAULT_TESSERACT_PATHS = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PDFI_", env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Paths (relative paths are resolved against the project root)
    input_dir: Path = Path("data/input")
    output_dir: Path = Path("data/output")
    logs_dir: Path = Path("logs")
    log_level: str = "INFO"
    max_file_size_mb: float = Field(default=100, gt=0)

    # Page detection heuristics
    detect_min_text_chars: int = 25
    detect_scanned_image_ratio: float = 0.5
    detect_mixed_image_ratio: float = 0.15

    # OCR
    tesseract_cmd: str | None = None
    ocr_lang: str = "eng"
    ocr_dpi: int = Field(default=300, ge=72, le=600)
    ocr_max_retries: int = Field(default=2, ge=0)
    ocr_retry_backoff_seconds: float = Field(default=0.2, ge=0)  # sleep = backoff x attempt
    ocr_min_confidence: float = Field(default=60, ge=0, le=100)
    # A ruled OCR grid is kept as a table only if at least this share of its cells contains text.
    # Evidence: the real ruled tables in the test fixtures are 100% filled; the false grids found on
    # slide decks (nav bars, coloured cards, logos) were 2-41% filled.
    ocr_grid_min_occupancy: float = Field(default=0.5, ge=0, le=1)
    # Tesseract engine options. Defaults reproduce the original behaviour exactly ("--psm 3", no --oem).
    ocr_psm: int = Field(default=3, ge=0, le=13)  # page segmentation mode
    ocr_oem: int | None = Field(default=None, ge=0, le=3)  # None/empty = Tesseract's default engine
    ocr_extra_config: str = ""  # appended verbatim to the Tesseract config string (e.g. "-c preserve_interword_spaces=1")
    # Adaptive DPI (off by default): render at the embedded image's own resolution, clamped to [min, max].
    ocr_adaptive_dpi: bool = False
    ocr_min_dpi: int = Field(default=150, ge=72, le=600)
    ocr_max_dpi: int = Field(default=400, ge=72, le=600)
    # Optional preprocessing steps (all off by default; applied in this order after grayscale + autocontrast
    # and after table-grid detection): ruled-line removal -> orientation -> denoise -> deskew -> threshold.
    ocr_remove_rule_lines: bool = False  # whiten ALL thin ruled lines (e.g. notebook paper), not only table grids
    ocr_denoise: bool = False
    ocr_denoise_kernel: int = Field(default=3, ge=3, le=9)  # odd median-filter size (pixels)
    # "median" = the original Pillow median filter; "nlm" = OpenCV Non-Local Means (needs opencv-python-headless).
    ocr_denoise_method: Literal["median", "nlm"] = "median"
    ocr_nlm_h: float = Field(default=10, gt=0, le=50)  # filter strength: higher removes more noise (and detail)
    ocr_nlm_template_window: int = Field(default=7, ge=3, le=21)  # odd patch size (pixels)
    ocr_nlm_search_window: int = Field(default=11, ge=3, le=35)  # odd search area; OpenCV's 21 is ~3.5x slower
    # 90/180/270-degree orientation via Tesseract OSD ('osd' traineddata), on a copy scaled to <= max_side px.
    # The page is rotated only when OSD's orientation confidence reaches the minimum; otherwise left as is.
    ocr_orientation: bool = False
    ocr_orientation_min_confidence: float = Field(default=3.0, ge=0)
    ocr_orientation_max_side: int = Field(default=2000, ge=500, le=6000)
    # S6 (opt-in): on a page that orientation correction rotated, use the upright frame for the reading order,
    # header/footer zones and OCR table cell rows/columns (coordinates stay in page space).
    ocr_upright_layout: bool = False
    ocr_deskew: bool = False
    ocr_deskew_max_angle: float = Field(default=5.0, gt=0, le=15)  # degrees searched either side of 0
    ocr_deskew_step: float = Field(default=0.25, gt=0, le=2)  # degrees between candidate angles
    ocr_adaptive_threshold: bool = False  # binarisation on/off (method below; "sauvola" = the original behaviour)
    # sauvola (numpy, original) | adaptive_gaussian | adaptive_mean | otsu (OpenCV)
    ocr_threshold_method: Literal["sauvola", "adaptive_gaussian", "adaptive_mean", "otsu"] = "sauvola"
    ocr_threshold_window: int = Field(default=41, ge=3, le=255)  # odd window size (pixels): sauvola + adaptive_*
    ocr_threshold_k: float = Field(default=0.2, gt=0, le=1)  # sauvola only
    ocr_threshold_c: float = Field(default=10, ge=-50, le=50)  # adaptive_* only: subtracted from the local mean
    # Keep the grayscale image when the binarised one looks damaged (flooded background, erased or fragmented
    # characters, speckle explosion), judged from the images only, never from OCR confidence. Off by default so
    # enabling the threshold keeps the original Sauvola behaviour.
    ocr_threshold_fallback: bool = False
    # Unreliable OCR (e.g. handwriting, illegible scans). Unreliable elements are never dropped: they are
    # kept with their IDs/coordinates, never promoted to headings, marked needs_review, listed separately
    # in the Markdown/TXT/report outputs and (by default) not sent to the LLM.
    ocr_unreliable_element_confidence: float = Field(default=0.5, ge=0, le=1)  # element confidence (0-1) below this
    ocr_unreliable_page_confidence: float = Field(default=50, ge=0, le=100)  # word-weighted page mean (0-100) below this
    ocr_unreliable_skip_llm: bool = True

    # Classification
    rule_confidence_threshold: float = Field(default=0.75, ge=0, le=1)

    # LLM (Ollama). Empty model => LLM disabled.
    llm_model: str | None = None
    # 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 ::1 first and Ollama listens on
    # IPv4 only, adding ~2 s to every request.
    ollama_base_url: str = "http://127.0.0.1:11434"
    llm_timeout_seconds: float = Field(default=60, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)
    llm_confidence_threshold: float = Field(default=0.7, ge=0, le=1)
    llm_cost_per_call: float = Field(default=0.0, ge=0)
    llm_max_input_chars: int = Field(default=2000, gt=0)
    # Ollama transport (inference logic unchanged): health/version and model-list timeouts, retry back-off.
    ollama_health_timeout_seconds: float = Field(default=3.0, gt=0)
    ollama_tags_timeout_seconds: float = Field(default=5.0, gt=0)
    llm_retry_backoff_seconds: float = Field(default=0.5, ge=0)  # sleep = min(max, backoff x attempt)
    llm_retry_backoff_max_seconds: float = Field(default=2.0, ge=0)
    # Inference parameters (provider-neutral; mapped per provider in src/classification/inference.py).
    # Defaults reproduce the original request exactly (temperature 0, seed 7); None = not sent, so the provider's
    # own default applies. Any non-default value is part of the cache key (see InferenceConfig.fingerprint).
    llm_temperature: float = Field(default=0.0, ge=0, le=2)
    llm_seed: int | None = 7
    llm_top_p: float | None = Field(default=None, gt=0, le=1)
    llm_top_k: int | None = Field(default=None, ge=1, le=1000)
    llm_repeat_penalty: float | None = Field(default=None, gt=0, le=2)
    llm_max_output_tokens: int | None = Field(default=None, ge=16, le=8192)
    # Context window sent to the provider (Ollama num_ctx). When set, element text is also cut so that prompt +
    # text + output fit, estimating tokens as chars / llm_chars_per_token (conservative: 2 chars per token).
    llm_context_window: int | None = Field(default=None, ge=512, le=131072)
    llm_chars_per_token: float = Field(default=2.0, gt=0, le=8)
    # Retry an invalid (non-JSON / schema-violating) response? With temperature 0 and a fixed seed the retry
    # usually returns the same answer; false saves those calls (the element goes to review either way).
    llm_retry_on_invalid_response: bool = True
    # Max LLM calls per document (0 = unlimited). Beyond it, remaining ambiguous elements go to review.
    llm_max_calls_per_document: int = Field(default=0, ge=0)
    # Max LLM calls in flight per document. 1 = strictly sequential (default). Never raised
    # automatically: a local CPU-bound model gains little from >1 (measure before changing).
    llm_concurrency: int = Field(default=1, ge=1, le=8)
    # Classification progress is logged at most this often (and once at the end).
    classification_progress_log_seconds: float = Field(default=15.0, gt=0)
    # ...and pushed to the job status (dashboard) at most this often.
    classification_progress_callback_seconds: float = Field(default=1.0, gt=0)

    # Redis cache
    cache_enabled: bool = True
    # 127.0.0.1, not localhost: avoids the IPv6 (::1) route through the Docker Desktop port proxy.
    redis_url: str = "redis://127.0.0.1:6379/0"
    redis_socket_timeout_seconds: float = Field(default=1.0, gt=0)
    redis_connect_timeout_seconds: float = Field(default=1.0, gt=0)
    # Outside a per-document session, a Redis failure bypasses the cache for this long.
    redis_outage_cooldown_seconds: float = Field(default=30.0, ge=0)
    # Within a document: 0 (default) = a Redis failure disables the cache for the rest of the document.
    # > 0 = pause the cache this long, then re-check with one PING; failed re-checks double the pause, up to the max.
    redis_document_retry_seconds: float = Field(default=0.0, ge=0)
    redis_document_retry_max_seconds: float = Field(default=600.0, gt=0)
    cache_ttl_seconds: int = Field(default=7 * 24 * 3600, gt=0)
    tenant_id: str = "default"

    # Output
    output_write_retries: int = Field(default=3, ge=0)
    output_write_retry_delay_seconds: float = Field(default=0.5, ge=0)  # sleep = delay x attempt

    # Upload API (FastAPI)
    uploads_dir: Path = Path("data/uploads")
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8010, ge=1, le=65535)
    api_workers: int = Field(default=1, ge=1, le=8)  # OCR + local LLM are CPU-bound
    # Optional access token for every /api/ endpoint except /api/health and /api/auth/*. Empty = no token: the
    # server then only starts on a loopback address. Never logged or returned by any endpoint.
    api_auth_token: SecretStr | None = None
    # Accepted Host header names (comma-separated, port ignored); blocks DNS-rebinding. Browser POSTs with an Origin
    # header must also come from one of these hosts.
    api_allowed_hosts: str = "127.0.0.1,localhost,::1"
    # Append-only JSON-lines audit log (uploads, views, downloads, page renders, outbound connections). No document text.
    audit_log_enabled: bool = True
    # Verified ground truth for the accuracy KPI: <ground_truth_dir>/<document_id>.json with "verified": true.
    ground_truth_dir: Path = Path("data/ground_truth")

    @field_validator("input_dir", "output_dir", "logs_dir", "uploads_dir", "ground_truth_dir")
    @classmethod
    def _resolve(cls, v: Path) -> Path:
        return v if v.is_absolute() else (PROJECT_ROOT / v)

    @field_validator("api_auth_token", mode="before")
    @classmethod
    def _empty_token(cls, v: Any) -> Any:
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("llm_model", "tesseract_cmd", "ocr_oem", "llm_seed", "llm_top_p", "llm_top_k",
                     "llm_repeat_penalty", "llm_max_output_tokens", "llm_context_window", mode="before")
    @classmethod
    def _empty_to_none(cls, v: Any) -> Any:
        return v.strip() or None if isinstance(v, str) else v

    @field_validator("ocr_denoise_kernel", "ocr_threshold_window", "ocr_nlm_template_window", "ocr_nlm_search_window")
    @classmethod
    def _odd(cls, v: int) -> int:
        if v % 2 == 0:
            raise ValueError("must be an odd number of pixels")
        return v

    @model_validator(mode="after")
    def _dpi_range(self) -> Settings:
        if self.ocr_min_dpi > self.ocr_max_dpi:
            raise ValueError("PDFI_OCR_MIN_DPI must not exceed PDFI_OCR_MAX_DPI")
        if (self.llm_context_window and self.llm_max_output_tokens
                and self.llm_max_output_tokens >= self.llm_context_window // 2):
            raise ValueError("PDFI_LLM_MAX_OUTPUT_TOKENS must be less than half of PDFI_LLM_CONTEXT_WINDOW")
        return self

    # Derived output folders
    @property
    def structured_dir(self) -> Path:
        return self.output_dir / "structured"

    @property
    def unstructured_dir(self) -> Path:
        return self.output_dir / "unstructured"

    @property
    def review_dir(self) -> Path:
        return self.output_dir / "review"

    @property
    def failed_dir(self) -> Path:
        return self.output_dir / "failed"

    @property
    def metadata_dir(self) -> Path:
        return self.output_dir / "metadata"

    @property
    def reports_dir(self) -> Path:
        """One combined report per document (everything the UI shows + the stage trace)."""
        return self.output_dir / "reports"

    @property
    def evaluation_dir(self) -> Path:
        return self.output_dir / "evaluation"

    @property
    def realworld_annotations_dir(self) -> Path:
        """Real-world evaluation (Phase A): append-only human verification records, one JSONL file per document.
        Separate from the reference files <ground_truth_dir>/<document_id>.json, which are never read from here."""
        return self.ground_truth_dir / "realworld"

    @property
    def allowed_hosts(self) -> set[str]:
        return {h.strip().lower().strip("[]") for h in self.api_allowed_hosts.split(",") if h.strip()}

    @property
    def max_file_size_bytes(self) -> int:
        return int(self.max_file_size_mb * 1024 * 1024)

    def ensure_dirs(self) -> None:
        for d in (
            self.input_dir,
            self.structured_dir,
            self.unstructured_dir,
            self.review_dir,
            self.failed_dir,
            self.metadata_dir,
            self.reports_dir,
            self.logs_dir,
            self.uploads_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def resolve_tesseract_cmd(self) -> str | None:
        """Configured path, else PATH lookup, else default Windows install locations."""
        if self.tesseract_cmd:
            return self.tesseract_cmd
        found = shutil.which("tesseract")
        if found:
            return found
        for p in _DEFAULT_TESSERACT_PATHS:
            if p.exists():
                return str(p)
        return None


def setting_default(name: str) -> Any:
    """The single source of a setting's default, for code that is also used without a Settings object."""
    return Settings.model_fields[name].default


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
