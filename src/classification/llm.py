"""LLM classifier backends. `ClassifierBackend` is the seam for swapping Ollama for another provider.

Every request parameter comes from `InferenceConfig` (built from Settings, see inference.py); nothing
inference-related is hard-coded here. Errors raised to callers are provider-independent `LLMError`s:

  llm_unavailable       connection refused/reset, HTTP 5xx/429/408, malformed HTTP body   (transient: retried)
  llm_timeout           request exceeded PDFI_LLM_TIMEOUT_SECONDS                          (transient: retried)
  llm_invalid_response  non-JSON / schema-violating / truncated answer  (retried only if PDFI_LLM_RETRY_ON_INVALID_RESPONSE)
  llm_rejected          other HTTP 4xx (missing model, bad request)                        (permanent: not retried)
  llm_budget_exhausted  per-document call budget used up (raised by the service, never by a backend)

There is no fallback to any other (paid) provider.
"""

from __future__ import annotations

import http.client
import json
import logging
import re
import socket
import time
import urllib.error
import urllib.request
from typing import Any, Protocol

from pydantic import ValidationError

from src.classification.inference import InferenceConfig
from src.classification.prompts import build_messages, prompt_overhead_chars
from src.config.settings import Settings
from src.models.classification import LLMClassificationResponse
from src.monitoring.redact import mask_text, safe_errors

logger = logging.getLogger(__name__)

# HTTP statuses that are worth retrying (server busy/overloaded/temporarily failing).
RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


class LLMError(RuntimeError):
    code = "llm_error"
    retryable = False


class LLMUnavailableError(LLMError):
    code = "llm_unavailable"
    retryable = True


class LLMTimeoutError(LLMError):
    code = "llm_timeout"
    retryable = True


class LLMResponseError(LLMError):
    code = "llm_invalid_response"


class LLMRejectedError(LLMUnavailableError):
    """Permanent request failure (HTTP 4xx other than 408/429). Subclass of LLMUnavailableError for
    backward compatibility with callers that catch that."""

    code = "llm_rejected"
    retryable = False


class LLMBudgetExhaustedError(LLMError):
    code = "llm_budget_exhausted"


class ClassifierBackend(Protocol):
    @property
    def model_id(self) -> str:
        """Stable identifier including model version; part of the cache key."""

    def classify(self, content: str, element_type: str) -> tuple[LLMClassificationResponse, int]:
        """Return (validated response, attempts used). Raise LLMError on failure."""


def _extract_json_object(raw: str) -> Any:
    """Strict JSON first; then tolerate a Markdown code fence or text around ONE JSON object."""
    text = raw.strip()
    m = _FENCE.match(text)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    raise LLMResponseError(f"LLM returned non-JSON output {mask_text(raw)}")


def parse_llm_json(raw: str) -> LLMClassificationResponse:
    if not raw or not raw.strip():
        raise LLMResponseError("LLM returned an empty answer")
    data = _extract_json_object(raw)
    if not isinstance(data, dict):
        raise LLMResponseError(f"LLM JSON is not an object {mask_text(raw)}")
    try:
        return LLMClassificationResponse.model_validate(data)
    except ValidationError as exc:
        raise LLMResponseError(f"LLM JSON failed schema validation: {safe_errors(exc)}") from exc


class OllamaBackend:
    provider = "ollama"

    def __init__(self, settings: Settings) -> None:
        if not settings.llm_model:
            raise LLMUnavailableError("PDFI_LLM_MODEL is not configured")
        self.settings = settings
        self.model = settings.llm_model
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.inference = InferenceConfig.from_settings(settings)
        self._overhead = prompt_overhead_chars()
        self._model_id: str | None = None

    # ---------------- configuration views ----------------

    @property
    def max_input_chars(self) -> int:
        """Element characters actually sent (longer text is cut; the service counts it as truncated)."""
        return self.inference.max_input_chars_for(self._overhead)

    @property
    def inference_fingerprint(self) -> str:
        """Part of the cache key: '' for the original request, else a hash of the inference parameters."""
        return self.inference.fingerprint(self._overhead)

    def describe(self) -> str:
        return f"{self.provider} model={self.model} {self.inference.describe(self._overhead)}"

    def build_payload(self, content: str, element_type: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": build_messages(content[: self.max_input_chars], element_type),
            "stream": False,
            "format": LLMClassificationResponse.model_json_schema(),
            "options": self.inference.ollama_options(),
        }

    # ---------------- transport ----------------

    def _request(self, path: str, payload: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers={"Content-Type": "application/json"},
            method="POST" if payload is not None else "GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (configured local URL)
            return json.loads(resp.read().decode("utf-8"))

    @property
    def model_id(self) -> str:
        if self._model_id is None:
            digest = "unknown"
            try:
                tags = self._request("/api/tags", None, timeout=self.settings.ollama_tags_timeout_seconds)
                for m in tags.get("models", []):
                    if m.get("name") == self.model or m.get("model") == self.model:
                        digest = (m.get("digest") or "unknown")[:12]
            except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
                logger.warning("Could not read Ollama model digest: %s", exc)
            self._model_id = f"ollama:{self.model}@{digest}"
        return self._model_id

    def is_available(self) -> bool:
        try:
            self._request("/api/version", None, timeout=self.settings.ollama_health_timeout_seconds)
            return True
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError):
            return False

    def _to_llm_error(self, exc: BaseException) -> LLMError:
        """Map any transport/parse failure to a provider-independent LLMError."""
        timeout = self.inference.timeout_seconds
        if isinstance(exc, LLMError):
            return exc
        if isinstance(exc, urllib.error.HTTPError):  # before URLError/OSError (it subclasses both)
            try:
                detail = mask_text(exc.read())
            except Exception:  # noqa: BLE001 (the body is only diagnostic)
                detail = ""
            msg = f"Ollama HTTP {exc.code}: {detail}"
            return LLMUnavailableError(msg) if exc.code in RETRYABLE_HTTP_STATUS else LLMRejectedError(msg)
        if isinstance(exc, (TimeoutError, socket.timeout)):
            return LLMTimeoutError(f"Ollama timed out after {timeout}s")
        if isinstance(exc, urllib.error.URLError):
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                return LLMTimeoutError(f"Ollama timed out after {timeout}s")
            return LLMUnavailableError(f"Ollama unreachable at {self.base_url}: {exc.reason}")
        if isinstance(exc, (http.client.HTTPException, ConnectionError, OSError)):
            return LLMUnavailableError(f"Ollama connection failed: {type(exc).__name__}: {exc}")
        if isinstance(exc, ValueError):  # body was not JSON (proxy page, partial write)
            return LLMUnavailableError(f"Ollama returned a malformed HTTP body: {exc}")
        return LLMError(f"Unexpected LLM failure: {type(exc).__name__}: {exc}")

    def _should_retry(self, err: LLMError) -> bool:
        if isinstance(err, LLMResponseError):
            return self.inference.retry_on_invalid_response
        return err.retryable

    def classify(self, content: str, element_type: str) -> tuple[LLMClassificationResponse, int]:
        payload = self.build_payload(content, element_type)
        max_attempts = 1 + self.inference.max_retries
        attempts = 0
        while True:
            attempts += 1
            try:
                body = self._request("/api/chat", payload, timeout=self.inference.timeout_seconds)
                if not isinstance(body, dict):
                    raise LLMResponseError("Ollama response is not a JSON object")
                message = body.get("message")
                answer = message.get("content", "") if isinstance(message, dict) else ""
                if not isinstance(answer, str):
                    raise LLMResponseError("Ollama message content is not text")
                try:
                    return parse_llm_json(answer), attempts
                except LLMResponseError as exc:
                    if body.get("done_reason") == "length":  # cut off by num_predict
                        raise LLMResponseError(
                            f"{exc} (answer truncated at PDFI_LLM_MAX_OUTPUT_TOKENS="
                            f"{self.inference.max_output_tokens})") from exc
                    raise
            except Exception as exc:  # noqa: BLE001 (mapped to LLMError; programming errors still surface)
                err = self._to_llm_error(exc)
                if type(err) is LLMError:  # unexpected: do not hide it
                    raise
                if attempts >= max_attempts or not self._should_retry(err):
                    if err is exc:
                        raise
                    raise err from exc
                logger.warning("LLM attempt %d/%d failed, retrying: [%s] %s", attempts, max_attempts, err.code, err)
                time.sleep(min(self.settings.llm_retry_backoff_max_seconds,
                               self.settings.llm_retry_backoff_seconds * attempts))


def make_backend(settings: Settings) -> OllamaBackend | None:
    """The configured backend, or None when the LLM is disabled (empty PDFI_LLM_MODEL). Ollama only;
    no other provider is selected automatically."""
    return OllamaBackend(settings) if settings.llm_model else None


def create_llm_backend(settings: Settings) -> OllamaBackend | None:
    """make_backend + reachability check. None => ambiguous elements go to review."""
    backend = make_backend(settings)
    if backend is None:
        logger.info("LLM disabled (PDFI_LLM_MODEL empty): ambiguous elements go to review")
        return None
    if not backend.is_available():
        logger.warning("Ollama not reachable at %s: ambiguous elements will go to review", settings.ollama_base_url)
        return None
    logger.info("LLM backend: %s", backend.describe())
    return backend
