"""Central LLM inference configuration: one place that turns Settings into provider requests.

* Provider-neutral parameters (temperature, top_p, ...) come only from Settings (PDFI_LLM_*).
* `ollama_options()` maps them to Ollama's option names; a parameter left unset (None) is not sent, so the
  provider's own default applies. Other providers need their own mapping (not every provider supports
  every parameter); none is implemented yet.
* `fingerprint()` identifies everything that can change the model's answer besides model and prompt version
  (sampling, output/context limits, input truncation). It is part of the cache key. For the ORIGINAL
  configuration it is empty, so cache keys written before this module existed stay valid.
* `max_input_chars_for()` bounds the element text so prompt + text + output fit the configured context window.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

from src.config.settings import Settings

# The request every cache entry written before configurable inference was made with. A configuration that
# produces exactly this request has an empty fingerprint, so those entries keep matching.
LEGACY_REQUEST = {"temperature": 0.0, "seed": 7, "max_input_chars": 2000}
# Output tokens reserved inside the context window when PDFI_LLM_MAX_OUTPUT_TOKENS is unset (the answer is a
# small JSON object: category, confidence, a reason of at most 500 characters).
DEFAULT_OUTPUT_RESERVE_TOKENS = 256


@dataclass(frozen=True)
class InferenceConfig:
    temperature: float
    seed: int | None
    top_p: float | None
    top_k: int | None
    repeat_penalty: float | None
    max_output_tokens: int | None
    context_window: int | None
    max_input_chars: int
    chars_per_token: float
    timeout_seconds: float
    max_retries: int
    retry_on_invalid_response: bool

    @classmethod
    def from_settings(cls, s: Settings) -> InferenceConfig:
        return cls(
            temperature=s.llm_temperature, seed=s.llm_seed, top_p=s.llm_top_p, top_k=s.llm_top_k,
            repeat_penalty=s.llm_repeat_penalty, max_output_tokens=s.llm_max_output_tokens,
            context_window=s.llm_context_window, max_input_chars=s.llm_max_input_chars,
            chars_per_token=s.llm_chars_per_token, timeout_seconds=s.llm_timeout_seconds,
            max_retries=s.llm_max_retries, retry_on_invalid_response=s.llm_retry_on_invalid_response,
        )

    # ---------------- provider mapping ----------------

    def ollama_options(self) -> dict[str, Any]:
        """Ollama /api/chat `options`. Unset parameters are omitted (Ollama/model defaults apply)."""
        mapped = {
            # whole numbers are sent as JSON integers ("temperature": 0), exactly as the original request did
            "temperature": int(self.temperature) if float(self.temperature).is_integer() else self.temperature,
            "seed": self.seed, "top_p": self.top_p, "top_k": self.top_k,
            "repeat_penalty": self.repeat_penalty, "num_predict": self.max_output_tokens,
            "num_ctx": self.context_window,
        }
        return {k: v for k, v in mapped.items() if v is not None}

    # ---------------- context budget ----------------

    def max_input_chars_for(self, prompt_overhead_chars: int) -> int:
        """Element characters that may be sent: PDFI_LLM_MAX_INPUT_CHARS, further reduced (when a context window
        is configured) so that prompt + text + output stay inside it, with a conservative chars/token estimate."""
        limit = self.max_input_chars
        if self.context_window:
            output_tokens = self.max_output_tokens or DEFAULT_OUTPUT_RESERVE_TOKENS
            prompt_tokens = math.ceil(prompt_overhead_chars / self.chars_per_token)
            budget_tokens = self.context_window - output_tokens - prompt_tokens
            limit = min(limit, max(0, int(budget_tokens * self.chars_per_token)))
        return limit

    # ---------------- cache scope ----------------

    def request_signature(self, prompt_overhead_chars: int) -> dict[str, Any]:
        sig: dict[str, Any] = {"max_input_chars": self.max_input_chars_for(prompt_overhead_chars)}
        sig.update({k: (float(v) if k == "temperature" else v) for k, v in self.ollama_options().items()})
        return sig

    def fingerprint(self, prompt_overhead_chars: int) -> str:
        """'' for the original request (legacy cache keys stay valid); otherwise a short hash of every
        output-affecting parameter. Timeouts and retries do not change answers and are not included."""
        sig = self.request_signature(prompt_overhead_chars)
        if sig == LEGACY_REQUEST:
            return ""
        return hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:16]

    def describe(self, prompt_overhead_chars: int) -> str:
        return (f"options={self.ollama_options()} max_input_chars={self.max_input_chars_for(prompt_overhead_chars)} "
                f"timeout={self.timeout_seconds}s retries={self.max_retries} "
                f"retry_invalid={self.retry_on_invalid_response} "
                f"fingerprint={self.fingerprint(prompt_overhead_chars) or 'legacy'}")
