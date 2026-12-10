"""Centralized LLM inference configuration: settings, request payload, parsing, retries, cache scope,
context bounding and the per-document call budget. No network: Ollama's HTTP layer is faked."""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import urllib.error

import pytest
from pydantic import ValidationError

from src.cache import ClassificationCache, build_cache_key
from src.cache.redis_cache import KEY_PREFIX, normalize_content
from src.classification.inference import LEGACY_REQUEST, InferenceConfig
from src.classification.llm import (
    LLMRejectedError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    OllamaBackend,
    make_backend,
    parse_llm_json,
)
from src.classification.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_messages, prompt_overhead_chars
from src.classification.service import ClassificationService
from src.config.settings import Settings
from src.models.classification import Category, ClassificationMethod, ClassificationResult
from src.models.elements import Element, ElementType, ExtractionSource

OK_ANSWER = '{"category": "STRUCTURED", "confidence": 0.9, "reason": "codes with values"}'


def settings(**kw) -> Settings:
    base = {"llm_model": "m", "llm_retry_backoff_seconds": 0, "llm_retry_backoff_max_seconds": 0}
    return Settings(_env_file=None, **{**base, **kw})


class FakeOllama:
    """Replaces OllamaBackend._request; `script` items are dicts (returned) or exceptions (raised)."""

    def __init__(self, *script) -> None:
        self.script = list(script)
        self.chat_payloads: list[dict] = []

    def __call__(self, path, payload, timeout):
        if path == "/api/tags":
            return {"models": [{"name": "m", "digest": "abcdef0123456789"}]}
        if path == "/api/version":
            return {"version": "test"}
        self.chat_payloads.append(payload)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, BaseException):
            raise item
        return item


def answer(content: str = OK_ANSWER, **extra) -> dict:
    return {"message": {"role": "assistant", "content": content}, **extra}


def backend(monkeypatch, fake: FakeOllama, **kw) -> OllamaBackend:
    b = OllamaBackend(settings(**kw))
    monkeypatch.setattr(b, "_request", fake)
    return b


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x/api/chat", code, "err", {}, io.BytesIO(b'{"error":"x"}'))


def el(content: str, etype: ElementType = ElementType.PARAGRAPH, eid: str = "E1") -> Element:
    return Element(element_id=eid, document_id="D", page_number=1, element_type=etype,
                   content=content, source=ExtractionSource.PYMUPDF)


class AllAmbiguous:
    """Rules stub: every element is ambiguous, so every one reaches cache/LLM."""

    def classify(self, e: Element) -> ClassificationResult:
        return ClassificationResult(element_id=e.element_id, category=Category.AMBIGUOUS, confidence=0.5,
                                    method=ClassificationMethod.RULE, reason="stub")


class FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    def ping(self) -> bool:
        return True

    def get(self, k):
        return self.store.get(k)

    def setex(self, k, ttl, v):
        self.store[k] = v


# ---------------- configuration ----------------

def test_defaults_reproduce_original_request():
    s = Settings(_env_file=None)
    assert (s.llm_temperature, s.llm_seed) == (0.0, 7)
    assert (s.llm_top_p, s.llm_top_k, s.llm_repeat_penalty) == (None, None, None)
    assert (s.llm_max_output_tokens, s.llm_context_window, s.llm_max_calls_per_document) == (None, None, 0)
    assert s.llm_retry_on_invalid_response is True
    assert InferenceConfig.from_settings(s).ollama_options() == {"temperature": 0.0, "seed": 7}


def test_environment_variables_load_and_empty_means_unset(monkeypatch):
    monkeypatch.setenv("PDFI_LLM_TEMPERATURE", "0.1")
    monkeypatch.setenv("PDFI_LLM_TOP_P", "0.9")
    monkeypatch.setenv("PDFI_LLM_TOP_K", "40")
    monkeypatch.setenv("PDFI_LLM_REPEAT_PENALTY", "1.1")
    monkeypatch.setenv("PDFI_LLM_MAX_OUTPUT_TOKENS", "512")
    monkeypatch.setenv("PDFI_LLM_CONTEXT_WINDOW", "")
    monkeypatch.setenv("PDFI_LLM_SEED", "")
    monkeypatch.setenv("PDFI_LLM_RETRY_ON_INVALID_RESPONSE", "false")
    s = Settings(_env_file=None)
    assert (s.llm_temperature, s.llm_top_p, s.llm_top_k, s.llm_repeat_penalty) == (0.1, 0.9, 40, 1.1)
    assert (s.llm_max_output_tokens, s.llm_context_window, s.llm_seed) == (512, None, None)
    assert s.llm_retry_on_invalid_response is False


@pytest.mark.parametrize("bad", [
    {"llm_temperature": -0.1}, {"llm_temperature": 2.5}, {"llm_top_p": 0}, {"llm_top_p": 1.5},
    {"llm_top_k": 0}, {"llm_repeat_penalty": 0}, {"llm_max_output_tokens": 8},
    {"llm_context_window": 100}, {"llm_chars_per_token": 0}, {"llm_max_calls_per_document": -1},
    {"llm_context_window": 1024, "llm_max_output_tokens": 512},  # output must be < half the window
])
def test_invalid_inference_settings_rejected(bad):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **bad)


def test_settings_documented_in_env_example():
    from src.config.settings import PROJECT_ROOT
    text = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    for name in Settings.model_fields:
        if name.startswith("llm_"):
            assert f"PDFI_{name.upper()}=" in text, name


# ---------------- request payload ----------------

def test_default_payload_is_byte_identical_to_original(monkeypatch):
    fake = FakeOllama(answer())
    b = backend(monkeypatch, fake)
    content = "Batch 7 QC 14/03 ok"
    b.classify(content, "PARAGRAPH")
    from src.models.classification import LLMClassificationResponse
    original = {"model": "m", "messages": build_messages(content[:2000], "PARAGRAPH"), "stream": False,
                "format": LLMClassificationResponse.model_json_schema(), "options": {"temperature": 0, "seed": 7}}
    assert json.dumps(fake.chat_payloads[0], sort_keys=True) == json.dumps(original, sort_keys=True)


def test_parameters_propagate_to_ollama_options(monkeypatch):
    fake = FakeOllama(answer())
    b = backend(monkeypatch, fake, llm_temperature=0.1, llm_seed=None, llm_top_p=0.9, llm_top_k=40,
                llm_repeat_penalty=1.1, llm_max_output_tokens=512, llm_context_window=4096,
                llm_timeout_seconds=12)
    seen_timeouts = []
    orig = fake.__call__

    def spy(path, payload, timeout):
        seen_timeouts.append(timeout)
        return orig(path, payload, timeout)

    monkeypatch.setattr(b, "_request", spy)
    b.classify("x", "TABLE")
    assert fake.chat_payloads[0]["options"] == {"temperature": 0.1, "top_p": 0.9, "top_k": 40,
                                                "repeat_penalty": 1.1, "num_predict": 512, "num_ctx": 4096}
    assert fake.chat_payloads[0]["stream"] is False and seen_timeouts == [12]


# ---------------- response parsing ----------------

@pytest.mark.parametrize("raw", [
    OK_ANSWER,
    f"```json\n{OK_ANSWER}\n```",
    f"```\n{OK_ANSWER}\n```",
    f"Here is the result: {OK_ANSWER} Hope this helps.",
    ' {"category": "structured", "confidence": 0.9, "reason": "codes with values"} ',
])
def test_valid_answers_parsed_with_tolerance(raw):
    r = parse_llm_json(raw)
    assert (r.category, r.confidence) == ("STRUCTURED", 0.9)


@pytest.mark.parametrize("raw", [
    "", "   ", "not json at all", "[1, 2]", '{"category": "STRUCTURED"',  # truncated
    '{"category": "SEMI_STRUCTURED", "confidence": 0.5, "reason": "x"}',  # unexpected label
    '{"category": "TABLE", "confidence": 0.5, "reason": "x"}',
    '{"category": "STRUCTURED", "confidence": "high", "reason": "x"}',
    '{"category": "STRUCTURED", "confidence": 0.5, "reason": ""}',
])
def test_invalid_answers_rejected(raw):
    with pytest.raises(LLMResponseError):
        parse_llm_json(raw)


def test_malformed_envelopes_become_invalid_response(monkeypatch):
    for body in ({"message": "oops"}, {"no_message": 1}, {"message": {"content": 5}}):
        b = backend(monkeypatch, FakeOllama(body), llm_max_retries=0)
        with pytest.raises(LLMResponseError):
            b.classify("x", "PARAGRAPH")


def test_truncated_answer_names_the_output_limit(monkeypatch):
    b = backend(monkeypatch, FakeOllama(answer('{"category": "STRUC', done_reason="length")),
                llm_max_output_tokens=16, llm_max_retries=0)
    with pytest.raises(LLMResponseError, match="PDFI_LLM_MAX_OUTPUT_TOKENS=16"):
        b.classify("x", "PARAGRAPH")


# ---------------- retries and timeouts ----------------

@pytest.mark.parametrize("exc, expected", [
    (TimeoutError("slow"), LLMTimeoutError),
    (urllib.error.URLError(TimeoutError("slow")), LLMTimeoutError),
    (urllib.error.URLError(ConnectionRefusedError("refused")), LLMUnavailableError),
    (http.client.RemoteDisconnected("closed"), LLMUnavailableError),
    (ConnectionResetError("reset"), LLMUnavailableError),
    (ValueError("Expecting value"), LLMUnavailableError),  # non-JSON HTTP body
    (http_error(503), LLMUnavailableError),
    (http_error(429), LLMUnavailableError),
])
def test_transient_failures_are_retried_then_raised(monkeypatch, exc, expected):
    fake = FakeOllama(exc)
    b = backend(monkeypatch, fake, llm_max_retries=2)
    with pytest.raises(expected) as info:
        b.classify("x", "PARAGRAPH")
    assert len(fake.chat_payloads) == 3 and not isinstance(info.value, LLMRejectedError)


@pytest.mark.parametrize("code", [400, 404, 413])
def test_permanent_http_errors_are_not_retried(monkeypatch, code):
    fake = FakeOllama(http_error(code))
    b = backend(monkeypatch, fake, llm_max_retries=2)
    with pytest.raises(LLMRejectedError) as info:
        b.classify("x", "PARAGRAPH")
    assert len(fake.chat_payloads) == 1
    assert isinstance(info.value, LLMUnavailableError) and info.value.code == "llm_rejected"


def test_transient_failure_then_success_reports_attempts(monkeypatch):
    fake = FakeOllama(TimeoutError("slow"), http_error(503), answer())
    resp, attempts = backend(monkeypatch, fake, llm_max_retries=2).classify("x", "PARAGRAPH")
    assert resp.category == "STRUCTURED" and attempts == 3


@pytest.mark.parametrize("retry_invalid, calls", [(True, 3), (False, 1)])
def test_invalid_response_retry_is_configurable(monkeypatch, retry_invalid, calls):
    fake = FakeOllama(answer("garbage"))
    b = backend(monkeypatch, fake, llm_max_retries=2, llm_retry_on_invalid_response=retry_invalid)
    with pytest.raises(LLMResponseError):
        b.classify("x", "PARAGRAPH")
    assert len(fake.chat_payloads) == calls


def test_programming_errors_are_not_disguised(monkeypatch):
    fake = FakeOllama(KeyError("bug"))
    with pytest.raises(KeyError):
        backend(monkeypatch, fake).classify("x", "PARAGRAPH")


def test_no_backend_without_model_and_no_other_provider():
    assert make_backend(Settings(_env_file=None, llm_model="")) is None
    assert type(make_backend(settings())) is OllamaBackend


# ---------------- cache scope ----------------

def _legacy_key(content, etype, model_id, tenant):
    """The cache-key formula before configurable inference existed (copied, not imported)."""
    material = json.dumps({"content": normalize_content(content),
                           "context": {"task": "structured_vs_unstructured", "element_type": etype},
                           "prompt_version": PROMPT_VERSION, "model_id": model_id, "tenant": tenant},
                          sort_keys=True, ensure_ascii=False)
    return f"{KEY_PREFIX}:{tenant}:{hashlib.sha256(material.encode('utf-8')).hexdigest()}"


def test_default_config_keeps_existing_cache_keys(monkeypatch):
    b = backend(monkeypatch, FakeOllama(answer()))
    assert b.inference_fingerprint == ""
    svc = ClassificationService(settings(), backend=b)
    e = el("Batch 7 QC 14/03 ok")
    assert svc._key(e, b.model_id) == _legacy_key(e.content, "PARAGRAPH", b.model_id, "default")


def test_legacy_cache_entry_is_still_a_hit_with_default_config(monkeypatch):
    fake = FakeOllama(answer())
    b = backend(monkeypatch, fake)
    redis = FakeRedis()
    e = el("Batch 7 QC 14/03 ok")
    redis.store[_legacy_key(e.content, "PARAGRAPH", b.model_id, "default")] = OK_ANSWER
    cache = ClassificationCache("redis://unused", 60, "default", client=redis)
    results, m = ClassificationService(settings(), rules=AllAmbiguous(), backend=b, cache=cache).classify([e])
    assert m.cache_hits == 1 and fake.chat_payloads == [] and results[0].method == ClassificationMethod.CACHE


@pytest.mark.parametrize("change", [
    {"llm_temperature": 0.1}, {"llm_seed": 8}, {"llm_seed": None}, {"llm_top_p": 0.9}, {"llm_top_k": 40},
    {"llm_repeat_penalty": 1.1}, {"llm_max_output_tokens": 256}, {"llm_context_window": 4096},
    {"llm_max_input_chars": 1000},
])
def test_output_affecting_changes_invalidate_cache(change):
    base = InferenceConfig.from_settings(settings()).fingerprint(prompt_overhead_chars())
    changed = InferenceConfig.from_settings(settings(**change)).fingerprint(prompt_overhead_chars())
    assert base == "" and changed and changed != base


def test_transport_settings_do_not_change_cache_key():
    a = InferenceConfig.from_settings(settings())
    b = InferenceConfig.from_settings(settings(llm_timeout_seconds=5, llm_max_retries=0,
                                               llm_retry_on_invalid_response=False, llm_concurrency=2))
    assert a.fingerprint(100) == b.fingerprint(100) == ""


def test_cache_key_changes_with_model_prompt_and_inference():
    kw = dict(context={"task": "t", "element_type": "PARAGRAPH"}, tenant_id="t1")
    base = build_cache_key("x", prompt_version="cls-v1", model_id="ollama:m@1", **kw)
    assert base == build_cache_key("x", prompt_version="cls-v1", model_id="ollama:m@1", inference="", **kw)
    assert len({base,
                build_cache_key("x", prompt_version="cls-v2", model_id="ollama:m@1", **kw),
                build_cache_key("x", prompt_version="cls-v1", model_id="ollama:m@2", **kw),
                build_cache_key("x", prompt_version="cls-v1", model_id="ollama:m@1", inference="abc", **kw)}) == 4


def test_service_key_uses_backend_fingerprint(monkeypatch):
    e = el("Batch 7 QC 14/03 ok")
    b0 = backend(monkeypatch, FakeOllama(answer()))
    b1 = backend(monkeypatch, FakeOllama(answer()), llm_temperature=0.1)
    k0 = ClassificationService(settings(), backend=b0)._key(e, b0.model_id)
    k1 = ClassificationService(settings(llm_temperature=0.1), backend=b1)._key(e, b1.model_id)
    assert k0 != k1


# ---------------- context window / large inputs ----------------

def test_context_window_bounds_input_and_reserves_output():
    cfg = InferenceConfig.from_settings(settings(llm_context_window=1024, llm_max_output_tokens=128,
                                                 llm_chars_per_token=2.0))
    overhead = prompt_overhead_chars()
    limit = cfg.max_input_chars_for(overhead)
    assert limit < 2000
    assert limit / 2.0 + overhead / 2.0 + 128 <= 1024  # prompt + text + output fit (estimated tokens)
    no_ctx = InferenceConfig.from_settings(settings(llm_max_input_chars=1500))
    assert no_ctx.max_input_chars_for(overhead) == 1500  # without a window the configured cap applies


def test_large_element_is_truncated_and_counted(monkeypatch):
    fake = FakeOllama(answer())
    b = backend(monkeypatch, fake, llm_context_window=1024, llm_max_output_tokens=128)
    big = el("row value 123 " * 2000)  # ~28k characters
    svc = ClassificationService(settings(llm_context_window=1024, llm_max_output_tokens=128),
                                rules=AllAmbiguous(), backend=b)
    results, m = svc.classify([big, el("short 1", eid="E2")])
    sent = fake.chat_payloads[0]["messages"][1]["content"]
    assert len(sent) < len(big.content) and b.max_input_chars <= 1024 * 2
    assert fake.chat_payloads[0]["messages"][0]["content"] == SYSTEM_PROMPT  # system prompt never dropped
    assert m.llm_input_truncated == 1 and m.llm_calls == 2


# ---------------- call budget ----------------

def test_per_document_call_budget(monkeypatch):
    fake = FakeOllama(answer())
    b = backend(monkeypatch, fake)
    s = settings(llm_max_calls_per_document=2)
    elements = [el(f"item {i}", eid=f"E{i}") for i in range(4)] + [el("item 0", eid="DUP")]
    results, m = ClassificationService(s, rules=AllAmbiguous(), backend=b).classify(elements)
    assert len(fake.chat_payloads) == 2 and m.llm_calls == 2 and m.llm_budget_skipped == 2
    assert m.llm_failures == 0
    skipped = [r for r in results if r.method == ClassificationMethod.FALLBACK]
    assert len(skipped) == 2 and all(r.needs_review and "llm_budget_exhausted" in r.reason for r in skipped)
    assert results[4].method == ClassificationMethod.LLM  # duplicate of a resolved key: reused, no call


def test_budget_zero_means_unlimited(monkeypatch):
    fake = FakeOllama(answer())
    elements = [el(f"item {i}", eid=f"E{i}") for i in range(5)]
    _, m = ClassificationService(settings(), rules=AllAmbiguous(),
                                 backend=backend(monkeypatch, fake)).classify(elements)
    assert m.llm_calls == 5 and m.llm_budget_skipped == 0


# ---------------- document independence ----------------

@pytest.mark.parametrize("etype", list(ElementType))
def test_every_element_type_uses_the_same_generic_request(monkeypatch, etype):
    fake = FakeOllama(answer())
    backend(monkeypatch, fake).classify("Some text 42", etype.value)
    p = fake.chat_payloads[0]
    assert p["messages"] == build_messages("Some text 42", etype.value)
    assert p["options"] == {"temperature": 0.0, "seed": 7}


def test_mixed_document_types_share_one_configuration(monkeypatch):
    """Invoice-, exam-, report- and form-like fragments: identical options, element-type only context."""
    fake = FakeOllama(answer())
    b = backend(monkeypatch, fake)
    samples = [("Invoice No: INV-0042  Total: 1,250.00", ElementType.KEY_VALUE if hasattr(ElementType, "KEY_VALUE")
                else ElementType.PARAGRAPH),
               ("Q3. Explain photosynthesis. (5 marks)", ElementType.LIST),
               ("Quarterly revenue grew 4% year on year.", ElementType.PARAGRAPH),
               ("Name: ____  Date of birth: ____", ElementType.TABLE)]
    elements = [el(t, et, f"E{i}") for i, (t, et) in enumerate(samples)]
    ClassificationService(settings(), rules=AllAmbiguous(), backend=b).classify(elements)
    assert len(fake.chat_payloads) == 4
    assert all(p["options"] == fake.chat_payloads[0]["options"] for p in fake.chat_payloads)
    assert all(p["messages"][0]["content"] == SYSTEM_PROMPT for p in fake.chat_payloads)


def test_legacy_request_constant_matches_settings_defaults():
    s = Settings(_env_file=None)
    assert LEGACY_REQUEST == {"temperature": s.llm_temperature, "seed": s.llm_seed,
                              "max_input_chars": s.llm_max_input_chars}
