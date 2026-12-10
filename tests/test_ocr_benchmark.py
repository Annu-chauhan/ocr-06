"""OCR benchmark harness: metrics, config validation, and a small synthetic run in a temp directory."""

from __future__ import annotations

import json

import pytest

from src.evaluation import ocr_benchmark as ob
from src.evaluation import synthetic
from tests.conftest import requires_tesseract


def test_cer_wer_basics():
    assert ob.cer("hello world", "hello world") == 0.0
    assert ob.cer("hallo world", "hello world") == pytest.approx(1 / 11)
    assert ob.wer("hello there world", "hello world") == pytest.approx(0.5)
    assert ob.cer("a | b", "a b") == 0.0  # table separators are ignored
    assert ob.wer("", "two words") == 1.0


def test_reading_order_accuracy():
    ref = ["first line of text", "second line of text", "third line here"]
    assert ob.reading_order_accuracy(ref, ref) == 1.0
    assert ob.reading_order_accuracy(list(reversed(ref)), ref) == 0.0
    assert ob.reading_order_accuracy(["zzz"], ref) is None  # nothing matched => not measurable


def test_load_configs_validates(tmp_path):
    good = tmp_path / "c.json"
    good.write_text(json.dumps({"base": {}, "p6": {"ocr_psm": 6}}), encoding="utf-8")
    assert ob.load_configs(good)["p6"] == {"ocr_psm": 6}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"x": {"not_a_setting": 1}}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown settings"):
        ob.load_configs(bad)


def test_cli_exposes_ocr_benchmark():
    from src.main import build_parser, cmd_ocr_benchmark

    args = build_parser().parse_args(["ocr-benchmark", "--configs", "c.json"])
    assert args.command == "ocr-benchmark" and args.configs == "c.json" and callable(cmd_ocr_benchmark)


def test_config_overrides_are_validated(settings):
    assert ob._config_settings(settings, {"ocr_psm": 6}).ocr_psm == 6
    with pytest.raises(Exception):
        ob._config_settings(settings, {"ocr_threshold_window": 40})


@requires_tesseract
def test_small_benchmark_run_writes_a_new_directory(settings, monkeypatch):
    monkeypatch.setattr(ob, "SOURCES", {"question_paper": synthetic.make_question_paper})
    monkeypatch.setattr(ob, "SCAN_VARIANTS", {"scan_clean": ob.SCAN_VARIANTS["scan_clean"]})
    configs = {"baseline": {}, "psm6": {"ocr_psm": 6}}
    payload, root = ob.run_ocr_benchmark(settings, configs, log=lambda _m: None)
    assert root.parent == settings.evaluation_dir and root.name.startswith("ocr_run_")
    assert {p.name for p in root.iterdir()} == {"corpus", "results.json", "summary.json", "summary.md"}
    base = {(r["variant"], r["page"]): r for r in payload["pages"]["baseline"]}
    assert base[("digital", 1)]["cer"] < 0.05 and base[("digital", 1)]["ocr_mean_word_confidence"] is None
    scan = base[("scan_clean", 1)]
    assert scan["page_type"] == "SCANNED" and scan["cer"] < 0.2 and scan["ocr_mean_word_confidence"] > 70
    assert scan["reading_order_accuracy"] == 1.0 and not scan["unreliable_page"]
    assert set(payload["summary"]) == {"baseline", "psm6"} and "ALL" in payload["summary"]["baseline"]
    _, root2 = ob.run_ocr_benchmark(settings, {"baseline": {}}, log=lambda _m: None)
    assert root2 != root and (root / "results.json").exists()  # earlier run untouched
