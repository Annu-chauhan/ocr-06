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


# ---------------- Stage 6/7: accuracy, selection rule, rotated scans ----------------

def test_cer_wer_formulas_and_accuracy():
    ref = "The total is 120 EUR"
    # CER = (S + D + I) / reference characters: 1 substitution in 20 characters
    assert ob.cer("The total is 12O EUR", ref) == pytest.approx(1 / 20)
    assert ob.character_accuracy("The total is 12O EUR", ref) == pytest.approx(95.0)
    # WER = (S + D + I) / reference words: 1 substitution + 1 deletion in 5 words
    assert ob.wer("The total 12O EUR", ref) == pytest.approx(2 / 5)
    assert ob.word_accuracy("The total 12O EUR", ref) == pytest.approx(60.0)
    # insertions can push the error above 1: accuracy is floored at 0
    assert ob.wer("a b c d e f", "x") == 6.0 and ob.word_accuracy("a b c d e f", "x") == 0.0
    # normalization policy: NFKC, '|' removed, whitespace collapsed, case and punctuation kept
    assert ob.cer("ﬁle  |  name\n", "file name") == 0.0
    assert ob.cer("File", "file") == pytest.approx(0.25) and ob.cer("file.", "file") == pytest.approx(0.25)


def _summary(cers: dict[str, dict[str, float]]) -> dict:
    out = {}
    for name, by_variant in cers.items():
        rows = {v: {"cer": c, "wer": c * 1.5} for v, c in by_variant.items()}
        scans = [c for v, c in by_variant.items() if v.startswith("scan_")]
        rows["SCANS"] = {"cer": sum(scans) / len(scans), "wer": 1.5 * sum(scans) / len(scans),
                         "ocr_mean_word_confidence": 99.0 if name == "confident_but_wrong" else 50.0}
        out[name] = rows
    return out


def test_recommend_uses_cer_only_and_rejects_regressions():
    summary = _summary({
        "baseline": {"scan_clean": 0.10, "scan_degraded": 0.30},
        "better": {"scan_clean": 0.08, "scan_degraded": 0.20},
        "best_mean_but_regresses": {"scan_clean": 0.15, "scan_degraded": 0.01},  # clean +0.05 -> rejected
        "confident_but_wrong": {"scan_clean": 0.12, "scan_degraded": 0.31},  # highest confidence, worse CER
    })
    rec = ob.recommend(summary)
    assert rec["recommended"] == "better"
    assert "best_mean_but_regresses" in rec["rejected_for_regression"]
    assert rec["ranking"].index("baseline") < rec["ranking"].index("confident_but_wrong")
    assert "confidence not used" in rec["rule"]


def test_rotated_scan_variants_keep_page_shape(tmp_path):
    import pymupdf
    src = tmp_path / "src.pdf"
    doc = pymupdf.open()
    doc.new_page(width=595, height=842).insert_text((50, 60), "Upright text line", fontsize=12)
    doc.save(src)
    rng = __import__("numpy").random.default_rng(0)
    shapes = {}
    for variant in ("scan_rot90", "scan_rot180", "scan_rot270", "scan_clean"):
        out = pymupdf.open()
        with pymupdf.open(src) as d:
            ob._degrade(d[0], out, ob.SCAN_VARIANTS[variant], rng)
        shapes[variant] = (round(out[0].rect.width), round(out[0].rect.height))
    assert shapes["scan_rot90"] == shapes["scan_rot270"] == (842, 595)  # sideways: landscape page
    assert shapes["scan_rot180"] == shapes["scan_clean"] == (595, 842)
