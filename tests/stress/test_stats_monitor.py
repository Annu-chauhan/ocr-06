"""Percentiles and the RAM guard / resource monitor."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.stress.monitor import ResourceMonitor
from tests.stress.stats import percentile, rate, summarize


def test_percentiles_match_linear_interpolation():
    data = list(range(1, 101))  # 1..100
    assert percentile(data, 50) == pytest.approx(50.5)
    assert percentile(data, 90) == pytest.approx(90.1)
    assert percentile(data, 99) == pytest.approx(99.01)
    assert percentile([7.0], 95) == 7.0
    assert percentile([], 50) is None


def test_summarize_and_rate():
    s = summarize([1.0, 2.0, 3.0, 4.0])
    assert s["count"] == 4 and s["mean"] == 2.5 and s["p50"] == 2.5 and s["max"] == 4.0
    assert summarize([])["count"] == 0 and summarize([])["p95"] is None
    assert rate(10, 5) == 2.0 and rate(10, 0) is None


class FakeVM:
    def __init__(self, *values: float) -> None:
        self.values, self.i = list(values), 0

    def __call__(self):
        v = self.values[min(self.i, len(self.values) - 1)]
        self.i += 1
        return SimpleNamespace(percent=v, total=16 * 2**30, available=16 * 2**30 * (1 - v / 100))


def test_soft_threshold_stops_submissions_without_stopping_the_server():
    stopped = []
    m = ResourceMonitor(ram_soft_pct=85, ram_critical_pct=92, vm=FakeVM(70, 86, 80),
                        on_critical=lambda: stopped.append(1))
    m.set_phase("p1")
    m.check()
    assert m.may_submit
    m.check()
    assert not m.may_submit and not stopped
    m.check()  # RAM fell again: still no new submissions in this run
    assert not m.may_submit
    assert [e["event"] for e in m.events if e["event"].startswith("ram")] == ["ram_soft"]


def test_critical_threshold_stops_the_isolated_server_once():
    stopped = []
    m = ResourceMonitor(ram_soft_pct=85, ram_critical_pct=92, vm=FakeVM(93, 95),
                        on_critical=lambda: stopped.append(1))
    m.check()
    m.check()
    assert stopped == [1] and m.critical_tripped.is_set() and not m.may_submit


def test_samples_are_summarised_per_phase():
    m = ResourceMonitor(vm=FakeVM(50, 60, 70, 80))
    m.set_phase("a")
    m.sample()
    m.sample()
    m.set_phase("b")
    m.sample()
    by = m.by_phase()
    assert set(by) == {"a", "b"} and by["a"]["samples"] == 2
    assert by["a"]["system_ram_pct"]["peak"] == 60 and by["b"]["system_ram_pct"]["peak"] == 70
    for key in ("server_cpu_pct", "server_rss_mb", "ollama_cpu_pct", "ollama_rss_mb", "system_cpu_pct"):
        assert key in by["a"]
