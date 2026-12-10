"""Latency statistics (linear-interpolated percentiles, same definition as numpy's default)."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable


def percentile(values: Iterable[float], p: float) -> float | None:
    data = sorted(values)
    if not data:
        return None
    if not 0 <= p <= 100:
        raise ValueError("p must be 0..100")
    k = (len(data) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return data[lo] + (data[hi] - data[lo]) * (k - lo)


def summarize(values: Iterable[float], digits: int = 3) -> dict[str, float | int | None]:
    data = [float(v) for v in values if v is not None]
    if not data:
        return {"count": 0, "mean": None, "min": None, "max": None, "p50": None, "p90": None, "p95": None, "p99": None}

    def r(x: float | None) -> float | None:
        return None if x is None else round(x, digits)

    return {
        "count": len(data),
        "mean": r(statistics.fmean(data)),
        "min": r(min(data)),
        "max": r(max(data)),
        **{f"p{p}": r(percentile(data, p)) for p in (50, 90, 95, 99)},
    }


def rate(count: float, seconds: float) -> float | None:
    return round(count / seconds, 4) if seconds > 0 else None
