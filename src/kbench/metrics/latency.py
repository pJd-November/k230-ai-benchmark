"""Dependency-free latency summary utilities."""

from __future__ import annotations

from statistics import fmean
from typing import Iterable, Sequence


def percentile(sorted_values: list[float], percent: float) -> float:
    if not sorted_values:
        raise ValueError("at least one latency sample is required")
    if not 0 <= percent <= 100:
        raise ValueError("percentile must be between 0 and 100")
    if len(sorted_values) == 1:
        return float(sorted_values[0])

    position = (len(sorted_values) - 1) * percent / 100
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction


def summarize_latency(
    samples_ms: Iterable[float],
    percentiles: Sequence[float] = (50, 95, 99),
) -> dict[str, float | int]:
    values = sorted(float(value) for value in samples_ms)
    if not values:
        raise ValueError("at least one latency sample is required")
    if any(value < 0 for value in values):
        raise ValueError("latency samples cannot be negative")
    summary: dict[str, float | int] = {
        "count": len(values),
        "mean_ms": fmean(values),
        "min_ms": values[0],
        "max_ms": values[-1],
    }
    for percent in percentiles:
        label = f"p{percent:g}_ms"
        summary[label] = percentile(values, percent)
    return summary
