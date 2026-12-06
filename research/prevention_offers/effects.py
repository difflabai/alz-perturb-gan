"""Absolute observed event differences per 1,000 participants in each trial."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
# Positive differences favor the randomized intervention.
SIGN = -1


def effects(rows):
    a, n = rows.active_events, rows.active_n
    b, m = rows.control_events, rows.control_n
    if (
        rows.study.duplicated().any()
        or rows.empty
        or not ((a > 0) & (a < n) & (b > 0) & (b < m)).all()
    ):
        raise ValueError("Expected distinct trials with valid event counts")
    active, control = a / n, b / m
    return rows.assign(
        effect=1000 * SIGN * (active - control),
        variance=1e6 * (active * (1 - active) / n + control * (1 - control) / m),
    )


def references(source):
    x, w = source.effect, 1 / source.variance
    fixed = np.average(x, weights=w)
    q = (w * (x - fixed) ** 2).sum()
    tau2 = max(0, (q - (len(x) - 1)) / (w.sum() - (w * w).sum() / w.sum()))
    return {
        "zero": 0.0,
        "mean": x.mean(),
        "median": x.median(),
        "fixed_effect": fixed,
        "random_effects": np.average(x, weights=1 / (source.variance + tau2)),
    }
