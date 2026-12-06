"""Summarize policy evidence and size a fixed-treatment replication scenario."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, hypergeom

ROOT = Path(__file__).resolve().parent


def exact_power(n, p0, p1):
    """Power of a two-sided Fisher test at 5% for equal allocation.

    With equal arm sizes the conditional null is symmetric about half the
    total successes. The two-sided exact tail is twice its smaller tail.
    """
    successes = np.arange(2 * n + 1)
    atom = hypergeom.ppf(0.025, 2 * n, successes, n).astype(int)
    lower = atom - (hypergeom.cdf(atom, 2 * n, successes, n) > 0.025 + 1e-14)
    i = np.arange(n + 1)
    j = i[:, None]
    total = i + j
    reject = (j <= lower[total]) | (i <= lower[total])
    return float(binom.pmf(i, n, p0) @ reject @ binom.pmf(i, n, p1))


def planning(counts):
    control = counts[counts.arm == "comparator"]
    p0 = float(control.events.sum() / control.total.sum())
    scenarios = []
    for delta in (0.10, 0.15):
        p1 = p0 + delta
        for n in range(10, 1001, 10):
            power = exact_power(n, p0, p1)
            if power >= 0.80:
                scenarios.append(
                    dict(
                        control=p0,
                        active=p1,
                        absolute_difference=delta,
                        per_arm=n,
                        total=2 * n,
                        power=power,
                    )
                )
                break
        else:
            raise ValueError("Planning target beyond grid")
    return scenarios


def main():
    values = pd.read_csv(ROOT / "policy_values.csv")
    contrasts = values[values.estimand.isin(["comparator", "active"])]
    decisions = []
    for (method, threshold), g in contrasts[
        contrasts.method.isin(["primary", "challenger", "empirical"])
    ].groupby(["method", "threshold"]):
        if len(g) != 4:
            raise ValueError("Expected paired comparisons in both halves")
        decisions.append(
            dict(
                method=method,
                threshold=float(threshold),
                improved_over_both_in_both_halves=bool((g.simultaneous_low > 0).all()),
            )
        )
    reference = contrasts[
        contrasts.method.isin(
            ["comparator", "active", "active_lower_only", "active_upper_only"]
        )
    ]
    frontier = []
    for half, g in reference.groupby("half_trained"):
        largest = g.groupby("method")[["documented", "simultaneous_high"]].min().max()
        frontier.append(
            dict(
                half_trained=int(half),
                best_observed_gain_over_best_uniform=float(largest.documented),
                simultaneous_upper_for_best_gain=float(largest.simultaneous_high),
            )
        )
    counts = pd.read_csv(ROOT / "evaluation_counts.csv")
    result = dict(
        promotion=decisions,
        possible_rules=frontier,
        uniform_trial_planning=planning(counts),
    )
    (ROOT / "decision.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
