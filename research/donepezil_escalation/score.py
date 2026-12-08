"""Evaluate marginal forecasts against the recorded counts within each trial arm."""

import math

import numpy as np
import pandas as pd
from data import HERE, save
from scipy.stats import binomtest


def contrast(a, n, b, m):
    p, q = a / n, b / m
    l1, u1 = binomtest(int(a), int(n)).proportion_ci(method="wilson")
    l2, u2 = binomtest(int(b), int(m)).proportion_ci(method="wilson")
    return {
        "risk_a": p,
        "risk_b": q,
        "difference": p - q,
        "lower95": p - q - math.hypot(p - l1, u2 - q),
        "upper95": p - q + math.hypot(u1 - p, q - l2),
        "risk_ratio": p / q if q else np.nan,
    }


def effects(counts):
    results = []
    for event, group in counts.groupby("event", sort=False):
        g = group.set_index("arm")
        a, b = g.loc["intermediate_15"], g.loc["alternating"]
        direct = g.loc["direct"]
        for name, k, n in [
            ("intermediate_15", a.cases, a.n),
            ("alternating", b.cases, b.n),
            ("either_intermediate", a.cases + b.cases, a.n + b.n),
        ]:
            results.append(
                {
                    "event": event,
                    "strategy": name,
                    "cases": k,
                    "n": n,
                    "direct_cases": direct.cases,
                    "direct_n": direct.n,
                    **contrast(k, n, direct.cases, direct.n),
                }
            )
    return pd.DataFrame(results)


def score(counts, observed, write):
    forecasts = pd.read_csv(HERE / "forecasts.csv")
    if missing := set(forecasts.event) - set(counts.event):
        print("Endpoints without comparable held counts:", sorted(missing))
    comparison = forecasts.merge(counts, on="event", validate="many_to_many")
    direct = counts[counts.arm.eq("direct")].set_index("event")
    comparison["observed"] = comparison.cases / comparison.n
    comparison["risk"] = np.where(
        comparison.arm.eq("direct"), comparison.direct, comparison.intermediate
    )
    comparison["absolute_error"] = abs(comparison.risk - comparison.observed)
    comparison["brier"] = (
        comparison.observed * (1 - comparison.risk) ** 2
        + (1 - comparison.observed) * comparison.risk**2
    )
    comparison["local_direct"] = comparison.event.map(direct.cases / direct.n)
    comparison["local_slow"] = (
        comparison.local_direct
        * comparison.odds_ratio
        / (
            1
            - comparison.local_direct
            + comparison.local_direct * comparison.odds_ratio
        )
    )
    comparison["local_absolute_error"] = abs(
        comparison.local_slow - comparison.observed
    ).where(~comparison.arm.eq("direct"))
    save(
        comparison[
            [
                "event",
                "method",
                "arm",
                "cases",
                "n",
                "observed",
                "risk",
                "absolute_error",
                "brier",
                "local_direct",
                "local_slow",
                "local_absolute_error",
            ]
        ],
        "external_risks",
        write,
    )
    target = observed[
        observed.event.eq("Nausea") & observed.strategy.eq("either_intermediate")
    ].iloc[0]
    scores = []
    for method, g in comparison.groupby("method", sort=False):
        nausea = g[g.event.eq("Nausea")].iloc[0]
        scores.append(
            {
                "method": method,
                "scored_arms": len(g),
                "mean_absolute_error": g.absolute_error.mean(),
                "mean_brier": g.brier.mean(),
                "local_titration_mae": g.local_absolute_error.mean(),
                "predicted_nausea_difference": nausea.slow_minus_direct,
                "observed_nausea_difference": target.difference,
                "nausea_contrast_error": abs(
                    nausea.slow_minus_direct - target.difference
                ),
                "local_nausea_difference": nausea.local_slow - nausea.local_direct,
            }
        )
    save(pd.DataFrame(scores), "scores", write)
