"""Compare frozen predictions with the independent trial's reported effects."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent


def wilson(events, n):
    if not (0 <= events <= n and n > 0):
        raise ValueError("Invalid event count")
    p = events / n
    z = norm.ppf(0.975)
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return center - half, center + half


def risk_difference(a, n, c, m):
    p, q = a / n, c / m
    al, ah = wilson(a, n)
    cl, ch = wilson(c, m)
    return np.array(
        [p - q - np.hypot(p - al, ch - q), p - q, p - q + np.hypot(ah - p, q - cl)]
    )


def observed(d, target):
    if d["measure"] == "person":
        contrast = risk_difference(
            target["events"],
            target["n"],
            d["target_control_events"],
            d["target_control_n"],
        )
        interval = np.sort(d["scale"] * d["direction"] * contrast)
        return interval[1], interval, "randomized risk difference"
    p = d["target_control_rate"]
    interval = np.sort(
        d["scale"]
        * d["direction"]
        * p
        * (np.array([target["ratio_low"], target["ratio"], target["ratio_high"]]) - 1)
    )
    raw = d["scale"] * d["direction"] * (target["rate"] - p)
    return raw, interval, "adjusted rate ratio at observed placebo rate"


def evaluate(d, target, forecasts):
    actual, interval, basis = observed(d, target)
    primary = forecasts[
        forecasts.baseline_factor.eq(1) & forecasts.target_to_index_se.eq(1)
    ].copy()
    primary["observed_raw_benefit"] = actual
    primary["absolute_error"] = (primary.median_benefit - actual).abs()
    simple = primary[
        primary.method.isin(["no_effect", "absolute", "relative", "half_log"])
    ]
    primary["beats_all_simple"] = primary.absolute_error < simple.absolute_error.min()
    rows = []
    for threshold in d["thresholds"]:
        decision = (
            "lower limit above"
            if interval[0] > threshold
            else "upper limit below"
            if interval[2] < threshold
            else "unresolved"
        )
        for row in primary.itertuples():
            rows.append(
                {
                    "threshold": threshold,
                    "method": row.method,
                    "forecast_reaches": bool(row.median_benefit >= threshold),
                    "observed_raw_benefit": actual,
                    "observed_interval_basis": basis,
                    "observed_low95": interval[0],
                    "observed_interval_center": interval[1],
                    "observed_high95": interval[2],
                    "evidence_relative_to_threshold": decision,
                }
            )
    return primary, pd.DataFrame(rows)


if __name__ == "__main__":
    d = json.loads((ROOT / "design.json").read_text())
    t = json.loads((ROOT / "target.json").read_text())
    forecasts = pd.read_csv(ROOT / "forecasts.csv")
    scores, thresholds = evaluate(d, t, forecasts)
    scores.to_csv(ROOT / "scores.csv", index=False, float_format="%.12g")
    thresholds.to_csv(ROOT / "thresholds.csv", index=False, float_format="%.12g")
