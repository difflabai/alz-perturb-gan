"""Bound an external control forecast using the target's published baseline moments."""

import json

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from source import ROOT


def constraint_set(baseline, target, use_sd):
    mu = target["control_baseline_mean"]
    centered = baseline - mu
    scale = np.ptp(baseline)
    z = centered / scale
    rows = [np.ones(len(z)), z]
    rhs = [1.0, 0.0]
    if use_sd:
        n = target["control_n"]
        rows.append(z**2)
        rhs.append((n - 1) / n * (target["control_baseline_sd"] / scale) ** 2)
    return np.array(rows), np.array(rhs)


def limits(y, constraints):
    a, b = constraints
    fits = [
        linprog(sign * y, A_eq=a, b_eq=b, bounds=(0, None), method="highs")
        for sign in [1, -1]
    ]
    if all(fit.status == 2 for fit in fits):
        return None
    for fit in fits:
        if not fit.success or not np.allclose(a @ fit.x, b, atol=1e-7):
            raise RuntimeError(f"Unable to verify linear program: {fit.message}")
    return float(fits[0].fun), float(-fits[1].fun)


def evaluate(curves, target):
    x = curves.baseline.to_numpy()
    mu, sd, n = (
        target["control_baseline_mean"],
        target["control_baseline_sd"],
        target["control_n"],
    )
    # The endpoints of the source range attain this bound, even on a continuous grid.
    max_variance = (
        (x.max() - mu) * (mu - x.min()) if x.min() <= mu <= x.max() else np.nan
    )
    support = dict(
        source_min=x.min(),
        source_max=x.max(),
        distinct_source_baselines=len(x),
        target_control_n=n,
        target_mean=mu,
        target_sd=sd,
        maximum_sample_sd_at_target_mean=np.sqrt(max_variance * n / (n - 1)),
    )
    predictions, comparisons = [], []
    for use_sd, label in [(False, "mean"), (True, "mean_and_sd")]:
        constraints = constraint_set(x, target, use_sd)
        possible = limits(np.zeros_like(x), constraints) is not None
        support["feasible_" + label] = possible
        if not possible:
            continue
        for method, curve in curves.drop(columns="baseline").items():
            low, high = limits(curve.to_numpy(), constraints)
            predictions.append(
                dict(
                    moment_constraints=label,
                    method=method,
                    lower_change=low,
                    upper_change=high,
                )
            )
            for visit in target["visits"]:
                actual = visit["control_change"]
                comparisons.append(
                    dict(
                        visit=visit["visit"],
                        moment_constraints=label,
                        method=method,
                        control_change=actual,
                        actual_minus_forecast_low=actual - high,
                        actual_minus_forecast_high=actual - low,
                        min_absolute_control_error=max(low - actual, actual - high, 0),
                        active_change=visit["active_change"],
                        historical_contrast_low=visit["active_change"] - high,
                        historical_contrast_high=visit["active_change"] - low,
                        trial_active_minus_control=visit["trial_contrast"],
                        trial_low95=visit["trial_low95"],
                        trial_high95=visit["trial_high95"],
                    )
                )
    return pd.DataFrame([support]), pd.DataFrame(predictions), pd.DataFrame(comparisons)


if __name__ == "__main__":
    spec = json.loads((ROOT / "target.json").read_text())
    curves = pd.read_csv(ROOT / "curves.csv")
    tables = evaluate(curves, spec)
    for name, frame in zip(
        ["feasibility", "forecast_bounds", "target_comparisons"], tables
    ):
        frame.to_csv(ROOT / f"{name}.csv", index=False, float_format="%.9f")
