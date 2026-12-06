"""Score frozen predictive distributions against independent observed trial estimates."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
Z = norm.ppf(0.975)
SIMPLE = ["unchanged", "empirical", "predictive_t"]


def clinical_effect(row):
    if row.measure == "risk_ratio_counts":
        e, n, c, m = row.active_events, row.active_n, row.control_events, row.control_n
        if not (0 < e < n and 0 < c < m):
            raise ValueError("Invalid participant counts")
        benefit = -np.log((e / n) / (c / m))
        se = np.sqrt(1 / e - 1 / n + 1 / c - 1 / m)
    else:
        values = np.array([row.lower95, row.estimate, row.upper95])
        if not np.isfinite(values).all() or not np.all(np.diff(values) > 0):
            raise ValueError("Invalid published interval")
        if row.measure == "recurrent_rate_ratio":
            if values.min() <= 0:
                raise ValueError("Invalid rate ratio")
            values = -np.log(values)[::-1]
        elif row.measure != "annual_cognitive_z":
            raise ValueError(f"Unknown measure {row.measure}")
        benefit = values[1]
        se = (values[2] - values[0]) / (2 * Z)
    return benefit, se


def observed_pairs():
    historical = pd.read_csv(ROOT / "historical_checks.csv")
    training = pd.read_csv(ROOT / "development.csv")
    if (
        len(historical) != 4
        or historical.study.nunique() != 4
        or historical.disease.nunique() != 1
        or set(historical.disease) & set(training.disease)
    ):
        raise ValueError("Invalid disease holdout")
    observed = historical.assign(panel="historical").to_dict("records")
    fresh = pd.read_csv(ROOT / "clinical_trials.csv").set_index(
        "trial", verify_integrity=True
    )
    for row in pd.read_csv(ROOT / "clinical_pairs.csv").itertuples():
        a, b = fresh.loc[row.index_trial], fresh.loc[row.comparison_trial]
        if a.measure != b.measure or row.index_trial == row.comparison_trial:
            raise ValueError(
                "Comparison requires separate trials on matching effect scales"
            )
        x, s = clinical_effect(a)
        y, t = clinical_effect(b)
        observed.append(
            {
                "panel": row.panel,
                "study": row.study,
                "index_trial": row.index_trial,
                "comparison_trial": row.comparison_trial,
                "index_benefit": x,
                "comparison_benefit": y,
                "index_se": s,
                "comparison_se": t,
            }
        )
    return observed


def crps(draws, outcome):
    # Half the mean pairwise absolute distance, evaluated in sorted order.
    n = len(draws)
    weights = 2 * np.arange(1, n + 1) - n - 1
    return np.abs(draws - outcome).mean() - np.dot(weights, draws) / n**2


def scores():
    distributions = pd.read_csv(ROOT / "distributions.csv")
    if len(distributions) != 1000 or not np.allclose(
        distributions.pop("quantile"), (np.arange(1000) + 0.5) / 1000
    ):
        raise ValueError("Incomplete forecast grid")
    result = []
    for p in observed_pairs():
        a, b = p["index_benefit"], p["comparison_benefit"]
        scale = np.hypot(p["index_se"], p["comparison_se"])
        drift = (b - a) / scale
        for method in distributions:
            draws = distributions[method].to_numpy()
            if not np.isfinite(draws).all() or (np.diff(draws) < 0).any():
                raise ValueError("Invalid quantiles")
            # The grid contains masses at the midpoint of each probability bin.
            lo, mid, hi = np.interp(
                [0.1, 0.5, 0.9], (np.arange(len(draws)) + 0.5) / len(draws), draws
            )
            result.append(
                {
                    "panel": p["panel"],
                    "study": p["study"],
                    "index_trial": p["index_trial"],
                    "comparison_trial": p["comparison_trial"],
                    "method": method,
                    "observed_drift": drift,
                    "crps": crps(draws, drift),
                    "absolute_median_error": abs(mid - drift),
                    "within80": (lo <= drift <= hi),
                    "index_benefit": a,
                    "comparison_benefit": b,
                    "conditional_precision": scale,
                    "predicted_benefit": a + scale * mid,
                    "predicted_lo80": a + scale * lo,
                    "predicted_hi80": a + scale * hi,
                }
            )
    return pd.DataFrame(result)


def decision(rows):
    table = (
        rows.groupby(["panel", "method"], sort=False)
        .agg(
            programs=("study", "nunique"),
            mean_crps=("crps", "mean"),
            mean_absolute_median_error=("absolute_median_error", "mean"),
            coverage80=("within80", "mean"),
        )
        .reset_index()
    )
    summary = table.set_index(["panel", "method"])
    better = {}
    for panel, n in [("historical", 4), ("clinical", 1)]:
        group = summary.loc[panel]
        if (group.programs != n).any():
            raise ValueError("Unexpected number of independent program pairs")
        better[panel] = bool(
            group.loc["primary", "mean_crps"] < group.loc[SIMPLE, "mean_crps"].min()
        )
    clinical = summary.loc["clinical"]
    no_worse = bool(
        clinical.loc["primary", "mean_absolute_median_error"]
        <= clinical.loc["unchanged", "mean_absolute_median_error"]
    )
    gate = pd.DataFrame(
        [
            {
                "beats_baselines_historical": better["historical"],
                "beats_baselines_clinical": better["clinical"],
                "median_no_worse_than_unchanged": no_worse,
                "advance": all(better.values()) and no_worse,
            }
        ]
    )
    return table, gate


if __name__ == "__main__":
    results = scores()
    summary, gate = decision(results)
    for frame, name in [
        (results, "scores.csv"),
        (summary, "summary.csv"),
        (gate, "decision.csv"),
    ]:
        frame.to_csv(ROOT / name, index=False, float_format="%.12g")
