"""Exactly average held-out forecasts over disjoint within-trial pilot samples."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

ROOT = Path(__file__).resolve().parent


def arm_splits(events, total, m, prior, weight, update):
    if not (0 <= events <= total and 0 <= m < total and 0 <= prior <= 1 and weight > 0):
        raise ValueError("invalid pilot size, prior or event count")
    observed = np.arange(max(0, m - (total - events)), min(m, events) + 1)
    prob = hypergeom.pmf(observed, total, events, m)
    if not np.isclose(prob.sum(), 1):
        raise ValueError("incomplete pilot support")
    forecast = (observed + weight * prior) / (m + weight)
    if not update:
        forecast = np.full(len(observed), prior)
    heldout = (events - observed) / (total - m)
    brier = heldout * (1 - forecast) ** 2 + (1 - heldout) * forecast**2
    return prob, forecast, heldout, prob @ brier


def evaluate(counts, priors, m, w, *, update=True):
    reduced, continued = (
        arm_splits(*counts[arm], m, getattr(priors, arm), w, update)
        for arm in ["reduced", "continued"]
    )
    joint = np.outer(reduced[0], continued[0])
    forecast = reduced[1][:, None] - continued[1][None, :]
    observed = reduced[2][:, None] - continued[2][None, :]
    error = forecast - observed
    return {
        "brier": (reduced[3] + continued[3]) / 2,
        "risk_difference_rmse": np.sqrt(np.sum(joint * error**2)),
        "mean_forecast_difference": np.sum(joint * forecast),
        "false_reassurance_split_fraction": np.sum(
            joint * ((forecast < 0.05 - 1e-12) & (observed >= 0.05 - 1e-12))
        ),
    }


def main():
    later = pd.read_csv(ROOT / "later.csv")
    prior = pd.read_csv(ROOT / "priors.csv")
    earlier = pd.read_csv(ROOT / "earlier.csv")
    if (
        set(earlier.subgroup) & set(later.trial)
        or len(later) != 2
        or set(later.arm) != {"reduced", "continued"}
        or later.trial.nunique() != 1
    ):
        raise ValueError("expected two arms from an independent trial")
    counts = {r.arm: (r.events, r.total) for r in later.itertuples()}
    rows = []
    for row in prior.itertuples():
        for m in [0, 4, 8, 16]:
            weights = (
                [1, 4, 8]
                if m == 8 and row.method != "pilot_only"
                else [row.prior_weight]
            )
            for w in weights:
                rows.append(
                    {
                        "method": row.method,
                        "pilot_per_arm": m,
                        "weight": w,
                        "standard_weight": w == row.prior_weight,
                        **evaluate(counts, row, m, w),
                    }
                )
    scores = pd.DataFrame(rows)
    scores.to_csv(ROOT / "validation.csv", index=False, float_format="%.12g")
    comparisons = []
    for row in prior.itertuples():
        if row.method == "pilot_only":
            continue
        for m in [4, 8, 16]:
            subset = scores[
                (scores.method == row.method)
                & (scores.pilot_per_arm == m)
                & scores.standard_weight
            ].iloc[0]
            static = evaluate(counts, row, m, row.prior_weight, update=False)
            comparisons.append(
                {
                    "method": row.method,
                    "pilot_per_arm": m,
                    "fixed_brier": static["brier"],
                    "updated_brier": subset.brier,
                    "fixed_difference_rmse": static["risk_difference_rmse"],
                    "updated_difference_rmse": subset.risk_difference_rmse,
                }
            )
    pd.DataFrame(comparisons).to_csv(
        ROOT / "updating.csv", index=False, float_format="%.12g"
    )
    fixed = scores[(scores.pilot_per_arm == 8) & scores.standard_weight].set_index(
        "method"
    )
    results = {}
    for metric in ["brier", "risk_difference_rmse"]:
        baseline = fixed.drop(["primary", "challenger"])[metric]
        best = baseline.idxmin()
        results[metric] = {
            "best_reference": best,
            "primary": fixed.at["primary", metric],
            "reference": baseline[best],
            "primary_better": bool(
                fixed.at["primary", metric] < baseline[best] - 1e-12
            ),
        }
    results["passes_both"] = all(item["primary_better"] for item in results.values())
    (ROOT / "decision.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
