"""Score the archived forecasts against the two reserved randomized groups."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.api import OLS, add_constant

from forecast import PRIMARY, TARGETS
from source import DR, HERE, POST, baseline, outcome, table


def contrast(a, b):
    """Difference of two means and an unequal-variance t interval."""
    a, b = np.asarray(a), np.asarray(b)
    v1, v2 = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    difference = a.mean() - b.mean()
    if v1 + v2 == 0:
        return {"difference": difference, "low": difference, "high": difference}
    df = (v1 + v2) ** 2 / (v1**2 / (len(a) - 1) + v2**2 / (len(b) - 1))
    half = t.ppf(0.975, df) * np.sqrt(v1 + v2)
    return {
        "difference": difference,
        "low": difference - half,
        "high": difference + half,
    }


def randomization_p(change, n, observed):
    rng = np.random.default_rng(20261208)
    hits = 0
    for _ in range(50):
        # Sorting independent IID uniform labels gives 1,000 balanced allocations.
        idx = np.argsort(rng.random((1000, len(change))), axis=1)
        values = np.asarray(change)[idx]
        diffs = values[:, :n].mean(1) - values[:, n:].mean(1)
        hits += np.sum(abs(diffs) >= abs(observed) - 1e-12)
    return (hits + 1) / 50001


def score(cache, write):
    d = baseline(cache)
    followup = outcome(cache, d.index, POST).rename(columns=POST)
    bmap = {
        "delayed": DR,
        "total": "Total Pre",
        "immediate": "IR Pre",
        "hmse": "HMSE Pre",
        "cdr": "CDR Pre",
    }
    for metric, pre in bmap.items():
        d[metric] = followup[metric] - d[pre]
    d["gain_at_least_one"] = (d.delayed >= 1).astype(int)
    desc = []
    contrasts = []
    for metric in [*bmap, "gain_at_least_one"]:
        for name, group in d.groupby("arm"):
            s = group[metric]
            row = {
                "arm": name,
                "metric": metric,
                "n": len(s),
                "mean_change_or_rate": s.mean(),
            }
            if metric in bmap:
                row.update(
                    baseline=group[bmap[metric]].mean(),
                    followup=followup.loc[group.index, metric].mean(),
                )
            desc.append(row)
        for a, b in [
            (TARGETS[1], TARGETS[0]),
            (TARGETS[0], "training"),
            ("training", "advice"),
            (TARGETS[1], "advice"),
        ]:
            contrasts.append(
                {
                    "arm_1": a,
                    "arm_0": b,
                    "metric": metric,
                    **contrast(d.loc[d.arm == a, metric], d.loc[d.arm == b, metric]),
                }
            )
    table(pd.DataFrame(desc), "arms.csv", write)
    table(pd.DataFrame(contrasts), "randomized_contrasts.csv", write)

    target = d[d.arm.isin(TARGETS)]
    exercise = (target.arm == TARGETS[1]).to_numpy()
    delta = target.delayed.to_numpy()
    expected_gain = d.loc[d.arm == "training", "delayed"].mean()
    obs = contrast(delta[exercise], delta[~exercise])
    perm_p = randomization_p(delta, exercise.sum(), obs["difference"])
    model = OLS(
        followup.loc[target.index, "delayed"],
        add_constant(
            pd.DataFrame(
                {"exercise": exercise.astype(int), "baseline": target[DR]},
                index=target.index,
            )
        ),
    ).fit(cov_type="HC3", use_t=True)
    lo, hi = model.conf_int().loc["exercise"]
    table(
        pd.DataFrame(
            [
                {"analysis": "change", "randomization_p": perm_p, **obs},
                {
                    "analysis": "baseline_adjusted_HC3",
                    "difference": model.params["exercise"],
                    "low": lo,
                    "high": hi,
                },
            ]
        ),
        "exercise_effect.csv",
        write,
    )
    f = pd.read_csv(HERE / "forecasts.csv")
    weights = f.pivot(index="sheet_row", columns="method", values="priority").loc[
        target.index
    ]
    np.testing.assert_allclose(weights.sum(), 15)
    baselines = [
        "training_mean",
        "baseline_recall",
        "training_nearest3",
        "training_ridge",
    ]
    policies, errors, groups = [], [], []
    for method, rows in f.groupby("method", sort=False):
        rows = rows.set_index("sheet_row").loc[target.index]
        assert len(rows) == 30 and rows.predicted.between(0, 10).all()
        w = rows.priority.to_numpy()
        for name in TARGETS:
            pick = target.arm == name
            obs_y = followup.loc[target.index[pick], "delayed"]
            prediction = rows.loc[pick, "predicted"]
            errors.append(
                {
                    "method": method,
                    "arm": name,
                    "n": pick.sum(),
                    "mae": (prediction - obs_y).abs().mean(),
                    "bias": (prediction - obs_y).mean(),
                    "forecast_min": prediction.min(),
                    "forecast_max": prediction.max(),
                }
            )
            for subset, weight in [("priority", w[pick]), ("remaining", 1 - w[pick])]:
                groups.append(
                    {
                        "method": method,
                        "arm": name,
                        "subset": subset,
                        "effective_slots": weight.sum(),
                        "weighted_mean_change": np.average(delta[pick], weights=weight)
                        if weight.sum()
                        else np.nan,
                    }
                )
        ref = baselines if method == PRIMARY else ["training_mean"]
        for comparison in ref:
            for center, offset in [("raw", 0.0), ("training_arm_mean", expected_gain)]:
                gain = (w - weights[comparison].to_numpy()) * (delta - offset)
                policies.append(
                    {
                        "method": method,
                        "reference": comparison,
                        "center": center,
                        **contrast(gain[exercise], gain[~exercise]),
                    }
                )
    table(pd.DataFrame(policies), "prioritization.csv", write)
    table(pd.DataFrame(errors), "forecast_error.csv", write)
    table(pd.DataFrame(groups), "slot_outcomes.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    score(args.cache, args.write)
