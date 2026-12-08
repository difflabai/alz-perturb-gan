"""Score frozen resident forecasts and compare randomized care-home schedules."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from data import HERE, baseline, followup, table, visits
from scipy.stats import t


def contrast(rows, outcome):
    homes = rows.groupby(["sequence", "home"])[outcome].mean().dropna().reset_index()
    early, late = (homes.loc[homes.sequence.eq(s), outcome] for s in (1, 3))
    diff = early.mean() - late.mean()
    v1, v3 = early.var() / len(early), late.var() / len(late)
    df = (v1 + v3) ** 2 / (v1**2 / (len(early) - 1) + v3**2 / (len(late) - 1))
    margin = t.ppf(0.975, df) * np.sqrt(v1 + v3)
    loo = [early.drop(i).mean() - late.mean() for i in early.index] + [
        early.mean() - late.drop(i).mean() for i in late.index
    ]
    return {
        "early_homes": len(early),
        "late_homes": len(late),
        "early_mean": early.mean(),
        "late_mean": late.mean(),
        "difference": diff,
        "lo": diff - margin,
        "hi": diff + margin,
        "width": 2 * margin,
        "omit_home_min": min(loo),
        "omit_home_max": max(loo),
    }


def held_results(d, forecasts, lo, hi):
    b = baseline(d).loc[lambda x: x.sequence.ne(2)]
    x = b.merge(followup(d, lo, hi), on="id", how="left", validate="one_to_one")
    x = x.merge(
        forecasts, on=["id", "sequence", "home"], how="left", validate="one_to_one"
    )
    x["missing_death_flag"] = x.Total.isna() & x.death.eq(1)
    x["lower"] = x.Total.fillna(0)
    x["upper"] = x.Total.fillna(100)
    coverage = x.groupby(["sequence", "home"], as_index=False).agg(
        baseline_residents=("id", "size"),
        rated=("Total", "count"),
        forecasts=("ridge", "count"),
        rated_mean=("Total", "mean"),
        exposed_rated=("intervention", "sum"),
        missing_flagged_dead=("missing_death_flag", "sum"),
        lower=("lower", "mean"),
        upper=("upper", "mean"),
    )
    limits = coverage.groupby("sequence")[["lower", "upper"]].mean()
    bounds = {
        "low_early_minus_late": limits.at[1, "lower"] - limits.at[3, "upper"],
        "high_early_minus_late": limits.at[1, "upper"] - limits.at[3, "lower"],
    }
    contrasts = [dict(method="unadjusted", **contrast(x, "Total"))]
    # Change is defined for every resident with a measured baseline and six-month score.
    x["change"] = x.Total - x.baseline
    contrasts.append(dict(method="change", **contrast(x, "change")))
    keys = ["id", "sequence", "home"]
    accuracy = []
    for method in forecasts.columns.drop(keys):
        x["residual"] = x.Total - x[method]
        contrasts.append(dict(method=method, **contrast(x, "residual")))
        control = x.loc[x.sequence.eq(3), "residual"].dropna()
        accuracy.append(
            {
                "method": method,
                "late_n": len(control),
                "late_rmse": np.sqrt(np.mean(control**2)),
                "late_mae": control.abs().mean(),
            }
        )
    return (
        coverage,
        pd.DataFrame(contrasts),
        pd.DataFrame(accuracy),
        pd.DataFrame([bounds]),
    )


def period_means(d):
    x = d.dropna(subset=["Total"]).copy()
    quarters = np.arange(6)
    distance = np.abs(x.day.to_numpy()[:, None] - 90 * quarters)
    x["period"] = quarters[distance.argmin(axis=1)]
    x["distance"] = distance.min(axis=1)
    x = (
        x.loc[x.distance.le(45)]
        .sort_values(["id", "period", "distance", "day"])
        .drop_duplicates(["id", "period"])
    )
    x["dose"] = x.TInInt.clip(0, 90) / 90
    means = x.groupby(["sequence", "home", "period"], as_index=False).agg(
        total=("Total", "mean"), residents=("id", "size"), dose=("dose", "mean")
    )
    means["scheduled"] = means.period.gt(means.sequence).astype(int)
    return means


def fixed_effects(d, exposure, period):
    # Cluster sandwich with CR1 degrees-of-freedom correction on home-period observations.
    factors = ["home", "period"] if period else ["home"]
    blocks = [np.ones(len(d)), d[exposure].to_numpy()]
    blocks.extend(pd.get_dummies(d[k], drop_first=True).to_numpy() for k in factors)
    x = np.column_stack(blocks)
    y = d.total.to_numpy()
    n, k = x.shape
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    assert rank == k
    inv = np.linalg.inv(x.T @ x)
    scores = x * (y - x @ beta)[:, None]
    home_scores = pd.DataFrame(scores).groupby(d.home.to_numpy()).sum().to_numpy()
    g = len(home_scores)
    variance = (
        inv @ (home_scores.T @ home_scores) @ inv * (g / (g - 1)) * ((n - 1) / (n - k))
    )
    se = np.sqrt(variance[1, 1])
    # The protocol fixes the reference t distribution at 23 randomized homes minus one.
    margin = t.ppf(0.975, 22) * se
    return {
        "homes": g,
        "home_periods": n,
        "person_visits": int(d.residents.sum()),
        "estimate": beta[1],
        "se": se,
        "lo": beta[1] - margin,
        "hi": beta[1] + margin,
    }


def evaluate(cache, write):
    forecasts = pd.read_csv(HERE / "forecasts.csv", dtype={"id": str})
    d = visits(cache, "all")
    results = {
        f"{lo}-{hi}": held_results(d, forecasts, lo, hi)
        for lo, hi in [(145, 215), (120, 240)]
    }
    for i, name in enumerate(["coverage", "effects", "accuracy", "bounds"]):
        tab = pd.concat(
            [frames[i].assign(window=window) for window, frames in results.items()],
            ignore_index=True,
        )
        table(tab, name + ".csv", write)
    means = period_means(d)
    table(means, "home_periods.csv", write)
    mixed = means.groupby("period").scheduled.nunique().loc[lambda s: s.eq(2)].index
    rows = []
    for model, data, exposure, period in [
        ("home_only", means, "scheduled", False),
        ("home_period", means, "scheduled", True),
        ("observed_dose", means, "dose", True),
        ("overlap_periods", means.loc[means.period.isin(mixed)], "scheduled", True),
    ]:
        rows.append(dict(model=model, **fixed_effects(data, exposure, period)))
    table(pd.DataFrame(rows), "rollout.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    evaluate(a.cache, a.write)
