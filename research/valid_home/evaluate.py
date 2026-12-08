"""Evaluate the frozen therapy offers with randomized assignments and family outcomes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from data import HERE, baseline, outcomes, table

VISITS = (12, 26, 52)
BOOT = 4000
TOL = 0.001


def weights(d):
    """Resample treated therapists and control families, keeping the original arm shares."""
    rng = np.random.default_rng(23811)
    w = np.zeros((BOOT, len(d)))
    for idx in d.groupby("arm").indices.values():
        codes, index = np.unique(d.cluster.to_numpy()[idx], return_inverse=True)
        sizes = rng.multinomial(len(codes), np.full(len(codes), 1 / len(codes)), BOOT)
        copies = sizes[:, index]
        w[:, idx] = copies / copies.sum(axis=1, keepdims=True) * len(idx) / len(d)
    return w


def ci(draw):
    return tuple(np.quantile(draw, [0.025, 0.975]))


def compare(d, q, w):
    summaries = {}
    for arm in [0, 1]:
        values = np.asarray(q, dtype=float)
        use = (d.arm.to_numpy() == arm) & np.isfinite(values)
        num = w[:, use] @ values[use]
        den = w[:, use].sum(axis=1)
        boot = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
        summaries[arm] = values[use].mean(), boot, int(use.sum())
    change = summaries[1][0] - summaries[0][0]
    draws = summaries[1][1] - summaries[0][1]
    return (
        summaries[0][2],
        summaries[1][2],
        summaries[0][0],
        summaries[1][0],
        change,
        *ci(draws[np.isfinite(draws)]),
    )


def policy(d, f, write):
    d = d[d.held].merge(f, on="id", validate="one_to_one").reset_index(drop=True)
    assert len(d) == len(f)
    w = weights(d)
    a = d.arm.to_numpy()
    prop = a.mean()
    offers = {c[6:]: d[c].to_numpy() for c in f if c.startswith("offer_")}
    offers.update(all=np.ones(len(d)), none=np.zeros(len(d)))
    primary = offers["primary_3000"]
    y = d.change26.le(TOL).to_numpy(float)
    missing = d.change26.isna().to_numpy()
    errors, values, contrasts, subgroups = [], [], [], []
    for c in f:
        if c.endswith("_0"):
            m = c[:-2]
            pred = np.where(a, d[m + "_1"], d[c])
            loss = (pred - y) ** 2
            errors.append(
                (m, len(y), pred.mean(), y.mean(), loss.mean(), *ci(w @ loss))
            )
    for adjust in (True, False):
        m0 = d.logistic_0.to_numpy() if adjust else np.zeros(len(d))
        m1 = d.logistic_1.to_numpy() if adjust else np.zeros(len(d))
        z0 = m0 + (1 - a) / (1 - prop) * (y - m0)
        z1 = m1 + a / prop * (y - m1)
        for method, q in offers.items():
            val = z0 + q * (z1 - z0)
            values.append((adjust, method, q.sum(), val.mean(), *ci(w @ val)))
            coef = (primary - q) * (a / prop - (1 - a) / (1 - prop))
            diff = (primary - q) * (z1 - z0)
            adj = coef[missing]
            contrasts.append(
                (
                    adjust,
                    method,
                    diff.mean(),
                    *ci(w @ diff),
                    diff.mean() + np.minimum(adj, 0).sum() / len(d),
                    diff.mean() + np.maximum(adj, 0).sum() / len(d),
                )
            )
    for selected in (0, 1):
        g = d.loc[d.offer_primary_3000.eq(selected)].reset_index(drop=True)
        yy = g.change26.le(TOL)
        subgroups.append(
            (
                selected,
                int(yy[g.arm.eq(0)].sum()),
                int(yy[g.arm.eq(1)].sum()),
                *compare(g, yy, weights(g)),
            )
        )
    table(
        pd.DataFrame(
            errors,
            columns=["method", "n", "forecast", "frequency", "brier", "low", "high"],
        ),
        "errors.csv",
        write,
    )
    table(
        pd.DataFrame(
            values, columns=["adjusted", "method", "places", "value", "low", "high"]
        ),
        "policy.csv",
        write,
    )
    table(
        pd.DataFrame(
            contrasts,
            columns=[
                "adjusted",
                "reference",
                "difference",
                "low",
                "high",
                "missing_low",
                "missing_high",
            ],
        ),
        "contrasts.csv",
        write,
    )
    table(
        pd.DataFrame(
            subgroups,
            columns=["offered", "control_events", "therapy_events", *CONTRAST],
        ),
        "subgroups.csv",
        write,
    )


CONTRAST = [
    "control_n",
    "therapy_n",
    "control_mean",
    "therapy_mean",
    "difference",
    "low",
    "high",
]


def trial(d, write):
    rows, effects = [], []
    for stratum, g in [
        ("all", d),
        ("below 15", d[d.badls < 15]),
        ("15 or above", d[d.badls >= 15]),
    ]:
        g = g.reset_index(drop=True)
        w = weights(g)
        for v in VISITS:
            change = g[f"change{v}"]
            metrics = {
                "maintained": change.le(TOL),
                "improved_4": change.le(-4 + TOL),
                "observed_change": change,
                "assessed": change.notna(),
            }
            if v == 26:
                raw = g.badls_total26 - g.badls_total0
                # Zero sum and zero average do not identify the number of answered items.
                exact = (
                    g.badls_total0.gt(0)
                    & g.badls_total26.gt(0)
                    & (g.badls_total0 - g.badls).abs().le(TOL)
                    & (g.badls_total26 - 20 * g.mean_badls26).abs().le(TOL)
                )
                leisure = g.leisure_activities_pwd26 - g.leisure_activities_pwd0
                metrics.update(
                    raw_change=raw,
                    complete20_change=raw.where(exact),
                    leisure_maintained=leisure.ge(0),
                    both_maintained=change.le(TOL) & leisure.ge(0),
                    both_measured=leisure.notna() & change.notna(),
                    competence_change=g.scq_total26 - g.scq_total0,
                )
            for name, q in metrics.items():
                effects.append((stratum, v, name, *compare(g, q, w)))
            for arm, ar in g.groupby("arm"):
                values = change.loc[ar.index]
                rows.append(
                    (
                        stratum,
                        v,
                        arm,
                        len(ar),
                        values.notna().sum(),
                        values.le(TOL).sum(),
                        values.le(-4 + TOL).sum(),
                        values.mean(),
                    )
                )
    table(
        pd.DataFrame(
            rows,
            columns=[
                "stratum",
                "week",
                "arm",
                "n",
                "assessed",
                "maintained",
                "improved_4",
                "mean_change",
            ],
        ),
        "trial_counts.csv",
        write,
    )
    table(
        pd.DataFrame(effects, columns=["stratum", "week", "outcome", *CONTRAST]),
        "trial_contrasts.csv",
        write,
    )


def evaluate(cache, write):
    d = baseline(cache).dropna(subset=["badls"])
    cols = [
        "badls_total0",
        "badls_total26",
        "scq_total26",
        "leisure_activities_pwd0",
        "leisure_activities_pwd26",
        *[f"mean_badls{i}" for i in VISITS],
    ]
    d = outcomes(cache, d, cols)
    for v in VISITS:
        d[f"change{v}"] = 20 * d[f"mean_badls{v}"] - d.badls
    policy(d, pd.read_csv(HERE / "forecasts.csv"), write)
    trial(d, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    evaluate(args.cache, args.write)
