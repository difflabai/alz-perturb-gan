"""Construct views from the other cell lines, without a prediction in the target."""

import argparse

import numpy as np
import pandas as pd

from choose import HERE, PREVIOUS, PRIMARY, TRAIN, WIDER, emit, frame, roster, sources

if HERE.parent != PREVIOUS.parent:
    raise ValueError("Unexpected layout")
import features as previous
from fixed import LINE, STUDY

VIEWS = ["Mean", "Median", "Best", "Worst", "First", "Rest", "Share positive"]
GEN = ["Generated " + v.lower() for v in VIEWS]
LEVELS = ["Log low", "Log high"]
VARS = VIEWS + GEN + LEVELS
SIX = ["Median", "Mean", "First", "Rest", "Generated mean", "Share positive"]


def measures(x):
    out = previous.aggregate(x)
    group = ["key", "low", "high", "scope"]
    a = x.groupby(group + ["line"])[previous.METHODS].min()
    if (x.line == LINE).any() or set(x.purpose) != {"benchmark"}:
        raise ValueError("Target leakage")
    results = []
    for cols, names in [(previous.METHODS[:2], VIEWS), (previous.METHODS[2:], GEN)]:
        p = a.loc[:, cols]
        low = p.min(axis=1).groupby(level=group)
        t = low.agg(["mean", "median", "max", "min"])
        t["first_only"] = p.iloc[:, 0].groupby(level=group).mean()
        t["rest_only"] = p.iloc[:, 1].groupby(level=group).mean()
        t["positive"] = p.min(axis=1).gt(0).groupby(level=group).mean()
        t.columns = names
        results.append(t)
    z = pd.concat(results, axis=1).reset_index()
    q = out.set_index(group).sort_index()
    z = z.set_index(group).sort_index()
    if not z.index.equals(q.index):
        raise ValueError("Group drift")
    np.testing.assert_allclose(
        z[SIX],
        q[["Median", "Mean", "First", "Rest", "Generated", "Share positive"]],
        rtol=0,
        atol=1e-15,
    )
    z["n"] = q.n
    z = z.reset_index()
    if not z.low.gt(0).all() or (z.low * 2 > z.high).any():
        raise ValueError("Pair")
    z[LEVELS] = np.log10(z[["low", "high"]].to_numpy())
    return z


def make(check=False):
    sources(True)
    roster(True)
    plan = frame(HERE / "coverage.csv")
    allrows = []
    for tag, pools in [("all", [WIDER, TRAIN]), ("cap", [PRIMARY])]:
        l = frame(HERE / (tag + "_lines.csv.gz"))
        tab = measures(l)
        gr = plan.loc[
            (plan.lines > 0) & plan.panel.isin(pools),
            ["key", "low", "high", "lines", "panel", "fold", "family", "previous"],
        ]
        cols = ["key", "low", "high"]
        t = gr.merge(tab, on=cols, validate="1:m")
        raw = t[t.scope == "all"]
        if len(raw) != len(gr) or not raw.n.eq(raw.lines).all() or raw.n.min() < 3:
            raise ValueError("Line coverage")
        allrows.append(t)
    u = (
        pd.concat(allrows, ignore_index=True)
        .sort_values(["panel", "key", "scope"])
        .reset_index(drop=True)
    )
    dev = u[(u.panel == TRAIN) & (u.scope == "all")].copy()
    y = previous.target(dev.assign(status="entered"), True)
    labels = y.set_index("key").minimum
    u["label"] = u.key.map(labels).where(u.scope.eq("all"))
    if (
        not u.label.notna().equals(u.panel.eq(TRAIN) & u.scope.eq("all"))
        or not np.isfinite(u[VARS]).all().all()
    ):
        raise ValueError("Labels")
    old = frame(PREVIOUS / "features.csv").set_index("key")
    t = (
        u[(u.panel != PRIMARY) & u.previous & (u.scope == "all")]
        .set_index("key")
        .sort_index()
    )
    if not old.index.equals(t.index):
        raise ValueError("Changed old cohort")
    np.testing.assert_allclose(
        t[SIX + ["label"]],
        old[
            ["Median", "Mean", "First", "Rest", "Generated", "Share positive", "label"]
        ],
        atol=1e-15,
        rtol=0,
        equal_nan=True,
    )
    emit("features.csv", u, check)
    print(STUDY, u[u.scope == "all"].groupby("panel").size().to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    make(p.parse_args().check)
