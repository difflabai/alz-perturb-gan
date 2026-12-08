"""Check the stability of simple week-one rules across new splits of the same people."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import ARMS, INPUTS, WEEKS, design, later, read_columns, table
from predict import near, priorities
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def sensitivity(cache, write):
    d = read_columns(cache, design(cache), WEEKS)
    d["later"] = later(d)
    features = [*INPUTS, WEEKS[0]]
    profiles = []
    for group, g in [("frozen_test", d[d.held]), ("all", d)]:
        for label, mask in [
            ("missing", g[WEEKS[0]].isna()),
            ("half_or_less", g[WEEKS[0]].le(0.5)),
            ("above_half", g[WEEKS[0]].gt(0.5)),
            ("all_week1", g[WEEKS[0]].eq(1)),
        ]:
            y = g.loc[mask, "later"]
            profiles.append((group, label, len(y), y.count(), y.lt(0.5).sum()))
    table(
        "early_performance.csv",
        pd.DataFrame(
            profiles, columns=["group", "week1", "people", "known_later", "low_later"]
        ),
        write,
    )
    rng = np.random.default_rng(17554)
    checks = []
    for repeat in range(500):
        test_ids = np.concatenate(
            [rng.choice(d.index[d.arm.eq(a)], 12, replace=False) for a in ARMS]
        )
        test = d.loc[test_ids].dropna(subset=[WEEKS[0]])
        train = d.loc[~d.index.isin(test_ids)].dropna(subset=[WEEKS[0], "later"])
        estimates = pd.DataFrame(index=test.index)
        estimates["direct_week1"] = test[WEEKS[0]]
        for a in ARMS:
            g = train[train.arm.eq(a)]
            ix = test.index[test.arm.eq(a)]
            x = g[features].to_numpy()
            y = g.later.to_numpy()
            scaler = StandardScaler().fit(x)
            z = scaler.transform(x)
            q = scaler.transform(test.loc[ix, features].to_numpy())
            estimates.loc[ix, "ridge"] = np.clip(
                Ridge(alpha=1).fit(z, y).predict(q), 0, 1
            )
            estimates.loc[ix, "neighbors"] = near(z, y, q, 5)
        for method, s in estimates.items():
            slots = priorities(s.to_numpy())
            low = test.later.lt(0.5)
            missing = test.later.isna()
            checks.append(
                (
                    repeat,
                    method,
                    slots.sum(),
                    slots[low].sum(),
                    slots[missing].sum(),
                    (s - test.later).abs().mean(),
                )
            )
    frame = pd.DataFrame(
        checks,
        columns=["split", "method", "slots", "low_found", "unresolved_slots", "mae"],
    )
    summary = frame.groupby("method").agg(
        mean_slots=("slots", "mean"),
        mean_found=("low_found", "mean"),
        median_found=("low_found", "median"),
        mean_unknown=("unresolved_slots", "mean"),
        mean_mae=("mae", "mean"),
    )
    paired = frame.pivot(index="split", columns="method", values="low_found")
    for method in summary.index:
        delta = paired[method] - paired.direct_week1
        summary.loc[method, "fraction_beating_direct"] = np.mean(delta > 1e-8)
        summary.loc[method, "fraction_tying_direct"] = np.mean(np.abs(delta) <= 1e-8)
    table("repeated_splits.csv", summary.reset_index(), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    sensitivity(a.cache, a.write)
