"""Measure forecast error, threshold disagreement and the yield of a fixed retest budget."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
METHODS = ("direct", "median", "ridge", "local_median", "primary", "challenger")


def write(rows, filename):
    pd.DataFrame(rows).to_csv(ROOT / filename, index=False, float_format="%.12g")


def nonnegative(values, project):
    return values >= 0 if project == "alz" else values > 0


def score():
    project = json.loads((ROOT.parent / "dose_window/design.json").read_text())[
        "project"
    ]
    first = pd.read_csv(ROOT / "forecasts.csv").drop(columns="compound")
    truth = pd.read_csv(ROOT / "reserved_outcomes.csv")
    split = pd.read_csv(ROOT / "split.csv")
    held = split.loc[split.reserved, ["point", "scaffold", "name"]]
    if not all(
        set(z.point) == set(held.point) and z.point.is_unique for z in (first, truth)
    ):
        raise ValueError("Reserved chemicals differ from split")
    rows = (
        held.merge(first, on="point", validate="one_to_one")
        .merge(truth, on="point", validate="one_to_one")
        .sort_values("point")
    )
    if not np.isfinite(rows[[*METHODS, "proxy", "target"]]).all().all():
        raise ValueError("Incomplete scores")
    rows["first_favorable"] = nonnegative(rows.proxy, project)
    rows["confirmed"] = nonnegative(rows.target, project)
    pool = rows if project == "alz" else rows[rows.first_favorable]
    budget = math.ceil(len(pool) / 5)
    desired = pool.confirmed if project == "alz" else ~pool.confirmed
    groups = rows.groupby("scaffold", sort=True)
    sizes = groups.size().to_numpy()
    draws = np.random.default_rng(615).integers(len(sizes), size=(5000, len(sizes)))
    actual = rows.confirmed
    summaries = []
    comparisons = []
    picks = []
    for method in METHODS:
        pred = nonnegative(rows[method], project)
        err = (rows[method] - rows.target).abs()
        ranked = pool.sort_values(
            [method, "point"], ascending=[project != "alz", True]
        ).head(budget)
        hits = int(desired.loc[ranked.index].sum())
        for rank, row in enumerate(ranked.itertuples(), 1):
            picks.append(
                {
                    "method": method,
                    "rank": rank,
                    "point": row.point,
                    "name": row.name,
                    "score": getattr(row, method),
                    "observed": row.target,
                    "priority_event": bool(desired.loc[row.Index]),
                }
            )
        summaries.append(
            {
                "method": method,
                "parents": len(rows),
                "scaffolds": len(sizes),
                "mae": err.mean(),
                "true_favorable": (pred & actual).sum(),
                "false_favorable": (pred & ~actual).sum(),
                "true_unfavorable": (~pred & ~actual).sum(),
                "false_unfavorable": (~pred & actual).sum(),
                "eligible_retests": len(pool),
                "eligible_events": desired.sum(),
                "retest_slots": budget,
                "events_found": hits,
                "random_expected": budget * desired.mean(),
            }
        )
        delta = (rows.primary - rows.target).abs() - err
        cluster = delta.groupby(rows.scaffold, sort=True).sum().to_numpy()
        boot = cluster[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        comparisons.append(
            {
                "comparator": method,
                "primary_minus_mae": delta.mean(),
                "lower_95": lo,
                "upper_95": hi,
            }
        )
    write(rows, "scored.csv")
    write(summaries, "performance.csv")
    write(comparisons, "paired_errors.csv")
    write(picks, "retest_picks.csv")
    return project


if __name__ == "__main__":
    score()
