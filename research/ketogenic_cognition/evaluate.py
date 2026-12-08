"""Score frozen individual forecasts and tabulate diary gates against measured gain."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from diet import HERE, extract, table


def evaluate(cache, write):
    d = extract(cache)
    f = pd.read_csv(HERE / "forecasts.csv")
    f = f.merge(
        d[["gain", "fold"]].reset_index(),
        on=["subject", "fold"],
        validate="many_to_one",
        suffixes=("_pred", ""),
    )
    f["absolute"] = abs(f.gain_pred - f.gain)
    f["brier"] = (f.p_gain4 - f.gain.ge(4)) ** 2
    assert f.groupby("method").subject.nunique().eq(10).all()
    scores = f.groupby("method")[["absolute", "brier", "p_gain4"]].mean().reset_index()
    table(scores, "scores.csv", write)
    intervals = []
    indices = np.random.default_rng(163).integers(len(d), size=(10000, len(d)))
    for endpoint in ["absolute", "brier"]:
        by = f.pivot(index="subject", columns="method", values=endpoint)
        for method in ["training_mean", "nearest3", "ridge"]:
            delta = (by[method] - by.primary_3000).to_numpy()
            intervals.append(
                [
                    endpoint,
                    method,
                    delta.mean(),
                    *np.quantile(delta[indices].mean(1), [0.025, 0.975]),
                ]
            )
    table(
        pd.DataFrame(
            intervals, columns=["error", "comparator", "improvement", "low95", "high95"]
        ),
        "paired_scores.csv",
        write,
    )
    counts = []
    for group, h in [("all", d), ("stable_medication", d.drop(index=5))]:
        for cutoff in [50, 75]:
            positive = h.diary_pct.ge(cutoff)
            for change in [1, 3, 4, 5]:
                gained = h.gain.ge(change)
                counts.append(
                    [
                        group,
                        cutoff,
                        change,
                        len(h),
                        positive.sum(),
                        (positive & gained).sum(),
                        (~positive & gained).sum(),
                        (positive & ~gained).sum(),
                        (~positive & ~gained).sum(),
                    ]
                )
    table(
        pd.DataFrame(
            counts,
            columns=[
                "population",
                "diary_cut",
                "gain_cut",
                "completers",
                "diary_positive",
                "gained_above",
                "gained_below",
                "no_gain_above",
                "no_gain_below",
            ],
        ),
        "diary_gates.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    evaluate(a.cache, a.write)
