"""Reconstruct the published wrong-answer summary from its different component tasks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
from recall_data import PREFIXES, source, table
from scipy.stats import kruskal

TASKS = [
    "wcst",
    "people",
    "doors",
    "figures",
    "names",
    "verbal_recall",
    "visual_recall",
]


def audit(cache, write):
    summaries, arithmetic = [], []
    for visit, prefix in PREFIXES.items():
        aggregate = {
            "pre": "total_mean_Wrong_Yes",
            "post": "post_total_mean_Wrong_Yes",
            "three": "three_total_mean_Wrong_Yes",
            "six": "six_total_mean_Wrong_Yes",
        }[visit]
        columns = [prefix + "Wrong_Yes_" + k for k in TASKS]
        df, _ = pyreadstat.read_sav(
            source(cache), usecols=["group_2", aggregate, *columns]
        )
        assert aggregate in df
        df = df.rename(columns=dict(zip(columns, TASKS, strict=True)))
        match = df.dropna(subset=[*TASKS, aggregate])
        error = (match[TASKS].mean(axis=1) - match[aggregate]).abs()
        arithmetic.append([visit, len(match), error.max(), (error < 1e-8).sum()])
        df["pooled_memory"] = df[TASKS[1:]].sum(axis=1, min_count=6)
        df["delayed_recall"] = df[["verbal_recall", "visual_recall"]].sum(
            axis=1, min_count=2
        )
        for column in [aggregate, *TASKS, "pooled_memory", "delayed_recall"]:
            valid = df.dropna(subset=[column])
            ranks = valid[column].rank()
            a = valid.group_2 == 1
            x = valid.loc[a, column].to_numpy()
            y = valid.loc[~a, column].to_numpy()
            h = kruskal(x, y).statistic if np.ptp(np.r_[x, y]) else 0
            summaries.append(
                [
                    visit,
                    "reported_average" if column == aggregate else column,
                    len(x),
                    len(y),
                    x.mean(),
                    y.mean(),
                    x.mean() - y.mean(),
                    ranks[a].mean(),
                    ranks[~a].mean(),
                    h,
                ]
            )
    table(
        "task_errors",
        pd.DataFrame(
            summaries,
            columns=[
                "visit",
                "task",
                "n_coaching",
                "n_exercises",
                "coaching_mean",
                "exercises_mean",
                "coaching_minus_exercises",
                "coaching_rank",
                "exercises_rank",
                "kruskal_h",
            ],
        ),
        write,
    )
    table(
        "aggregate_check",
        pd.DataFrame(
            arithmetic,
            columns=[
                "visit",
                "all_tasks_and_aggregate",
                "maximum_absolute_discrepancy",
                "exact_mean_rows",
            ],
        ),
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    audit(a.cache, a.write)
