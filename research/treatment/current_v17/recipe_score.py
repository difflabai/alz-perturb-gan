"""Evaluate only complete v21 runs. Recompute the nine baselines on the same donors."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import label_score
import score_v21
from control_v21 import read, serialized
from diagnose import empirical, measure, norm
from fit_v21 import FOLDS
from inputs import external
from label_fit import ROOT as LABELS
from label_lock import training_data
from recipe_fit import ROOT
from recipe_lock import lock, path
from v17 import SEEDS, STEPS

BASELINES = (
    *score_v21.BASE,
    "v21 separate",
    "v17-alternating",
    "v17-mixed",
    "v21-alternating",
    "v21-mixed",
)


def compare(table, methods):
    keys = ["fold", "cohort", "method", "updates", "seed"]
    if (
        table.duplicated(keys).any()
        or "" in table.cohort.unique()
        or not methods
        or set(table.method) != set(BASELINES) | set(methods)
    ):
        raise ValueError("Incomplete comparison")
    with patch.object(score_v21, "BASE", BASELINES):
        return score_v21.comparison(table, methods)


def evaluate(cache, source):
    methods = lock()
    if not methods:
        raise ValueError("No qualifying methods")
    prior = label_score.collect(cache, source)
    for name, frame in prior.items():
        if serialized(frame) != (LABELS / f"{name}.csv").read_bytes():
            raise ValueError("Previous results did not reproduce")
    baselines = prior["scores"]
    rows = []
    directions = []
    for fold in FOLDS:
        space = training_data(cache, fold)
        test = np.isin(space.donor, space.test)
        train = empirical(space.coord[~test], space.labels[~test], space.donor[~test])
        truth = score_v21.gap(train)
        panels = [
            ("held_out", space.coord[test], space.labels[test], space.donor[test]),
            *external(source, space),
        ]
        if {k for k, *_ in panels} != set(baselines.cohort) or len(
            panels
        ) != baselines.cohort.nunique():
            raise ValueError("Changed cohort")
        targets = {k: empirical(x, y, ids) for k, x, y, ids in panels}
        for method in methods:
            pair = []
            for seed in SEEDS:
                with np.load(path(method, fold, seed), allow_pickle=False) as data:
                    for step in STEPS:
                        estimate = score_v21.labelled(data[f"support_{step}"])
                        for cohort, target in targets.items():
                            rows.append(
                                dict(
                                    fold=fold,
                                    cohort=cohort,
                                    method=method,
                                    seed=seed,
                                    updates=step,
                                    **measure(target, estimate),
                                )
                            )
                    pair.append(score_v21.gap(estimate))
            u, v = pair
            directions.append(
                {
                    "fold": fold,
                    "method": method,
                    "fraction_22": np.linalg.norm(u) / np.linalg.norm(truth),
                    "fraction_251": np.linalg.norm(v) / np.linalg.norm(truth),
                    "training_cosine_22": norm(u) @ norm(truth),
                    "training_cosine_251": norm(v) @ norm(truth),
                    "seed_agreement": norm(u) @ norm(v),
                }
            )
    scores = pd.DataFrame(rows)
    all_scores = pd.concat([baselines, scores], ignore_index=True)
    return {
        "scores": scores,
        "agreement": pd.DataFrame(directions),
        "learning": all_scores.groupby(["cohort", "method", "updates"], as_index=False)[
            list(score_v21.ERRORS)
        ].mean(),
        "tests": compare(all_scores, methods),
    }


def replay():
    methods = lock()
    a = read(ROOT / "scores.csv")
    b = read(LABELS / "scores.csv")
    all_rows = pd.concat([b, a], ignore_index=True)
    tests = compare(all_rows, methods)
    if serialized(tests) != (ROOT / "tests.csv").read_bytes():
        raise ValueError("Summary changed")
    if (
        serialized(
            all_rows.groupby(["cohort", "method", "updates"], as_index=False)[
                list(score_v21.ERRORS)
            ].mean()
        )
        != (ROOT / "learning.csv").read_bytes()
    ):
        raise ValueError("Learning curve changed")
    return tests.groupby("method").passes.all().to_dict()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path, nargs="?")
    cli.add_argument("source", type=Path, nargs="?")
    cli.add_argument("--check", action="store_true")
    a = cli.parse_args()
    if a.cache is not None and a.source is not None:
        tables = evaluate(a.cache, a.source)
        with patch.object(score_v21, "OUT", ROOT):
            score_v21.run(tables, a.check)
    elif a.cache or a.source or not a.check:
        cli.error("Use --check for a public replay or supply cache and source")
    print("Meets rule", replay())
