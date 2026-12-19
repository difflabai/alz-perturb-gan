"""Test the frozen, explicit-label models against all five earlier comparators."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import fit_v21 as previous
import score_v21 as prior
from control_v21 import read
from diagnose import empirical, measure, norm
from inputs import external
from label_fit import ROOT
from label_lock import file, lock, training_data
from v17 import SEEDS, STEPS


def collect(cache, source):
    methods = lock()
    if not methods:
        raise ValueError("No qualifying fit")
    rows = []
    agreement = []
    # Re-evaluate the earlier networks on identical donors and verify that
    # their held and external metrics are unchanged before adding rows.
    comparators = prior.collect(cache, source)
    for k, x in comparators.items():
        ref = read(previous.OUT / (k + ".csv"))
        pd.testing.assert_frame_equal(x.reset_index(drop=True), ref, check_exact=True)
    bases = (*prior.BASE, "v21 separate")
    for fold in previous.FOLDS:
        space = training_data(cache, fold)
        test = np.isin(space.donor, space.test)
        training = empirical(
            space.coord[~test], space.labels[~test], space.donor[~test]
        )
        truth = prior.gap(training)
        groups = [
            ("held_out", space.coord[test], space.labels[test], space.donor[test]),
            *external(source, space),
        ]
        references = {k: empirical(x, y, ids) for k, x, y, ids in groups}
        if set(references) != set(comparators["scores"].cohort):
            raise ValueError("Changed evaluation donors")
        for method in methods:
            directions = []
            for seed in SEEDS:
                with np.load(file(method, fold, seed), allow_pickle=False) as model:
                    for n in STEPS:
                        estimate = prior.labelled(model[f"support_{n}"])
                        for cohort, observations in references.items():
                            rows.append(
                                {
                                    "fold": fold,
                                    "cohort": cohort,
                                    "method": method,
                                    "seed": seed,
                                    "updates": n,
                                    **measure(observations, estimate),
                                }
                            )
                    directions.append(prior.gap(estimate))
            a, b = directions
            scale = np.linalg.norm(truth)
            agreement.append(
                {
                    "fold": fold,
                    "method": method,
                    "training_gap": scale,
                    "fraction_22": np.linalg.norm(a) / scale,
                    "fraction_251": np.linalg.norm(b) / scale,
                    "training_cosine_22": norm(a) @ norm(truth),
                    "training_cosine_251": norm(b) @ norm(truth),
                    "seed_agreement": norm(a) @ norm(b),
                }
            )
    scores = pd.concat([comparators["scores"], pd.DataFrame(rows)], ignore_index=True)
    with patch.object(prior, "BASE", bases):
        tests = prior.comparison(scores, methods)
    return {
        "scores": scores,
        "agreement": pd.concat(
            [comparators["agreement"], pd.DataFrame(agreement)], ignore_index=True
        ),
        "learning": scores.groupby(["cohort", "method", "updates"], as_index=False)[
            list(prior.ERRORS)
        ].mean(),
        "tests": tests,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    tables = collect(args.cache, args.source)
    with patch.object(prior, "OUT", ROOT):
        prior.run(tables, args.check)
