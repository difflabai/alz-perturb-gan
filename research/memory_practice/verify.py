"""Independently replay the main readout and appointment decisions from saved arrays."""

from itertools import combinations
from math import ceil

import numpy as np
import pandas as pd

from source import HERE, STUDIES


def verify():
    predictions = pd.read_csv(HERE / "predictions.csv")
    scores = pd.read_csv(HERE / "scores.csv")
    assert len(list((HERE / "weights").glob("*.npz"))) == 40
    assert len(predictions) == 15 * 5 * 30 + 20 * 3 * 30
    for study in STUDIES:
        people = pd.read_csv(HERE / f"{study}.csv")
        cutoff = 0.33 if study == "event" else 0.75
        final = predictions.query(
            "study == @study and method == 'primary' and seed == 'both' and "
            "step == 3000 and mass == .05 and threshold == @cutoff"
        )
        assert set(final.person) == set(people.person)
        assert final.person.is_unique
        observed = []
        for r in final.itertuples():
            person = people[people.person == r.person].iloc[0]
            expected = []
            for seed in (22, 251):
                with np.load(
                    HERE / "weights" / f"{study}-{r.fold}-primary-{seed}.npz"
                ) as fit:
                    ids = set(fit["train_ids"])
                    assert ids == set(
                        people.loc[(people.person - 1) % 5 != r.fold, "person"]
                    )
                    assert r.person not in ids
                    draws = fit["draws_3000"]
                    scaled_x = (person.predictor - fit["mean"][0]) / fit["sd"][0]
                    # Sort projections directly on the standardized axis, independently of forecast.py.
                    order = np.argsort(
                        abs(draws[:, 0].astype(float) - scaled_x), kind="stable"
                    )
                    y = draws[order[: ceil(0.05 * len(draws))], 1].astype(float)
                    expected.extend(np.clip(y * fit["sd"][1] + fit["mean"][1], 0, 1))
            y = np.array(expected)
            flag = (
                (lambda v: v <= cutoff) if study == "event" else (lambda v: v < cutoff)
            )
            np.testing.assert_allclose(r.prediction, y.mean(), atol=5e-9)
            np.testing.assert_allclose(r.probability, flag(y).mean(), atol=5e-9)
            observed.append(
                dict(fold=r.fold, score=r.prediction, actual=flag(person.outcome))
            )
        check = pd.DataFrame(observed)
        summary = scores.query(
            "study == @study and method == 'primary' and seed == 'both' and "
            "step == 3000 and mass == .05 and threshold == @cutoff"
        ).iloc[0]
        for k in (1, 2):
            hits = 0.0
            for _, block in check.groupby("fold"):
                # Enumerate all equal-priority selections at the cutoff.
                selections = list(combinations(range(len(block)), k))
                cost = [sum(block.score.iloc[list(c)]) for c in selections]
                count = [sum(block.actual.iloc[list(c)]) for c in selections]
                hits += np.mean(
                    np.asarray(count)[np.isclose(cost, min(cost), rtol=0, atol=1e-12)]
                )
            np.testing.assert_allclose(summary[f"within_fold_capture_{5 * k}"], hits)
        print(
            f"Verified all {len(final)} primary {study} forecasts and both appointment budgets."
        )


if __name__ == "__main__":
    verify()
