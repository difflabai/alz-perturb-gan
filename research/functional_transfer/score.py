"""Score frozen proxy forecasts against the reserved functional measurements."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCES = ["identity", "median", "ridge"]
MODELS = ["primary", "challenger"]


def score():
    criteria = json.loads((ROOT / "decision.json").read_text())
    forecasts = pd.read_csv(ROOT / "forecasts.csv")
    observations = pd.read_csv(ROOT / "reserved_outcomes.csv")
    keys = ["compound", "point"]
    if set(map(tuple, forecasts[keys].to_numpy())) != set(
        map(tuple, observations[keys].to_numpy())
    ):
        raise ValueError("frozen predictions and outcome keys differ")
    scores = forecasts.merge(observations, on=keys, validate="one_to_one")

    def favorable(values):
        rule = (
            values <= criteria["threshold"]
            if criteria["favorable"] == "lower"
            else values >= criteria["threshold"]
        )
        return rule & scores.eligible

    positive = favorable(scores.target)
    errors = pd.DataFrame(index=sorted(scores.compound.unique()))
    result = {}

    def counts(truth, pred):
        return {
            key: int(group.sum())
            for key, group in [
                ("tp", truth & pred),
                ("tn", ~truth & ~pred),
                ("fp", ~truth & pred),
                ("fn", truth & ~pred),
            ]
        }

    groups = scores.compound
    for kind in REFERENCES + MODELS:
        errors[kind] = (scores[kind] - scores.target).abs().groupby(groups).mean()
        call = favorable(scores[kind])
        ranked = (
            scores[kind].groupby(groups).min()
            if criteria["favorable"] == "lower"
            else scores[kind].groupby(groups).max()
        )
        result[kind] = dict(
            mae=errors[kind].mean(),
            points=counts(positive, call),
            compounds=counts(
                positive.groupby(groups).any(), call.groupby(groups).any()
            ),
            compound_rank=ranked.rank(
                ascending=criteria["favorable"] == "lower", method="min"
            ).to_dict(),
        )
    best = errors[REFERENCES].mean().idxmin()
    rng = np.random.default_rng(20261205)
    idx = rng.integers(len(errors), size=(10000, len(errors)))
    for arm in MODELS:
        diff = (errors[arm] - errors[best]).to_numpy()
        low, high = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
        result[arm].update(
            difference=float(diff.mean()),
            interval=[low, high],
            passes=bool(
                len(errors) >= 5
                and result[arm]["mae"] <= 0.9 * result[best]["mae"]
                and high < 0
            ),
        )
    summary = dict(
        held_out_compounds=len(errors),
        held_out_points=len(scores),
        observed_positive_points=int(positive.sum()),
        observed_positive_compounds=int(positive.groupby(groups).any().sum()),
        best_reference=best,
        criterion=criteria,
        methods=result,
    )
    (ROOT / "scores.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    errors.to_csv(
        ROOT / "errors_by_compound.csv", index_label="compound", float_format="%.8g"
    )
    scores.to_csv(ROOT / "scored_forecasts.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    score()
