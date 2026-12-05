"""Evaluate the frozen treatment-effect forecasts, giving each program one vote."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCES = ["anchor", "no_effect", "gaussian", "empirical"]
MODELS = ["primary", "challenger"]


def score():
    forecasts = pd.read_csv(ROOT / "forecasts.csv")
    confirmation = pd.read_csv(ROOT / "confirmations.csv")
    if not confirmation.trial.is_unique or set(forecasts.drug) != set(
        confirmation.drug
    ):
        raise ValueError("duplicate trial or mismatched drug panel")
    all_rows = confirmation.merge(forecasts, on="drug", validate="many_to_one")
    methods = REFERENCES + MODELS
    if (
        not np.isfinite(all_rows[methods + ["effect", "se"]].to_numpy()).all()
        or (all_rows.se <= 0).any()
    ):
        raise ValueError("invalid forecast or effect estimate")
    errors = (
        all_rows[methods]
        .subtract(all_rows.effect, axis=0)
        .abs()
        .groupby(all_rows.drug)
        .mean()
    )
    means = errors.mean()
    reference = means[REFERENCES].idxmin()
    same_direction = (
        np.sign(all_rows[methods])
        .eq(np.sign(all_rows.effect), axis=0)
        .groupby(all_rows.drug)
        .mean()
        .mean()
    )
    scores = dict(
        drug_programs=len(errors),
        confirmation_trials=len(all_rows),
        mae=means.to_dict(),
        directional_accuracy=same_direction.to_dict(),
        best_reference=reference,
        comparisons={},
    )
    rng = np.random.default_rng(20261205)
    indices = rng.integers(len(errors), size=(10000, len(errors)))
    for arm in MODELS:
        diff = (errors[arm] - errors[reference]).to_numpy()
        low, high = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])
        scores["comparisons"][arm] = dict(
            signed_mae_difference=diff.mean(),
            paired_bootstrap95=[low, high],
            passes_numerical_rule=bool(
                means[arm] <= 0.9 * means[reference] and high < 0
            ),
        )
    (ROOT / "scores.json").write_text(
        json.dumps(scores, indent=2, allow_nan=False) + "\n"
    )
    errors.to_csv(ROOT / "program_errors.csv", index_label="drug", float_format="%.10g")
    all_rows.to_csv(ROOT / "scored_trials.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    score()
