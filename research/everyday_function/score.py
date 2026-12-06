"""Evaluate frozen, treatment-blinded forecasts on people excluded from each fit."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from forecast import FORMULATION, eligible, predict
from trial_source import ACTIVE, CONTROL, HIGH, LOW, participants

from model import smooth, standardize

ROOT = Path(__file__).resolve().parent


def baselines(train, test):
    x = train[["baseline"]].to_numpy()
    q = test[["baseline"]].to_numpy()
    y = train.outcome.to_numpy()
    xn, qn = standardize(x, q)
    design = np.column_stack((np.ones(len(xn)), xn))
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    return {
        "training mean": np.full(len(q), y.mean()),
        "baseline carried forward": q[:, 0],
        "linear regression": coefficients[0] + coefficients[1] * qn[:, 0],
        "empirical kernel": smooth(xn, y, qn),
    }


def main():
    data = participants()
    records = eligible(data)
    scores = []
    predictions = []
    reference_names = []
    digests = []
    for fold in [0, 1]:
        train = records.loc[records.fold != fold].dropna(subset=["outcome"])
        test = records.loc[records.fold == fold]
        if set(train.key) & set(test.key):
            raise ValueError("Patient appears in both halves")
        methods = baselines(train, test)
        reference_names = list(methods)
        for variant in FORMULATION["variants"]:
            draws = [
                predict(data, fold, variant, seed, True)
                for seed in FORMULATION["seeds"]
            ]
            methods[variant] = np.mean(draws, axis=0)
        for name, raw in methods.items():
            pred = np.clip(raw, LOW, HIGH)
            digests.append(
                {
                    "fold": fold,
                    "method": name,
                    "sha256": hashlib.sha256(
                        np.round(pred, 10).astype("<f8").tobytes()
                    ).hexdigest(),
                }
            )
            evaluation = test[["arm", "outcome"]].assign(pred=pred).dropna()
            error = evaluation.outcome - evaluation.pred
            scores.append(
                {
                    "fold": fold,
                    "method": name,
                    "training": len(train),
                    "forecasted": len(test),
                    "scored": len(error),
                    "rmse": np.sqrt(np.mean(error**2)),
                    "mae": np.mean(np.abs(error)),
                }
            )
            predictions.append(evaluation.assign(method=name, residual=error))
    df = pd.DataFrame(scores)
    outputs = []
    for name, g in pd.concat(predictions).groupby("method"):
        means = g.groupby("arm")[["outcome", "residual"]].mean()
        outputs.append(
            {
                "method": name,
                "paired": len(g),
                "raw_difference": means.loc[ACTIVE, "outcome"]
                - means.loc[CONTROL, "outcome"],
                "residual_difference": means.loc[ACTIVE, "residual"]
                - means.loc[CONTROL, "residual"],
            }
        )
    grid = df.pivot(index="fold", columns="method", values="rmse")
    threshold = grid[reference_names].min(axis=1)
    decision = {
        v: {
            "beats_simple_each_fold": (grid[v] < threshold).tolist(),
            "advance": bool((grid[v] < threshold).all()),
        }
        for v in FORMULATION["variants"]
    }
    df.to_csv(ROOT / "scores.csv", index=False, float_format="%.10g")
    pd.DataFrame(outputs).to_csv(
        ROOT / "residuals.csv", index=False, float_format="%.10g"
    )
    pd.DataFrame(digests).to_csv(ROOT / "prediction_hashes.csv", index=False)
    (ROOT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")


if __name__ == "__main__":
    main()
