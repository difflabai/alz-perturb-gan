"""Freeze predictions and reassessment priorities before reading target outcomes."""

import json

import numpy as np
import pandas as pd
from train import ROOT, predict

from model import smooth, standardize

DESIGN = json.loads((ROOT / "design.json").read_text())


def priority(frame, risk):
    table = frame[["key", "earlier"]].assign(
        missing=frame.earlier.isna(), risk=np.round(risk, 8)
    )
    return table.sort_values(
        ["missing", "risk", "key"], ascending=[False, False, True]
    ).key.tolist()


def main():
    train = pd.read_csv(ROOT / "development.csv").dropna()
    target = pd.read_csv(ROOT / "target_inputs.csv")
    known = target.dropna(subset=["earlier"]).set_index("key")
    x = train.earlier.to_numpy()
    y = train.later.to_numpy()
    query = known.earlier.to_numpy()
    z, zt = standardize(x[:, None], query[:, None])
    slope, intercept = np.polyfit(x, y, 1)
    predictions = {
        "source_mean": np.repeat(y.mean(), len(known)),
        "carry_forward": query,
        "mean_change": query + (y - x).mean(),
        "linear": slope * query + intercept,
        "source_kernel": smooth(z, y, zt),
    }
    for variant in ("primary", "challenger"):
        seeds = pd.concat([predict(variant, seed, True) for seed in (22, 251)], axis=1)
        predictions[variant] = seeds.loc[known.index].mean(axis=1).to_numpy()

    result = []
    for method in [*predictions, "earlier_severity"]:
        score = pd.Series(np.nan, index=target.key)
        if method == "earlier_severity":
            risk = target.earlier * (-1 if DESIGN["higher_is_better"] else 1)
        else:
            score.loc[known.index] = predictions[method]
            values = target.key.map(score)
            if DESIGN["rule"] == "above_level":
                risk = values - DESIGN["threshold"]
            else:
                risk = DESIGN["threshold"] - (values - target.earlier)
        order = {key: pos for pos, key in enumerate(priority(target, risk), 1)}
        for key in target.key:
            result.append((key, method, score[key], order[key]))
    pd.DataFrame(result, columns=["key", "method", "forecast", "priority"]).to_csv(
        ROOT / "forecasts.csv", index=False, float_format="%.10f"
    )


if __name__ == "__main__":
    main()
