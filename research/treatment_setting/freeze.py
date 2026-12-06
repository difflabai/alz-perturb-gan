"""Forecast the later treatment effect from the earlier trial and historical weights."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from effect import Z, effect

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT.parent / "benefit_harm_transfer"
sys.path.insert(0, str(HISTORY))
from compare import baseline_validation, references
from model import FORMULATION, balanced_pairs, run, smooth


def main():
    anchors = json.loads((ROOT / "anchors.json").read_text())
    history = pd.read_csv(HISTORY / "history.csv")
    if any(
        row["drug"].casefold() in set(history.drug.str.casefold()) for row in anchors
    ):
        raise ValueError("target ingredient is present in training history")
    if len({r["endpoint"] for r in anchors}) != len(anchors):
        raise ValueError("duplicate endpoint")
    pairs = balanced_pairs(history)
    bandwidth = 0.6 * pairs[:, 0].std()
    _, best, _ = baseline_validation()
    samples, receipts = {}, []
    for variant in FORMULATION["variants"]:
        samples[variant] = []
        for seed in FORMULATION["seeds"]:
            draws = run(variant, seed, replay=True)
            samples[variant].append(draws)
            weight = HISTORY / "fits" / f"{variant}-{seed}.pt"
            receipts.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "weights_sha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
                    "draws_sha256": hashlib.sha256(
                        draws.astype("<f8").tobytes()
                    ).hexdigest(),
                }
            )
    rows = []
    for row in anchors:
        value, se, _, _ = effect(row)
        x = value / se
        series = []
        for query in x + np.linspace(-Z, Z, 41):
            estimates = references(pairs, query)
            for variant, draws in samples.items():
                estimates[variant] = np.mean(
                    [smooth(a, query, bandwidth) for a in draws]
                )
            series.append(estimates)
        grid = pd.DataFrame(series) * se
        for method in grid:
            rows.append(
                {
                    "earlier_trial": row["trial"],
                    "endpoint": row["endpoint"],
                    "method": method,
                    "forecast_benefit": grid[method].iloc[20],
                    "input_sensitivity_min": grid[method].min(),
                    "input_sensitivity_max": grid[method].max(),
                    "earlier_effect": value,
                    "earlier_se": se,
                    "earlier_z": x,
                    "training_z_min": pairs[:, 0].min(),
                    "training_z_max": pairs[:, 0].max(),
                    "historical_reference": best,
                }
            )
    pd.DataFrame(rows).to_csv(ROOT / "forecasts.csv", index=False, float_format="%.12g")
    pd.DataFrame(receipts).to_csv(ROOT / "checkpoints.csv", index=False)


if __name__ == "__main__":
    main()
