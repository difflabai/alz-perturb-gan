"""Compare frozen forecasts and model state across the two ALZ transport settings."""

import json

import numpy as np
import pandas as pd
import torch
from train import FORMULATION, ROOT


def same_state(left, right):
    if isinstance(left, torch.Tensor):
        a = left.detach().contiguous().reshape(-1).view(torch.uint8)
        b = right.detach().contiguous().reshape(-1).view(torch.uint8)
        return (
            left.dtype == right.dtype
            and left.shape == right.shape
            and torch.equal(a, b)
        )
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            same_state(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            same_state(a, b) for a, b in zip(left, right)
        )
    return left == right


def audit():
    rows = []
    probabilities = pd.read_csv(
        ROOT / "forecasts.csv", float_precision="round_trip"
    ).pivot(index="key", columns="method", values="probability")
    ensemble_delta = np.abs(probabilities.primary - probabilities.challenger).max()
    for seed in FORMULATION["seeds"]:
        states = []
        receipts = []
        for variant in ("primary", "challenger"):
            stem = ROOT / "fits" / "fold-1" / f"{variant}-{seed}"
            states.append(
                torch.load(
                    stem.with_suffix(".pt"), map_location="cpu", weights_only=True
                )
            )
            receipts.append(json.loads(stem.with_suffix(".json").read_text()))
        a, b = receipts
        rows.append(
            {
                "seed": seed,
                "primary_epsilon": a["epsilon"],
                "challenger_epsilon": b["epsilon"],
                "primary_rho": a["rho"],
                "challenger_rho": b["rho"],
                **{
                    f"same_{name}": same_state(states[0][name], states[1][name])
                    for name in ("generator", "critic", "prior")
                },
                "same_seed_forecast_digest": a["forecast_sha256"]
                == b["forecast_sha256"],
                "max_ensemble_probability_difference": ensemble_delta,
            }
        )
    pd.DataFrame(rows).to_csv(ROOT / "variants.csv", index=False)


if __name__ == "__main__":
    audit()
