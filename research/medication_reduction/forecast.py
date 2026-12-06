"""Freeze arm-risk forecasts from a completed earlier trial."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "subgroup_transfer"))
from model import FORMULATION, run

ARMS = ["reduced", "continued"]


def fit(variant, seed, replay):
    return run(variant, seed, replay, source=ROOT / "earlier.csv", folder=ROOT / "fits")


def freeze():
    earlier = pd.read_csv(ROOT / "earlier.csv").set_index("arm")
    if (
        set(earlier.index) != set(ARMS)
        or not earlier.index.is_unique
        or earlier.subgroup.nunique() != 1
    ):
        raise ValueError("expected two randomized arms of a single trial")
    k = earlier.loc[ARMS, "events"].to_numpy()
    n = earlier.loc[ARMS, "total"].to_numpy()
    # Jeffreys smoothing keeps rare-event reference forecasts finite.
    risks = {
        "historical_arm": (k + 0.5) / (n + 1),
        "historical_pooled": np.repeat((k.sum() + 0.5) / (n.sum() + 1), 2),
        "pilot_only": np.repeat(0.5, 2),
    }
    seeds = []
    for variant in FORMULATION["variants"]:
        predictions = []
        for seed in FORMULATION["seeds"]:
            result = fit(variant, seed, True)
            pair = [result[(earlier.subgroup.iloc[0], arm)] for arm in ARMS]
            predictions.append(pair)
            seeds.append(
                {"variant": variant, "seed": seed, **dict(zip(ARMS, pair, strict=True))}
            )
        risks[variant] = np.mean(predictions, axis=0)
    priors = (
        pd.DataFrame.from_dict(risks, orient="index", columns=ARMS)
        .rename_axis("method")
        .reset_index()
    )
    priors["prior_weight"] = np.where(priors.method == "pilot_only", 1, 4)
    priors.to_csv(ROOT / "priors.csv", index=False, float_format="%.15g")
    pd.DataFrame(seeds).to_csv(
        ROOT / "seed_risks.csv", index=False, float_format="%.15g"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "freeze"])
    parser.add_argument("variant", nargs="?", choices=FORMULATION["variants"])
    parser.add_argument("seed", type=int, nargs="?", choices=FORMULATION["seeds"])
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.variant is not None and args.seed is not None:
        fit(args.variant, args.seed, False)
    else:
        parser.error("fit requires a variant and seed")
