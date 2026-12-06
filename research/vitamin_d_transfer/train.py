"""Fit eight independent drug programs or replay their out-of-disease forecasts."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "participant_outcomes"))
import model


def program_pairs(trials):
    anchors = trials[trials.role == "anchor"].set_index("drug", verify_integrity=True)
    other = trials[trials.role == "confirmation"].copy()
    other["weight"] = 1 / other.se**2
    other["weighted"] = other.effect * other.weight
    totals = other.groupby("drug")[["weighted", "weight"]].sum()
    if set(anchors.index) != set(totals.index) or not trials.se.gt(0).all():
        raise ValueError("Each drug needs an anchor and independent confirmations")
    return (
        pd.DataFrame(
            {
                "x": anchors.effect / anchors.se,
                "y": (totals.weighted / totals.weight) / anchors.se,
            }
        )
        .sort_index()
        .rename_axis("key")
        .reset_index()
    )


def inputs():
    path = ROOT / "development_trials.csv"
    source = program_pairs(pd.read_csv(path))
    local = pd.read_csv(ROOT.parent / "trial_replication/anchors.csv")
    anchors = pd.read_csv(ROOT / "vitamin_d_anchors.csv")
    se = (np.log(anchors.upper) - np.log(anchors.lower)) / 3.92
    query = pd.concat(
        [
            pd.DataFrame(
                {
                    "key": local.drug,
                    "x": local.effect / local.se,
                    "unit": local.se,
                    "panel": "holdout",
                }
            ),
            pd.DataFrame(
                {
                    "key": anchors.key,
                    "x": -np.log(anchors.ratio) / se,
                    "unit": se,
                    "panel": "supplement",
                }
            ),
        ],
        ignore_index=True,
    )
    if len(source) != 8 or len(local) != 4 or set(source.key) & set(query.key):
        raise ValueError(
            "Expected eight development and four distinct held-out programs"
        )
    return source, query, hashlib.sha256(path.read_bytes()).hexdigest()


def predict(variant, seed, replay, *, observe_draws=None):
    source, query, sha = inputs()
    records = pd.concat(
        [source.assign(fold=0), query.assign(fold=1)], ignore_index=True
    )
    return model.run(
        records,
        1,
        variant,
        seed,
        replay,
        features=["x"],
        outcome_fn=lambda frame: frame.y.to_numpy(),
        study_root=ROOT,
        source_sha256=sha,
        observe_draws=observe_draws,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["fit", "replay"])
    cli.add_argument("variant", choices=["primary", "challenger"])
    cli.add_argument("seed", type=int, choices=[22, 251])
    args = cli.parse_args()
    predict(args.variant, args.seed, args.action == "replay")
