"""Fit one source-cohort model or reproduce its external predictions."""

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "participant_outcomes"))
from model import run


def predict(variant, seed, replay):
    train_file = ROOT / "development.csv"
    source = pd.read_csv(train_file).dropna(subset=["earlier", "later"])
    target = pd.read_csv(ROOT / "target_inputs.csv").dropna(subset=["earlier"])
    records = pd.concat(
        [source.assign(fold=0), target.assign(fold=1)], ignore_index=True
    )
    estimates = run(
        records,
        1,
        variant,
        seed,
        replay,
        features=["earlier"],
        outcome_fn=lambda frame: frame.later.to_numpy(dtype=float),
        study_root=ROOT,
        source_sha256=hashlib.sha256(train_file.read_bytes()).hexdigest(),
    )
    return pd.Series(estimates, index=target.key, name=variant)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["fit", "replay"])
    cli.add_argument("variant", choices=["primary", "challenger"])
    cli.add_argument("seed", type=int, choices=[22, 251])
    args = cli.parse_args()
    predict(args.variant, args.seed, args.mode == "replay")
