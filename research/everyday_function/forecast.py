"""Train or replay a treatment-blinded, out-of-fold forecast of follow-up function."""

import argparse
import sys
from pathlib import Path

from trial_source import ACTIVE, CONTROL, SHA256, participants

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "participant_outcomes"))
from model import FORMULATION, run


def observed(train):
    return train.outcome.to_numpy(dtype=float)


def eligible(data):
    return data.loc[data.arm.isin([ACTIVE, CONTROL]) & data.baseline.notna()]


def predict(data, fold, variant, seed, replay):
    records = eligible(data)[["key", "fold", "baseline", "outcome"]].copy()
    records.loc[records.fold == fold, "outcome"] = float("nan")
    return run(
        records,
        fold,
        variant,
        seed,
        replay,
        features=["baseline"],
        outcome_fn=observed,
        study_root=ROOT,
        source_sha256=SHA256,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["fit", "replay"])
    cli.add_argument("fold", type=int, choices=[0, 1])
    cli.add_argument("variant", choices=FORMULATION["variants"])
    cli.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = cli.parse_args()
    predict(participants(), args.fold, args.variant, args.seed, args.mode == "replay")
