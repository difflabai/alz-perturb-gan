"""Fit one source-cohort model or reproduce its external predictions."""

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "participant_outcomes"))
import model


def data(reverse):
    if reverse:
        inputs = pd.read_csv(ROOT / "target_inputs.csv")
        outcomes = pd.read_csv(ROOT / "target_outcomes.csv", usecols=["key", "later"])
        source = inputs.merge(outcomes, on="key", validate="one_to_one")
        target = pd.read_csv(ROOT / "development.csv", usecols=["key", "earlier"])
        fingerprint = source[["key", "earlier", "later"]].to_csv(index=False).encode()
    else:
        train_file = ROOT / "development.csv"
        source = pd.read_csv(train_file)
        target = pd.read_csv(ROOT / "target_inputs.csv")
        fingerprint = train_file.read_bytes()
    return (
        source.dropna(subset=["earlier", "later"]),
        target.dropna(subset=["earlier"]),
        hashlib.sha256(fingerprint).hexdigest(),
    )


def predict(variant, seed, replay, *, reverse=False, observe_draws=None):
    source, target, fingerprint = data(reverse)
    records = pd.concat(
        [source.assign(fold=0), target.assign(fold=1)], ignore_index=True
    )
    estimates = model.run(
        records,
        1,
        variant,
        seed,
        replay,
        features=["earlier"],
        outcome_fn=lambda frame: frame.later.to_numpy(dtype=float),
        study_root=ROOT / "reverse" if reverse else ROOT,
        source_sha256=fingerprint,
        observe_draws=observe_draws,
    )
    return pd.Series(estimates, index=target.key, name=variant)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["fit", "replay"])
    cli.add_argument("variant", choices=["primary", "challenger"])
    cli.add_argument("seed", type=int, choices=[22, 251])
    cli.add_argument("--reverse", action="store_true")
    args = cli.parse_args()
    predict(args.variant, args.seed, args.mode == "replay", reverse=args.reverse)
