"""Fit comparator-arm symptom outcomes and replay active-arm baseline-only forecasts."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "participant_outcomes"))
from model import FORMULATION, run, smooth, standardize

FEATURES = ["baseline", "companion"]


def inputs():
    directory = ROOT / ".inputs"
    records = []
    for name, columns in [
        ("reference", ["key", *FEATURES, "outcome"]),
        ("query", ["key", *FEATURES]),
    ]:
        path = directory / (name + ".csv")
        d = pd.read_csv(path, dtype={"key": str}, float_precision="round_trip")
        if list(d) != columns or d.key.isna().any() or d.key.duplicated().any():
            raise ValueError("Invalid forecast input columns or identifiers")
        records.append(d)
    train, held = records
    if set(train.key) & set(held.key) or train.outcome.isna().any():
        raise ValueError("Missing training outcomes or overlapping participants")
    sha = hashlib.sha256((directory / "reference.csv").read_bytes()).hexdigest()
    return train, held, sha


def pgan(variant, seed, replay):
    train, held, sha = inputs()
    return run(
        pd.concat([train.assign(fold=0), held.assign(fold=1)], ignore_index=True),
        1,
        variant,
        seed,
        replay,
        features=FEATURES,
        outcome_fn=lambda d: d.outcome.to_numpy(),
        study_root=ROOT,
        source_sha256=sha,
    )


def forecasts():
    train, held, _ = inputs()
    x, q = standardize(train[FEATURES].to_numpy(), held[FEATURES].to_numpy())
    y = train.outcome.to_numpy()
    baseline = held.baseline.to_numpy()
    result = pd.DataFrame(
        {
            "key": held.key,
            "mean": y.mean(),
            "carry": baseline,
            "average_change": baseline + (train.outcome - train.baseline).mean(),
            "ridge": Ridge(alpha=1).fit(x, y).predict(q),
            "kernel": smooth(x, y, q),
        }
    )
    for variant in FORMULATION["variants"]:
        result[variant] = np.mean(
            [pgan(variant, seed, True) for seed in FORMULATION["seeds"]], axis=0
        )
    return result


def freeze():
    # Record one digest per method; individual trial rows stay in the local cache.
    estimates = forecasts().set_index("key")
    out = []
    for name, s in estimates.items():
        digest = hashlib.sha256(s.round(10).to_csv(header=True).encode()).hexdigest()
        out.append({"method": name, "people": len(s), "sha256": digest})
    pd.DataFrame(out).to_csv(ROOT / "forecast_hashes.csv", index=False)
    estimates.to_csv(ROOT / ".inputs/predictions.csv", float_format="%.17g")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["fit", "freeze"])
    cli.add_argument("variant", nargs="?", choices=FORMULATION["variants"])
    cli.add_argument("seed", nargs="?", choices=FORMULATION["seeds"], type=int)
    args = cli.parse_args()
    if args.action == "fit":
        if args.variant is None or args.seed is None:
            cli.error("fit requires a variant and seed")
        pgan(args.variant, args.seed, False)
    else:
        freeze()
