"""Fit arm-blind change forecasts out of fold and freeze the patient forecast digests."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / ".inputs"
FEATURES = ["baseline", "companion"]
sys.path.insert(0, str(ROOT.parent / "participant_outcomes"))
import model


def load():
    d = pd.read_csv(INPUTS / "participants.csv", float_precision="round_trip")
    if list(d) != ["key", "fold", *FEATURES, "outcome"] or d.key.duplicated().any():
        raise ValueError("Unexpected participant data or treatment field")
    return d.dropna(subset=["baseline"]).copy()


def fold_input(d, fold):
    # Remove held-out outcomes before calling any learner, including on replay.
    x = d.copy()
    x.loc[x.fold.eq(fold), "outcome"] = np.nan
    digest = hashlib.sha256(
        x.to_csv(index=False, float_format="%.17g").encode()
    ).hexdigest()
    return x, digest


def pgan(d, fold, variant, seed, replay):
    x, digest = fold_input(d, fold)
    delta = model.run(
        x,
        fold,
        variant,
        seed,
        replay,
        features=FEATURES,
        outcome_fn=lambda frame: (frame.outcome - frame.baseline).to_numpy(),
        study_root=ROOT,
        source_sha256=digest,
    )
    return x.loc[x.fold.eq(fold), "baseline"].to_numpy() + delta


def forecasts(d, fold):
    x, _ = fold_input(d, fold)
    train = x.loc[x.fold.ne(fold)].dropna(subset=["outcome"])
    held = x.loc[x.fold.eq(fold)]
    z, q = model.standardize(train[FEATURES].to_numpy(), held[FEATURES].to_numpy())
    delta = (train.outcome - train.baseline).to_numpy()
    base = held.baseline.to_numpy()
    out = dict(
        key=held.key,
        fold=fold,
        unadjusted=np.zeros_like(base),
        baseline=base,
        mean_change=base + delta.mean(),
        ridge=base + Ridge(alpha=1).fit(z, delta).predict(q),
        kernel=base + model.smooth(z, delta, q),
    )
    for variant in model.FORMULATION["variants"]:
        out[variant] = np.mean(
            [pgan(d, fold, variant, seed, True) for seed in model.FORMULATION["seeds"]],
            axis=0,
        )
    return pd.DataFrame(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("fold", type=int, choices=(0, 1))
    fit.add_argument("variant", choices=model.FORMULATION["variants"])
    fit.add_argument("seed", type=int, choices=model.FORMULATION["seeds"])
    sub.add_parser("freeze")
    args = cli.parse_args()
    d = load()
    if args.action == "fit":
        pgan(d, args.fold, args.variant, args.seed, False)
        return
    predicted = (
        pd.concat([forecasts(d, fold) for fold in (0, 1)])
        .sort_values("key")
        .set_index("key")
    )
    predicted.to_csv(INPUTS / "predictions.csv", float_format="%.17g")
    rows = []
    for name, s in predicted.drop(columns="fold").items():
        rows.append(
            dict(
                method=name,
                people=len(s),
                sha256=hashlib.sha256(s.round(10).to_csv().encode()).hexdigest(),
            )
        )
    pd.DataFrame(rows).to_csv(ROOT / "forecast_hashes.csv", index=False)


if __name__ == "__main__":
    main()
