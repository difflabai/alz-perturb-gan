"""Fit or replay conditional probabilities for a later adverse functional outcome."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".inputs"
sys.path.insert(0, str(ROOT.parent / "participant_outcomes"))
import model

FEATURES = ["first", "companion"]


def pgan(data, variant, seed, replay):
    draws = []
    model.run(
        data,
        1,
        variant,
        seed,
        replay,
        features=FEATURES,
        outcome_fn=lambda g: g.outcome.to_numpy(),
        study_root=ROOT,
        source_sha256=hashlib.sha256((CACHE / "training.csv").read_bytes()).hexdigest(),
        observe_draws=draws.append if replay else None,
    )
    if replay:
        ref = data.loc[data.fold.eq(0)].dropna(subset=["outcome"])
        test = data.loc[data.fold.eq(1)]
        _, query = model.standardize(
            ref[FEATURES].to_numpy(), test[FEATURES].to_numpy()
        )
        samples = draws[0]
        events = samples[:, -1] * ref.outcome.std(ddof=0) + ref.outcome.mean() >= 0.5
        return model.smooth(samples[:, :-1], events, query)


def main():
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("variant", choices=model.FORMULATION["variants"])
    fit.add_argument("seed", type=int, choices=model.FORMULATION["seeds"])
    sub.add_parser("freeze")
    args = cli.parse_args()
    raw = pd.read_csv(CACHE / "training.csv", float_precision="round_trip")
    if (
        raw.key.duplicated().any()
        or list(raw) != ["key", *FEATURES, "flag", "outcome", "fold"]
        or raw.loc[raw.fold.eq(1), "outcome"].notna().any()
    ):
        raise ValueError("Unexpected inputs or a reserved outcome reached the learner")
    data = raw.dropna(subset=FEATURES).copy()
    ref = data.loc[data.fold.eq(0)].dropna(subset=["outcome"])
    held = data.loc[data.fold.eq(1)].copy()
    if set(ref.outcome) != {0, 1}:
        raise ValueError("The development cohort needs both outcomes")
    if args.action == "fit":
        pgan(data, args.variant, args.seed, False)
        return
    z, q = model.standardize(ref[FEATURES].to_numpy(), held[FEATURES].to_numpy())
    target = ref.outcome.to_numpy()
    probability = (target.sum() + 0.5) / (len(target) + 1)
    groups = ref.groupby("flag").outcome.agg(["sum", "count"])
    held["prevalence"] = probability
    held["direct"] = held.flag.astype(float)
    held["stratified"] = held.flag.map(
        (groups["sum"] + 0.5) / (groups["count"] + 1)
    ).fillna(probability)
    held["logistic"] = (
        LogisticRegression(C=1, max_iter=2000).fit(z, target).predict_proba(q)[:, 1]
    )
    held["kernel"] = model.smooth(z, target, q)
    for variant in model.FORMULATION["variants"]:
        held[variant] = np.mean(
            [pgan(data, variant, seed, True) for seed in model.FORMULATION["seeds"]],
            axis=0,
        )
    pred = held.set_index("key")[
        [
            "direct",
            "prevalence",
            "stratified",
            "logistic",
            "kernel",
            "primary",
            "challenger",
        ]
    ]
    if not np.isfinite(pred).all().all() or np.any((pred < 0) | (pred > 1)):
        raise ValueError("Invalid event probabilities")
    pred.to_csv(CACHE / "forecasts.csv", float_format="%.17g")
    hashes = [
        dict(
            method=col,
            people=len(pred),
            sha256=hashlib.sha256(
                pred[[col]].to_csv(float_format="%.12f").encode()
            ).hexdigest(),
        )
        for col in pred
    ]
    pd.DataFrame(hashes).to_csv(ROOT / "forecast_hashes.csv", index=False)


if __name__ == "__main__":
    main()
