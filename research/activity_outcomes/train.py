"""Train on development reference patients, then forecast from baseline only."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from records import FEATURES, SHA256, participants
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "participant_outcomes"))
from model import FORMULATION, run, smooth, standardize


def development(data):
    return data.loc[
        data.fold.eq(0) & data.arm.eq(0), ["key", "fold", *FEATURES, "event"]
    ].copy()


def query(data):
    return data.loc[data.fold.eq(1), ["key", "fold", *FEATURES]].copy()


def pgan(train, held, variant, seed, replay):
    if "event" in held or "arm" in held:
        raise ValueError("Validation labels entered forecast input")
    joint = pd.concat([train, held], ignore_index=True)
    return run(
        joint,
        1,
        variant,
        seed,
        replay,
        features=FEATURES,
        outcome_fn=lambda d: d.event.to_numpy(float),
        study_root=ROOT,
        source_sha256=SHA256,
    )


def freeze(train, held):
    x, xt = standardize(train[FEATURES].to_numpy(float), held[FEATURES].to_numpy(float))
    y = train.event.to_numpy()
    out = pd.DataFrame(
        {
            "key": held.key.to_numpy(),
            "prevalence": (y.sum() + 0.5) / (len(y) + 1),
            "kernel": smooth(x, y, xt),
            "logistic": LogisticRegression(C=1, solver="lbfgs", max_iter=2000)
            .fit(x, y)
            .predict_proba(xt)[:, 1],
        }
    )
    for variant in FORMULATION["variants"]:
        out[variant] = np.mean(
            [pgan(train, held, variant, s, True) for s in FORMULATION["seeds"]], axis=0
        )
    rows = []
    for method in list(out)[1:]:
        ordered = out[["key", method]].rename(columns={method: "probability"}).copy()
        ordered["probability"] = ordered.probability.clip(0.01, 0.99)
        ordered = ordered.sort_values(["probability", "key"], ascending=[False, True])
        ordered["priority"] = np.arange(len(ordered)) < (len(ordered) + 2) // 3
        rows.append(ordered.assign(method=method))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["fit", "freeze"])
    cli.add_argument("variant", choices=FORMULATION["variants"], nargs="?")
    cli.add_argument("seed", type=int, choices=FORMULATION["seeds"], nargs="?")
    args = cli.parse_args()
    data = participants()
    train = development(data)
    held = query(data)
    if args.action == "fit":
        pgan(train, held, args.variant, args.seed, False)
    else:
        freeze(train, held).to_csv(
            ROOT / "forecasts.csv", index=False, float_format="%.16g"
        )
