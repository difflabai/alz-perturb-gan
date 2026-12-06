"""Fit the shared ALZ scalar model to training participants' changes by treatment arm."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "baseline_prognosis"))
from trial import participants

sys.path.insert(0, str(ROOT.parent / "patient_outcomes"))
from fit import FORMULATION, run

DESIGN = json.loads((ROOT / "design.json").read_text())
ARMS = [DESIGN["comparator"], DESIGN["active"]]


def cohort():
    data = participants()
    return data.loc[data.arm.isin(ARMS)].copy()


def bands(before, cut):
    return np.where(before <= cut, "lower", "higher")


def split(data, fold):
    train = data.loc[data.fold.ne(fold)].copy()
    test = data.loc[data.fold.eq(fold)].copy()
    if set(train.key) & set(test.key):
        raise ValueError("Participant overlap")
    cut = float(train.before.median())
    for frame in [train, test]:
        frame["band"] = bands(frame.before, cut)
    full = pd.MultiIndex.from_product([ARMS, ["lower", "higher"]])
    counts = train.groupby(["arm", "band"]).size().reindex(full, fill_value=0)
    supported = bool(counts.min() >= 2)
    for frame in [train, test]:
        frame["group"] = frame.band if supported else "pooled"
    return train, test, cut, supported


def fit_or_draw(data, fold, variant, seed, replay, fit_directory=None):
    train, _, _, _ = split(data, fold)
    development = pd.DataFrame(
        {
            "study": train.key,
            "condition": train.arm + "/" + train.group,
            "effect": train.after - train.before,
        }
    ).sort_values("study")
    means = {}

    def summarize(draws):
        means.update({k: float(np.mean(v, dtype=np.float64)) for k, v in draws.items()})

    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        development.to_csv(directory / "development.csv", index=False, float_format="%.17g")
        run(
            variant,
            seed,
            replay,
            directory,
            fit_directory=fit_directory or ROOT / "fits" / f"fold-{fold}",
            observe_replay_draws=summarize,
        )
    return means


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "replay"])
    parser.add_argument("fold", type=int, choices=[0, 1])
    parser.add_argument("variant", choices=FORMULATION["variants"])
    parser.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    fit_or_draw(cohort(), args.fold, args.variant, args.seed, args.mode == "replay")
