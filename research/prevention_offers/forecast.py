"""Fit independent seeds or freeze forecasts without opening the external trial."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from effects import ROOT, effects, references

sys.path.insert(0, str(ROOT.parent / "patient_outcomes"))
from fit import FORMULATION, run

CONDITION = "preventive offer"
ALZ_SHA = "d05242cc708831f50e7d6fca2f3166ab557727e630f03ba25b063b502716a12a"


def prepare():
    source = effects(pd.read_csv(ROOT / "source_trials.csv"))
    training = source[["study", "effect"]].assign(condition=CONDITION)
    training.to_csv(ROOT / "development.csv", index=False)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "fit", "freeze"])
    parser.add_argument("variant", nargs="?", choices=FORMULATION["variants"])
    parser.add_argument("seed", nargs="?", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    if (
        hashlib.sha256(
            (ROOT.parent / "patient_outcomes/formulation.json").read_bytes()
        ).hexdigest()
        != ALZ_SHA
    ):
        raise ValueError("The formulation must match ALZ unified_v17")
    if args.action == "fit":
        if args.variant is None or args.seed is None:
            parser.error("fit requires a variant and a seed")
        run(args.variant, args.seed, False, study_dir=ROOT)
        return
    source = prepare()
    if args.action == "prepare":
        return
    forecasts = references(source)
    for variant in FORMULATION["variants"]:
        medians = []
        for seed in FORMULATION["seeds"]:
            draws = {}
            run(variant, seed, True, study_dir=ROOT, observe_replay_draws=draws.update)
            meta = json.loads((ROOT / "fits" / f"{variant}-{seed}.json").read_text())
            if (
                meta["updates"] != FORMULATION["updates"]
                or len(draws[CONDITION]) != 512
            ):
                raise ValueError("Incomplete model fit or draws")
            medians.append(float(np.median(draws[CONDITION])))
        forecasts[variant] = np.mean(medians)
    pd.Series(forecasts, name="effect_per_1000").rename_axis("method").to_csv(
        ROOT / "frozen.csv", float_format="%.12g"
    )


if __name__ == "__main__":
    main()
