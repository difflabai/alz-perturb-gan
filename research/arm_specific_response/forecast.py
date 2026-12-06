"""Build separate arm training tables, fit the reference recipe and freeze arm contrasts."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "paired_response"
sys.path.insert(0, str(PRIOR))
from model import ARMS, FORMULATION, run


def prepare():
    for half in (0, 1):
        counts = pd.read_csv(PRIOR / f"development{half}.csv")
        for arm in ARMS:
            counts[counts.arm.eq(arm)].to_csv(
                ROOT / f"half{half}-{arm}.csv", index=False
            )


def single(half, arm, variant, seed, replay):
    return run(
        half,
        variant,
        seed,
        replay=replay,
        arms=(arm,),
        source=ROOT / f"half{half}-{arm}.csv",
        directory=ROOT / "fits" / f"half{half}" / arm,
    )


def freeze(half):
    forecasts = []
    for arm in ARMS:
        values = {"arm": arm}
        for variant in FORMULATION["variants"]:
            values[variant] = np.mean(
                [
                    single(half, arm, variant, seed, True)[0].item()
                    for seed in FORMULATION["seeds"]
                ]
            )
        forecasts.append(values)
    pd.DataFrame(forecasts).to_csv(
        ROOT / f"separate{half}.csv", index=False, float_format="%.12f"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    commands.add_parser("prepare")
    commands.add_parser("freeze").add_argument("half", type=int, choices=(0, 1))
    fit = commands.add_parser("fit")
    fit.add_argument("half", type=int, choices=(0, 1))
    fit.add_argument("arm", choices=ARMS)
    fit.add_argument("variant", choices=FORMULATION["variants"])
    fit.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "freeze":
        freeze(args.half)
    else:
        single(args.half, args.arm, args.variant, args.seed, False)
