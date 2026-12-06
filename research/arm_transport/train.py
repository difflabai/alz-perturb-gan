"""Fit or replay a shared or arm-specific model with the ALZ Unified v17 recipe."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "subgroup_transfer"))
from model import FORMULATION, run

INPUTS = {"joint": "source.csv", "active": "active.csv", "control": "control.csv"}


def fit(scope, variant, seed, replay):
    return run(
        variant, seed, replay, source=ROOT / INPUTS[scope], folder=ROOT / "fits" / scope
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "replay"])
    parser.add_argument("scope", choices=INPUTS)
    parser.add_argument("variant", choices=FORMULATION["variants"])
    parser.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    fit(args.scope, args.variant, args.seed, args.stage == "replay")
