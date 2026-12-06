"""Use the shared ALZ Unified v17 binary model with only the source trial inputs."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "subgroup_transfer"))
from model import FORMULATION, run


def model_risks(variant, seed, replay, *, study=ROOT):
    estimates = run(
        variant, seed, replay, source=study / "source.csv", folder=study / "fits"
    )
    return {arm: risk for (_, arm), risk in estimates.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "replay"])
    parser.add_argument("variant", choices=list(FORMULATION["variants"]))
    parser.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    model_risks(args.variant, args.seed, args.mode == "replay")
