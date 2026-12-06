"""Fit or replay the ALZ binary-outcome model on one development half."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
original_path = sys.path.copy()
sys.path.insert(0, str(ROOT.parent / "subgroup_transfer"))
from model import FORMULATION, run

sys.path[:] = original_path


def probabilities(half, variant, seed, replay):
    return run(
        variant,
        seed,
        replay,
        source=ROOT / f"development{half}.csv",
        folder=ROOT / "fits" / f"half{half}",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "replay"])
    parser.add_argument("half", type=int, choices=[0, 1])
    parser.add_argument("variant", choices=FORMULATION["variants"])
    parser.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    probabilities(args.half, args.variant, args.seed, args.mode == "replay")
