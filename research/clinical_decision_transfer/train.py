"""Fit or replay the study using the unchanged ALZ Unified v17 binary model."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "subgroup_transfer"))
from model import FORMULATION, run


def probabilities(variant, seed, replay, *, observe_replay_draws=None):
    return run(
        variant,
        seed,
        replay,
        source=ROOT / "development.csv",
        folder=ROOT / "fits",
        observe_replay_draws=observe_replay_draws,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "replay"])
    parser.add_argument("variant", choices=FORMULATION["variants"])
    parser.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    probabilities(args.variant, args.seed, args.mode == "replay")
