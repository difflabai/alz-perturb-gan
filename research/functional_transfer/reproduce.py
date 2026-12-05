"""Replay all four checkpoints and regenerate published results, or retrain from scratch."""

import argparse
from forecast import FORMULATION, fit, combine
from prepare import prepare
from score import score

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    prepare()
    for arm in FORMULATION["variants"]:
        for seed in FORMULATION["seeds"]:
            fit(arm, seed, replay=not args.refit)
    combine()
    score()
