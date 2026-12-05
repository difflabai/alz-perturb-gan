"""Replay the recorded trial analysis on CPU, or retrain the four models."""

import argparse

import fit
import forecast
import precision
import prepare
import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Train from scratch and replace saved fit artifacts",
    )
    args = parser.parse_args()
    prepare.main()
    for variant in fit.FORMULATION["variants"]:
        for seed in fit.FORMULATION["seeds"]:
            fit.run(variant, seed, replay=not args.refit)
    forecast.main()
    precision.main()
    score.main()


if __name__ == "__main__":
    main()
