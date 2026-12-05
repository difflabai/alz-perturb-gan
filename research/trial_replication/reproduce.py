"""Replay all cross-program priors and score the forecasts or retrain with --refit."""

import argparse
from replicate import FORMULATION, combine, load_design, run
from score import score
from clinical import clinical
from audit import audit

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    for drug in load_design().index:
        for arm in FORMULATION["variants"]:
            for seed in FORMULATION["seeds"]:
                run(drug, arm, seed, replay=not args.refit)
    combine()
    audit()
    score()
    clinical()
