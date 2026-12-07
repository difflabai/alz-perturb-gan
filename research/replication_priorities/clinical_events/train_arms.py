"""Fit two randomized arms independently under ordinary and enriched event sampling."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "risk_readout"))
from calibrate import read, table
from train import ALZ_SPEC_SHA256, SPEC_FILE, check_pypi, fit

ARMS = ("active", "control")
WEIGHTS = {"ordinary": 1, "enriched": 8}


def population_probability(sample_probability, weight):
    return sample_probability / (weight - (weight - 1) * sample_probability)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sampling", choices=WEIGHTS)
    parser.add_argument("setting", choices=("primary", "challenger"))
    parser.add_argument("seed", type=int, choices=(22, 251))
    parser.add_argument("--check-pypi", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=HERE,
        help="Directory containing development.csv and the saved arm forecasts",
    )
    args = parser.parse_args()
    spec = json.loads(SPEC_FILE.read_text())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError(
            "ParticleGAN release or ALZ formulation differs from the reference"
        )
    if args.check_pypi:
        check_pypi(spec)
    torch.set_num_threads(1)
    data = read(args.data_dir / "development.csv")
    if sorted(r["arm"] for r in data) != sorted(ARMS):
        raise ValueError("Expected one development row per randomized arm")
    weight = WEIGHTS[args.sampling]
    output = []
    for row in data:
        arm = row["arm"]
        i = ARMS.index(arm)
        e, n = int(row["events"]), int(row["total"])
        if not 0 < e < n:
            raise ValueError("Need observed events and nonevents")
        events, totals = np.zeros(2, dtype=int), np.zeros(2, dtype=int)
        events[i] = weight * e
        totals[i] = n - e + events[i]
        hard, soft = fit(spec, args.setting, args.seed, totals, events)
        values = [
            hard[i],
            soft[i],
            population_probability(hard[i], weight),
            population_probability(soft[i], weight),
        ]
        output.append([arm, *[f"{v:.10f}" for v in values]])
    path = args.data_dir / f"{args.sampling}_{args.setting}_{args.seed}.csv"
    table(
        path,
        ["arm", "positive_draw", "continuous", "positive_risk", "continuous_risk"],
        output,
        args.write,
    )


if __name__ == "__main__":
    main()
