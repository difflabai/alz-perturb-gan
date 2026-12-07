"""Fit the locked ALZ formulation using development participants only."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import read, table
from clinical_events.train_arms import population_probability
from risk_readout.train import ALZ_SPEC_SHA256, SPEC_FILE, check_pypi, fit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("setting", choices=("primary", "challenger"))
    cli.add_argument("seed", type=int, choices=(22, 251))
    cli.add_argument(
        "--data-dir",
        type=Path,
        default=HERE,
        help="Directory containing the cohort tables and fitted probabilities",
    )
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--check-pypi", action="store_true")
    args = cli.parse_args()
    folder = args.data_dir
    spec = json.loads(SPEC_FILE.read_text())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("Installed release or reference formulation differs")
    if args.check_pypi:
        check_pypi(spec)
    torch.set_num_threads(1)
    rows = read(folder / "development.csv")
    events = np.array([int(r["events"]) for r in rows])
    sizes = np.array([int(r["n"]) for r in rows])
    if (sizes < 2).any() or (events < 0).any() or (events > sizes).any():
        raise ValueError("Invalid development cells")
    weight = 8
    positive, continuous = fit(
        spec, args.setting, args.seed, sizes + (weight - 1) * events, weight * events
    )
    output = [
        [
            row["profile"],
            f"{population_probability(h, weight):.10f}",
            f"{population_probability(s, weight):.10f}",
        ]
        for row, h, s in zip(rows, positive, continuous, strict=True)
    ]
    table(
        folder / f"{args.setting}_{args.seed}.csv",
        ["profile", "positive", "continuous"],
        output,
        args.write,
    )


if __name__ == "__main__":
    main()
