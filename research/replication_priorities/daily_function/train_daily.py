"""Train treatment-arm forecasts using only the development counts for one outcome."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "risk_readout"))
from calibrate import read, table
from train import ALZ_SPEC_SHA256, SPEC_FILE, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "outcome", choices=[r["outcome"] for r in read(ROOT / "development.csv")]
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    spec = json.loads(SPEC_FILE.read_text())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("Unexpected ParticleGAN release or ALZ formulation")
    row = next(
        r for r in read(ROOT / "development.csv") if r["outcome"] == args.outcome
    )
    arms = ("active", "placebo")
    n = np.array([int(row[a + "_n"]) for a in arms])
    events = np.array([int(row[a + "_events"]) for a in arms])
    if (events < 0).any() or (events > n).any() or (n < 1).any():
        raise ValueError("Invalid development arm counts")
    torch.set_num_threads(1)
    results = []
    for variant in spec["variants"]:
        for seed in spec["seeds"]:
            hard, continuous = fit(spec, variant, seed, n, events)
            for arm, h, c in zip(arms, hard, continuous, strict=True):
                results.append([variant, seed, arm, f"{h:.10f}", f"{c:.10f}"])
    table(
        ROOT / f"draws_{args.outcome}.csv",
        ["setting", "seed", "arm", "positive_draw", "continuous"],
        results,
        args.write,
    )


if __name__ == "__main__":
    main()
