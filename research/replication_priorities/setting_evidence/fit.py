"""Fit 12-week global improvement on the published phase II groups only."""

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
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    spec = json.loads(SPEC_FILE.read_text())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("Unexpected ParticleGAN version or ALZ formulation")
    groups = read(ROOT / "source.csv")
    if [r["arm"] for r in groups] != ["active", "placebo"]:
        raise ValueError("Expected one row for each phase II arm")
    columns = [
        "marked_improvement",
        "moderate_improvement",
        "minimal_improvement",
        "no_change",
        "minimal_worsening",
        "moderate_worsening",
        "marked_worsening",
    ]
    counts = np.array([[int(r[c]) for c in columns] for r in groups])
    totals, improved = counts.sum(axis=1), counts[:, :3].sum(axis=1)
    if (counts < 0).any() or (totals < 2).any():
        raise ValueError("Invalid phase II counts")
    torch.set_num_threads(1)
    rows = []
    for setting in spec["variants"]:
        for seed in spec["seeds"]:
            hard, continuous = fit(spec, setting, seed, totals, improved)
            for r, h, c in zip(groups, hard, continuous, strict=True):
                rows.append([setting, seed, r["arm"], f"{h:.10f}", f"{c:.10f}"])
    table(
        ROOT / "draws.csv",
        ["setting", "seed", "arm", "positive_draw", "continuous"],
        rows,
        args.write,
    )


if __name__ == "__main__":
    main()
