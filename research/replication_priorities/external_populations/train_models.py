"""Train the frozen ALZ configuration on development-trial groups."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outcome")
    parser.add_argument("setting", choices=("primary", "challenger"))
    parser.add_argument("seed", type=int, choices=(22, 251))
    parser.add_argument("--check-pypi", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    spec = json.loads(SPEC_FILE.read_text())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError(
            "ParticleGAN or the ALZ formulation differs from the reference"
        )
    if args.check_pypi:
        check_pypi(spec)
    torch.set_num_threads(1)
    groups = [r for r in read(HERE / "development.csv") if r["outcome"] == args.outcome]
    if not groups or len({(r["group"], r["arm"]) for r in groups}) != len(groups):
        raise ValueError("Unknown outcome or duplicated training condition")
    events = np.array([int(r["events"]) for r in groups])
    sizes = np.array([int(r["total"]) for r in groups])
    if (events < 0).any() or (events > sizes).any() or (sizes < 2).any():
        raise ValueError("Invalid development counts")
    hard, continuous = fit(spec, args.setting, args.seed, sizes, events)
    output = [
        [r["group"], r["arm"], f"{p:.10f}", f"{q:.10f}"]
        for r, p, q in zip(groups, hard, continuous, strict=True)
    ]
    table(
        HERE / f"{args.outcome}_{args.setting}_{args.seed}.csv",
        ["group", "arm", "risk_positive", "risk_continuous"],
        output,
        args.write,
    )


if __name__ == "__main__":
    main()
