"""Estimate a later interval hazard from eight early cumulative-hazard increments per arm."""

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
from train import (
    ALZ_SPEC_SHA256,
    SPEC_FILE,
    ConditionalPGAN,
    NormalNoiseManipulator,
    TrainingSettings,
    check_pypi,
    seeded_cpu_rng,
)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("setting", choices=("primary", "challenger"))
    cli.add_argument("seed", type=int, choices=(22, 251))
    cli.add_argument("--check-pypi", action="store_true")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    spec = json.loads(SPEC_FILE.read_text())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("Reference release or ALZ formulation differs")
    if args.check_pypi:
        check_pypi(spec)
    early = read(HERE / "early.csv")
    if len(early) != 33:
        raise ValueError("Expected 33 early curve landmarks")
    arms = ("active", "control")
    s = np.array([[float(row[a]) for a in arms] for row in early[::4]])
    if (
        not np.all((s > 0) & (s <= 1))
        or not np.all(s[0] == 1)
        or np.any(np.diff(s, axis=0) > 0)
    ):
        raise ValueError("Invalid early survivor curve")
    inc = -np.diff(np.log(s), axis=0)
    center = float(np.median(inc.mean(axis=1)))
    scale = float(np.std(inc.mean(axis=1)))
    if not scale > 0:
        raise ValueError("No variation in early intervals")
    data = ((inc - center) / scale).reshape(-1, 1)
    labels = np.tile(np.arange(2), len(inc))
    config = spec["variants"][args.setting].copy()
    lr = config.pop("lr")
    settings = TrainingSettings(**spec["settings"], **config)
    torch.set_num_threads(1)
    with seeded_cpu_rng(args.seed):
        model = ConditionalPGAN(
            1,
            2,
            args.seed,
            recipe_name=spec["recipe"],
            learning_rate=lr,
            settings=settings,
        )
        model.fit(data, labels, spec["updates"], min_condition_rows=2)
        if model.trainer.completed_steps != spec["updates"]:
            raise ValueError("Incomplete fit")
        (noise,) = [
            m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
        ]
        jitter = noise.sigma
        try:
            noise.sigma = spec["draw_jitter"]
            medians = [
                float(
                    np.median(
                        model.sample(i, 512, seed=8003 + args.seed) * scale + center
                    )
                )
                for i in range(2)
            ]
        finally:
            noise.sigma = jitter
    if not np.isfinite(medians).all():
        raise ValueError("Non-finite predicted increment")
    table(
        HERE / f"{args.setting}_{args.seed}.csv",
        ["arm", "median_increment"],
        [[a, f"{v:.12f}"] for a, v in zip(arms, medians, strict=True)],
        args.write,
    )


if __name__ == "__main__":
    main()
