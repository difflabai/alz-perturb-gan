"""Fit the ALZ formulation using one development fold and archive living-score draws."""

import argparse
import csv
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from particlegan.priors import NormalNoiseManipulator

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "replication_priorities" / "risk_readout"))
from train import (
    ALZ_SPEC_SHA256,
    SPEC_FILE,
    ConditionalPGAN,
    TrainingSettings,
    check_pypi,
    seeded_cpu_rng,
)


def forecast(heldout, setting, seed):
    spec = json.loads(SPEC_FILE.read_text())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("Unexpected ALZ formulation or ParticleGAN version")
    check_pypi(spec)
    torch.set_num_threads(1)
    limit = json.loads((ROOT / "trial.json").read_text())["limit"]
    source = ROOT / "cohort.csv"
    scores, arms = [], []
    with source.open() as stream:
        for row in csv.DictReader(stream):
            if int(row["fold"]) == 1 - heldout and row["status"] == "score":
                n = int(row["count"])
                scores.extend([int(row["low"])] * n)
                arms.extend([int(row["arm"])] * n)
    if min(arms.count(i) for i in (0, 1)) < 2:
        raise ValueError(
            "At least two measured living participants per training arm are required"
        )
    settings = spec["variants"][setting].copy()
    lr = settings.pop("lr")
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            2,
            seed,
            recipe_name=spec["recipe"],
            learning_rate=lr,
            settings=TrainingSettings(**spec["settings"], **settings),
        )
        model.fit(
            (2 * np.asarray(scores) / limit - 1)[:, None],
            np.asarray(arms),
            spec["updates"],
            min_condition_rows=2,
        )
        if model.trainer.completed_steps != spec["updates"]:
            raise ValueError("Incomplete fit")
        (noise,) = [
            m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
        ]
        if noise.sigma != settings["prior_sigma"]:
            raise ValueError("Unexpected training jitter")
        noise.sigma = spec["draw_jitter"]
        draws = np.stack(
            [model.sample(i, 4096, seed=8003 + seed)[:, 0] for i in (0, 1)]
        )
    if not np.isfinite(draws).all():
        raise ValueError("Nonfinite draws")
    ticks = np.rint((np.clip(draws, -1, 1) + 1) * limit / 2).astype(int)
    return {
        "heldout": heldout,
        "setting": setting,
        "seed": seed,
        "formulation_sha256": ALZ_SPEC_SHA256,
        "cohort_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "training_living_counts": [arms.count(i) for i in (0, 1)],
        "clipped_counts": (abs(draws) > 1).sum(axis=1).tolist(),
        "living_histograms": [
            np.bincount(x, minlength=limit + 1).tolist() for x in ticks
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heldout", type=int, choices=(0, 1))
    parser.add_argument("setting", choices=("primary", "challenger"))
    parser.add_argument("seed", type=int, choices=(22, 251))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = ROOT / "fits" / f"fold{args.heldout}-{args.setting}-{args.seed}.json"
    content = (
        json.dumps(forecast(args.heldout, args.setting, args.seed), indent=2) + "\n"
    )
    if args.write:
        path.parent.mkdir(exist_ok=True)
        path.write_text(content)
    elif path.read_text() != content:
        raise ValueError(f"Refit differs from {path.name}")
    print(path.name, flush=True)
