"""Fit one clinical contrast with separate treatment-arm weights, or check saved outputs."""

import argparse
import hashlib
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "risk_readout"))
from calibrate import read, table
from train import ALZ_SPEC_SHA256, SPEC_FILE, check_pypi, fit, readouts

ARMS = ("active", "placebo")


def member(job):
    spec, row, arm, variant, seed = job
    torch.set_num_threads(1)
    n = np.array([int(row[a + "_n"]) for a in ARMS])
    events = np.array([int(row[a + "_events"]) for a in ARMS])
    if (events < 0).any() or (events > n).any() or (n < 2).any():
        raise ValueError("Invalid development counts")
    indices = range(2) if arm == "shared" else [ARMS.index(arm)]
    rows = []

    def record(step, hard, continuous):
        for i in indices:
            rows.append(
                [
                    arm,
                    variant,
                    seed,
                    step,
                    ARMS[i],
                    f"{hard[i]:.10f}",
                    f"{continuous[i]:.10f}",
                ]
            )

    def checkpoint(step, model):
        if step == spec["updates"] // 2:
            with torch.random.fork_rng(devices=[]):
                record(step, *readouts(model, 2, seed, spec))

    if arm != "shared":
        # Keep both condition codes. Only the observed arm receives training batches.
        absent = 1 - ARMS.index(arm)
        n[absent] = 0
        events[absent] = 0
    hard, continuous = fit(
        spec,
        variant,
        seed,
        n,
        events,
        after_step=checkpoint if arm != "shared" else None,
    )
    record(spec["updates"], hard, continuous)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "outcome", choices=[r["outcome"] for r in read(ROOT / "development.csv")]
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check-pypi", action="store_true")
    args = parser.parse_args()

    spec = json.loads(SPEC_FILE.read_text())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("Unexpected ParticleGAN release or ALZ formulation")
    if args.check_pypi:
        check_pypi(spec)
    if args.workers < 1:
        parser.error("--workers must be positive")
    (row,) = [r for r in read(ROOT / "development.csv") if r["outcome"] == args.outcome]
    modes = (*ARMS, "shared") if args.outcome == "vertebral_fracture" else ARMS
    jobs = [
        (spec, row, *j)
        for j in itertools.product(modes, spec["variants"], spec["seeds"])
    ]
    if args.workers == 1:
        groups = list(map(member, jobs))
    else:
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(jobs)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            groups = list(pool.map(member, jobs))
    table(
        ROOT / f"members_{args.outcome}.csv",
        [
            "fit_arm",
            "setting",
            "seed",
            "updates",
            "read_arm",
            "positive_draw",
            "continuous",
        ],
        list(itertools.chain.from_iterable(groups)),
        args.write,
    )


if __name__ == "__main__":
    main()
