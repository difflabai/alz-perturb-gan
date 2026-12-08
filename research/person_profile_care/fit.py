"""Fit the ALZ Unified v17 joint model using only middle-sequence homes."""

import argparse
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from data import HERE, inputs, training

sys.path.insert(0, str(HERE.parent / "replication_priorities/risk_readout"))
from fit_joint import fit_distribution, restore  # noqa: F401
from train import SPEC_FILE, check_pypi, seeded_cpu_rng  # noqa: F401


def archive(variant, seed):
    return HERE / "weights" / f"{variant}-{seed}.npz"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    check_pypi(spec)
    dev = training(a.cache)
    raw, meta = inputs(dev)
    print("Development residents, homes:", len(dev), dev.home.nunique(), flush=True)
    with ProcessPoolExecutor(
        max_workers=a.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(fit_distribution, raw, meta, v, s, archive(v, s), a.write)
            for v, s in itertools.product(spec["variants"], spec["seeds"])
        ]
        for job in jobs:
            job.result()
