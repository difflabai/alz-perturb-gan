"""Fit separate randomized memory-aid arms with the shared ALZ settings."""

import argparse
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cohort import ARMS, HERE, training

sys.path.insert(0, str(HERE.parent / "replication_priorities" / "risk_readout"))
from fit_joint import fit_distribution
from train import SPEC_FILE, check_pypi


def archive(arm, variant, seed):
    return HERE / "weights" / f"{ARMS[arm]}-{variant}-{seed}.npz"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    check_pypi(spec)
    data = training(a.cache)
    print("Verified", spec["release"], spec["recipe"], flush=True)
    with ProcessPoolExecutor(
        max_workers=a.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(
                fit_distribution,
                *data[arm],
                variant,
                seed,
                archive(arm, variant, seed),
                a.write,
            )
            for arm, variant, seed in itertools.product(
                ARMS, spec["variants"], spec["seeds"]
            )
        ]
        for job in jobs:
            job.result()
