"""Fit the reference ALZ settings to partial plasma exposure in first-dose profiles."""

import argparse
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cohort import HERE, profiles, training

sys.path.insert(0, str(HERE.parent / "replication_priorities" / "risk_readout"))
from fit_joint import fit_distribution
from train import SPEC_FILE, check_pypi


def archive(fold, variant, seed):
    return HERE / "weights" / f"fold{fold}-{variant}-{seed}.npz"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    check_pypi(spec)
    first = profiles(a.cache, 1)
    print("Verified", spec["release"], spec["recipe"], flush=True)
    with ProcessPoolExecutor(
        max_workers=a.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(
                fit_distribution,
                *training(first, fold),
                variant,
                seed,
                archive(fold, variant, seed),
                a.write,
            )
            for fold, variant, seed in itertools.product(
                range(3), spec["variants"], spec["seeds"]
            )
        ]
        for job in jobs:
            job.result()
