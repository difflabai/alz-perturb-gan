"""Fit or reproduce the ten-person diet study's five whole-person splits."""

import argparse
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from diet import HERE, extract, training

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
    d = extract(a.cache)
    spec = json.loads(SPEC_FILE.read_bytes())
    check_pypi(spec)
    print(
        "Verified", spec["release"], spec["recipe"], len(d), "participants", flush=True
    )
    groups = [training(d, i) for i in range(5)]
    with ProcessPoolExecutor(
        max_workers=a.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(fit_distribution, *groups[i], v, s, archive(i, v, s), a.write)
            for i, v, s in itertools.product(range(5), spec["variants"], spec["seeds"])
        ]
        for job in jobs:
            job.result()
