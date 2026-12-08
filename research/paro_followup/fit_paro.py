"""Fit or verify separate empirical study arms under the shared ALZ formulation."""

import argparse
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from paro_data import ARMS, HERE, training, workbook

sys.path.insert(0, str(HERE.parent / "replication_priorities" / "risk_readout"))
from fit_joint import fit_distribution
from train import SPEC_FILE, check_pypi


def fit(cache, arm, variant, seed, write):
    df, raw, digest = training(cache, arm)
    meta = {"input_sha256": np.array(digest), "source_rows": df.index.to_numpy()}
    fit_distribution(
        raw,
        meta,
        variant,
        seed,
        HERE / "weights" / f"{arm}-{variant}-{seed}.npz",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    check_pypi(spec)
    workbook(a.cache)
    print("Verified", spec["release"], spec["recipe"], flush=True)
    with ProcessPoolExecutor(
        max_workers=a.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(fit, a.cache, *job, a.write)
            for job in itertools.product(ARMS, spec["variants"], spec["seeds"])
        ]
        for job in jobs:
            job.result()
