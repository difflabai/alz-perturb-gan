"""Fit separate WHELD and usual-care outcomes under the shared ALZ formulation."""

import argparse
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from wheld_data import HERE, development, directory, training

sys.path.insert(0, str(HERE.parent / "replication_priorities" / "risk_readout"))
from fit_joint import fit_distribution
from train import SPEC_FILE, check_pypi


def archive(arm, variant, seed, block=3):
    return directory(block) / "weights" / f"arm{arm}-{variant}-{seed}.npz"


def run(data, arm, variant, seed, write, block):
    raw, meta = data
    fit_distribution(
        raw, meta, variant, seed, archive(arm, variant, seed, block), write
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--block", type=int, choices=[1, 2, 3], default=3)
    a = p.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    check_pypi(spec)
    d = development(a.cache, a.block)
    if a.write:
        directory(a.block).mkdir(exist_ok=True)
    data = [training(d, arm) for arm in [0, 1]]
    print(
        "Verified", spec["release"], spec["recipe"], "development", len(d), flush=True
    )
    with ProcessPoolExecutor(
        max_workers=a.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [
            pool.submit(run, data[arm], arm, v, s, a.write, a.block)
            for arm, v, s in itertools.product([0, 1], spec["variants"], spec["seeds"])
        ]
        for f in futures:
            f.result()
