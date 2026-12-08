"""Fit or replay the ALZ formulation separately for observed functional loss and its absence."""

import argparse
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from data import CLASSES, HERE, training

sys.path.insert(0, str(HERE.parent / "replication_priorities" / "risk_readout"))
from fit_joint import fit_distribution, restore  # noqa: F401
from train import SPEC_FILE, check_pypi, seeded_cpu_rng  # noqa: F401


def archive(cls, variant, seed):
    return HERE / "weights" / f"{CLASSES[cls]}-{variant}-{seed}.npz"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    check_pypi(spec)
    data = training(a.cache)
    print(
        spec["release"],
        spec["recipe"],
        {CLASSES[k]: len(raw) for k, (raw, _) in data.items()},
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=a.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [
            pool.submit(fit_distribution, *data[k], v, s, archive(k, v, s), a.write)
            for k, v, s in itertools.product(CLASSES, spec["variants"], spec["seeds"])
        ]
        for f in futures:
            f.result()
