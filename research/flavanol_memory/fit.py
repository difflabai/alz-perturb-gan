"""Train the ALZ reference formulation on the two non-assayed randomized arms."""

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


def archive(arm, variant, seed):
    return HERE / "weights" / f"arm-{arm}-{variant}-{seed}.npz"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    check_pypi(spec)
    d = training(a.cache)
    print("Development people by arm", d.arm.value_counts().to_dict(), flush=True)
    with ProcessPoolExecutor(
        max_workers=a.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = []
        for arm, v, s in itertools.product((0, 1), spec["variants"], spec["seeds"]):
            jobs.append(
                pool.submit(
                    fit_distribution, *inputs(d, arm), v, s, archive(arm, v, s), a.write
                )
            )
        for job in jobs:
            job.result()
