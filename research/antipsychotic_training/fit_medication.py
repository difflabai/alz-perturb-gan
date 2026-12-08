"""Train or exactly verify the four ParticleGAN archives for a reserved WHELD block."""

import argparse
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from medication_data import HERE, split, training

sys.path.insert(0, str(HERE.parent / "replication_priorities" / "risk_readout"))
from fit_joint import fit_distribution
from train import SPEC_FILE, check_pypi


def archive(block, variant, seed, balanced=False):
    prefix = "balanced-" if balanced else ""
    return HERE / "weights" / f"{prefix}block{block}-{variant}-{seed}.npz"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--block", type=int, choices=[1, 2, 3], default=3)
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    check_pypi(spec)
    train, held = split(a.cache, a.block)
    raw, meta = training(train, a.balanced)
    print(
        "Verified",
        spec["recipe"],
        spec["release"],
        "training",
        len(train),
        "documented successes",
        int(train.success.sum()),
        "reserved",
        len(held),
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=a.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(
                fit_distribution,
                raw,
                meta,
                v,
                s,
                archive(a.block, v, s, a.balanced),
                a.write,
            )
            for v, s in itertools.product(spec["variants"], spec["seeds"])
        ]
        for job in jobs:
            job.result()
