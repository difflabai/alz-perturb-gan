"""Train both ParticleGAN settings in each arm holding out whole participants."""

import argparse
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from visits import ARMS, HERE, load_visits, training

sys.path.insert(0, str(HERE.parent / "replication_priorities" / "risk_readout"))
from fit_joint import fit_distribution
from train import SPEC_FILE, check_pypi


def archive(fold, arm, variant, seed):
    return HERE / "weights" / f"{arm}-fold{fold}-{variant}-{seed}.npz"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    check_pypi(spec)
    d = load_visits(a.cache)
    print("Verified", spec["release"], spec["recipe"], len(d), "patients", flush=True)
    with ProcessPoolExecutor(
        max_workers=a.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [
            pool.submit(
                fit_distribution,
                *training(d, f, arm),
                v,
                s,
                archive(f, arm, v, s),
                a.write,
            )
            for f, arm, v, s in itertools.product(
                range(3), ARMS, spec["variants"], spec["seeds"]
            )
        ]
        for future in futures:
            future.result()
