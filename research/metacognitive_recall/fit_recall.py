"""Train or reproduce all arm-specific three-month ParticleGAN distributions."""

import argparse
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from recall_data import HERE, fit_data, frame

sys.path.insert(0, str(HERE.parent / "replication_priorities" / "risk_readout"))
from fit_joint import fit_distribution
from train import SPEC_FILE, check_pypi


def archive(fold, arm, variant, seed):
    return HERE / "weights" / f"fold{fold}-arm{arm}-{variant}-{seed}.npz"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    check_pypi(spec)
    df = frame(args.cache, ["pre", "three"])
    print("PyPI verified", spec["release"], spec["recipe"], flush=True)
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = []
        for fold, arm in itertools.product(range(3), range(2)):
            raw, metadata = fit_data(df, fold, arm)
            for variant, seed in itertools.product(spec["variants"], spec["seeds"]):
                futures.append(
                    pool.submit(
                        fit_distribution,
                        raw,
                        metadata,
                        variant,
                        seed,
                        archive(fold, arm, variant, seed),
                        args.write,
                    )
                )
        for job in futures:
            job.result()
