"""Fit the ALZ generators to the fast and slow escalation tables for each symptom."""

import argparse
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from data import HERE, inputs, save, training

sys.path.insert(0, str(HERE.parent / "replication_priorities/risk_readout"))
from fit_joint import fit_distribution, restore  # noqa: F401
from train import SPEC_FILE, check_pypi, seeded_cpu_rng  # noqa: F401


def archive(event, variant, seed):
    return HERE / "weights" / f"{event.lower()}-{variant}-{seed}.npz"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    check_pypi(spec)
    d = training(args.cache)
    save(d, "development", args.write)
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = []
        for _, row in d.iterrows():
            raw, meta = inputs(row)
            for v, s in itertools.product(spec["variants"], spec["seeds"]):
                futures.append(
                    pool.submit(
                        fit_distribution,
                        raw,
                        meta,
                        v,
                        s,
                        archive(row.event, v, s),
                        args.write,
                    )
                )
        for f in futures:
            f.result()
