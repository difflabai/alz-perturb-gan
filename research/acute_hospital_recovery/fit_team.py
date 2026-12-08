"""Fit and exactly refit transferred ward models using the released ALZ formulation."""

import argparse
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from team_data import ARMS, FEATURES, HERE, eligible, load

sys.path.insert(0, str(HERE.parent / "replication_priorities" / "risk_readout"))
from fit_joint import fit_distribution
from train import SPEC_FILE, check_pypi


def archive(arm, variant, seed):
    return HERE / "weights" / f"{arm}-{variant}-{seed}.npz"


def fit(rows, arm, variant, seed, write):
    raw = rows[FEATURES + ["po_trans_b"]].to_numpy(dtype=float)
    fit_distribution(
        raw,
        {"development_ids": rows.index.to_numpy()},
        variant,
        seed,
        archive(arm, variant, seed),
        write,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    check_pypi(spec)
    cohort = load(args.cache)
    groups = {arm: eligible(cohort, arm).dropna(subset=["po_trans_b"]) for arm in ARMS}
    print(
        "Verified",
        spec["release"],
        spec["recipe"],
        {k: len(v) for k, v in groups.items()},
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(fit, groups[arm], arm, variant, seed, args.write)
            for arm, variant, seed in itertools.product(
                ARMS, spec["variants"], spec["seeds"]
            )
        ]
        for job in jobs:
            job.result()
