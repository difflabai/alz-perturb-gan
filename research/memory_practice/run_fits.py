"""Train or replay the independent participant folds."""

import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from source import HERE, STUDIES


def run(job, *, write):
    cmd = [sys.executable, str(HERE / "fit.py"), *map(str, job)]
    if write:
        cmd.append("--write")
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    # All children use the same environment. Verify its wheel once before the batch.
    verifier = HERE.parent / "replication_priorities/risk_readout/train.py"
    subprocess.run([sys.executable, str(verifier), "--check-pypi"], check=True)
    jobs = itertools.product(range(5), ("primary", "challenger"), (22, 251), STUDIES)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(run, (s, f, v, seed), write=args.write)
            for f, v, seed, s in jobs
        ]
        for future in futures:
            future.result()
