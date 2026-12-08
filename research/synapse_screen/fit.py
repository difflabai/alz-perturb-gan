"""Fit joint source-response models on whole training compounds."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version

import numpy as np
from source import FEATURES, HERE, KEYS, digest, training

sys.path.insert(0, str(HERE.parent / "replication_priorities/risk_readout"))
from fit_joint import fit_distribution
from train import ALZ_SPEC_SHA256, SPEC_FILE, check_pypi


def fit(fold, setting, seed, write):
    frame = training(fold)
    cols = FEATURES + ["target_score"]
    train = frame[cols].to_numpy()
    metadata = {
        "input_sha256": np.array(digest(frame[KEYS + cols])),
        "chemicals": np.array(frame.chemical.tolist()),
        "dose_uM": frame.dose_uM.to_numpy(),
    }
    path = HERE / "weights" / f"{fold}-{setting}-{seed}.npz"
    fit_distribution(train, metadata, setting, seed, path, write)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    from itertools import product
    from multiprocessing import get_context

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--fold", type=int, choices=range(4))
    parser.add_argument("--setting", choices=("primary", "challenger"))
    parser.add_argument("--seed", type=int, choices=(22, 251))
    parser.add_argument("--write", action="store_true")
    opts = parser.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    assert hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() == ALZ_SPEC_SHA256
    assert version("particlegan") == spec["release"]
    check_pypi(spec)
    print(
        f"Verified ParticleGAN {spec['release']} and ALZ {spec['recipe']}", flush=True
    )
    jobs = product(
        range(4) if opts.fold is None else [opts.fold],
        [opts.setting] if opts.setting else spec["variants"],
        [opts.seed] if opts.seed else spec["seeds"],
    )
    with ProcessPoolExecutor(
        max_workers=opts.jobs, mp_context=get_context("spawn")
    ) as pool:
        futures = [pool.submit(fit, *job, opts.write) for job in jobs]
        for future in futures:
            future.result()
