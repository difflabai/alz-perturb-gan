"""Fit the paired plasma and CSF distribution with whole oral-dose cohorts held out."""

import argparse
import hashlib
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from source import HERE

sys.path.insert(0, str(HERE.parent / "replication_priorities" / "risk_readout"))
from fit_joint import fit_distribution
from train import ALZ_SPEC_SHA256, SPEC_FILE, check_pypi

FOLDS = ("50", "100", "125", "all")


def data(fold, residual=False):
    all_rows = pd.read_csv(HERE / "participants.csv")
    train = all_rows if fold == "all" else all_rows[all_rows.dose_mg != int(fold)]
    raw = train[["free_plasma_nM", "csf_nM"]].to_numpy()
    if residual:
        x, y = raw.T
        beta = (x @ y) / (x @ x)
        raw = np.column_stack([x, y - beta * x])
    meta = {
        "input_sha256": np.array(
            hashlib.sha256(np.asarray(raw, dtype="<f8").tobytes()).hexdigest()
        ),
        "train_points": train.point.to_numpy(),
    }
    if residual:
        meta["slope"] = np.array(beta)
    return train, raw, meta


def fit(fold, setting, seed, write, residual=False):
    _, raw, meta = data(fold, residual)
    fit_distribution(
        raw,
        meta,
        setting,
        seed,
        HERE
        / ("residual_weights" if residual else "weights")
        / f"{fold}-{setting}-{seed}.npz",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--write", action="store_true")
    p.add_argument("--residual", action="store_true")
    p.add_argument("--fold", choices=FOLDS)
    p.add_argument("--seed", type=int, choices=(22, 251))
    p.add_argument("--setting", choices=("primary", "challenger"))
    a = p.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    assert hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() == ALZ_SPEC_SHA256
    check_pypi(spec)
    print(
        f"Verified PyPI ParticleGAN {spec['release']} and ALZ {spec['recipe']}",
        flush=True,
    )
    jobs = itertools.product(
        [a.fold] if a.fold else FOLDS,
        [a.setting] if a.setting else spec["variants"],
        [a.seed] if a.seed else spec["seeds"],
    )
    with ProcessPoolExecutor(
        max_workers=a.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(fit, *job, a.write, a.residual) for job in jobs]
        for future in futures:
            future.result()
