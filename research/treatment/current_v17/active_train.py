"""Run the unchanged mixed-label benchmark on the active PyPI release.

The locked Python files and .npz headers belong to the original experiment.
Run in one fresh process per seed and swap only the settings reader, which
returns the true active release and the unchanged ALZ settings. No library
version, checkpoint metadata, model or measurement is rewritten here.
"""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import active_release as active
import label_fit
import label_lock as saved
import refit_inputs
from label_control import ARMS
from v17 import HERE, SEEDS, VERSION, WHEEL_SHA256

ARMS_CURRENT = ("v17-mixed", "v21-mixed")


def verify():
    cfg = active.configuration()
    if (VERSION, WHEEL_SHA256) != (active.TRAINED, active.TRAINED_WHEEL):
        raise ValueError("Different training archive")
    eligible = saved.lock()
    if not set(ARMS_CURRENT) <= set(eligible):
        raise ValueError("Missing eligible mixed-label fits")
    print(
        "Archived fits", VERSION, "runtime", cfg["release"], "verified", *ARMS_CURRENT
    )


def compare(model, archive):
    """Identity fields refer to the old run. Compare every computational field."""
    expected = set(archive) - {
        "release",
        "wheel_sha256",
        "training_sha256",
        "arm",
        "fold",
        "seed",
    }
    if set(model) != expected or not expected:
        raise ValueError("Different set of fitted fields")
    for name, value in model.items():
        other = archive[name]
        if (
            value.shape != other.shape
            or value.dtype != other.dtype
            or value.tobytes() != other.tobytes()
        ):
            raise ValueError(f"Refit changed {name}")
    return len(expected)


def train(cache, arm, seed):
    if arm not in ARMS_CURRENT or seed not in SEEDS or arm not in saved.active():
        raise ValueError("Unexpected comparison")
    cfg = active.configuration()
    recipe, mode = ARMS[arm]
    report = []
    for fold in saved.prev.FOLDS:
        space = saved.training_data(cache, fold)
        path = saved.file(arm, fold, seed)
        with np.load(path, allow_pickle=False) as archive:
            if saved.verify(archive, arm, fold, seed) != "completed":
                raise ValueError("Incomplete reference")
            with patch.object(label_fit, "configuration", active.configuration):
                state = label_fit.fit(space, seed, recipe, mode)
            fields = compare(state, archive)
            record = {
                "arm": arm,
                "seed": seed,
                "fold": fold,
                "release": cfg["release"],
                "wheel": cfg["wheel_sha256"],
                "reference": archive["release"].item(),
                "checkpoint": saved.prev.digest(path),
                "fields": fields,
            }
        report.append(record)
        print(json.dumps(record, sort_keys=True), flush=True)
    return report


def private(path):
    dest = path.resolve()
    if dest.is_relative_to(HERE.parents[2]):
        raise ValueError("Use a private folder outside this checkout")
    return dest


def run(args):
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    active.configuration()
    if args.lock:
        if any([args.seed, args.arm, args.cache]):
            raise ValueError("Use --lock alone")
        verify()
    elif args.prepare:
        if any([args.seed, args.arm, args.cache]):
            raise ValueError("Use --prepare alone")
        source, cache = args.prepare
        with patch.object(refit_inputs, "configuration", active.configuration):
            refit_inputs.prepare(
                "current_v17", source, private(cache) / "current_v17" / "splits"
            )
    elif args.arm and args.seed:
        train(private(args.cache), args.arm, args.seed)
    else:
        raise ValueError("A refit requires an arm and seed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    g = cli.add_mutually_exclusive_group(required=True)
    g.add_argument("--lock", action="store_true")
    g.add_argument("--prepare", nargs=2, type=Path, metavar=("SOURCE", "CACHE"))
    g.add_argument("--cache", type=Path)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    cli.add_argument("--arm", choices=ARMS_CURRENT)
    run(cli.parse_args())
