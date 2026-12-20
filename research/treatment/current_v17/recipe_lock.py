"""Require complete controls and verify all learned tables before donor scoring."""

import argparse
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from control_v21 import read, serialized
from fit_v21 import FOLDS, digest
from label_lock import lock as verify_earlier
from label_lock import training_data, verify
from recipe_fit import ARMS, ORIGINAL, ROOT, fit
from v17 import HERE, SEEDS, STEPS, VERSION, WHEEL_SHA256

CONTROL = ROOT / "controls.csv"
TESTS = ("shift", "null")


def allowed(rows):
    keys = ["arm", "seed", "test"]
    if (
        set(rows[keys].itertuples(index=False, name=None))
        != set(product((*ARMS, ORIGINAL), SEEDS, TESTS))
        or rows.duplicated(keys + ["updates"]).any()
        or not rows.release.eq(VERSION).all()
        or not rows.wheel.eq(WHEEL_SHA256).all()
    ):
        raise ValueError("Wrong controls, wheel or repeats")
    passing = []
    for arm in (ORIGINAL, *ARMS):
        subset = rows[rows.arm.eq(arm)]
        passed = True
        for (seed, test), group in subset.groupby(["seed", "test"]):
            group = group.sort_values("updates")
            last = group.iloc[-1]
            if last.status != "completed":
                if (
                    last.status
                    not in ("_LinAlgError", "LinAlgError", "FloatingPointError")
                    or not 1 <= last.updates <= STEPS[-1]
                ):
                    raise ValueError("Unknown failure")
                passed = False
                expected = [n for n in STEPS if n < last.updates]
                complete = group.iloc[:-1]
            else:
                expected = list(STEPS)
                complete = group
            if (
                list(complete.updates) != expected
                or not complete.status.eq("completed").all()
                or not np.allclose(complete.expected, 2 if test == "shift" else 0)
                or not np.isfinite(complete[["size", "error", "energy"]]).all().all()
                or not complete["size"].ge(0).all()
            ):
                raise ValueError("Missing checkpoint or incorrect control")
            if last.status == "completed":
                passed &= (
                    bool(1.4 <= last["size"] <= 2.6 and 0.90 <= last.cosine <= 1.000001)
                    if test == "shift"
                    else bool(last["size"] < 0.50)
                )
        if arm == ORIGINAL:
            ref = read(HERE / "labels" / "controls.csv")
            ref = ref[ref.arm.eq(arm)]

            def ordered(table):
                return serialized(table.sort_values(keys + ["updates"]))

            if not passed or ordered(subset) != ordered(ref):
                raise ValueError("Earlier v21 replay changed")
        elif passed:
            passing.append(arm)
    return passing


def collate(source, check):
    table = pd.concat(
        [
            read(source / f"{arm}-{seed}-{test}.csv")
            for arm, seed, test in product((ORIGINAL, *ARMS), SEEDS, TESTS)
        ],
        ignore_index=True,
    )
    passing = allowed(table)
    ROOT.mkdir(exist_ok=True)
    if check:
        if serialized(table) != CONTROL.read_bytes():
            raise ValueError("Changed controls")
    else:
        with CONTROL.open("xb") as f:
            f.write(serialized(table))
    return passing


def path(arm, fold, seed):
    if arm not in ARMS or fold not in FOLDS or seed not in SEEDS:
        raise ValueError("Unregistered model")
    return ROOT / f"{arm}-{fold}-{seed}.npz"


def train(cache, arm, fold, seed, check):
    if arm not in allowed(read(CONTROL)):
        raise ValueError("Ineligible settings")
    target = path(arm, fold, seed)
    if target.exists() and not check:
        raise FileExistsError("Do not replace a finished model")
    space = training_data(cache, fold)
    data = fit(space, arm, seed)
    data.update(
        arm=np.array(arm),
        fold=np.array(fold),
        seed=np.array(seed),
        release=np.array(VERSION),
        wheel_sha256=np.array(WHEEL_SHA256),
        training_sha256=np.array(space.signature()),
    )
    status = verify(data, arm, fold, seed)
    if check:
        with np.load(target, allow_pickle=False) as old:
            if set(data) != set(old.files) or any(
                v.dtype != old[k].dtype
                or v.shape != old[k].shape
                or v.tobytes() != old[k].tobytes()
                for k, v in data.items()
            ):
                raise ValueError("Refit changed")
    else:
        temp = target.with_suffix(".tmp")
        with temp.open("xb") as out:
            np.savez_compressed(out, **data)
        os.link(temp, target)
        temp.unlink()
    return status


def lock(check=True):
    torch.set_num_threads(1)
    verify_earlier()
    eligible = allowed(read(CONTROL))
    files = [
        HERE / n
        for n in (
            "DEFAULT_PLAN.md",
            "recipe_fit.py",
            "recipe_lock.py",
            "labels/lock.json",
            "defaults/controls.csv",
            "../formulation.json",
        )
    ]
    results = {}
    for arm in eligible:
        results[arm] = {}
        for fold, seed in product(FOLDS, SEEDS):
            file = path(arm, fold, seed)
            with np.load(file, allow_pickle=False) as data:
                results[arm][file.name] = verify(data, arm, fold, seed)
            files.append(file)
    if set(ROOT.glob("*.npz")) != {p for p in files if p.suffix == ".npz"}:
        raise ValueError("Unexpected model")
    audit = {
        "hashes": {str(p.relative_to(HERE)): digest(p) for p in files},
        "status": results,
        "wheel": WHEEL_SHA256,
        "release": VERSION,
    }
    out = ROOT / "lock.json"
    if check:
        if json.loads(out.read_text()) != audit:
            raise ValueError("Digest or status changed")
    else:
        with out.open("x") as handle:
            handle.write(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    return [a for a, v in results.items() if set(v.values()) == {"completed"}]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cmd = cli.add_subparsers(dest="mode", required=True)
    controls = cmd.add_parser("controls")
    controls.add_argument("folder", type=Path)
    training = cmd.add_parser("train")
    training.add_argument("cache", type=Path)
    training.add_argument("arm", choices=ARMS)
    training.add_argument("fold", choices=FOLDS)
    training.add_argument("seed", type=int, choices=SEEDS)
    cmd.add_parser("lock")
    cmd.add_parser("eligible")
    a = cli.parse_args()
    if a.mode == "controls":
        print("Passed controls", collate(a.folder, a.check))
    elif a.mode == "eligible":
        print(*allowed(read(CONTROL)))
    elif a.mode == "train":
        print(
            a.arm,
            a.fold,
            a.seed,
            train(a.cache, a.arm, a.fold, a.seed, a.check),
            flush=True,
        )
    else:
        print("Available for testing", lock(a.check))
