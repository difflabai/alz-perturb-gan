"""Retain every allowed donor fit and verify each final prediction from the network."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import fit_v21 as prev
from control_v21 import read
from label_control import ARMS, FILE, allowed
from label_fit import ROOT, fit
from refit_inputs import restore
from v17 import HERE, SEEDS, STEPS, VERSION, WHEEL_SHA256, Conditional


def active():
    passed, changes = allowed(read(FILE))
    if not changes.equals(read(ROOT / "change.csv")):
        raise ValueError("Control table changed")
    return passed


def training_data(cache, fold):
    if fold not in prev.FOLDS:
        raise ValueError("Unknown split")
    with np.load(
        cache / "current_v17" / "splits" / f"{fold}.npz", allow_pickle=False
    ) as raw:
        space = restore(raw)
    space.validate()
    if space.name != fold or any(
        space.signature() != prev.reference(fold, s) for s in SEEDS
    ):
        raise ValueError("Changed training projection")
    return space


def verify(data, arm, fold, seed):
    meta = {
        "arm": arm,
        "fold": fold,
        "seed": seed,
        "release": VERSION,
        "wheel_sha256": WHEEL_SHA256,
        "training_sha256": prev.reference(fold, seed),
    }
    if any(data[k].item() != v for k, v in meta.items()):
        raise ValueError("Wrong settings or donor split")
    status = data["status"].item()
    if status == "completed":
        stop = STEPS[-1] + 1
    else:
        stop = int(data["failed_at"])
        if status not in ("_LinAlgError", "LinAlgError", "FloatingPointError") or not (
            1 <= stop <= STEPS[-1]
        ):
            raise ValueError("Unrecognized failure")
    if stop > 1 and not (
        1 <= int(data["first_unique"]) <= 64 and 0 <= int(data["first_shared"]) <= 32
    ):
        raise ValueError("Invalid sampled centers")
    for n in STEPS:
        field = f"support_{n}"
        if n >= stop:
            if field in data:
                raise ValueError("Failed fit used")
            continue
        a = data[field]
        if (
            a.shape != (2, 64, 8)
            or not np.isfinite(a).all()
            or not np.array_equal(data[f"counts_{n}"], [32 * n, 32 * n])
        ):
            raise ValueError("Invalid prediction or sampling imbalance")
    if status == "completed":
        with torch.no_grad():
            g = Conditional(16, 8)
            g.net.load_state_dict(
                {k: torch.from_numpy(data["net." + k]) for k in g.net.state_dict()}
            )
            centers = torch.from_numpy(data["centers"])
            if centers.shape != (64, 16):
                raise ValueError("Changed center count")
            rebuilt = np.stack(
                [
                    g(centers, torch.full((64,), k, dtype=torch.long)).numpy()
                    for k in (0, 1)
                ]
            )
            if not np.array_equal(rebuilt, data[f"support_{STEPS[-1]}"]):
                raise ValueError("Prediction replay failed")
    return status


def file(arm, fold, seed):
    return ROOT / f"{arm}-{fold}-{seed}.npz"


def train(cache, arm, seed, check=False):
    if arm not in active() or seed not in SEEDS:
        raise ValueError("Ineligible network")
    recipe, mode = ARMS[arm]
    for fold in prev.FOLDS:
        path = file(arm, fold, seed)
        if path.exists() and not check:
            raise FileExistsError("Do not rerun a finished trial")
        space = training_data(cache, fold)
        data = fit(space, seed, recipe, mode)
        data.update(
            arm=np.array(arm),
            fold=np.array(fold),
            seed=np.array(seed),
            training_sha256=np.array(space.signature()),
            release=np.array(VERSION),
            wheel_sha256=np.array(WHEEL_SHA256),
        )
        status = verify(data, arm, fold, seed)
        if check:
            with np.load(path, allow_pickle=False) as old:
                if set(data) != set(old.files) or any(
                    v.dtype != old[k].dtype
                    or v.shape != old[k].shape
                    or v.tobytes() != old[k].tobytes()
                    for k, v in data.items()
                ):
                    raise ValueError("Refit changed")
        else:
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as handle:
                np.savez_compressed(handle, **data)
            tmp.replace(path)
        print(arm, fold, seed, status, flush=True)


def lock(check=True):
    torch.set_num_threads(1)
    prev.lock()
    files = [
        HERE / s
        for s in (
            "LABEL_PLAN.md",
            "label_fit.py",
            "label_control.py",
            "label_lock.py",
            "balance.py",
            "v17.py",
            "v21/lock.json",
            "labels/controls.csv",
            "labels/change.csv",
        )
    ]
    outcomes = {}
    for arm in active():
        status = {}
        for fold in prev.FOLDS:
            for seed in SEEDS:
                path = file(arm, fold, seed)
                with np.load(path, allow_pickle=False) as data:
                    status[path.name] = verify(data, arm, fold, seed)
                files.append(path)
        outcomes[arm] = status
    if set(ROOT.glob("*.npz")) != {f for f in files if f.suffix == ".npz"}:
        raise ValueError("Unexpected fit")
    audit = {
        "hashes": {str(p.relative_to(HERE)): prev.digest(p) for p in files},
        "fits": outcomes,
        "wheel": WHEEL_SHA256,
        "release": VERSION,
    }
    path = ROOT / "lock.json"
    if check:
        if json.loads(path.read_text()) != audit:
            raise ValueError("Changed files")
    else:
        path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    return [k for k, v in outcomes.items() if set(v.values()) == {"completed"}]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--seed", choices=SEEDS, type=int)
    p.add_argument("--check", action="store_true")
    p.add_argument("--lock", action="store_true")
    args = p.parse_args()
    if args.cache is not None:
        if args.cache.resolve().is_relative_to(HERE.parents[2]):
            p.error("Keep donor data outside the checkout")
        train(args.cache, args.arm, args.seed, args.check)
    if args.lock:
        print("Verified components", lock(args.check))
    elif args.cache is None:
        p.error("Specify --cache for training or --lock for replay")
