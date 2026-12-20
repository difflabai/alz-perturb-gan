"""Fit the same mixed-label ParticleGAN on blood. Keep all predeclared attempts."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold

import blood_data as bd
import label_fit
import label_lock as ll
from v17 import HERE, SEEDS, STEPS, VERSION, WHEEL_SHA256, Space, configuration

B = bd.B
ARM = "v21-mixed"
FRACTIONS = ("full", "half")
NET = B / "models"


def eligible():
    configuration()
    if (
        VERSION != "0.19.0"
        or ARM not in ll.active()
        or tuple(ll.ARMS[ARM]) != ("unified_v21", "mixed")
    ):
        raise ValueError("Training or controls changed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def subsets(y, n):
    splitter = StratifiedKFold(3, shuffle=True, random_state=bd.SEED)
    for i, (train, test) in enumerate(splitter.split(y, y)):
        yield i, "full", train, test
        rng = np.random.default_rng([bd.SEED, n, i])
        half = []
        for j in range(2):
            ids = train[y[train] == j]
            k = max(5, (len(ids) + 1) // 2)
            half.extend(rng.choice(ids, k, replace=False))
        yield i, "half", np.sort(half), test


def fold(n, i, scope):
    return f"GSE{n}-{i}-{scope}"


def space(x, y, genes, train, test, name):
    if len(np.unique(np.r_[train, test])) != len(train) + len(test):
        raise ValueError("Repeated or overlapping sample")
    panel = np.argsort(-x[train].var(axis=0), kind="stable")[:256]
    fit = PCA(n_components=8, svd_solver="full").fit(x[train][:, panel])
    scale = np.sqrt(fit.explained_variance_)
    if (scale < 1e-9).any() or len(panel) != 256:
        raise ValueError("Insufficient variation")
    dual = fit.components_.T / scale
    ids = np.sort(np.r_[train, test])
    z = (x[ids][:, panel] - fit.mean_) @ dual
    sp = Space(name, z.astype(np.float32), y[ids], ids, train, test, genes[panel], dual)
    sp.validate()
    return sp


def fit(sp, seed):
    if seed not in SEEDS:
        raise ValueError("Unknown seed")
    state = label_fit.fit(sp, seed, *ll.ARMS[ARM])
    state.update(
        arm=np.array(ARM),
        fold=np.array(sp.name),
        seed=np.array(seed),
        training_sha256=np.array(sp.signature()),
        release=np.array(VERSION),
        wheel_sha256=np.array(WHEEL_SHA256),
    )
    return state


def verify(t, name, seed, signature):
    with patch.object(ll.prev, "reference", return_value=signature):
        return ll.verify(t, ARM, name, seed)


def path(name, seed):
    return NET / f"{name}-{seed}.npz"


def train(folder, n, seed, check=False, resume=False, scope=None):
    eligible()
    x, y, genes = bd.load_training(folder, n)
    for i, size, tr, te in subsets(y, n):
        if scope is not None and scope != size:
            continue
        name = fold(n, i, size)
        out = path(name, seed)
        sp = space(x, y, genes, tr, te, name)
        if resume and out.is_file():
            with np.load(out, allow_pickle=False) as prev:
                print(
                    "replay",
                    name,
                    seed,
                    verify(prev, name, seed, sp.signature()),
                    flush=True,
                )
            continue
        state = fit(sp, seed)
        status = verify(state, name, seed, sp.signature())
        if check:
            with np.load(out, allow_pickle=False) as old:
                if set(old.files) != set(state) or any(
                    v.dtype != old[k].dtype
                    or v.shape != old[k].shape
                    or v.tobytes() != old[k].tobytes()
                    for k, v in state.items()
                ):
                    raise ValueError("Different fit")
        else:
            NET.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **state)
            tmp.replace(out)
        print(name, seed, status, flush=True)


def lock(folder, check):
    eligible()
    files = [
        HERE / j
        for j in (
            "BLOOD_PLAN.md",
            "blood_data.py",
            "blood_vehicle.py",
            "blood_fit.py",
            "label_fit.py",
            "label_lock.py",
            "balance.py",
            "v17.py",
            "labels/change.csv",
            "blood/genes.csv.gz",
            "blood/data.json",
            "context/profiles.json",
            "../formulation.json",
        )
    ]
    attempts = {}
    for n in bd.TRAIN:
        x, y, genes = bd.load_training(folder, n)
        for i, size, tr, te in subsets(y, n):
            name = fold(n, i, size)
            sp = space(x, y, genes, tr, te, name)
            for seed in SEEDS:
                p = path(name, seed)
                with np.load(p, allow_pickle=False) as z:
                    status = verify(z, name, seed, sp.signature())
                attempts[p.name] = {
                    "status": status,
                    "training_sha256": sp.signature(),
                    "train": np.bincount(y[tr]).tolist(),
                    "test": np.bincount(y[te]).tolist(),
                }
                files.append(p)
    if {p.name for p in NET.glob("*.npz")} != set(attempts):
        raise ValueError("Unexpected models")
    bd.publish(
        "models.json",
        {
            "plan": bd.PLANS[bd.STUDY],
            "arm": ARM,
            "version": VERSION,
            "wheel": WHEEL_SHA256,
            "seeds": SEEDS,
            "steps": STEPS,
            "attempts": attempts,
            "sha256": {str(k.relative_to(HERE)): bd.cd.stamp(k) for k in files},
        },
        check,
    )
    print(len(attempts), "models verified")
    return attempts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--series", type=int, choices=bd.TRAIN)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--scope", choices=FRACTIONS)
    p.add_argument("--lock", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.lock:
        lock(a.folder, a.check)
    else:
        for study in (a.series,) if a.series else bd.TRAIN:
            for seed in (a.seed,) if a.seed else SEEDS:
                train(a.folder, study, seed, a.check, a.resume, a.scope)
