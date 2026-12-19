"""Refit all seven comparisons and the older-donor check on shared genes."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import age_fit as af
import balance
import label_fit as lf
import label_lock as ll
import shared_data as sd
from seattle_score import REFERENCE
from v17 import HERE, SEEDS, STEPS, VERSION, WHEEL_SHA256, Conditional, paired

OLDER = "balanced"
BASE = REFERENCE[2:]
ARMS = (*BASE, *ll.ARMS, OLDER)
FOLDS = ll.prev.FOLDS
ROOT = sd.ROOT / "models"


def path(arm, fold, seed):
    return ROOT / f"{arm.replace(' ', '_')}-{fold}-{seed}.npz"


def replay(state, arm, fold, seed, record):
    if (
        state["resolution"].item() != arm
        or state["fold"].item() != fold
        or state["seed"].item() != seed
        or state["release"].item() != VERSION
        or state["wheel_sha256"].item() != WHEEL_SHA256
        or state["training_sha256"].item() != record["training"]
        or state["sample_sha256"].item()
        != (record["sample"] if arm == OLDER else "all")
    ):
        raise ValueError("Wrong inputs or settings")
    status = state["status"].item()
    if arm not in BASE:
        method = af.ARM if arm == OLDER else arm
        with patch.object(ll.prev, "reference", return_value=record["training"]):
            return ll.verify(state, method, fold, seed)
    if status != "completed":
        if status not in ("_LinAlgError", "LinAlgError", "FloatingPointError"):
            raise ValueError("Unrecognized failure")
        return status
    for k in STEPS:
        a = state[f"support_{k}"]
        if not np.isfinite(a).all() or a.shape != (2, 64, 8):
            raise ValueError("Invalid saved estimate")

    def reload(prefix, k=None):
        model = Conditional(16, 8)
        model.net.load_state_dict(
            {
                name: torch.from_numpy(state[prefix + "net." + name])
                for name in model.net.state_dict()
            }
        )
        z = torch.from_numpy(state[prefix + "centers"])
        if z.shape != (64, 16):
            raise ValueError("Wrong centers")
        if k is None:
            return paired(model, z)
        model.select(k)
        return model(z).detach().numpy()

    pred = (
        reload("")
        if arm == BASE[0]
        else np.stack([reload(f"arm{k}.", k) for k in (0, 1)])
    )
    np.testing.assert_array_equal(pred, state[f"support_{STEPS[-1]}"])
    return status


def component(sp, meta, seed, arm):
    if arm != OLDER:
        return lf.fit(sp, seed, *ll.ARMS[arm])
    init = lf.Loop
    expected = af.initialization(seed)

    def build(recipe, seed):
        m = init(recipe, seed)
        if af.digest(m) != expected:
            raise ValueError("Initialization mismatch")
        return m

    with (
        patch.object(lf, "training", lambda *args: af.batches(meta, *args)),
        patch.object(lf, "Loop", build),
    ):
        return lf.fit(sp, seed, *ll.ARMS[af.ARM])


def fit(sp, meta, arm, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if arm in BASE:
        try:
            mode = arm.split()[1]
            if arm == BASE[-1]:
                result = ll.prev.challenge(sp, seed, mode)
            else:
                result = balance.fit(sp, seed, mode)
            result["status"] = np.array("completed")
        except (torch.linalg.LinAlgError, FloatingPointError) as e:
            result = {"status": np.array(type(e).__name__)}
    else:
        result = component(sp, meta, seed, arm)
    result.update(
        arm=np.array(af.ARM if arm == OLDER else arm),
        resolution=np.array(arm),
        fold=np.array(sp.name),
        seed=np.array(seed),
        release=np.array(VERSION),
        wheel_sha256=np.array(WHEEL_SHA256),
        training_sha256=np.array(sp.signature()),
        sample_sha256=np.array(
            af.sample_id(af.strata(sp, meta)) if arm == OLDER else "all"
        ),
    )
    return result


def train(cache, arm, fold, seed, check):
    if (
        arm not in ARMS
        or seed not in SEEDS
        or fold not in FOLDS
        or set(ll.active()) != set(ll.ARMS)
    ):
        raise ValueError("Unexpected search")
    sp, _, meta = sd.verify(cache, fold)
    dest = path(arm, fold, seed)
    if not check and dest.exists():
        raise FileExistsError("Previous attempt")
    ROOT.mkdir(exist_ok=True, parents=True)
    t = fit(sp, meta, arm, seed)
    status = replay(t, arm, fold, seed, sd.manifest()[fold])
    if check:
        with np.load(dest, allow_pickle=False) as old:
            if set(t) != set(old.files) or any(
                v.shape != old[k].shape
                or v.dtype != old[k].dtype
                or v.tobytes() != old[k].tobytes()
                for k, v in t.items()
            ):
                raise ValueError("Refit changed")
    else:
        temp = dest.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez_compressed(f, **t)
        temp.replace(dest)
    print(fold, seed, arm, status, flush=True)


def jobs():
    for arm in ARMS:
        for fold in FOLDS:
            for seed in SEEDS:
                yield arm, fold, seed


def lock(check=True):
    torch.set_num_threads(1)
    if not af.lock():
        raise ValueError("Missing older comparator")
    files = [
        HERE / p
        for p in (
            "SHARED_PLAN.md",
            "shared_fit.py",
            "shared/inputs.json",
            "age/lock.json",
            "seattle/receipt.json",
            "seattle_score.py",
            "seattle_data.py",
            "projection.py",
            "inputs.py",
            "control_v21.py",
        )
    ]
    if set(ROOT.glob("*.npz")) != {path(*job) for job in jobs()}:
        raise ValueError("Missing attempts")
    ref = sd.manifest()
    results = {}
    failures = set()
    for arm, fold, seed in jobs():
        dest = path(arm, fold, seed)
        with np.load(dest, allow_pickle=False) as state:
            status = replay(state, arm, fold, seed, ref[fold])
        files.append(dest)
        results[dest.name] = status
        if status != "completed":
            failures.add(arm)
    audit = {
        "plan": sd.PLAN,
        "version": VERSION,
        "wheel": WHEEL_SHA256,
        "fits": results,
        "files": {str(f.relative_to(HERE)): ll.prev.digest(f) for f in files},
    }
    sd.save(sd.ROOT / "lock.json", sd.frame(audit), check)
    return tuple(arm for arm in ARMS if arm not in failures)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path)
    p.add_argument("--job", type=int, choices=range(len(list(jobs()))))
    p.add_argument("--check", action="store_true")
    p.add_argument("--lock", action="store_true")
    a = p.parse_args()
    if a.train:
        sd.keep(a.train)
        for j, job in enumerate(jobs()):
            if a.job is None or a.job == j:
                train(a.train, *job, a.check)
    if a.lock:
        print("Complete methods", lock(a.check))
    elif not a.train:
        p.error("Specify --train or --lock")
