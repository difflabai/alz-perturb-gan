"""Test what changes when the donor mix, rather than the network, changes."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import torch

import label_fit as lf
import label_lock as ll
from inputs import categorical, donors
from v17 import HERE, SEEDS, VERSION, WHEEL_SHA256

ROOT = HERE / "age"
ARM = "v21-mixed"
SEX = ("female", "male")
OLDER = "age 80+"
SOURCE_SHA = "1af8ba326c074115c919de3194b401cb4d19ec235907ddbf463147ca37920f47"
PLAN = "9d84d1f38eec59daccd2887d63eee76273541391"


def age(value):
    if value == "80 year-old and over stage":
        return 80
    if not re.fullmatch(r"[1-9]\d-year-old stage", value):
        raise ValueError("Unknown age group")
    return int(value[:2])


def metadata(folder):
    _, y, sex, _ = donors(folder)
    with h5py.File(folder / "psychad-neurons.h5ad") as f:
        obs = f["obs"]
        ids = categorical(obs["donor_id"])
        ages = categorical(obs["development_stage"])
        _, first, inv = np.unique(ids, return_index=True, return_inverse=True)
        raw = np.asarray(ages[first], dtype=str)
        if (
            not np.array_equal(raw[inv], ages)
            or hashlib.sha256(raw.tobytes()).hexdigest() != SOURCE_SHA
            or not np.array_equal(categorical(obs["sex"])[first], sex)
            or not np.array_equal(
                categorical(obs["diagnosis"])[first] == "Alzheimer", y
            )
            or set(categorical(obs["tissue"])) != {"dorsolateral prefrontal cortex"}
        ):
            raise ValueError("Age metadata or donor order changed")
    x = pd.DataFrame({"label": y, "sex": sex, OLDER: [age(s) >= 80 for s in raw]})
    if set(x.sex) != set(SEX) or np.bincount(x.loc[x[OLDER], "label"]).tolist() != [
        91,
        222,
    ]:
        raise ValueError("Changed counts")
    return x


def strata(space, meta):
    if (
        not np.array_equal(space.donor, np.arange(len(meta)))
        or not np.array_equal(meta.index.to_numpy(), space.donor)
        or not np.array_equal(space.labels, meta.label)
    ):
        raise ValueError("Expected one row per person")
    t = meta.loc[space.train]
    keep = t[t[OLDER]].sort_index()
    groups = [
        keep.index[keep.label.eq(k) & keep.sex.eq(s)].to_numpy()
        for k in (0, 1)
        for s in SEX
    ]
    if any(not len(g) for g in groups) or not np.array_equal(
        np.sort(np.concatenate(groups)), keep.index
    ):
        raise ValueError("Missing or repeated stratum")
    return groups


def batches(meta, space, seed, mode):
    if mode != lf.MIXED:
        raise ValueError("Expected a mixed batch")
    draw = np.random.default_rng([seed, 4187])
    perm = np.random.default_rng([seed, 371])
    groups = strata(space, meta)
    while True:
        indices = [draw.choice(ids, size=16, replace=True) for ids in groups]
        ids = np.concatenate(indices)[perm.permutation(64)]
        labels = space.labels[ids]
        strata_codes = 2 * labels + (meta.sex.to_numpy()[ids] == "male")
        if (
            not np.array_equal(np.bincount(strata_codes), [16] * 4)
            or not meta[OLDER].to_numpy()[ids].all()
        ):
            raise ValueError("Unequal weights in training")
        yield torch.as_tensor(labels, dtype=torch.long), ids


def sample_id(groups):
    h = hashlib.sha256()
    for g in groups:
        h.update(np.asarray([len(g), *g], dtype=np.int64).tobytes())
    return h.hexdigest()


def digest(m):
    h = hashlib.sha256()
    for tensor in [*m.g.parameters(), *m.d.parameters(), m.prior.z]:
        h.update(tensor.detach().numpy().tobytes())
    return h.hexdigest()


def initialization(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        m = lf.Loop(ll.ARMS[ARM][0], seed)
        return digest(m)


def path(fold, seed):
    return ROOT / f"{fold}-{seed}.npz"


def train(folder, cache, fold, seed, check=False):
    if ARM not in ll.active() or seed not in SEEDS or fold not in ll.prev.FOLDS:
        raise ValueError("Ineligible trial")
    ROOT.mkdir(exist_ok=True)
    dest = path(fold, seed)
    if dest.exists() and not check:
        raise FileExistsError("Trial already attempted")
    meta = metadata(folder)
    space = ll.training_data(cache, fold)
    sample = sample_id(strata(space, meta))
    recipe, mode = ll.ARMS[ARM]
    checksum = initialization(seed)
    # Verify that the actual initialization matches the original loop.
    init = lf.Loop
    checked = []

    def build(recipe, seed):
        m = init(recipe, seed)
        if digest(m) != checksum:
            raise ValueError("Changed initialization")
        checked.append(True)
        return m

    with (
        patch.object(lf, "training", lambda *args: batches(meta, *args)),
        patch.object(lf, "Loop", build),
    ):
        res = lf.fit(space, seed, recipe, mode)
    if checked != [True]:
        raise ValueError("Unverified initialization")
    res.update(
        arm=np.array(ARM),
        fold=np.array(fold),
        seed=np.array(seed),
        training_sha256=np.array(space.signature()),
        sample_sha256=np.array(sample),
        init_sha256=np.array(checksum),
        release=np.array(VERSION),
        wheel_sha256=np.array(WHEEL_SHA256),
    )
    status = ll.verify(res, ARM, fold, seed)
    if check:
        with np.load(dest, allow_pickle=False) as old:
            if set(res) != set(old.files) or any(
                v.dtype != old[k].dtype
                or v.shape != old[k].shape
                or v.tobytes() != old[k].tobytes()
                for k, v in res.items()
            ):
                raise ValueError("Changed refit")
    else:
        temp = dest.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez_compressed(f, **res)
        temp.replace(dest)
    print(fold, seed, status, flush=True)


def lock(check=True):
    if ARM not in ll.lock():
        raise ValueError("Incomplete comparator")
    files = [
        HERE / f
        for f in (
            "age_fit.py",
            "AGE_PLAN.md",
            "labels/lock.json",
            "receipt.json",
            "seattle/receipt.json",
        )
    ]
    expected = {path(fold, s) for fold in ll.prev.FOLDS for s in SEEDS}
    if set(ROOT.glob("*.npz")) != expected:
        raise ValueError("Wrong set of models")
    files.extend(sorted(expected))
    init = {seed: initialization(seed) for seed in SEEDS}
    result = {}
    for fold in ll.prev.FOLDS:
        sample = set()
        for seed in SEEDS:
            p = path(fold, seed)
            with np.load(p, allow_pickle=False) as f:
                status = ll.verify(f, ARM, fold, seed)
                if f["init_sha256"].item() != init[seed]:
                    raise ValueError("Wrong initialization")
                sample.add(f["sample_sha256"].item())
                result[p.name] = status
        if len(sample) != 1:
            raise ValueError("Seeds used different donors")
    audit = {
        "plan": PLAN,
        "wheel": WHEEL_SHA256,
        "release": VERSION,
        "fits": result,
        "age_sha256": SOURCE_SHA,
        "files": {str(f.relative_to(HERE)): ll.prev.digest(f) for f in files},
    }
    receipt = ROOT / "lock.json"
    if check:
        if json.loads(receipt.read_text()) != audit:
            raise ValueError("Unexpected change to inputs")
    else:
        receipt.write_text(json.dumps(audit, sort_keys=True, indent=2) + "\n")
    return set(result.values()) == {"completed"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs=2, type=Path, metavar=("PSYCHAD", "CACHE"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--fold", choices=ll.prev.FOLDS)
    parser.add_argument("--lock", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.train:
        if any(p.resolve().is_relative_to(HERE.parents[2]) for p in args.train):
            parser.error("Keep donor data outside this checkout")
        if args.seed is None or args.fold is None:
            parser.error("Supply one fold and seed")
        train(*args.train, args.fold, args.seed, args.check)
    if args.lock:
        print("All six completed", lock(args.check))
    elif not args.train:
        parser.error("Train a model or verify the locked set")
