"""Fit ParticleGAN to psychAD astrocytes and neurons paired within donor."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parent
CORE = ROOT.parents[1] / "current_v17"
sys.path.insert(0, str(CORE))

from independent import retrieve
from inputs import categorical, donors, folds
from projection import reduced
from v17 import SEEDS, STEPS, configuration, fit, replay

CELLS = ("neurons", "astrocytes")


TYPES = {
    "astrocytes": "astrocyte",
    "microglia": "microglial cell",
    "endothelium": "endothelial cell",
}


def groups(folder, cell, *, include_depth=False):
    if cell not in TYPES and (cell != "neurons" or include_depth):
        raise ValueError("Unsupported cell type or depth request")
    path = folder / f"psychad-{cell}.h5ad"
    info = json.loads(path.with_suffix(".json").read_text())
    assert info["dataset_version_id"] == "83bb53d2-7eb5-44e1-997e-4875050e104a"
    assert (
        info["release"] == "2025-11-17"
        and info["min_nuclei"] == 20
        and info["cap"] == 64
        and info["seed"] == 12
    )
    with h5py.File(path) as f:
        ids = categorical(f["obs/donor_id"])
        names, idx, inv, counts = np.unique(
            ids, return_index=True, return_inverse=True, return_counts=True
        )
        assert min(counts) >= 20 and max(counts) <= 64
        columns = {}
        for col in ("diagnosis", "sex", "development_stage", "tissue"):
            x = categorical(f["obs/" + col])
            assert (x[idx][inv] == x).all()
            columns[col] = x[idx]
        assert set(columns["tissue"]) == {"dorsolateral prefrontal cortex"}
        assert set(columns["diagnosis"]) == {"Alzheimer", "control"}
        sel = np.sort(f["obs/soma_joinid"][:].astype(np.int64))
        assert (
            len(np.unique(sel)) == len(ids) == len(sel)
            and hashlib.sha256(sel.tobytes()).hexdigest() == info["selection_sha256"]
        )
        if cell in TYPES:
            assert set(categorical(f["obs/cell_type"])) == {TYPES[cell]}
            genes = categorical(f["var/feature_name"])
            raw = f["X"]
            x = sparse.csr_matrix(
                (raw["data"][:], raw["indices"][:], raw["indptr"][:]),
                shape=raw.attrs["shape"],
            )
            assert x.shape == (len(ids), len(genes))
            group = sparse.csr_matrix(
                (np.ones(len(ids)), (inv, np.arange(len(ids)))),
                shape=(len(idx), len(ids)),
            )
            totals = group @ x
            library = np.asarray(totals.sum(axis=1))
            assert library.min() > 0
            scaled = np.log1p(totals.multiply(10000 / library).toarray())
            matrix = pd.DataFrame(scaled, columns=genes).T.groupby(level=0).mean().T
        else:
            matrix, y, sex, _ = donors(folder)
            assert np.array_equal(columns["sex"], sex)
            assert np.array_equal(columns["diagnosis"] == "Alzheimer", y)
    assert len(matrix) == len(names)
    meta = pd.DataFrame(columns, index=names)
    result = matrix, meta, counts, info["selection_sha256"]
    return (*result, library.ravel()) if include_depth else result


def align(left, right, fold):
    assert left.index.is_unique and right.index.is_unique
    assert np.array_equal(np.unique(fold), [0, 1, 2]) and len(left) == len(fold)
    common = left.index.intersection(right.index, sort=False)
    assert len(common) and left.loc[common].equals(right.loc[common])
    rows = {
        k: m.index.get_indexer(common)
        for k, m in zip(CELLS, (left, right), strict=True)
    }
    return rows, left.loc[common].reset_index(drop=True), fold[rows["neurons"]]


BROAD_AGE = 1000


def age_strata(stages):
    # Preserve the broad 80+ category separately from every single-year level.
    value = stages.str.extract(r"^(\d+)-year-old stage$", expand=False)
    broad = stages.eq("80 year-old and over stage")
    assert value.isna().equals(broad)
    return value.where(~broad, str(BROAD_AGE)).astype(int).to_numpy()


def data(folder):
    package = {k: groups(folder, k) for k in CELLS}
    left, right = (package[k][1] for k in CELLS)
    membership = np.full(len(left), -1)
    for i, (_, train, test) in enumerate(folds(folder)):
        assert np.all(membership[test] == -1)
        assert not np.intersect1d(train, test).size
        membership[test] = i
    rows, meta, fold = align(left, right, membership)
    labels = meta.diagnosis.eq("Alzheimer").to_numpy(dtype=int)
    age = age_strata(meta.development_stage)
    sex = meta.sex.to_numpy(dtype=str)
    receipt = {
        "paired": len(meta),
        "cases": int(labels.sum()),
        "controls": int((1 - labels).sum()),
        "same_neurons": len(meta) == len(left),
        "broad_80_plus": int((age == BROAD_AGE).sum()),
    }
    frames = {}
    for cell in CELLS:
        x, _, counts, key = package[cell]
        selected = rows[cell]
        observed = x.iloc[selected].reset_index(drop=True)
        assert observed.columns.is_unique and np.isfinite(observed.values).all()
        frames[cell] = observed
        digest = hashlib.sha256()
        for part in [
            labels,
            age,
            sex,
            fold,
            counts[selected],
            np.asarray(x.columns, dtype=str),
            observed.values,
        ]:
            digest.update(np.ascontiguousarray(part).tobytes())
        receipt[cell] = {
            "available": len(counts),
            "cells": int(counts.sum()),
            "excluded": len(counts) - len(selected),
            "matched_cells": int(counts[selected].sum()),
            "selection_sha256": key,
            "paired_sha256": digest.hexdigest(),
        }
    assert frames["neurons"].columns.equals(frames["astrocytes"].columns)
    return frames, labels, sex, age, fold, receipt


def space_and_root(x, y, fold, receipt, cell, index):
    matched = cell == "neurons" and receipt["same_neurons"]
    name = ("fold" if matched else cell + "-fold") + str(index)
    space, center = reduced(
        name,
        x,
        y,
        np.arange(len(y)),
        np.flatnonzero(fold != index),
        np.flatnonzero(fold == index),
    )
    return space, center, CORE if matched else ROOT


def predictions(space, root, seed, train=False):
    dest = root / "fit" / f"{space.name}-{seed}.npz"
    can_train = train and root in (ROOT, CORE.parent / "vascular")
    if can_train and not dest.exists():
        dest.parent.mkdir(exist_ok=True)
        values = fit(space, seed)
        replay(values)
        temp = dest.with_suffix(".tmp")
        with temp.open("wb") as out:
            np.savez_compressed(out, **values)
        temp.replace(dest)
    with np.load(dest) as state:
        assert (
            state["training_sha256"].item() == space.signature()
            and state["seed"].item() == seed
        )
        replay(state)
        joint = {s: state[f"support_{s}"].astype(float) for s in STEPS}
    separate = retrieve(root, space, seed, can_train)
    return {"conditional": joint, "separate": separate}


def validated(folder, write=False):
    torch.set_num_threads(1)
    configuration()
    inputs = data(folder)
    receipt = inputs[-1]
    path = ROOT / "receipt.json"
    if write and not path.exists():
        path.write_text(json.dumps(receipt, indent=2) + "\n")
    assert json.loads(path.read_text()) == receipt
    return inputs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--fold", type=int, choices=range(3))
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--prepare", action="store_true")
    opts = ap.parse_args()
    xx, y, _, _, fold, receipt = validated(opts.data, opts.prepare)
    print(receipt, flush=True)
    if not opts.prepare:
        for k in range(3) if opts.fold is None else [opts.fold]:
            for cell in CELLS:
                space, _, root = space_and_root(xx[cell], y, fold, receipt, cell, k)
                for seed in SEEDS:
                    predictions(space, root, seed, opts.train)
                    print("replayed", cell, k, seed, flush=True)
