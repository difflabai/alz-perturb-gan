"""Build a common assay using feature tables alone before fitting on PsychAD."""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

import age_fit as af
import label_lock as ll
import seattle_data as sea
from control_v21 import serialized
from inputs import categorical, donors, folds
from projection import reduced
from refit_inputs import restore
from v17 import HERE

ROOT = HERE / "shared"
PLAN = "8976f63db290cf2ea2bfe4fe2894c37abbef4f18"
N = 28112


def keep(folder):
    if folder.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Store participant records outside the checkout")
    folder.mkdir(parents=True, exist_ok=True)


def digest(a):
    a = np.ascontiguousarray(a)
    if a.dtype.hasobject:
        raise ValueError("Expected numerical or fixed length values")
    return hashlib.sha256(a.tobytes()).hexdigest()


def save(path, content, check):
    if check:
        if path.read_bytes() != content:
            raise ValueError(f"Changed {path.name}")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)


def frame(data):
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()


def columns(var):
    x = pd.DataFrame(
        {
            "ensembl": categorical(var[var.attrs["_index"]]),
            "symbol": categorical(var["feature_name"]),
        }
    )
    if x.isna().any().any() or x.eq("").any().any() or not x.ensembl.is_unique:
        raise ValueError("Ambiguous identifiers")
    return x


def meet(x, y):
    def valid(a):
        if not a.ensembl.is_unique:
            raise ValueError("Duplicate feature identifier")
        return a[~a.symbol.duplicated(keep=False)]

    s = valid(x).merge(valid(y), on=["symbol", "ensembl"], validate="1:1")
    return s.sort_values("symbol", ignore_index=True)


def mapping(source, folder):
    with h5py.File(source / "psychad-neurons.h5ad") as f:
        x = columns(f["var"])
    with h5py.File(folder / sea.PANEL) as f:
        y = columns(f["raw/var"])
    common = meet(x, y)
    if (len(x), len(y), len(common)) != (34176, 35483, N):
        raise ValueError("Different gene annotation")
    return x, y, common


def restrict(counts, source, shared, index):
    if len(source) != counts.shape[1] or not index.is_unique:
        raise ValueError("Mismatched gene order or repeated donor")
    ids = source.set_index("ensembl").index.get_indexer(shared.ensembl)
    if (ids < 0).any() or not source.iloc[ids].reset_index(drop=True).equals(shared):
        raise ValueError("Missing shared gene")
    return sea.pseudobulk(counts[:, ids], shared.symbol.to_numpy(), index)


def psychad(folder, x, common):
    # Reproduce the full donor matrix, including multi-symbol averaging,
    # before changing the library-size denominator.
    orig, y, _, _ = donors(folder)
    with h5py.File(folder / "psychad-neurons.h5ad") as f:
        ids = categorical(f["obs/donor_id"])
        raw = f["X"]
        m = sparse.csr_matrix(
            (raw["data"][:], raw["indices"][:], raw["indptr"][:]),
            shape=raw.attrs["shape"],
        )
    labels, idx = np.unique(ids, return_inverse=True)
    sums = (
        sparse.csr_matrix(
            (np.ones(len(ids)), (idx, np.arange(len(ids)))),
            shape=(len(labels), len(ids)),
        )
        @ m
    )
    total = sums.toarray()
    if len(orig) != len(labels) or not np.array_equal(total, np.floor(total)):
        raise ValueError("Invalid raw PsychAD counts")
    pd.testing.assert_frame_equal(
        orig, sea.pseudobulk(total, x.symbol.to_numpy(), orig.index), check_exact=True
    )
    return restrict(total, x, common, orig.index), y


def previous(earlier, x, y):
    missing = []
    for fold in ll.prev.FOLDS:
        orig = ll.training_data(earlier, fold)
        names = pd.Index(orig.genes).difference(y.symbol)
        absent = x[x.symbol.isin(names)]
        if (
            len(absent) != len(names)
            or absent.ensembl.isin(y.ensembl).any()
            or len(names) <= 0.05 * len(orig.genes)
        ):
            raise ValueError("Recheck the original coverage failure")
        missing.append(absent.assign(fold=fold))
    return pd.concat(missing, ignore_index=True)


def record_older(meta):
    return {
        k: meta[k].to_numpy(dtype=str) if k == "sex" else meta[k].to_numpy()
        for k in meta
    }


def prepare(source, folder, earlier, cache, check):
    keep(cache)
    if sea.digest(folder / sea.PANEL) != sea.SHA:
        raise ValueError("Wrong Seattle file")
    x, y, common = mapping(source, folder)
    save(ROOT / "genes.csv", serialized(common), check)
    save(ROOT / "absent.csv", serialized(previous(earlier, x, y)), check)
    matrix, labels = psychad(source, x, common)
    meta = af.metadata(source)
    info = record_older(meta)
    receipts = {}
    for name, train, test in folds(source):
        sp, mean = reduced(name, matrix, labels, np.arange(len(labels)), train, test)
        old = ll.training_data(earlier, name)
        for k in ("labels", "donor", "train", "test"):
            np.testing.assert_array_equal(getattr(sp, k), getattr(old, k))
        if not set(sp.genes) <= set(common.symbol) or len(sp.genes) != 256:
            raise ValueError("Missing projected genes")
        arrays = {k: np.asarray(v) for k, v in asdict(sp).items()}
        payload = {**arrays, "mean": mean, **info}
        receipts[name] = {
            "previous_covered": int(np.isin(old.genes, y.symbol).sum()),
            "unchanged": int(np.isin(sp.genes, old.genes).sum()),
            "covered": int(np.isin(sp.genes, y.symbol).sum()),
            "training": sp.signature(),
            "sample": af.sample_id(af.strata(sp, meta)),
            "fields": {k: digest(v) for k, v in payload.items()},
        }
        dest = cache / (name + ".npz")
        if not check or not dest.exists():
            np.savez_compressed(dest, **payload)
        verify(cache, name, receipts[name])
        print(
            name,
            "original coverage",
            receipts[name]["previous_covered"],
            "overlap",
            receipts[name]["unchanged"],
            "new",
            receipts[name]["covered"],
            flush=True,
        )
    receipt = {
        "plan": PLAN,
        "psychad": len(x),
        "seattle": len(y),
        "common": len(common),
        "files": {
            p.name: ll.prev.digest(p)
            for p in (
                ROOT / "genes.csv",
                ROOT / "absent.csv",
                HERE / "receipt.json",
                HERE / "shared_data.py",
            )
        },
        "folds": receipts,
    }
    save(ROOT / "inputs.json", frame(receipt), check)


def manifest():
    receipt = json.loads((ROOT / "inputs.json").read_text())
    for name, value in receipt["files"].items():
        path = (ROOT if name.endswith(".csv") else HERE) / name
        if ll.prev.digest(path) != value:
            raise ValueError("Changed source files")
    if receipt["plan"] != PLAN or receipt["common"] != N:
        raise ValueError("Changed eligibility")
    return receipt["folds"]


def verify(cache, name, record=None):
    if name not in ll.prev.FOLDS:
        raise ValueError("Unknown fold")
    if record is None:
        record = manifest()[name]
    with np.load(cache / (name + ".npz"), allow_pickle=False) as t:
        saved = {k: t[k] for k in t.files}
    if {k: digest(v) for k, v in saved.items()} != record["fields"]:
        raise ValueError("Different observations")
    meta = pd.DataFrame({k: saved.pop(k) for k in ("label", "sex", af.OLDER)})
    mean = saved.pop("mean")
    sp = restore(saved)
    sp.validate()
    if (
        sp.name != name
        or sp.signature() != record["training"]
        or af.sample_id(af.strata(sp, meta)) != record["sample"]
    ):
        raise ValueError("Changed training group")
    return sp, mean, meta


def target(source, folder):
    manifest()
    _x, y, common = mapping(source, folder)
    save(ROOT / "genes.csv", serialized(common), True)
    _, _, meta, selected = sea.read_metadata(folder)
    with h5py.File(folder / sea.PANEL) as f:
        total, features = sea.sum_counts(f, selected, meta.index)
    receipt = json.loads((sea.ROOT / "receipt.json").read_text())
    if (
        digest(total.astype("<f8")) != receipt["counts_sha256"]
        or digest(selected.position.to_numpy(dtype="<i8"))
        != receipt["selection_sha256"]
        or not np.array_equal(features, y.symbol)
        or len(meta) != receipt["eligible_donors"]
    ):
        raise ValueError("Changed Seattle donor sample")
    return restrict(total, y, common, meta.index), meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("psychad", type=Path)
    p.add_argument("seattle", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("private", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    prepare(args.psychad, args.seattle, args.prior, args.private, args.check)
