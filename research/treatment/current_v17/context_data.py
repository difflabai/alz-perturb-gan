"""Translate the locked treatment-independent models to matched drug study inputs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from reconstruct import coefficient
from v17 import HERE, SEEDS, STEPS, VERSION, WHEEL_SHA256, configuration

ROOT = HERE.parent
WIDE = ROOT / "wider_tests"
OUT = HERE / "context"
D = json.loads((ROOT / "repurpose" / "freeze.json").read_text())["study"]
PLANS = {
    "copd": "51bcb385718aa384414294ca46050c8eeb5126e1",
    "osteo": "6ba3450aabcc91d48ef161133233806c1566ed05",
    "alz": "e7447cedb3d7605d64545cc3cb3eb9c64f85c2ec",
}
ARM = "v21-mixed"
BASE = "reference"
DIRECT = "direct"
PROJ = "projected"
MODEL = "generated"
PAIRS = (DIRECT, PROJ, MODEL)
CONTEXTS = (BASE, *PAIRS)
FINAL = STEPS[-1]
REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"


def read(f):
    return pd.read_csv(f, keep_default_na=False, float_precision="round_trip")


def stamp(p):
    with p.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def publish(p, t, check):
    f = OUT / p
    if isinstance(t, pd.DataFrame):
        b = t.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    else:
        b = (json.dumps(t, indent=2, allow_nan=False, sort_keys=True) + "\n").encode()
    if f.suffix == ".gz":
        b = gzip.compress(b, mtime=0)
    if check:
        if f.read_bytes() != b:
            raise ValueError(f"Changed output {p}")
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b)


def donor_weights(sp):
    w = np.zeros((2, len(sp.labels)))
    for k in (0, 1):
        chosen = np.flatnonzero(np.isin(sp.donor, sp.train) & (sp.labels == k))
        ids, ix, n = np.unique(
            sp.donor[chosen], return_inverse=True, return_counts=True
        )
        w[k, chosen] = 1 / (len(ids) * n[ix])
    return w


def balanced(size, strata):
    if (
        len(strata) != 4
        or any(not len(u) for u in strata)
        or len(np.unique(np.concatenate(strata))) != sum(map(len, strata))
    ):
        raise ValueError("Missing or repeated stratum")
    w = np.zeros((2, size))
    for j, ids in enumerate(strata):
        w[j // 2, ids] = 0.5 / len(ids)
    return w


def audit(w, sp):
    if not np.isfinite(w).all() or (w < 0).any() or w.shape != (2, len(sp.labels)):
        raise ValueError("Bad weights")
    np.testing.assert_allclose(w.sum(1), 1)
    for k in [0, 1]:
        if w[k, ~np.isin(sp.donor, sp.train) | (sp.labels != k)].any():
            raise ValueError("Held participant or mistaken group")


def group_predictions(sp, paths):
    if len(paths) != len(SEEDS):
        raise ValueError("Wrong models")
    predictions = []
    for p, seed in zip(paths, SEEDS, strict=True):
        with np.load(p, allow_pickle=False) as t:
            if (
                t["release"].item() != VERSION
                or t["seed"].item() != seed
                or t["training_sha256"].item() != sp.signature()
            ):
                raise ValueError("Wrong fold or release")
            v = t[f"support_{FINAL}"].astype(float)
            if v.shape != (2, 64, 8) or not np.isfinite(v).all():
                raise ValueError("Missing support")
            predictions.append(v.mean(axis=1))
    return np.mean(predictions, axis=0)


def views(sp, x, beta, w, files):
    audit(w, sp)
    observed = w @ x.to_numpy(float)
    z = w @ sp.coord
    model = group_predictions(sp, files)

    def delta(a):
        return (a[1] - a[0]) @ beta

    return pd.DataFrame(
        {
            BASE: observed[0],
            DIRECT: observed[1] - observed[0],
            PROJ: delta(z),
            MODEL: delta(model),
        },
        index=x.columns,
    )


def lung(cache):
    import lung_data as ld
    import lung_fit as lf

    if ARM not in lf.lock():
        raise ValueError("Lung model unavailable")
    t = ld.cache(cache, ld.STUDY)
    x = pd.DataFrame(t["x"], columns=t["genes"])
    for name in ld.FOLDS:
        sp, _, _ = ld.training(cache, name)
        beta = coefficient(sp.coord[sp.train], x.iloc[sp.train])
        yield views(
            sp, x, beta, donor_weights(sp), [lf.path(ARM, name, s) for s in SEEDS]
        )


def bone(source):
    import label_lock as ll
    from reconstruction_data import setups

    if ARM not in ll.lock():
        raise ValueError("Bone model unavailable")
    for sp, x, z, mask, ids in setups(source):
        np.testing.assert_allclose(z[ids], sp.coord, atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(mask[ids], np.isin(sp.donor, sp.train))
        beta = coefficient(z[mask], x.to_numpy(float)[mask])
        yield views(
            sp,
            x.iloc[ids],
            beta,
            donor_weights(sp),
            [ll.file(ARM, sp.name, s) for s in SEEDS],
        )


def neurons(source, cache):
    import h5py

    import age_fit as af
    import shared_data as sd
    import shared_fit as sf

    if sf.OLDER not in sf.lock():
        raise ValueError("Matched model unavailable")
    with h5py.File(source / "psychad-neurons.h5ad") as f:
        prior = sd.columns(f["var"])
    x, labels = sd.psychad(source, prior, read(sd.ROOT / "genes.csv"))
    for name in sf.FOLDS:
        sp, mean, meta = sd.verify(cache, name)
        np.testing.assert_array_equal(sp.labels, labels)
        z = (x[sp.genes].to_numpy() - mean) @ sp.dual
        np.testing.assert_allclose(z, sp.coord, atol=1e-5, rtol=1e-5)
        beta = coefficient(z[sp.train], x.iloc[sp.train])
        w = balanced(len(x), af.strata(sp, meta))
        yield views(sp, x, beta, w, [sf.path(sf.OLDER, name, s) for s in SEEDS])


def average(source, cache):
    configuration()
    pieces = {
        "copd": lambda: lung(cache),
        "osteo": lambda: bone(source),
        "alz": lambda: neurons(source, cache),
    }
    folds = list(pieces[D]())
    if len(folds) != 3 or any(
        not f.index.is_unique or not f.index.equals(folds[0].index) for f in folds
    ):
        raise ValueError("Missing or changed projection")
    t = sum(folds) / len(folds)
    if not np.isfinite(t).all().all():
        raise ValueError("Non-finite contrast")
    return t.sort_index().rename_axis("gene")


def transfer(t, base):
    if not base.index.is_unique or not t.index.is_unique:
        raise ValueError("Ambiguous gene")
    genes = t.index.intersection(base.index).sort_values()
    a = t.loc[genes].copy()
    values = np.sort(base.loc[genes].to_numpy())[::-1]
    if not np.isfinite(values).all() or (values > 0).sum() < 1000:
        raise ValueError("Missing reference levels")
    for k in PAIRS:
        a[k] += a[BASE]
    states = {}
    for name in CONTEXTS:
        order = a[name].sort_values(ascending=False, kind="stable").index
        states[name] = pd.Series(values, index=order).reindex(genes)
    return pd.DataFrame(states).rename_axis("gene")


def references():
    return {"copd": "lung", "alz": "shared", "osteo": "labels"}[D]


def lock():
    files = [
        HERE / "CONTEXT_PLAN.md",
        HERE / "context_data.py",
        HERE / references() / "lock.json",
        ROOT / "cell_state" / "profiles.csv.gz",
        ROOT / "formulation.json",
        OUT / "profiles.csv.gz",
        OUT / "differences.csv.gz",
        *[
            WIDE / k
            for k in (
                "compounds.csv",
                "identity.csv",
                "inputs.json",
                "inference.json",
                "signals.csv",
                "vectors.csv.gz",
                "predictions.csv.gz",
                "groups.csv",
            )
        ],
    ]
    return {
        "study": D,
        "plan": PLANS[D],
        "release": VERSION,
        "wheel": WHEEL_SHA256,
        "revision": REVISION,
        "hashes": {str(f.relative_to(ROOT)): stamp(f) for f in files},
    }


def frozen():
    if json.loads((OUT / "profiles.json").read_text()) != lock():
        raise ValueError("Profiles changed")


def run(source, cache, check=False):
    import torch

    torch.set_num_threads(1)
    t = average(source, cache)
    archived = read(ROOT / "cell_state" / "profiles.csv.gz").set_index("gene")
    profiles = transfer(t, archived.reference)
    publish("differences.csv.gz", t[list(PAIRS)].reset_index(), check)
    publish("profiles.csv.gz", profiles.reset_index(), check)
    publish("profiles.json", lock(), check)
    frozen()
    print(D, len(t), "genes", len(profiles), "shared", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.source, a.cache, a.check)
