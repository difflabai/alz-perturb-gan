"""Base predictions for unseen families, using development outcomes only."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from study import HERE, OLD, STUDY, digest, models, panel, read, roster, save, sizes

sys.path.insert(0, str(OLD))
from predictors import NAMES, cosine, data, predict, ridge
from search import verify_refits


def calibrate(v, train, test, y):
    use = np.isfinite(v[train])
    ref = v[train][use]
    if len(ref) < 2:
        raise ValueError("Insufficient calibration")
    m = ref.mean()
    b = (ref - m) @ y[use] / ((ref - m) @ (ref - m) + 0.01)
    return np.where(np.isfinite(v[test]), y[use].mean() + b * (v[test] - m), y.mean())


def matrices(work, products, bridge):
    if digest(products / STUDY / "inputs.csv") != digest(OLD / "inputs.csv"):
        raise ValueError("Different targets")
    verify_refits()
    u, x, z = data(STUDY, products / STUDY, bridge)
    t = roster()
    a = read(HERE / "profiles.csv")
    if not t.key.equals(a.key) or not u.loc[t["index"], "key"].reset_index(
        drop=True
    ).equals(t.key):
        raise ValueError("Incomplete panel")
    with np.load(work / (STUDY + ".npz"), allow_pickle=False) as f:
        np.testing.assert_array_equal(f["keys"], t.key)
        m = f["profile"]
    if not np.array_equal(a.used.gt(0), np.linalg.norm(m, axis=1) > 0):
        raise ValueError("Absent profiles")
    q = x.loc[t["index"]].reset_index(drop=True)
    if not q.development.equals(t.outcome):
        raise ValueError("Wrong masks")
    return q, z, a, m


def forecasts(t, vals):
    x, z, a, m = vals
    index = pd.Index(a.key).get_indexer(t.key)
    if min(index) < 0:
        raise ValueError("Incorrect subset")
    x = x.loc[index].reset_index(drop=True)
    b = t["index"].to_numpy()
    z = {k: (v[:, b] if k == "assay" else v[b]) for k, v in z.items()}
    a = a.loc[index].reset_index(drop=True)
    m = m[index]
    folds = t.fold.to_numpy()
    raw = np.full((len(t), 16), np.nan)
    means, cuts = np.full((2, len(t)), np.nan)
    used = a.used.gt(0).to_numpy()
    for i in [0, 1, 2, 3, 4, -1]:
        train = np.flatnonzero((folds >= 0) & (folds != i))
        test = np.flatnonzero(folds == i)
        y = t.outcome.to_numpy()[train]
        old, other, means[test], cuts[test] = predict(t, x, z, train, test)
        for j, name in enumerate(models[:13]):
            raw[test, j] = other if name == "Other cells" else old[:, NAMES.index(name)]
        for j, name in enumerate(["direct", "separate"], 13):
            raw[test, j] = calibrate(a[name].to_numpy(), train, test, y)
        raw[test, 15] = ridge(cosine(m, train), train, test, y)
    if not np.isfinite(raw).all() or not np.array_equal(
        raw[~used, 13:], np.repeat(means[~used, None], 3, axis=1)
    ):
        raise ValueError("Uncalibrated or unusable predictions")
    r = t[["key", "family", "fold", "outcome"]].assign(
        available=used, center=means, cutoff=cuts
    )
    return pd.concat([r, pd.DataFrame(raw, columns=models)], axis=1)


def build(work, products, bridge, check):
    values = matrices(work, products, bridge)
    for fraction in sizes:
        t = panel(fraction)
        r = forecasts(t, values)
        fit = t.fold.ge(0)
        print(
            STUDY,
            fraction,
            fit.sum(),
            r[fit].family.nunique(),
            r.loc[fit, "available"].sum(),
        )
        save(r, f"features_{fraction}.csv.gz", check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["work", "products", "bridge"]:
        p.add_argument(name, type=Path)
    p.add_argument("--check", action="store_true")
    build(**vars(p.parse_args()))
