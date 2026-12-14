"""Freeze drug predictions without opening the test endpoint."""

import argparse
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import (
    Crippen,
    Descriptors,
    Lipinski,
    rdFingerprintGenerator,
    rdMolDescriptors,
)
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from registry import HERE, hypotheses, registry

METHODS = ("one", "median", "nearest", "ridge")
MORGAN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=True
)


@cache
def features(smi):
    m = Chem.MolFromSmiles(smi)
    return MORGAN.GetFingerprint(m), [
        Descriptors.MolWt(m),
        Crippen.MolLogP(m),
        rdMolDescriptors.CalcTPSA(m),
        Lipinski.NumHDonors(m),
        Lipinski.NumHAcceptors(m),
        Lipinski.NumRotatableBonds(m),
        Lipinski.NumAromaticRings(m),
        rdMolDescriptors.CalcFractionCSP3(m),
    ]


def similarity(a, b):
    right = [features(x)[0] for x in b]
    return np.array(
        [DataStructs.BulkTanimotoSimilarity(features(x)[0], right) for x in a]
    )


def matrices(train, test):
    x = np.array([features(s)[1] for s in train])
    z = np.array([features(s)[1] for s in test])
    # Differences cancel the mean. Compute the population SD in train alone.
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    tan = similarity(test, train)
    k = (
        tan + np.exp(-cdist(z / scale, x / scale, metric="sqeuclidean") / len(scale))
    ) / 2
    return tan, k


def fit(train, test):
    assert train.key.is_unique and train.key.is_monotonic_increasing
    y = train.log_ratio.to_numpy()
    t, k = matrices(train.parent, train.parent)
    f, new = matrices(train.parent, test.parent)
    np.testing.assert_allclose(np.diag(t), 1)
    np.testing.assert_allclose(k, k.T)
    b = solve(k + np.eye(len(k)), y - y.mean(), assume_a="pos")
    nn = np.argsort(-f, axis=1, kind="stable")[:, :3]
    out = test.copy()
    out["train_n"] = len(y)
    out["in_fit"] = test.key.isin(train.key)
    out["nearest_key"] = train.key.to_numpy()[nn[:, 0]]
    out["max_tc"] = f.max(axis=1)
    out["one"] = 1.0
    out["median"] = 10 ** np.median(y)
    out["nearest"] = 10 ** y[nn].mean(axis=1)
    out["ridge"] = 10 ** (new @ b + y.mean())
    assert np.isfinite(out[list(METHODS)]).all().all()
    return out


def aggregate(data):
    return data.groupby("key", as_index=False).agg(
        parent=("parent", "first"), log_ratio=("log_ratio", "median")
    )


def subsets(data, test):
    train = aggregate(data[data.reason.eq("train")])
    yield "all", train
    yield "refined", aggregate(data[data.reason.eq("train") & data.refined])
    similar = similarity(train.parent, test.parent).max(axis=1)
    yield "distant", train[similar < 0.6]
    # Retain conflicting structures exactly as printed for this sensitivity
    # only, still excluding test chemicals, ref. 3 and human material.
    raw = data.reason.eq("train") | (
        data.identity.eq("conflict")
        & ~data.clinical_overlap
        & data.reference.ne("3")
        & data.species.ne("Human")
    )
    yield "source_conflicts", aggregate(data[raw])
    for seed in range(20):
        order = np.random.default_rng(211 + seed).permutation(len(train))
        for pct in (25, 50, 75):
            yield (
                f"sample{pct}-{seed}",
                train.iloc[np.sort(order[: round(len(order) * pct / 100)])],
            )


def forecasts(data, test):
    outputs = []
    for name, train in subsets(data, test):
        assert set(train.key).isdisjoint(test.key)
        out = fit(train, test)
        assert not out.in_fit.any()
        if name == "distant":
            assert out.max_tc.lt(0.6).all()
        outputs.append(out.drop(columns=["parent", "in_fit"]).assign(subset=name))
    return pd.concat(outputs, ignore_index=True)


def select(forecast):
    top = []
    for name, block in forecast.groupby("subset", sort=False):
        if name.startswith("sample"):
            continue
        for m in METHODS:
            rows = block.sort_values([m, "key"], ascending=[False, True]).head(5).copy()
            top.append(
                rows[["subset", "compound", "key", "cid"]].assign(
                    method=m, rank=np.arange(1, 6), estimated_ratio=rows[m]
                )
            )
    return pd.concat(top, ignore_index=True)


def tables(folder):
    data, test = registry(folder)
    names = forecasts(data, test)
    main = aggregate(data[data.reason.eq("train")])
    projections = fit(main, hypotheses())
    projections["clinical_table"] = projections.key.isin(test.key)
    public = data[
        [
            "page",
            "reference",
            "compound",
            "species",
            "method",
            "refined",
            "key",
            "cid",
            "pubchem_key",
            "identity",
            "clinical_overlap",
            "reason",
        ]
    ]
    return {
        "audit": public,
        "forecasts": names,
        "lists": select(names),
        "candidates": projections.drop(columns="parent"),
    }


def save(tables, write):
    for prefix, frame in tables.items():
        path = HERE / (prefix + ".csv")
        text = frame.to_csv(index=False, float_format="%.10g")
        if write:
            path.write_text(text)
        elif path.read_text() != text:
            raise ValueError(f"Replay failed for {prefix}")
        print(prefix, len(frame))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    save(tables(args.folder), args.write)
