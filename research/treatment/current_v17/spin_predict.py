"""Apply training-only transformations and lock forecasts without external observations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import spin_extract as se
import spin_infer as si
import spin_train as st
from spin_screen import HERE, D, bs, save, stamp

FILES = [
    "spin_extract.py",
    "spin_infer.py",
    "spin_predict.py",
    "SPIN_SCORING.md",
    "spin/forecast.json",
    "spin/training.json",
    "spin/lincs.json",
    "blood/assay.csv",
]


def forecast(cache, folder, check=True):
    table, parts = st.training(cache)
    axes, drug, out = si.frozen()
    w = st.locked()
    s, panel, x = se.profiles(folder)
    keys = pd.Index(drug.inchikey)
    weights = w[w["size"] == max(st.SIZES)].set_index("method", verify_integrity=True)[
        list(st.NAMES)
    ]
    if len(table) != 86 or len(keys) != 128 or len(weights) != 32:
        raise ValueError("Different roster")
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    np.testing.assert_array_equal(weights.loc[list(st.NAMES)], np.eye(len(st.NAMES)))
    if (weights < 0).any(axis=None) or set(table.family) & set(drug.family):
        raise ValueError("Invalid fit")
    # Lock positive controls on the directly overlapping drugs, never used for learning.
    c = bs.catalog()
    overlap = c[c.eligible & c.inchikey.isin(keys)]
    refkeys = pd.Index(overlap.inchikey)
    if not refkeys.equals(keys[drug.previous]) or len(refkeys) != 14:
        raise ValueError("Different positive control")
    measured = st.observed(cache, panel.gene, pd.Index(overlap.drug))
    predictions, crosscheck, digest = {}, {}, {}
    for space in st.SPACES:
        genes, mask = st.genes(panel, space)
        columns = axes.index.get_indexer(genes)
        if columns.min() < 0:
            raise ValueError("Missing axis")
        external = st.lincs(s, x[:, mask], keys)
        a, b, _ = parts[space]
        basis = st.transform(a, b, external)
        crosscheck[space] = st.UNIT(st.UNIT(measured[:, :, mask]).mean(axis=0))
        digest[space + "-op3"] = bs.digest(crosscheck[space])
        for cohort in si.STUDIES:
            current = {
                **basis,
                **st.gemma(cohort, out, np.arange(len(keys)), columns, True),
            }
            if tuple(current) != st.METHODS:
                raise ValueError("Missing method")
            for k, vec in current.items():
                if vec.shape != (len(keys), len(genes)):
                    raise ValueError("Wrong matrix")
                np.testing.assert_allclose(np.linalg.norm(vec, axis=1), 1)
                digest[f"{cohort}-{space}-{k}"] = bs.digest(vec)
            predictions.setdefault(cohort, {})[space] = current
    receipt = {
        "inputs": {p: stamp(HERE / p) for p in FILES},
        "predictions": digest,
        "ordered_keys": keys.tolist(),
        "op3_control": refkeys.tolist(),
        "features": list(weights.columns),
        "weights": bs.digest(weights.to_numpy(float)),
    }
    save("predict.json", receipt, check)
    print(
        D,
        "training",
        len(table),
        "testing",
        len(drug),
        "families",
        drug.family.nunique(),
        "OP3 controls",
        len(refkeys),
        "locked",
        len(digest),
        flush=True,
    )
    return drug, panel, weights, predictions, crosscheck


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    forecast(a.cache, a.folder, a.check)
