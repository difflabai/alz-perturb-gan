"""Lock the full testing matrix for each held compound before scoring any label."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from scipy.linalg import solve

from match import tables
from secondary import publish

ORDER = "20261212"
METHODS = ("kernel", "nearest", "prevalence")


def similarity(train, held):
    gen = GetMorganGenerator(radius=2, fpSize=2048)
    x = np.asarray(
        [gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in [*train, *held]],
        dtype=np.float64,
    )
    q = x @ x.T
    n = len(train)
    s = q / (np.diag(q)[None, :] + np.diag(q)[:, None] - q)
    assert np.isfinite(s).all()
    return s[:n, :n], s[n:, :n]


def model(k, t, y):
    assert set(y) <= {0.0, 1.0} and len(y) >= 5
    m = y.mean()
    coefs = solve(k + np.eye(len(y)), y - m, assume_a="pos")
    idx = np.argsort(-t, axis=1, kind="stable")[:, :5]
    return {
        "kernel": m + t @ coefs,
        "nearest": y[idx].mean(axis=1),
        "prevalence": np.repeat(m, len(t)),
        "closest": t.max(axis=1),
    }


def stable(key):
    return hashlib.sha256((ORDER + "_" + key).encode()).hexdigest()


def forecasts(train, held):
    candidates = train.loc[train.positive.notna()].copy()
    catalog = candidates.drop_duplicates("key").set_index("key")
    catalog = catalog.assign(order=[stable(k) for k in catalog.index]).sort_values(
        "order"
    )
    assert not set(catalog.index) & set(held.key)
    k, t = similarity(catalog.parent, held.parent)
    held_scaffolds = set(held.group)
    rows = []
    audit = []
    counts = []
    studies = [("ordinary", v) for v in [0.25, 0.5, 1.0]] + [("scaffold", 1.0)]
    for test, fraction in studies:
        eligible = (
            catalog
            if test == "ordinary"
            else catalog.loc[~catalog.group.isin(held_scaffolds)]
        )
        if test == "scaffold":
            assert not (set(eligible.group) & held_scaffolds)
        group = eligible.index[: int(np.floor(fraction * len(eligible)))]
        obs = candidates.loc[candidates.key.isin(group)]
        count = 0
        for label, g in obs.groupby("label", sort=True):
            if len(g) < 100 or g.positive.sum() < 5:
                continue
            count += 1
            idx = catalog.index.get_indexer(g.key)
            assert np.all(idx >= 0) and len(set(idx)) == len(idx)
            # Tie-break nearest neighbors in a stable order unrelated to potency.
            order = np.argsort(idx)
            y = g.positive.to_numpy()[order]
            idx = idx[order]
            pred = model(k[np.ix_(idx, idx)], t[:, idx], y)
            r = {
                "split": test,
                "fraction": fraction,
                "label": label,
                "train_n": len(g),
                "events": int(y.sum()),
            }
            audit.append(r)
            rows.append(pd.DataFrame({**r, "key": held.key.to_numpy(), **pred}))
        counts.append(
            {
                "split": test,
                "fraction": fraction,
                "training_parents": len(group),
                "assays": count,
                "predicted_parents": len(held),
            }
        )
    tmp = pd.concat(rows, ignore_index=True)
    assert not tmp.duplicated(["key", "label", "split", "fraction"]).any()
    return {
        "forecast": tmp,
        "training": pd.DataFrame(audit),
        "coverage": pd.DataFrame(counts),
    }


def run(folder, write):
    train, test, m, a = tables(folder)
    publish({"train_audit": a, "alignment": m}, False)
    pred = forecasts(train, test)
    print(pred["coverage"].to_string(index=False))
    print("Scored", len(pred["forecast"]))
    publish(pred, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    run(args.folder, args.write)
