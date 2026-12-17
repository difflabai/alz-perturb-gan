"""Freeze signed predictions from known inputs. Does not import the scoring module."""

import argparse

import numpy as np
import pandas as pd

from catalog import (
    FEATURES,
    MODELS,
    SEEDS,
    SELECT,
    STUDY,
    SWAPS,
    TECH,
    digest,
    read,
    save,
)
from inputs import features, weights


def ridge(t, x, y, cols):
    train = t[t.fold.ge(0)]
    w = weights(train)
    q = x[train.index][:, cols]
    v = np.zeros(len(FEATURES))
    v[cols] = np.linalg.solve(
        q.T @ (w[:, None] * q) + np.eye(q.shape[1]), q.T @ (w * y[train.index])
    )
    return v


def substituted(v):
    z = v.copy()
    for src, dest in SWAPS.items():
        z[dest] += z[src]
        z[src] = 0
    return z


def run(check=False):
    a, x, y = features()
    if not np.array_equal(np.isnan(y), a.fold.lt(0)):
        raise ValueError("Unexpected target")
    group = a[a.fold.eq(-1)]
    w = {
        "Coin flip": np.zeros(len(FEATURES)),
        **dict(zip(FEATURES, np.eye(len(FEATURES)))),
    }
    for label, cols in (
        ("Technical", list(range(TECH))),
        ("Full", list(range(16))),
        ("Measured", SELECT),
    ):
        if label != "Measured":
            v = np.zeros(16)
            v[cols] = 1 / len(cols)
            w[label + " mean"] = v
        w[label + " ridge"] = ridge(a, x, y, cols)
    files = [
        "PLAN.md",
        "catalog.py",
        "layout.py",
        "inputs.py",
        "fit.py",
        "freeze.py",
        "coverage.csv",
        "pairs.csv.gz",
        "unpaired.csv.gz",
        "inputs.csv.gz",
        "development.csv.gz",
    ]
    for seed in SEEDS:
        s = read(f"plate_references/selected_{seed}.csv").set_index("method")
        if list(s) != FEATURES:
            raise ValueError("Features changed")
        for name, row in s.iterrows():
            w[f"{name} / {seed}"] = row.to_numpy(dtype=float)
        w[f"Swap / {seed}"] = substituted(w[f"ParticleGAN 1200 / {seed}"])
        files.extend(
            [
                f"attempts_{seed}.json",
                f"history_{seed}.csv",
                f"selected_{seed}.csv",
                f"proposals_{seed}.csv.gz",
            ]
        )
    rules = pd.DataFrame(w, index=FEATURES).T.rename_axis("method")
    save("rules.csv", rules.reset_index(), check)
    out = pd.DataFrame(
        np.sign(x[group.index] @ rules.to_numpy().T).astype(np.int8),
        columns=rules.index,
    )
    old = read("borrow_cells/scores.csv.gz", ["key", *MODELS]).set_index("key")[MODELS]
    m = old.loc[group.left].to_numpy() - old.loc[group.right].to_numpy()
    if not np.isfinite(m).all() or not np.isfinite(rules.to_numpy()).all():
        raise ValueError("Predictions missing")
    for j, c in enumerate(MODELS):
        out["Previous / " + c] = np.sign(m[:, j]).astype(np.int8)
    out.insert(0, "row", group.index)
    save("predictions.csv.gz", out, check)
    files += [
        "rules.csv",
        "predictions.csv.gz",
        "../borrow_cells/scores.csv.gz",
        "../borrow_cells/features_100.csv.gz",
        "../repurpose/search.py",
        "../repurpose/release.py",
        "../formulation.source.json",
    ]
    save(
        "lock.json",
        {
            "study": STUDY,
            "rows": len(out),
            "rules": len(out.columns) - 1,
            "files": {p: digest(p) for p in files},
        },
        check,
    )
    print(STUDY, len(out), "reserved comparisons", len(out.columns) - 1, "rules")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
