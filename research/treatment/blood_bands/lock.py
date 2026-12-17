"""Freeze first observations and model guesses before evaluating repeat orders."""

import argparse

import numpy as np
import pandas as pd

from cohort import STUDY, digest, local, read, save, selective, source

# isort: split
from catalog import signals

BASE = ["Raw", "Solvent", "Raw pattern", "Solvent pattern"]
OTHERS = [
    "CellGemma measured",
    "CellGemma generated",
    "Other cells",
    "Full measured",
    "Ridge",
    "Measured ridge",
    *selective.PG,
    "Swap / 22",
    "Swap / 251",
]


def units(a, n, tag):
    return list(
        a[["left" if n == 1 else "right", f"d{n}", f"{tag}{n}"]].itertuples(
            index=False, name=None
        )
    )


def values(a, tag="s"):
    _, m, _ = source()
    keys = [units(a, n, tag) for n in [1, 2]]
    raw = signals(m, False, set(keys[0] + keys[1]))
    mat = np.stack([np.stack([raw[k] for k in v]) for v in keys], axis=1)
    if not np.isfinite(mat).all():
        raise ValueError("Incomplete plate")
    return mat


def make(check=False):
    a = local("pairs.csv.gz")
    if a.duplicated(["set", "swap", "left", "right"]).any():
        raise ValueError("Row duplicate")
    m = values(a)
    diff = m[:, 0, :] - m[:, 1, :]
    out = pd.DataFrame(diff, columns=selective.FEATURES[:4])
    base = selective.base()
    allowed = base[base.fold.eq(-1)]
    mask = a.left.isin(allowed.key) & a.right.isin(allowed.key)
    u = a[mask].copy()
    u["fold"] = -1
    x = selective.contrasts(u, diff[mask])
    weights = read("close_calls/rules.csv").set_index("method")
    if list(weights) != selective.FEATURES:
        raise ValueError("Input changes")
    guesses = selective.predict(x, weights)
    for name in OTHERS:
        out.loc[mask, name] = guesses[name].to_numpy()
    out.insert(0, "models", mask)
    if not np.array_equal(out[OTHERS].notna().all(axis=1), mask):
        raise ValueError("Inconsistent model support")
    save("predictions.csv.gz", out, check)
    files = [
        "PLAN.md",
        "cohort.py",
        "lock.py",
        "coverage.csv",
        "counts.json",
        "measurements.csv",
        "pairs.csv.gz",
        "predictions.csv.gz",
        "../close_calls/rules.csv",
        "../close_calls/lock.json",
        "../close_calls/selective.py",
        "../plate_references/catalog.py",
        "../borrow_cells/features_100.csv.gz",
        "../parent_levels/current.csv",
        "../individual_wells/plates.csv.gz",
        "../individual_wells/solvent_wells.csv.gz",
        "../individual_wells/cutoffs.csv",
        "../growth_transfer/families.csv",
    ]
    save(
        "lock.json",
        {
            "study": STUDY,
            "cases": len(a),
            "models": int(mask.sum()),
            "files": {p: digest(p) for p in files},
        },
        check,
    )
    print(STUDY, "predictions", len(a), "with models", mask.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    make(p.parse_args().check)
