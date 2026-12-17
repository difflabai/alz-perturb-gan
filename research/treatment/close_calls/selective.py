"""Rebuild the restricted inputs shared by the optimizer and the locked evaluation."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREV = ROOT / "plate_references"
sys.path.append(str(PREV))
import catalog
from inputs import io, weights

STUDY = catalog.STUDY
SEEDS = catalog.SEEDS
read = catalog.read

COLUMNS = [
    "Fingerprint",
    "Three neighbors",
    "ChemBERTa",
    "Assay networks",
    "CellGemma drug",
    "CellGemma measured",
    "CellGemma generated",
    "Linked measured",
    "Linked generated",
    "Other cells",
    "Full measured",
    "Full generated",
]
FEATURES = catalog.FEATURES[:4] + COLUMNS
SWAP = {1: 0, 3: 2, 10: 9, 12: 11, 15: 14}
MEASURED = [i for i in range(16) if i not in SWAP]
PG = [f"ParticleGAN 1200 / {s}" for s in SEEDS]
RAW = ["Raw", "Solvent"]
KEYS = ["left", "right", "dose"]
COV = [100, 50, 25, 10]


def save(path, data, check=False):
    catalog.save(HERE / path, data, check)


def local(name):
    return read("close_calls/" + name)


def digest(file):
    return hashlib.sha256((HERE / file).read_bytes()).hexdigest()


def base(elsewhere=False):
    cols = ["key", "family", "fold", *COLUMNS]
    name = "history_features.csv" if elsewhere else "features_100.csv.gz"
    a = read("borrow_cells/" + name, cols)
    if a.key.duplicated().any() or not np.isfinite(a[COLUMNS].to_numpy()).all():
        raise ValueError("Invalid features")
    return a


def contrasts(t, m, other=False):
    z = base(other).set_index("key")
    for side in ("left", "right"):
        if (
            not t[side + "_family"].eq(t[side].map(z.family)).all()
            or not t.fold.eq(t[side].map(z.fold)).all()
        ):
            raise ValueError("Feature join mismatch")
    f = z.loc[t.left, COLUMNS].to_numpy() - z.loc[t.right, COLUMNS].to_numpy()
    if not np.isfinite(m).all() or m.shape != (len(t), 4):
        raise ValueError("Source values")
    return np.tanh(10 * np.c_[m, f])


def features():
    data = io("pairs")
    t = data[data.fold.ge(0)].copy()
    raw = io("inputs").loc[t.index, FEATURES[:4]].to_numpy()
    y = io("development").set_index("row").margin.loc[t.index].to_numpy()
    t = t.reset_index(drop=True)
    if not t.dose.eq(10).all() or not np.isfinite(y).all():
        raise ValueError("Fit rows")
    return t, contrasts(t, raw), np.sign(y)


def keep(x, pct):
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Invalid predictions")
    return np.argsort(-np.abs(x), kind="stable")[: (len(x) * pct + 99) // 100]


def ridge(t, x, y, cols):
    w = weights(t)
    z = x[:, cols]
    v = np.zeros(16)
    v[cols] = np.linalg.solve(
        z.T @ (w[:, None] * z) + np.eye(z.shape[1]), z.T @ (w * y)
    )
    return v


def rules(check=False):
    t, x, y = features()
    rules = {"Coin flip": np.zeros(16), **dict(zip(FEATURES, np.eye(16)))}
    rules.update(
        {
            "Mean": np.ones(16) / 16,
            "Reading mean": np.r_[np.ones(4) / 4, np.zeros(12)],
            "Ridge": ridge(t, x, y, list(range(16))),
            "Measured ridge": ridge(t, x, y, MEASURED),
        }
    )
    for s in SEEDS:
        a = local(f"selected_{s}.csv").set_index("method")
        if list(a) != FEATURES:
            raise ValueError("Feature order")
        for name, row in a.iterrows():
            rules[f"{name} / {s}"] = row.to_numpy(dtype=float)
        v = rules[f"ParticleGAN 1200 / {s}"].copy()
        for i, j in SWAP.items():
            v[j] += v[i]
            v[i] = 0
        rules[f"Swap / {s}"] = v
    w = pd.DataFrame(rules, index=FEATURES).T
    if not np.isfinite(w.to_numpy()).all():
        raise ValueError("Rules")
    save("rules.csv", w.rename_axis("method").reset_index(), check)
    return w


def predict(x, w):
    v = pd.DataFrame(x @ w.to_numpy().T, columns=w.index)
    u = v.Raw.to_numpy()
    a = v.Solvent.to_numpy()
    v["Agreement"] = np.where(
        u * a > 0, np.sign(u) * np.minimum(np.abs(u), np.abs(a)), 0.0
    )
    if not np.isfinite(v.to_numpy()).all():
        raise ValueError("Predictions")
    return v
