"""Transfer across chemical families using drug, cell and measured-response features."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.linalg import solve

from measurements import HERE, SOURCE, load_panel, standard, unit

NAMES = (
    "Fingerprint",
    "Three neighbors",
    "ChemBERTa",
    "Assay networks",
    "CellGemma drug",
    "CellGemma measured",
    "CellGemma generated",
    "Linked measured",
    "Linked generated",
    "PC3",
    "MCF7",
    "PC3 transfer",
    "MCF7 transfer",
    "Joint transfer",
    "Full measured",
    "Full generated",
)
GENERATED = (6, 8, 15)
MEASURED = (5, 7, 14)
DRUG = "Other cells"
RIDGE = "Regression"
PLAIN = "Regression without ParticleGAN"


def unpack(bits):
    if bits.dtype != np.uint16:
        raise ValueError("Expected bfloat16 bits")
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def data(study, cache, bridge):
    u = load_panel()
    x = pd.read_csv(cache / "inputs.csv", float_precision="round_trip")
    if (
        not u.key.equals(x.key)
        or not x.development.notna().equals(u.role.eq("fit"))
        or not (x.development_n.gt(0) == u.role.eq("fit")).all()
    ):
        raise ValueError("Development inputs")
    root = HERE.parent / "mechanisms"
    info = json.loads((root / "arrays.json").read_text())
    z = {}
    with np.load(bridge / (study + "-chemical.npz"), allow_pickle=False) as f:
        np.testing.assert_array_equal(u.key, f["keys"])
        for k in ["chemberta", "fingerprint", "assay"]:
            v = f[k]
            if (
                sha256(v.tobytes()).hexdigest() != info[k]["sha256"]
                or not np.isfinite(v).all()
            ):
                raise ValueError("Unexpected chemical features")
            z[k] = v.astype(float)
    with np.load(root / "states.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["keys"], ["blank", *u.key])
        for k in ("prefix", "separate", "direct"):
            v = unpack(f[k])
            if not np.isfinite(v).all() or v.shape != (len(x) + 1, 2560):
                raise ValueError("CellGemma features")
            z[k] = v[1:] - v[0]
    with np.load(cache / "other.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["keys"], u.key)
        for k in SOURCE:
            v = f[k].astype(float)
            if v.shape != (len(x), 978) or not np.array_equal(
                np.isfinite(v).all(1), x[k].notna()
            ):
                raise ValueError("Unrelated line response")
            z[k] = standard(np.nan_to_num(v))
    return u, x, z


def families(u):
    train = u[u.role == "fit"]
    by_family = sorted(
        set(train.family),
        key=lambda v: sha256(("2026-12-15-bridge|" + v).encode()).hexdigest(),
    )
    groups = {
        key: i for i, fold in enumerate(np.array_split(by_family, 5)) for key in fold
    }
    result = u.family.map(groups).fillna(-1).to_numpy(int)
    if not np.array_equal(result >= 0, u.role == "fit") or set(result) != set(
        range(-1, 5)
    ):
        raise ValueError("Family assignment")
    return result


def tanimoto(x):
    a = x @ x.T
    n = x.sum(axis=1)
    den = n[:, None] + n[None, :] - a
    return np.divide(a, den, out=np.zeros_like(a), where=den > 0)


def cosine(x, train):
    present = np.linalg.norm(x, axis=1) > 0
    keep = train[present[train]]
    if not len(keep):
        raise ValueError("No training responses")
    v = unit(x - x[keep].mean(axis=0))
    v[~present] = 0
    return v @ v.T


def kernels(z, tr):
    fp = tanimoto(z["fingerprint"])
    chem = cosine(z["chemberta"], tr)
    assay = np.mean([cosine(a, tr) for a in z["assay"]], axis=0)
    prefix, measured, generated = [
        cosine(z[k], tr) for k in ("prefix", "direct", "separate")
    ]
    related = fp + chem + assay
    m = related + measured
    g = related + generated
    a, b = [cosine(z[k], tr) for k in SOURCE]
    both = (a + b) / 2
    return {
        0: fp,
        2: chem,
        3: assay,
        4: prefix,
        5: measured,
        6: generated,
        7: m / 4,
        8: g / 4,
        11: a,
        12: b,
        13: both,
        14: (m + both) / 5,
        15: (g + both) / 5,
    }


def ridge(k, tr, te, y):
    if len(y) != len(tr) or not np.isfinite(y).all():
        raise ValueError("Regression labels")
    avg = y.mean()
    weights = solve(k[np.ix_(tr, tr)] + np.eye(len(tr)), y - avg, assume_a="pos")
    return avg + k[np.ix_(te, tr)] @ weights


def predict(u, x, z, tr, te):
    if (
        set(u.family.iloc[tr]) & set(u.family.iloc[te])
        or not u.role.iloc[tr].eq("fit").all()
    ):
        raise ValueError("Family leakage")
    y = x.development.to_numpy()[tr]
    k = kernels(z, tr)
    raw = np.empty((len(te), len(NAMES)))
    for idx, gram in k.items():
        raw[:, idx] = ridge(gram, tr, te, y)
    nearest = np.argsort(-k[0][np.ix_(te, tr)], axis=1, kind="stable")[:, :3]
    raw[:, 1] = y[nearest].mean(1)
    for i, name in enumerate(SOURCE, 9):
        raw[:, i] = x[name].iloc[te].fillna(x[name].iloc[tr].mean()).to_numpy()
    other = x[list(SOURCE)].iloc[te].mean(axis=1).fillna(y.mean()).to_numpy()
    if not np.isfinite(raw).all() or not np.isfinite(other).all():
        raise ValueError("Incomplete predictions")
    return raw, other, y.mean(), float(max(0.05, np.quantile(y, 0.9)))


def forecasts(u, x, z):
    assignment = families(u)
    raw = np.full((len(u), len(NAMES)), np.nan)
    other, baseline, cutoff = np.full((3, len(u)), np.nan)
    for fold in [0, 1, 2, 3, 4, -1]:
        tr = np.flatnonzero((assignment >= 0) & (assignment != fold))
        te = np.flatnonzero(assignment == fold)
        raw[te], other[te], baseline[te], cutoff[te] = predict(u, x, z, tr, te)
    features = np.tanh(10 * (raw - baseline[:, None]))
    if not np.isfinite(features).all():
        raise ValueError("Missing scores")
    frame = pd.DataFrame(raw, columns=NAMES)
    frame[DRUG] = other
    frame["mean"] = baseline
    frame["cutoff"] = cutoff
    frame["fold"] = assignment
    frame.insert(0, "key", u.key)
    return frame, features


def regression(features, y, indices, columns):
    x = features[:, columns]
    m = x[indices].mean(axis=0)
    design = x[indices] - m
    b = solve(
        design.T @ design + np.eye(len(m)), design.T @ (y - y.mean()), assume_a="pos"
    )
    return y.mean() + (x - m) @ b
