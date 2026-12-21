"""Compare fixed rules for predicting a complete assay response on unseen families."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.linalg import solve

from iteration_scope import local_imports, require_local

with local_imports():
    import three_base as base
require_local(base)
D = base.D
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P = HERE / "calibration"
ROUND = ROOT.parent / "rounds/2026-12-21-calibration"
SEED = 21122026
FRACS = (0.25, 0.5, 1.0)
K = 5
PG = "ParticleGAN"
STATES = ("Vehicle", "Measured", "Compressed", PG, "Tissue")
MAIN = "Chemistry + ParticleGAN"
CHEM = "Chemistry"
NEIGH = "Three neighbors"
MEAN = "Training mean"
DOSE = "Amount"
SCALAR = "Projection"
SHUFFLE = "Shuffled training"
MUST = [
    CHEM,
    "Chemistry + Measured",
    "Chemistry + Compressed",
    "Chemistry + Vehicle",
    "Raw ParticleGAN",
]
KEYS = (
    ["Raw " + k for k in STATES]
    + ["Fit " + k for k in STATES]
    + ["Chemistry + " + k for k in STATES]
    + [CHEM, NEIGH, DOSE, MEAN, SHUFFLE, SCALAR]
)
EXPECTED = {"osteo": (121, 7818), "copd": (72, 6934), "alz": (114, 16044)}
PLANS = {
    "alz": "6599dcb82168f7208be842258ce1a380132106d1",
    "copd": "fe53ca935e1495fdc50e6e63ed56bedb9de11811",
    "osteo": "a8b8bf63f91aa77a9164467e8fc6064d021efa1a",
}
ROOTS = {"copd": base.L, "osteo": base.B, "alz": base.N}
if HERE != ROOTS[D] / "current_v17":
    raise ValueError("Wrong project")


def read(file):
    return pd.read_csv(file, float_precision="round_trip", keep_default_na=False)


def stamp(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(a):
    a = np.asarray(a, dtype="<f8")
    if not np.isfinite(a).all():
        raise ValueError("Incomplete measurements")
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def emit(file, data, check):
    import gzip

    if isinstance(data, pd.DataFrame):
        s = data.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    else:
        s = json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n"
    content = s.encode()
    if file.suffix == ".gz":
        content = gzip.compress(content, mtime=0)
    if check:
        if content != file.read_bytes():
            raise ValueError("Changed output " + str(file))
    else:
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes(content)


def merged_ids(t):
    # The archived parent graph can include compounds outside this assay subset.
    links = base.structural(t[["key", "smiles"]])
    f = t.key.map(links)
    if f.isna().any() or t.earlier.eq("").any():
        raise ValueError("Unknown family")
    for _ in range(len(t)):
        h = f.groupby(t.earlier).transform("min")
        h = h.groupby(t.key.map(links)).transform("min")
        if f.equals(h):
            return h
        f = h
    raise ValueError("Broken closure")


def unit(x, center=False):
    z = np.asarray(x, dtype=float)
    if center:
        z = z - z.mean(-1, keepdims=True)
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    if (norm <= 0).any() or not np.isfinite(norm).all():
        raise ValueError("Bad direction")
    return z / norm


def chemical(t):
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=False
    )
    fps = []
    for row in t.itertuples():
        mol = Chem.MolFromSmiles(row.smiles)
        if mol is None or Chem.MolToInchiKey(mol) != row.key:
            raise ValueError("Structure/key mismatch")
        fps.append(gen.GetFingerprint(mol))
    return np.array([DataStructs.BulkTanimotoSimilarity(i, fps) for i in fps])


def kernels(t, views):
    if set(views) != set(STATES):
        raise ValueError("Changed contexts")
    d = np.log2(t.um.to_numpy(float))
    amount = np.exp(-np.abs(d[:, None] - d))
    chem = chemical(t) * amount
    table = {CHEM: chem, DOSE: amount}
    for k, x in views.items():
        u = unit(x)
        f = (u @ u.T) * amount
        table["Fit " + k] = f
        table["Chemistry + " + k] = (f + chem) / 2
    for v in table.values():
        if not np.isfinite(v).all() or not np.allclose(
            np.diag(v), 1, rtol=0, atol=1e-11
        ):
            raise ValueError("Invalid kernel")
    return table


def split(t, block, frac):
    if (
        frac not in FRACS
        or not t.index.equals(pd.RangeIndex(len(t)))
        or t.block.nunique() != 2
    ):
        raise ValueError("Bad design")
    test = np.flatnonzero(t.block.eq(block))
    omit = set(t.family.iloc[test])
    pool = sorted(
        set(t.family) - omit,
        key=lambda k: hashlib.sha256(f"{SEED}|{k}".encode()).hexdigest(),
    )
    kept = pool[: math.ceil(frac * len(pool))]
    tr = np.flatnonzero(t.family.isin(kept))
    if (
        len(tr) < 3
        or len(test) < K
        or set(t.block.iloc[tr]) & set(t.block.iloc[test])
        or set(t.family.iloc[tr]) & omit
    ):
        raise ValueError("Wrong batch or split family")
    return tr, test


def weights(k, train, test):
    if not len(train) or len(set(train)) != len(train) or set(train) & set(test):
        raise ValueError("Invalid split")
    g = k[np.ix_(train, train)]
    q = k[np.ix_(test, train)]
    if not np.isfinite(g).all() or not np.isfinite(q).all():
        raise ValueError("Missing kernel")
    n = len(g)
    ref = np.ones((len(test), n)) / n
    mu = g.mean(0, keepdims=True)
    gc = g - mu - mu.T + mu.mean()
    qc = q - mu - q.mean(1, keepdims=True) + mu.mean()
    scale = np.trace(gc) / n
    if scale < 1.0e-12:
        return ref
    w = solve(gc + np.eye(n) * scale, qc.T, assume_a="pos").T
    return ref + w - w.mean(1, keepdims=True)


def neighbor(k, train, test):
    s = k[np.ix_(test, train)]
    if len(train) < 3 or not np.isfinite(s).all():
        raise ValueError("Missing neighbors")
    limit = np.sort(s, axis=1)[:, [-3]]
    definite = s > limit
    tied = s == limit
    return (
        definite
        + tied * ((3 - definite.sum(1, keepdims=True)) / tied.sum(1, keepdims=True))
    ) / 3


def permute(levels):
    order = np.arange(len(levels))
    rng = np.random.default_rng(SEED)
    for k in np.unique(levels):
        i = np.flatnonzero(levels == k)
        order[i] = rng.permutation(i)
    return order


def forecast(t, train, test, training_targets, views, mat, axis):
    y = training_targets
    if len(y) != len(train) or not np.isfinite(y).all() or y.shape[1:] != axis.shape:
        raise ValueError("Provide training rows only")
    if set(t.family.iloc[train]) & set(t.family.iloc[test]) or set(
        t.block.iloc[train]
    ) & set(t.block.iloc[test]):
        raise ValueError("Training rows overlap test")
    raw = {"Raw " + name: a[test] for name, a in views.items()}
    coefs = {k: weights(z, train, test) for k, z in mat.items()}
    coefs[NEIGH] = neighbor(mat[CHEM], train, test)
    coefs[MEAN] = np.full((len(test), len(train)), 1 / len(train))
    order = permute(t.um.to_numpy()[train])
    coefs[SHUFFLE] = coefs[MAIN][:, np.argsort(order)]
    for w in coefs.values():
        np.testing.assert_allclose(w.sum(1), 1, atol=1e-11, rtol=0)
    out = {**raw, **{k: w @ y for k, w in coefs.items()}}
    if set(out) != set(KEYS) - {SCALAR}:
        raise ValueError("Missing method")
    # Projection scores are compared with a separately calculated scalar fit.
    proj = coefs[MAIN] @ (y @ axis)
    err = float(np.max(np.abs(proj - out[MAIN] @ axis)))
    np.testing.assert_allclose(proj, out[MAIN] @ axis, atol=1e-10, rtol=1e-10)
    for name, a in out.items():
        yield name, a, unit(a, D != "copd") @ axis, err
    yield SCALAR, None, proj, err
