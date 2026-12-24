"""Define the library. No disease endpoint enters eligibility or ranking."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
V17 = BASE / "current_v17"
STUDY = json.loads((BASE / "repurpose/freeze.json").read_text())["study"]
BONE = STUDY == "osteo"
PANEL = BASE / ("formation_library" if BONE else "wider_tests")
TISSUE, N_TRAIN, N_TEST, N_PEAK, N_FOLDS, N_GENES = {
    "alz": ("brain", 509, 136, 12, 3, 940),
    "copd": ("lung", 142, 304, 46, 3, 803),
    "osteo": ("formation", 280, 76, 12, 5, 947),
}[STUDY]
SEEDS = (22, 251)
RUNS = {"screen": 5, "peak": 3}
ALPHA = 0.1
SEED = 20261224
RECIPE = "unified_v17"
METHODS = {
    "particles": "ParticleGAN",
    "mean": "Observed mean",
    "observations": "Observed population",
    "projection": "Projected population",
    "centers": "ParticleGAN mean",
    "nearest": "Three neighbors and observed mean",
    "reverse": "Opposite step in ParticleGAN",
}


def read(path, **kwargs):
    return pd.read_csv(
        path, keep_default_na=False, float_precision="round_trip", **kwargs
    )


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj, check=False):
    if isinstance(obj, pd.DataFrame):
        data = obj.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    else:
        data = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    data = data.encode()
    if path.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    if check:
        if path.read_bytes() != data:
            raise ValueError(f"Different artifact {path.name}")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)


def rows():
    t = (
        read(PANEL / "compounds.csv")
        .set_index("key", verify_integrity=True)
        .sort_index()
    )
    q = read(
        PANEL / "amounts.csv",
        usecols=["key", "pool", "profiles", "lines", "lowest", "highest"],
    )
    q = q.loc[q.pool.eq("near")].set_index("key", verify_integrity=True)
    available = t.index.isin(q.index)
    if BONE:
        strict = t.primary & t.two_sources & ~t.hold
        if (t.listed & strict & ~t.verified).any():
            raise ValueError("Unverified listing")
    else:
        audit = (
            read(PANEL / "identity.csv")
            .set_index("key", verify_integrity=True)
            .loc[t.index]
        )
        strict = audit.strict
        if not (t.listed & strict).equals(audit.usable_listing):
            raise ValueError("Listing mismatch")
    test = t.test & available & strict & t.listed
    family = t.family.isin(t.loc[test, "family"])
    train = t.test & available & strict & ~family
    reason = np.select(
        [~t.test, ~strict, ~available, test, family, train],
        ["other assay", "identity", "no nearby RNA", "medicine", "related", "training"],
        default="error",
    )
    split = t[["name", "family", "external_id"]].assign(role=reason)
    if (reason == "error").any() or train.sum() != N_TRAIN or test.sum() != N_TEST:
        raise ValueError("Unexpected split")
    if t.loc[train, "listed"].any() or not set(t.loc[train, "family"]).isdisjoint(
        t.loc[test, "family"]
    ):
        raise ValueError("Training includes a listed candidate or its family")
    panel = t.loc[test].join(q, how="left", validate="one_to_one")
    med = (
        read(BASE / "extended/enrolled.csv")
        .set_index("key", verify_integrity=True)
        .loc[panel.external_id]
    )
    if (
        not med.index.is_unique
        or med.inchikey.to_list() != list(panel.index)
        or not med.group.isin(["original", "added"]).all()
    ):
        raise ValueError("Unconfirmed parent match")
    products = pd.concat(
        [
            read(BASE / (folder + "/products.csv"))
            for folder in ("repurpose", "extended")
        ]
    )
    if set(med.index) - set(products.key):
        raise ValueError("No registry record")
    peak = pd.to_numeric(med.peak.replace("", np.nan), errors="raise").to_numpy()
    panel["medicine"] = med.name.to_numpy()
    panel["peak_um"] = peak
    panel["peak_screen"] = peak >= panel.um
    if panel.peak_screen.sum() != N_PEAK or panel.medicine.duplicated().any():
        raise ValueError("Unexpected secondary pool")
    return t.loc[train], panel, split


def vectors(keys):
    """Select by parent and pool before parsing any signature as a number."""
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated compound")
    wanted = set(keys)
    table = {}
    with gzip.open(PANEL / "vectors.csv.gz", "rt", newline="") as f:
        h = next(csv.reader([f.readline()]))
        if h[:2] != ["key", "pool"] or len(h) != 980 or len(set(h)) != len(h):
            raise ValueError("Signature format")
        for raw in f:
            k, pool, values = raw.split(",", maxsplit=2)
            if k not in wanted or pool != "near":
                continue
            if k in table:
                raise ValueError("Duplicate response")
            table[k] = [float(val) for val in values.split(",")]
    if set(table) != wanted:
        raise ValueError("Missing response")
    x = pd.DataFrame([table[k] for k in keys], columns=h[2:], index=keys)
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, rtol=1e-9)
    return x


def unit(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms < 1e-12):
        raise ValueError("Empty response direction")
    return x / norms


def kernels(train, held):
    """Recheck the split against parent connectivity, scaffolds and Tanimoto."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold

    data = pd.concat([train, held])
    if not data.index.is_unique:
        raise ValueError("Duplicated parent")
    mol = [Chem.MolFromSmiles(s) for s in data.smiles]
    if [Chem.MolToInchiKey(m) for m in mol] != list(data.index):
        raise ValueError("Structure mismatch")
    engine = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=False
    )
    fp = [engine.GetFingerprint(m) for m in mol]
    n = len(train)
    k = np.array([DataStructs.BulkTanimotoSimilarity(f, fp[:n]) for f in fp])
    cores = [MurckoScaffold.GetScaffoldForMol(m) for m in mol]
    scaffold = [
        Chem.MolToSmiles(c, isomericSmiles=False) if c.GetNumHeavyAtoms() >= 6 else ""
        for c in cores
    ]
    if (
        (set(scaffold[:n]) & set(scaffold[n:])) - {""}
        or set(train.index.str[:14]) & set(held.index.str[:14])
        or k[n:].max() >= 0.5
    ):
        raise ValueError("Split bridges a chemical family")
    return k[:n], k[n:]


def neighbors(k):
    # Split the last slot equally across all ties.
    cut = np.partition(k, -3, axis=1)[:, [-3]]
    passed = k > cut
    boundary = k == cut
    share = (3 - passed.sum(axis=1, keepdims=True)) / boundary.sum(
        axis=1, keepdims=True
    )
    return (passed + boundary * share) / 3


def fit(k, cross, y):
    """Kernel ridge, penalty 1, with an unpenalized intercept."""
    n = len(k)
    mat = np.block(
        [[k + np.eye(n), np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]]
    )
    coef = np.linalg.solve(mat, np.vstack([y, np.zeros((1, y.shape[1]))]))
    return cross @ coef[:-1] + coef[-1]


def forecasts(train, held):
    k, x = kernels(train, held)
    y = vectors(train.index)
    a = y.to_numpy()
    rna = {
        "ridge": fit(k, x, a),
        "nearest": neighbors(x) @ a,
        "constant": np.broadcast_to(a.mean(axis=0), (len(x), a.shape[1])),
    }
    return {
        method: pd.DataFrame(unit(arr), index=held.index, columns=y.columns)
        for method, arr in rna.items()
    }


def signature(df):
    # Commit the entire forecast, not just its score along a tissue axis.
    return hashlib.sha256(
        df.to_csv(float_format="%.9f", lineterminator="\n").encode()
    ).hexdigest()
