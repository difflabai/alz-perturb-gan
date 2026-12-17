"""Shared keys for the fixed-budget laboratory transfer check."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "repurpose"
CONFIG = json.loads((OLD / "freeze.json").read_text())
STUDY = CONFIG["study"]
DIM = {"copd": (472, 440), "osteo": (205, 186), "alz": (165, 172)}
HI = "10 µM"
PAIR = "10 and near 1 µM"
LOW = "Near 1 µM"
BLOOD = "Two in range"
ALL = "Original"
EXTRA = "With THP-1"
BASE = "Without THP-1"
PRES = "Availability only"
SHUF = "Scrambled THP-1"
K = 10
MAIN = "ParticleGAN"
MODES = ["with", "without"]
SAVED = "Earlier • "
DIRECT = "THP-1 direct"
GEN = "THP-1 generated"
SEEDS = (22, 251)
sizes = (25, 50, 75, 100)
models = [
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
    "Joint transfer",
    "Full measured",
    "Full generated",
    "THP-1 measured",
    "THP-1 reconstruction",
    "THP-1 transfer",
]
sensitive = [6, 8, 12, 14]
measured = [5, 7, 11, 13]


def modelname(method, mode, seed):
    return f"{method} • {mode} • {seed}"


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(data, name, check=False):
    path = HERE / name
    if isinstance(data, pd.DataFrame):
        raw = data.to_csv(index=False, float_format="%.17g").encode()
    else:
        raw = (
            json.dumps(
                data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
            )
            + "\n"
        ).encode()
    if check:
        old = path.read_bytes()
        if name.endswith(".gz"):
            old = gzip.decompress(old)
        if old != raw:
            raise ValueError("Changed " + name)
    else:
        path.write_bytes(gzip.compress(raw, mtime=0) if name.endswith(".gz") else raw)


def roster():
    u = read(OLD / "universe.csv")
    f = read(ROOT / "growth_transfer/families.csv").set_index("key")
    if (
        not f.index.is_unique
        or not u.key.is_unique
        or not u.key.is_monotonic_increasing
    ):
        raise ValueError("Invalid keys")
    f = f.loc[u.key].reset_index()
    np.testing.assert_array_equal(f.inchikey, u.inchikey)
    x = read(OLD / "inputs.csv")
    if not x.key.equals(u.key) or not x.development.notna().equals(u.role.eq("fit")):
        raise ValueError("Unexpected outcomes")
    take = u.role.eq("listed")
    train = u.role.eq("fit") & f.role.eq("development")
    if (
        (train.sum(), take.sum()) != DIM[STUDY]
        or not f.role.eq("listed").equals(take)
        or set(f.family[train]) & set(f.family[take])
    ):
        raise ValueError("Wrong split")
    z = u.loc[train | take, ["key", "inchikey", "name", "role"]].copy()
    z["family"] = f.family
    z["outcome"] = x.development
    families = sorted(
        f.family[train].unique(),
        key=lambda t: hashlib.sha256(
            ("2026-12-17-extra-lab|" + t).encode()
        ).hexdigest(),
    )
    chunks = np.array_split(families, 5)
    info = {
        family: (i, k, len(fs))
        for i, fs in enumerate(chunks)
        for k, family in enumerate(fs)
    }
    z[["fold", "order", "n"]] = [info.get(t, (-1, -1, -1)) for t in z.family]
    z["index"] = z.index
    if (z.fold.lt(0) != z.outcome.isna()).any() or not z.inchikey.is_unique:
        raise ValueError("Incorrect groups")
    return z.reset_index(drop=True)


def panel(percent):
    if percent not in sizes:
        raise ValueError("Unknown size")
    t = roster()
    return t[(t.fold < 0) | (100 * t.order < percent * t.n)].reset_index(drop=True)


def pools():
    a = read(ROOT / "shared_tests/eligible.csv")
    u = roster()
    t = u[u.fold.lt(0)]
    if not a.key.reset_index(drop=True).equals(
        t.key.reset_index(drop=True)
    ) or not np.array_equal(a.family, t.family):
        raise ValueError("Old eligibility changed")
    return {
        ALL: set(a.key),
        HI: set(a.key[a[HI].notna()]),
        PAIR: set(a.key[a[PAIR].notna()]),
        LOW: set(a.key[a[PAIR].notna()]),
        BLOOD: set(a.key[a[BLOOD].notna()]),
    }


def available():
    return set(read(HERE / "profiles.csv").query("used > 0").key)
