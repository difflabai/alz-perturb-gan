"""Common settings for the A549 image count study."""

import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
DATA = Path(os.environ.get("IM", "."))
SERIES = "2016_04_01_a549_48hr_batch1"
MAPS = DATA / "metadata/platemaps" / SERIES
IMAGE = DATA / "profiles/cell_count" / SERIES
SPECIAL = ["BRD-K50691590-001-02-2", "BRD-K60230970-001-10-0"]
DOSE = 10 / 3.0 ** np.arange(6)
SEEDS = (22, 251)
MODEL = "ParticleGAN"
SHIFT = "ParticleGAN around examples"
SWAP = "Measured substitute"
MODS = [
    "PRISM panel",
    "PRISM A549",
    "PRISM fraction low",
    "PRISM model",
    "PC3 strength",
    "MCF7 strength",
    "RNA agreement",
    "RNA model",
    "Three neighbors",
    "Fingerprint",
    "ChemBERTa",
    "Assay networks",
    "CellGemma drug",
    "CellGemma measured",
    "CellGemma generated",
    "Combined",
]
K = 10
KEY = ["key", "name", "family", "layout", "role", "fold", "order"]


def hashkey(key):
    return hashlib.sha256(("image17|" + key).encode()).hexdigest()


def read(path, **kw):
    return pd.read_csv(
        path,
        low_memory=False,
        float_precision="round_trip",
        keep_default_na=False,
        na_values=[""],
        **kw,
    )


def save(name, table, check):
    path = HERE / name
    raw = table.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()
    if check:
        old = path.read_bytes()
        if path.suffix == ".gz":
            old = gzip.decompress(old)
        if old != raw:
            raise ValueError("Changed result " + name)
    else:
        path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_panel():
    p = read(HERE / "materials.csv")
    ref = p[p.decision.eq("include")].sort_values("key").reset_index(drop=True)
    if (
        not ref.key.is_unique
        or not ref.inchikey.is_unique
        or ref.role.value_counts().to_dict()
        != {"development": 384, "listed": 310, "no features": 63}
    ):
        raise ValueError("Different image panel")
    fit = ref[ref.role.eq("development")]
    hidden = ref[~ref.role.eq("development")]
    if (
        len(set(fit.family) & set(hidden.family))
        or fit.family.nunique() != 372
        or fit.groupby("family").fold.nunique().max() != 1
    ):
        raise ValueError("Chemical family leak")
    return ref
