"""Shared local sources. No values are predicted for missing cells or gene levels."""

import gzip
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("CACHE", ".")).resolve()
NERVE = "GSE119291-GPL25480_series_matrix.txt.gz"
BLOOD = "GSE279945_sc_counts_processed.h5ad"
MODELS = [
    "ParticleGAN",
    "ParticleGAN repeat",
    "Regression",
    "Regression without ParticleGAN",
    "Other cells",
    "CellGemma drug",
    "CellGemma measured",
    "CellGemma generated",
    "Fingerprint",
]
PANELS = {"copd": "A549", "osteo": "myeloid", "alz": "neural"}
UNITS = {
    "neural": "line",
    "other neural": "line",
    "A549": "line",
    "other lines": "line",
    "myeloid": "donor",
    "T": "donor",
}
MINIMUM = {
    "neural": 8,
    "other neural": 8,
    "A549": 1,
    "other lines": 3,
    "myeloid": 3,
    "T": 3,
}
GROUPS = list(PANELS)
LO = "free_peak_min_uM"
HI = "free_peak_max_uM"
KEYS = ["screen", "key", "level"]
LOCKS = {
    NERVE: "67b13a852b989fdf8a9f7f1f2b8460963ebe107b84ce978575971e714b4fbaf8",
    "GPL25480.meta": "4b9f0e19b6824b93edcd53d00938c7ab0bcf029b3d57fc725e2fe57beb8195a0",
    "GPL96.annot.gz": "88e0b22362bac779eb220b3b185c80faa6510a92b9358eaad159a561ab4351c4",
    "geneinfo_beta.txt": "e739d06bad42ff9285c00b778e65d8999425062a3375cc7e7cdab0e7154490b5",
}


def sha(f):
    with f.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verified(name):
    p = CACHE / name
    if sha(p) != LOCKS[name]:
        raise ValueError("source file " + name)
    return p


def read(s, **kwargs):
    return pd.read_csv(
        BASE / s,
        float_precision="round_trip",
        low_memory=False,
        keep_default_na=False,
        na_values=[""],
        **kwargs,
    )


def save(filename, frame, check):
    if frame.empty:
        raise ValueError("empty output " + filename)
    raw = frame.to_csv(index=False, float_format="%.13g", lineterminator="\n").encode()
    out = BASE / filename
    if check:
        data = out.read_bytes()
        if (gzip.decompress(data) if filename.endswith(".gz") else data) != raw:
            raise ValueError("changed " + filename)
    else:
        out.write_bytes(
            gzip.compress(raw, mtime=0) if filename.endswith(".gz") else raw
        )


def population():
    p = read("../parent_levels/current.csv")
    e = read("../extended/enrolled.csv")
    e = e[e.group.isin(["added", "original"])]
    t = p.merge(e[["name", "key", "inchikey"]], on=["name", "key"], validate="1:1")
    if len(t) != len(p) or not t.inchikey.is_unique or not t.name.is_unique:
        raise ValueError("roster")
    return t


def study():
    return read("../missing_levels/comparisons.csv").study.unique().item()


def cutoff():
    return json.loads((BASE.parent / "extended/summary.json").read_text())["threshold"]


def seal(paths, check):
    s = "".join(f"{sha(BASE / p)}  {p}\n" for p in sorted(paths))
    out = BASE / "PREDICTIONS.sha256"
    if check:
        if out.read_text() != s:
            raise ValueError("freeze")
    else:
        out.write_text(s)


def validate():
    for line in (BASE / "PREDICTIONS.sha256").read_text().splitlines():
        h, p = line.split("  ")
        if sha(BASE / p) != h:
            raise ValueError(p)
