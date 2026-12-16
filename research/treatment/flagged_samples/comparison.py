"""Shared, data-only routines. Scoring does not import the ML stack."""

import gzip
import hashlib
from pathlib import Path

import pandas as pd

STUDIES = ("copd", "osteo")
KEY = ["study", "key", "pert_dose"]
STEPS = (300, 750, 1200)
FRACTIONS = (25, 50, 75, 100)
SEEDS = (22, 251)
COMP = [
    "Mean",
    "Technical",
    "Flagged",
    "Solvent",
    "Linear",
    "Ridge",
    "Trees",
    "RNA",
    "Fingerprint",
    "ChemBERTa",
    "Assays",
    "Drug context",
    "CellGemma",
    "Generated linear",
    "Generated context",
    "All kernels",
]


def read(path):
    return pd.read_csv(path, float_precision="round_trip", low_memory=False)


def output(name, t, check):
    p = Path(name)
    b = t.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    if check:
        current = (
            gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
        )
        if current != b:
            raise ValueError("Changed " + name)
    else:
        p.write_bytes(gzip.compress(b, mtime=0) if p.suffix == ".gz" else b)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(file):
    for line in Path(file).read_text().splitlines():
        h, p = line.split()
        if h != sha(p):
            raise ValueError("Unexpected change in " + p)


def weights(t):
    # Total weight = number of distinct study/drug pairs. Equal totals for each study.
    size = t.groupby(["study", "key"]).key.transform("size")
    n = t.groupby("study").key.transform("nunique")
    total = len(t[["study", "key"]].drop_duplicates())
    return total / (t.study.nunique() * n.to_numpy(float) * size.to_numpy(float))


def order(families):
    def rank(f):
        return hashlib.sha256(("plate-fit-20261216|" + f).encode()).hexdigest()

    return {f: i for i, f in enumerate(sorted(set(families), key=rank))}


def chosen(t, method):
    a = t.sort_values([method, "key", "pert_dose"], ascending=[False, True, True])
    return a.drop_duplicates("key").head(10)


def identifier(row):
    return f"{row.study}|{row.key}|{row.pert_dose:.17g}"


def membership(current, levels):
    ids = current[["study", "key", "reference", "free_peak_min_uM", "result"]]
    q = levels.merge(ids, on=["key", "study"], how="left", validate="m:1")
    if q.reference.isna().any():
        raise ValueError("Exposure")
    return q.reference.ne("total upper bound") & q.pert_dose.le(q.free_peak_min_uM)


def groupings(t):
    return {
        "all": t,
        "in range": t[t.within.eq(1)],
        "repeat": t[t.available.ge(2)],
        "in range repeated": t[t.available.ge(2) & t.within.eq(1)],
    }
