"""Fixed IDs, features and deterministic public tables for the exact pair review."""

import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
LABELS = {"copd": "COPD", "osteo": "Osteoporosis", "alz": "Alzheimer’s"}
CELLS = {"copd": "A549", "osteo": "THP1", "alz": "NPC"}
LINE = CELLS[STUDY]
ROUND = ROOT.parent / "rounds/2026-12-17-matched-cells"
SEEDS = (22, 251)
PRED = [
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
]
NEW = ["Median", "Mean", "First", "Rest", "Generated", "Share positive"]
FEATURES = PRED + NEW
THRESHOLDS = ["direct", "separate"]
LEVEL = ["key", "pert_dose"]
GROUP = [*LEVEL, "line"]
LIMIT = 1.25
VALID = {"consistent", "supported by earlier structure"}


def read(file, **k):
    return pd.read_csv(
        ROOT / file,
        float_precision="round_trip",
        keep_default_na=False,
        low_memory=False,
        **k,
    )


def frame(file, **k):
    return read(file, na_values=[""], **k)


def stamp(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def emit(file, tab, check=False):
    path = HERE / file
    if isinstance(tab, str):
        b = tab.encode()
    elif isinstance(tab, pd.DataFrame):
        b = tab.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()
    else:
        b = (
            json.dumps(tab, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode()
    if path.suffix == ".gz":
        b = gzip.compress(b, mtime=0)
    if check:
        if path.read_bytes() != b:
            raise ValueError("Out of date " + str(file))
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b)


def universe():
    f = read("growth_transfer/families.csv")[["key", "name", "inchikey", "family"]]
    t = read(
        "borrow_cells/features_100.csv.gz", usecols=["key", "family", "fold", *PRED]
    )
    m = read("missing_reports/medicines.csv")[
        ["key", "name", "lab", "planned", "unresolved_list_difference"]
    ]
    merged = f.merge(t, how="left", on=["family", "key"], validate="1:1")
    u = merged[merged.key.isin(set(m.key) | set(t.key))].sort_values("key")
    if (
        len(t) != u.fold.notna().sum()
        or u.inchikey.duplicated().any()
        or len(u) != len(set(m.key) | set(t.key))
    ):
        raise ValueError("Lost parent")
    u = u.merge(m.drop(columns="name"), on="key", how="left", validate="1:1")
    u.loc[u.key.isin(m.key), "name"] = u.loc[u.key.isin(m.key), "key"].map(
        m.set_index("key").name
    )
    u["fold"] = u.fold.fillna(-2).astype(int)
    if (not u.fold.lt(0).equals(u.lab.notna())) or (
        (
            u.assign(pool=u.fold.clip(lower=-1)).groupby("family").pool.nunique() > 1
        ).any()
    ):
        raise ValueError("Split family")
    return u


def datafiles():
    return [
        "growth_transfer/families.csv",
        "borrow_cells/features_100.csv.gz",
        "missing_reports/medicines.csv",
        "active_parent/plans.csv",
        "parent_levels/current.csv",
        "available_peaks/material.csv",
        "repurpose/contrasts.csv.gz",
        "individual_wells/cutoffs.csv",
        "individual_wells/levels.csv.gz",
        "wider_plates/levels.csv.gz",
        "individual_wells/plates.csv.gz",
        "wider_plates/plates.csv.gz",
        "formulation.source.json",
        "repurpose/release.py",
        "repurpose/search.py",
    ]
