"""Recreate the test roster from metadata and load only high-dose held measurements."""

import argparse
import csv
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "shared_tests"))
import eligibility as e

STUDY = e.STUDY
SEEDS = (22, 251)
LEVELS = ["direct", "separate", "adjusted_direct", "adjusted_separate"]
SLOTS = [
    "Fingerprint",
    "Three neighbors",
    "ChemBERTa",
    "Assay networks",
    "CellGemma drug",
    "CellGemma measured",
    "CellGemma generated",
    "Other cells",
    "Linked measured",
    "Linked generated",
    "Full measured",
    "Full generated",
    *LEVELS,
]
GENERATED = [6, 9, 11, 13, 15]
MEASURED = [5, 8, 10, 12, 14]
CUT = float(
    next(
        r["cutoff"]
        for r in e.rows("individual_wells/cutoffs.csv")
        if r["view"] == "direct"
    )
)


def read(name, **kw):
    return pd.read_csv(
        HERE / name,
        low_memory=False,
        keep_default_na=False,
        na_values=[""],
        float_precision="round_trip",
        **kw,
    )


def emit(file, t, check):
    raw = t.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    path = HERE / file
    if check:
        old = path.read_bytes()
        if (gzip.decompress(old) if file.endswith(".gz") else old) != raw:
            raise ValueError(file)
    else:
        path.write_bytes(gzip.compress(raw, mtime=0) if file.endswith(".gz") else raw)


def pair(r):
    value = e.choices(r, None)[e.JOINT]
    return value[1] if value else np.nan


def panels():
    ranks, wide, old = e.inputs()
    _now, _, _, good = e.inventory(ranks, wide)
    families = read("../growth_transfer/families.csv")
    # This selects by lab quality, identity, and level availability. It does not read outcomes.
    sel = []
    for k in sorted(ranks):
        cnt = good[k]
        if cnt.get(10.0, 0) < 2:
            continue
        level = pair(cnt)
        sel.append(
            {
                "key": k,
                "name": ranks[k]["name"],
                "family": wide[k]["family"],
                "inchikey": wide[k]["inchikey"],
                "high_plates": cnt[10.0],
                "low_uM": level,
                "low_plates": cnt.get(level, 0),
            }
        )
    high = pd.DataFrame(sel)
    prior = e.index(e.rows("shared_tests/eligible.csv"))
    if set(high.key) != {k for k in ranks if prior[k][e.MAIN]}:
        raise ValueError("different high group")
    if {r.key: r.low_uM for r in high.itertuples() if r.low_plates} != {
        k: float(prior[k][e.JOINT].split("|")[-1]) for k in ranks if prior[k][e.JOINT]
    }:
        raise ValueError("different low group")
    highrows = []
    with gzip.open(ROOT / "individual_wells/levels.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if (
                r["role"] == "listed"
                and float(r["pert_dose"]) == 10
                and r["key"] in ranks
            ):
                highrows.append(
                    dict(
                        key=r["key"],
                        plates=int(r["plates"]),
                        **{v: float(r[v]) if r[v] else np.nan for v in LEVELS},
                    )
                )
    inp = high.merge(pd.DataFrame(highrows), on="key", validate="1:1")
    if len(inp) != len(high) or (inp.high_plates != inp.plates).any():
        raise ValueError("different profile")
    te = inp.drop(columns="plates").merge(
        read("../repurpose/rankings.csv").drop(columns=["name", "family", "role"]),
        on="key",
        validate="1:1",
    )
    if len(te) != len(high):
        raise ValueError("missing archived model")
    # Restrict all development levels to the expanded clean training cohort.
    archive = read(
        "../wider_plates/levels.csv.gz",
        usecols=["key", "pert_dose", "held", "plates", *LEVELS],
    )
    cal = read("../wider_plates/drugs.csv.gz", usecols=["key", "calibration"])
    selected = set(cal[cal.calibration.eq(1)].key)
    ok = archive[
        archive.key.isin(selected) & archive.held.eq(0) & archive.plates.ge(2)
    ].copy()
    first = (
        ok[ok.pert_dose.eq(10)]
        .rename(columns={"plates": "high_plates"})
        .drop(columns=["held", "pert_dose"])
    )
    lo = ok[ok.pert_dose.between(0.8, 1.25)].copy()
    lo["distance"] = np.maximum(lo.pert_dose, 1 / lo.pert_dose)
    lo = lo.sort_values(["key", "distance", "pert_dose"]).drop_duplicates("key")
    lo = lo[["key", "plates", "pert_dose", "direct"]].rename(
        columns={"plates": "low_plates", "direct": "target", "pert_dose": "low_uM"}
    )
    tr = first.merge(lo, on="key", validate="1:1").merge(
        read("../repurpose/development.csv"), on="key", validate="1:1"
    )
    tr = tr.merge(
        families[["key", "name", "family", "inchikey", "role"]],
        on="key",
        validate="1:1",
    ).sort_values("key", ignore_index=True)
    if len(tr) != len(set(first.key) & set(lo.key)) or set(tr.role) != {"development"}:
        raise ValueError("development cohort")
    if tr.groupby("family").fold.nunique().max() != 1 or set(tr.fold) != set(range(5)):
        raise ValueError("training folds")
    if (
        tr.target.isna().any()
        or "target" in te
        or set(tr.family) & set(te.family)
        or set(tr.inchikey) & set(te.inchikey)
    ):
        raise ValueError("outcomes or shared families")
    if te[SLOTS[:14]].isna().any().any() or tr[SLOTS[:14]].isna().any().any():
        raise ValueError("missing measurements")
    if list(te.key) != sorted(te.key) or len(set(te.key)) != len(te):
        raise ValueError("order")
    return tr, te, list(old)


def summary(check):
    tr, te, methods = panels()
    spec = {
        "study": STUDY,
        "training": len(tr),
        "families": tr.family.nunique(),
        "folds": tr.groupby("fold").size().tolist(),
        "test": len(te),
        "measured": int(te.low_plates.gt(0).sum()),
        "test_families": int(te[te.low_plates.gt(0)].family.nunique()),
        "methods": len(methods),
        "threshold": CUT,
        "plan": e.digest(HERE / "PLAN.md"),
    }
    e.public(HERE / "sample.json", spec, check)
    emit(
        "train.csv",
        tr[
            [
                "key",
                "name",
                "inchikey",
                "family",
                "fold",
                "high_plates",
                "low_uM",
                "low_plates",
                *SLOTS,
                "target",
            ]
        ],
        check,
    )
    emit("inputs.csv", te, check)
    print(STUDY, spec["folds"], spec["measured"], "of", len(te))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    summary(not p.parse_args().write)
