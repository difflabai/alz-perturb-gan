"""Assemble a non-24-hour panel using prior compound identity decisions."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "individual_wells"))
from roster import CELLS, COMMON, REPOS, check, read
from tables import emit

VALID = {"consistent", "supported by earlier structure"}
FIELDS = ["sample_id", "rna_plate", "rna_well", "failure_mode"]
META = [
    "cell_iname",
    "pert_time",
    "project_code",
    "rna_plate",
    "rna_well",
    "sample_id",
    "qc_pass",
]


def subset(source):
    check(source)
    parts = []
    for p in pd.read_csv(
        source,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        chunksize=200000,
        usecols=COMMON + FIELDS,
    ):
        time = pd.to_numeric(p.pert_time, errors="coerce")
        dose = pd.to_numeric(p.pert_dose, errors="coerce")
        relevant = (
            p.cell_iname.isin(CELLS.values())
            & p.pert_time_unit.eq("h")
            & time.gt(0)
            & time.ne(24)
        )
        drug = (
            p.pert_type.eq("trt_cp")
            & p.pert_dose_unit.eq("uM")
            & dose.gt(0)
            & dose.le(10)
        )
        control = p.pert_type.eq("ctl_vehicle") & p.pert_id.eq("DMSO")
        t = p[relevant & (drug | control)].copy()
        t["pert_time"] = time[t.index].astype(int)
        if not time[t.index].eq(t.pert_time).all():
            raise ValueError("decimal hours")
        t["pert_dose"] = dose[t.index].astype(float)
        t["qc_pass"] = pd.to_numeric(t.qc_pass, errors="raise").astype(int)
        parts.append(t)
    f = pd.concat(parts, ignore_index=True)
    if not f.sample_id.is_unique or not f.qc_pass.isin([0, 1]).all():
        raise ValueError("sample ids or QC")
    return f


def roster(d, p, f):
    compounds = read(p / "extended/enrolled.csv")
    current = read(p / "parent_levels/current.csv")
    wider = read(p / "wider_plates/drugs.csv.gz")
    links = pd.concat(
        [
            read(p / "wider_plates/materials.csv.gz"),
            read(p / "available_peaks/material.csv"),
        ]
    )
    if set(links.key) != set(compounds.key) or not links.pert_id.is_unique:
        raise ValueError("identity")
    use = f[(f.cell_iname == CELLS[d]) & f.pert_type.eq("trt_cp")]
    matches = use.merge(
        links[["key", "name", "pert_id", "decision"]], on="pert_id", validate="m:1"
    ).merge(compounds[["key", "group", "inchikey"]], on="key", validate="m:1")
    matches["panel"] = np.select(
        [
            matches.key.isin(current.key),
            matches.key.isin(wider.loc[wider.calibration.eq(1), "key"]),
            matches.group.eq("history"),
        ],
        ["listed", "development", "history"],
        default="other",
    )
    valid = matches.decision.isin(VALID) & ~matches.key.isin(
        current.loc[current.gap.eq("material"), "key"]
    )
    matches["state"] = np.select(
        [~valid, ~matches.qc_pass.eq(1)],
        ["check form", "failed QC"],
        default="included",
    )
    listed = matches[matches.panel.eq("listed")]
    if not set(listed.key) <= set(current.key):
        raise ValueError("missing current drug")
    counts = (
        matches.groupby(["panel", "pert_time", "state"])
        .agg(
            detections=("sample_id", "size"),
            plates=("rna_plate", "nunique"),
            drugs=("key", "nunique"),
        )
        .reset_index()
    )
    output = [
        "key",
        "name",
        "inchikey",
        "panel",
        "group",
        "pert_id",
        "decision",
        "pert_dose",
        *META,
    ]
    w = (
        matches[matches.state.eq("included")][output]
        .sort_values(["pert_time", "key", "pert_dose", "sample_id"])
        .copy()
    )
    c = (
        f[
            f.cell_iname.eq(CELLS[d])
            & f.pert_type.eq("ctl_vehicle")
            & f.qc_pass.eq(1)
            & f.rna_plate.isin(w.rna_plate)
        ][META]
        .sort_values(["pert_time", "rna_plate", "rna_well", "sample_id"])
        .copy()
    )
    wells = ["rna_plate", "rna_well"]
    if w.groupby(wells)[["key", "pert_dose"]].nunique().gt(1).any().any() or len(
        w.merge(c, on=wells)
    ):
        raise ValueError("wells mixed")
    if pd.concat([w, c]).groupby("rna_plate").pert_time.nunique().max() != 1:
        raise ValueError("time mismatch")
    if w.rna_plate.isin(["", "-666"]).any() or c.rna_plate.isin(["", "-666"]).any():
        raise ValueError("missing plate id")
    return w, c, counts


def prepare(source, folder, verify):
    folder.mkdir(parents=True, exist_ok=True)
    records = subset(source)
    combined = []
    for d, p in REPOS.items():
        items = roster(d, p, records)
        print(
            d,
            len(items[0]),
            len(items[1]),
            items[0].key.nunique(),
            items[0].rna_plate.nunique(),
            flush=True,
        )
        for name, table in zip(
            ["wells.csv.gz", "solvents.csv.gz", "coverage.csv"], items
        ):
            emit(p / "other_times" / name, table, verify)
        combined.append(items[:2])
    for name, batch in zip(["wells.csv", "solvents.csv"], zip(*combined)):
        full = pd.concat(batch, ignore_index=True)
        if not full.sample_id.is_unique:
            raise ValueError("samples reused")
        full.sort_values("sample_id").to_csv(
            folder / name, index=False, float_format="%.17g"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    prepare(args.file, args.cache, not args.write)
