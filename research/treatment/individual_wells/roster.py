"""Construct the individual and calibration rosters using public metadata only."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import pandas as pd

REPOS = {
    d: Path(os.environ[e]) / "research/treatment"
    for d, e in zip(("copd", "osteo", "alz"), ("LUNG", "BONE", "NEURON"), strict=True)
}
sys.path.insert(0, str(REPOS["copd"] / "lincs"))
import catalogue

CELLS = {"copd": "A549", "osteo": "THP1", "alz": "NPC"}
LINCS = Path(os.environ["LINCS"])
PINS = {
    "instinfo_beta.txt": "2676189e8ea4a4cfdafc6c7e1b9f1776f4459ebfe4f79f6a736c3f3a732d3249",
    "siginfo_beta.txt": catalogue.PINS["siginfo_beta.txt"],
    "geneinfo_beta.txt": "e739d06bad42ff9285c00b778e65d8999425062a3375cc7e7cdab0e7154490b5",
}
COMMON = [
    "pert_id",
    "cell_iname",
    "pert_time",
    "pert_time_unit",
    "pert_dose",
    "pert_dose_unit",
    "pert_type",
    "qc_pass",
    "project_code",
]


def read(path, **kwargs):
    return pd.read_csv(
        path,
        float_precision="round_trip",
        low_memory=False,
        keep_default_na=False,
        **kwargs,
    )


def check(file):
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != PINS[file.name]:
            raise ValueError(file)


def subset(file, fields):
    check(file)
    parts = []
    for p in pd.read_csv(
        file,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        chunksize=100000,
        usecols=COMMON + fields,
    ):
        use = (
            p.cell_iname.isin(CELLS.values())
            & p.pert_time_unit.eq("h")
            & pd.to_numeric(p.pert_time, errors="coerce").eq(24)
        )
        dose = pd.to_numeric(p.pert_dose, errors="coerce")
        compound = (
            p.pert_type.eq("trt_cp")
            & p.pert_dose_unit.eq("uM")
            & dose.gt(0)
            & dose.le(10)
        )
        solvent = p.pert_type.eq("ctl_vehicle") & p.pert_id.eq("DMSO")
        t = p[use & (compound | solvent)].copy()
        t["pert_dose"] = dose[t.index]
        t["qc_pass"] = pd.to_numeric(t.qc_pass, errors="raise")
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def roster(study, inst, sig, lib):
    root = REPOS[study]
    line = CELLS[study]
    listed = read(root / "quality/wells.csv.gz")
    listed["role"] = "listed"
    parents = read(root / "growth_transfer/families.csv")
    dev = set(parents[parents.role.eq("development")].key)
    cohort = read(root / "repurpose/universe.csv")
    tr = cohort[cohort.key.isin(dev) & cohort.role.eq("fit")]
    if set(listed.key) & set(tr.key):
        raise ValueError("Overlap in drug")
    links = lib.merge(tr[["key", "inchikey"]], on="inchikey", validate="m:1")

    def select(frame):
        return frame[
            frame.cell_iname.eq(line)
            & frame.pert_type.eq("trt_cp")
            & frame.pert_dose.eq(10)
        ].merge(links, on="pert_id", validate="m:1")

    sel = select(sig)
    sel["sample_id"] = sel.distil_ids.str.split("|", regex=False)
    if not sel.sample_id.str.len().eq(sel.nsample.astype(int)).all():
        raise ValueError("Changed membership")
    attrs = ["key", "pert_id", "project_code", "pert_dose", "sample_id"]
    t = select(inst).merge(
        sel.explode("sample_id")[attrs + ["sig_id", "qc_pass"]].rename(
            columns={"qc_pass": "profile_pass"}
        ),
        on=attrs,
        how="outer",
        indicator=True,
        validate="1:1",
    )
    if set(tr.key) != set(t.key) or t._merge.eq("right_only").any():
        raise ValueError("Missing calibrator")
    t["role"] = "development"
    t = t[listed.columns].sort_values(["key", "sig_id", "sample_id"])
    w = pd.concat([listed, t], ignore_index=True)
    if not w.sample_id.is_unique or not w.qc_pass.isin([0, 1]).all():
        raise ValueError("Duplicate wells")
    ctrl = inst[
        inst.cell_iname.eq(line)
        & inst.pert_type.eq("ctl_vehicle")
        & inst.pert_id.eq("DMSO")
        & inst.rna_plate.isin(w.rna_plate)
    ]
    if not ctrl.sample_id.is_unique:
        raise ValueError("DMSO identity")
    w["study"] = study
    c = (
        ctrl[
            [
                "project_code",
                "rna_plate",
                "rna_well",
                "sample_id",
                "qc_pass",
                "failure_mode",
            ]
        ]
        .copy()
        .sort_values(["rna_plate", "rna_well", "sample_id"])
    )
    c["study"] = study
    return w, c


def create(folder, file):
    lib = catalogue.library()[["pert_id", "key"]].rename(columns={"key": "inchikey"})
    inst = subset(file, ["sample_id", "rna_plate", "rna_well", "failure_mode"])
    sig = subset(LINCS / "siginfo_beta.txt", ["sig_id", "nsample", "distil_ids"])
    pairs = [roster(d, inst, sig, lib) for d in REPOS]
    for label, frames in zip(
        ["wells", "solvents"], zip(*pairs, strict=True), strict=True
    ):
        data = pd.concat(frames, ignore_index=True)
        if not data.sample_id.is_unique or data.rna_plate.isin(["", "-666"]).any():
            raise ValueError(label)
        print(
            label,
            data.groupby("study")
            .agg({"sample_id": "size", "qc_pass": "sum", "rna_plate": "nunique"})
            .to_dict(),
        )
        data.to_csv(folder / (label + ".csv"), float_format="%.17g", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("instinfo", type=Path)
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    create(args.folder, args.instinfo)
