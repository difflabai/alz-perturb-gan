"""Select exact treatments and vehicle controls before reading expression data."""

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "individual_wells"))
from roster import CELLS, LINCS, REPOS, catalogue, read, subset
from tables import emit


def join(study, inst, sig, lib):
    root = REPOS[study]
    en = read(root / "extended/enrolled.csv")
    outside = en[en.group.isin(["history", "other"])]
    if not outside.key.is_unique or not outside.inchikey.is_unique:
        raise ValueError("Identity")
    ids = lib.merge(outside[["key", "inchikey"]], on="inchikey", validate="m:1")
    line = CELLS[study]

    def treatments(t):
        sel = t[t.cell_iname.eq(line) & t.pert_type.eq("trt_cp")]
        return sel.merge(ids, on="pert_id", validate="m:1")

    sel = treatments(sig)
    original = read(root / "extended/signatures.csv.gz")
    original = original[original.key.isin(outside.key)]
    if not set(original.sig_id) <= set(sel.sig_id):
        raise ValueError("Missing profile")
    k = sel[sel.sig_id.isin(original.sig_id)]
    if not k.qc_pass.eq(1).all() or len(k) != len(original):
        raise ValueError("Profile set")
    cols = ["key", "pert_id", "pert_dose", "sig_id", "nsample"]
    q = k[cols].copy()
    q["nsample"] = q.nsample.astype(int)
    for t in [q, original]:
        if not t.sig_id.is_unique:
            raise ValueError("Duplicate profile")
    pd.testing.assert_frame_equal(
        q.sort_values("sig_id").reset_index(drop=True),
        original[cols].sort_values("sig_id").reset_index(drop=True),
        check_exact=True,
        check_dtype=False,
    )
    sel["sample_id"] = sel.distil_ids.str.split("|", regex=False)
    if not sel.sample_id.str.len().eq(sel.nsample.astype(int)).all():
        raise ValueError("Wrong sample count")
    attrs = ["key", "pert_id", "project_code", "pert_dose", "sample_id"]
    pairs = treatments(inst).merge(
        sel.explode("sample_id")[attrs + ["sig_id", "qc_pass"]].rename(
            columns={"qc_pass": "profile_pass"}
        ),
        on=attrs,
        how="outer",
        indicator=True,
        validate="1:1",
    )
    if pairs._merge.eq("right_only").any() or set(pairs.key) != set(outside.key):
        raise ValueError("Missing treatment")
    pairs["accepted_profile"] = pairs.sig_id.isin(original.sig_id).astype(int)
    pairs["study"] = study
    fields = [
        "study",
        "key",
        "pert_dose",
        "pert_id",
        "project_code",
        "sig_id",
        "profile_pass",
        "accepted_profile",
        "sample_id",
        "rna_plate",
        "rna_well",
        "qc_pass",
        "failure_mode",
    ]
    w = (
        pairs[fields]
        .sort_values(["key", "pert_dose", "rna_plate", "sample_id"])
        .reset_index(drop=True)
    )
    ctrl = inst[
        inst.cell_iname.eq(line)
        & inst.pert_type.eq("ctl_vehicle")
        & inst.pert_id.eq("DMSO")
        & inst.rna_plate.isin(w.rna_plate)
    ]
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
        .sort_values(["rna_plate", "rna_well", "sample_id"])
        .copy()
    )
    c["study"] = study
    if len(w.merge(c, on=["rna_plate", "rna_well"])) or set(w.sample_id) & set(
        read(root / "quality/wells.csv.gz").sample_id
    ):
        raise ValueError("Incorrect arm")
    return w, c


def build(cache, file, check):
    lib = catalogue.library()[["pert_id", "key"]].rename(columns={"key": "inchikey"})
    inst = subset(file, ["sample_id", "rna_plate", "rna_well", "failure_mode"])
    sig = subset(LINCS / "siginfo_beta.txt", ["sig_id", "nsample", "distil_ids"])
    pairs = [join(d, inst, sig, lib) for d in REPOS]
    for target, frames in zip(
        ["wells", "solvents"], zip(*pairs, strict=True), strict=True
    ):
        z = pd.concat(frames, ignore_index=True)
        if (
            not z.sample_id.is_unique
            or z.rna_plate.isin(["", "-666"]).any()
            or not z.qc_pass.isin([0, 1]).all()
        ):
            raise ValueError("Repeated or invalid " + target)
        print(
            target,
            z.groupby("study")
            .agg({"sample_id": "size", "qc_pass": "sum", "rna_plate": "nunique"})
            .to_dict(),
        )
        emit(cache / (target + ".csv"), z, False)
        for d, root in REPOS.items():
            emit(root / "wider_plates" / (target + ".csv.gz"), z[z.study.eq(d)], check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("inst", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    build(args.cache, args.inst, args.check)
