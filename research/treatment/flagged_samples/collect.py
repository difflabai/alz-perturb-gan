"""Pin extra LINCS wells for calibration and the locked plate test."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "individual_wells"))
from download import extract
from roster import CELLS, LINCS, REPOS, catalogue, check, read, subset
from tables import LEVEL, reference

QUALITY = [
    "count_mean",
    "count_cv",
    "qc_f_logp",
    "qc_iqr",
    "qc_slope",
    "dyn_range",
    "inv_level_10",
]
KEY = ["study", *LEVEL]
PLATE = [*KEY, "rna_plate"]


def choose(d, inst, lib):
    root = REPOS[d]
    parent = reference(root).merge(
        read(root / "growth_transfer/families.csv")[["key", "inchikey"]], validate="1:1"
    )
    links = lib.merge(parent, on="inchikey", validate="m:1")
    v = inst[inst.cell_iname.eq(CELLS[d])]
    t = (
        v[v.pert_type.eq("trt_cp")]
        .merge(links, on="pert_id", validate="m:1")
        .assign(study=d)
    )
    old = read(root / "quality/wells.csv.gz")
    cols = [
        "key",
        "pert_dose",
        "rna_plate",
        "sample_id",
        "rna_well",
        "qc_pass",
        "failure_mode",
    ]
    pd.testing.assert_frame_equal(
        t.loc[t.role.eq("listed"), cols].sort_values("sample_id", ignore_index=True),
        old[cols].sort_values("sample_id", ignore_index=True),
        check_exact=True,
    )
    if (
        not t.qc_pass.isin([0, 1]).all()
        or (t.qc_pass.eq(1) & t.failure_mode.ne("")).any()
    ):
        raise ValueError("Inconsistent QC")
    t["flagged"] = t.qc_pass.eq(0) & t.failure_mode.eq("count_cv")
    t["overlap"] = t.flagged & t.groupby(PLATE).qc_pass.transform("max").gt(0)
    # Include every flagged measurement, preserving the exact reason for exclusion.
    # Other development levels are needed only when there is a flagged measurement.
    mask = t.groupby(KEY).flagged.transform("any") & (t.qc_pass.eq(1) | t.flagged)
    w = t.loc[
        mask,
        [
            *KEY,
            "name",
            "role",
            "family",
            "project_code",
            "rna_plate",
            "rna_well",
            "sample_id",
            "qc_pass",
            "flagged",
            "overlap",
            *QUALITY,
        ],
    ]
    c = v[
        v.pert_type.eq("ctl_vehicle")
        & v.rna_plate.isin(w.rna_plate)
        & v.pert_id.eq("DMSO")
        & v.qc_pass.eq(1)
    ].copy()
    c["study"] = d
    return w, c[["study", "rna_plate", "rna_well", "sample_id"]]


def build(folder, source):
    lib = catalogue.library()[["pert_id", "key"]].rename(columns={"key": "inchikey"})
    inst = subset(
        source, ["sample_id", "rna_plate", "rna_well", "failure_mode", *QUALITY]
    )
    pairs = [choose(d, inst, lib) for d in REPOS]
    for name, data in zip(
        ["instances", "controls"], zip(*pairs, strict=True), strict=True
    ):
        x = pd.concat(data, ignore_index=True).sort_values("sample_id")
        if not x.sample_id.is_unique or x.rna_plate.isin(["", "-666"]).any():
            raise ValueError("Ambiguous RNA plate")
        x.to_csv(folder / (name + ".csv"), float_format="%.17g", index=False)
        print(name, x.groupby("study").size().to_dict(), flush=True)


def supplement(folder, prior, workers):
    check(LINCS / "geneinfo_beta.txt")
    g = read(LINCS / "geneinfo_beta.txt", sep="\t")
    symbols = read(REPOS["copd"] / "mechanisms/direction.csv").gene.to_list()
    g = g[g.feature_space.eq("landmark")].set_index("gene_symbol").loc[symbols]
    if len(g) != 978 or not g.gene_id.is_unique:
        raise ValueError("Mapping")
    for name, old in [("controls", "solvents"), ("instances", "wells")]:
        ids = set(read(folder / (name + ".csv")).sample_id)
        existing = set(read(prior / (old + ".csv")).sample_id)
        extra = sorted(ids - existing)
        if not extra:
            print(name, "no new samples")
            continue
        extract(folder, name, extra, symbols, g.gene_id.astype(str).to_list(), workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("--metadata", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--roster-only", action="store_true")
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    if a.metadata:
        build(a.folder, a.metadata)
    if not a.roster_only:
        supplement(a.folder, a.prior, a.workers)
