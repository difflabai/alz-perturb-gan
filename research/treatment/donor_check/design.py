"""Review identities, experimental units and frozen ranks using metadata only."""

import argparse
import csv
import gzip
import io

import numpy as np
import pandas as pd

from donor_io import (
    BLOOD,
    CACHE,
    HI,
    KEYS,
    LO,
    MODELS,
    NERVE,
    PANELS,
    population,
    read,
    save,
    seal,
    study,
    verified,
)

OBS = [
    "sm_name",
    "SMILES",
    "sm_lincs_id",
    "dose_uM",
    "timepoint_hr",
    "cell_type",
    "cell_type_orig",
    "donor_id",
    "well",
    "plate_name",
    "control",
    "library_id",
]
SCREENS = {"A549": "GSE119291", "neural": "GSE119291", "myeloid": "OP3"}


def gpl(name):
    p = verified(name)
    raw = gzip.decompress(p.read_bytes()) if name.endswith("gz") else p.read_bytes()
    text = (
        raw.decode("latin-1")
        .split("!platform_table_begin")[1]
        .split("!platform_table_end")[0]
    )
    return pd.read_csv(
        io.StringIO(text.strip()),
        sep="\t",
        dtype=str,
        keep_default_na=False,
        quoting=csv.QUOTE_NONE,
    )


def probes():
    lm = gpl("GPL25480.meta").query("FLAG=='LM'")
    ann = gpl("GPL96.annot.gz")
    genes = pd.read_csv(verified("geneinfo_beta.txt"), sep="\t", dtype=str).query(
        "feature_space=='landmark'"
    )
    g = genes.set_index("gene_id").gene_symbol.to_dict()
    table = lm[["ID"]].merge(
        ann[["ID", "Gene ID"]], on="ID", how="left", validate="1:1"
    )
    ids = table["Gene ID"].str.split("///")
    labels = ids.map(lambda v: sorted(set(v) & set(g)))
    table["gene"] = [g[t[0]] if len(t) == 1 else "" for t in labels]
    table["strict"] = ids.str.len().eq(1) & table.gene.ne("")
    if (len(table), table.gene.ne("").sum(), table.strict.sum()) != (
        978,
        977,
        957,
    ) or not table.gene.is_unique:
        raise ValueError("probe mapping")
    if set(genes.gene_symbol) != set(read("../repurpose/contrasts.csv.gz").gene):
        raise ValueError("landmark release")
    return table


def nerve_meta():
    tags = {}
    labels = []
    with gzip.open(verified(NERVE), "rt", newline="") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if not row:
                continue
            if row[0] == "!series_matrix_table_begin":
                break
            if row[0] == "!Sample_characteristics_ch1":
                labels.append(row[1:])
            if row[0] == "!Sample_geo_accession":
                tags["id"] = row[1:]
            if row[0] == "!Sample_source_name_ch1":
                tags["group"] = row[1:]
    # Vehicle metadata omits dosage. Never assign labels by row number.
    cols = [
        dict(x.split(": ", 1) for x in v if ": " in x)
        for v in zip(*labels, strict=True)
    ]
    n = pd.concat([pd.DataFrame(tags), pd.DataFrame(cols)], axis=1)
    n = n.rename(
        columns={
            "plate id": "plate",
            "cell id": "unit",
            "well id": "well",
            "perturbagen": "drug",
            "perturbation type": "kind",
        }
    )
    n["level"] = n.dosage.str.removesuffix("_uM").astype(float)
    n["panel"] = n.group.map(
        {
            "hiPSC_SZ": "other neural",
            "hiPSC_control": "neural",
            "cancerCells": "other lines",
        }
    )
    n.loc[n.unit == "A549", "panel"] = "A549"
    if (
        len(n) != 5674
        or not n.id.is_unique
        or n.groupby("batch").unit.nunique().max() != 1
        or n.panel.isna().any()
    ):
        raise ValueError("batch")
    if (
        set(n[n.kind == "test"].duration) != {"6_hours"}
        or not n[n.kind == "vehicle"].drug.eq("DMSO").all()
    ):
        raise ValueError("exposure")
    if (
        n.duplicated(["plate", "well"]).any()
        or n[n.kind == "vehicle"].groupby("batch").size().min() < 8
    ):
        raise ValueError("vehicle")
    return n[["id", "unit", "panel", "plate", "batch", "well", "drug", "kind", "level"]]


def op_frame(file):
    import h5py

    def labels(a):
        if isinstance(a, h5py.Group):
            v = a["categories"][:]
            cats = [s.decode() if isinstance(s, bytes) else s for s in v]
            return pd.Categorical.from_codes(a["codes"][:], categories=cats)
        return a.asstr()[:] if a.dtype.kind == "O" else a[:]

    with h5py.File(file, "r") as f:
        return pd.DataFrame({c: labels(f["obs"][c]) for c in OBS})


def op_input():
    return CACHE / BLOOD if (CACHE / BLOOD).is_file() else CACHE / ("ranges_" + BLOOD)


def blood_meta(o):
    if (
        len(o) != 298087
        or o.isna().any().any()
        or not o.timepoint_hr.eq(24).all()
        or o.donor_id.nunique() != 3
    ):
        raise ValueError("OP3 design")
    for k, v in [
        ("library_id", "donor_id"),
        ("library_id", "plate_name"),
        ("SMILES", "sm_name"),
        ("sm_name", "dose_uM"),
    ]:
        if o.groupby(k, observed=True)[v].nunique().max() != 1:
            raise ValueError(k)
    key = [
        "donor_id",
        "plate_name",
        "library_id",
        "well",
        "sm_name",
        "SMILES",
        "sm_lincs_id",
        "control",
        "dose_uM",
    ]
    x = o.assign(
        myeloid=o.cell_type.eq("Myeloid cells"),
        original=o.cell_type_orig.eq("Myeloid cells"),
        Tcell=o.cell_type.eq("T cells"),
    )
    w = (
        x.groupby(key, observed=True)
        .agg(
            total=("well", "size"),
            myeloid=("myeloid", "sum"),
            original=("original", "sum"),
            Tcell=("Tcell", "sum"),
        )
        .reset_index()
    )
    w = w.rename(
        columns={
            "donor_id": "unit",
            "plate_name": "plate",
            "library_id": "batch",
            "sm_name": "drug",
            "dose_uM": "level",
        }
    )
    w["id"] = w.plate.astype(str) + "_" + w.well.astype(str)
    w["kind"] = np.select(
        [w.drug.eq("Dimethyl Sulfoxide"), w.control], ["vehicle", "poscon"], "test"
    )
    if (
        not w.id.is_unique
        or len(w) != 567
        or w[w.kind == "vehicle"].batch.nunique() != 48
        or not w[w.kind == "vehicle"].batch.is_unique
    ):
        raise ValueError("paired vehicle")
    return w.sort_values("id", ignore_index=True)


def structures(w):
    from rdkit import Chem, rdBase

    if rdBase.rdkitVersion != "2025.09.6":
        raise ValueError("RDKit")
    v = w[w.kind != "vehicle"][
        ["drug", "level", "kind", "SMILES", "sm_lincs_id"]
    ].drop_duplicates()
    if v.SMILES.str.contains(r"\.").any():
        raise ValueError("review fragments separately")
    with rdBase.BlockLogs():
        v["inchikey"] = [Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in v.SMILES]
    if v.inchikey.eq("").any() or not v.drug.is_unique:
        raise ValueError("OP3 chemistry")
    return v


def crosswalk(n, w):
    p = population()
    p = p[["name", "key", "gap", "inchikey", "result", LO, HI]].copy()
    b = structures(w).merge(p, on="inchikey", how="left", validate="m:1")
    b["match"] = np.where(b.key.notna(), "full structure", "unmatched")
    b["screen"] = "OP3"
    a = n[n.kind == "test"][["drug", "level", "kind"]].drop_duplicates().copy()
    a["screen"] = "GSE119291"
    a["name"] = a.drug.str.lower().str.replace(
        r" (?:hydrochloride|sodium)$", "", regex=True
    )
    a = a.merge(p, on="name", how="left", validate="m:1")
    a["match"] = np.where(
        a.key.isna(),
        "unmatched",
        np.where(a.name.eq(a.drug.str.lower()), "name", "name without salt"),
    )
    a.loc[a.key.isna(), "name"] = None
    v = pd.concat([a, b], ignore_index=True)
    v["reason"] = np.select(
        [v.key.isna(), v.gap.eq("material"), ~v.level.gt(0)],
        ["outside search", "material", "invalid level"],
        default="linked",
    )
    v.loc[(v.screen == "GSE119291") & v.key.notna(), "inchikey"] = None
    selected = v[v.reason == "linked"]
    if selected.duplicated(KEYS).any():
        raise ValueError("collision")
    return v.sort_values(["screen", "drug", "level"], ignore_index=True)


def paired(w):
    rows = []
    for source, col, minimum in [
        ("myeloid", "myeloid", 20),
        ("myeloid50", "myeloid", 50),
        ("earlier labels", "original", 20),
        ("T", "Tcell", 20),
    ]:
        v = w.copy()
        v["cells"] = v[col].to_numpy()
        controls = v[v.kind == "vehicle"].set_index("batch")
        v["vehicle"] = v.batch.map(controls.id)
        v["control_cells"] = v.batch.map(controls.cells).astype(int)
        v["control_total"] = v.batch.map(controls.total).astype(int)
        v["panel"] = source
        v["eligible"] = (v.cells >= minimum) & (v.control_cells >= minimum)
        rows.append(
            v[
                [
                    "id",
                    "panel",
                    "unit",
                    "plate",
                    "batch",
                    "kind",
                    "drug",
                    "level",
                    "cells",
                    "total",
                    "vehicle",
                    "control_cells",
                    "control_total",
                    "eligible",
                ]
            ]
        )
    return pd.concat(rows, ignore_index=True)


def scores(links):
    f = read("../repurpose/rankings.csv")
    f = f[f.role == "listed"]
    active = links[links.reason == "linked"][
        KEYS + ["name", "drug", "match", "kind", "result", LO, HI]
    ]
    t = active.merge(
        f[["name", "key", "family", *MODELS]],
        on=["name", "key"],
        how="left",
        validate="m:1",
    )
    if t[MODELS].isna().any(axis=1).ne(t.family.isna()).any():
        raise ValueError("incomplete models")
    t["primary"] = t.screen.eq(SCREENS[PANELS[study()]])
    return t.sort_values(KEYS, ignore_index=True)


def make(check=True, staged=False):
    n = nerve_meta()
    o = pd.read_parquet(CACHE / "opobs.pq") if staged else op_frame(op_input())
    b = blood_meta(o)
    links = crosswalk(n, b)
    planned = scores(links)
    files = {
        "probes.csv": probes(),
        "neural_wells.csv.gz": n,
        "blood_wells.csv.gz": b,
        "paired_controls.csv.gz": paired(b),
        "screened.csv.gz": links,
        "planned.csv": planned,
    }
    for name, t in files.items():
        save(name, t, check)
    prior = [
        "repurpose/rankings.csv",
        "repurpose/contrasts.csv.gz",
        "extended/enrolled.csv",
        "extended/summary.json",
        "parent_levels/current.csv",
        "missing_levels/comparisons.csv",
        "source_check/checked.csv",
    ]
    seal(
        [
            *files,
            "donor_io.py",
            "design.py",
            "PLAN.md",
            "DETAILS.md",
            *["../" + p for p in prior],
        ],
        check,
    )
    print(
        study(),
        planned.groupby("screen").key.nunique().to_dict(),
        planned.groupby("screen").size().to_dict(),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--metadata-only", action="store_true")
    args = ap.parse_args()
    make(not args.write, args.metadata_only)
