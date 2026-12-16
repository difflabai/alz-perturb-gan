"""Extract observed CTRP responses and recheck both PRISM runs on the same cell labels."""

import argparse
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import rdBase

from aggregate import INPUTS, PRISM, output, read, read_nci, verify

sys.path.insert(0, str(Path(os.environ["LUNG"]) / "research/treatment/lincs"))
import catalogue

FILES = {
    **PRISM,
    "20237763": "9d0d1fb4faa87a63cd84965ec5e2b55a9df5680520a41b029abb679cfd4384f7",
    "20238123": "ed453e2bbaecff26cf923d8a69290f2c18fd7488d5a7d6903821980e6d49c99d",
    "archive.zip": "8f62b3b5ed70cfd367cf52ce0a99884dd0a674d1a8c301474b707648689bdee3",
}
AZA = "CHEMBL1489"


def ctrp(file, keep):
    with zipfile.ZipFile(file) as book:

        def load(tag):
            with book.open(f"v20.{tag}.txt") as f:
                return pd.read_csv(f, sep="\t", keep_default_na=False, low_memory=False)

        cpd = load("meta.per_compound")
        cell = load("meta.per_cell_line")
        ass = load("meta.per_experiment")
        with rdBase.BlockLogs():
            cpd["inchikey"] = cpd.cpd_smiles.map(catalogue.parent_key)
        # Named mixtures and combinations cannot be identified with one parent.
        cpd = cpd[~cpd.cpd_name.str.contains(":", regex=False)].copy()
        cpd = cpd.merge(keep, on="inchikey", validate="m:1")
        lines = ass[
            ["experiment_id", "master_ccl_id", "snp_fp_status"]
        ].drop_duplicates()
        if not lines.experiment_id.is_unique:
            raise ValueError("Unknown experiment identity")
        e = lines[lines.snp_fp_status.eq("SNP-matched-reference")].merge(
            cell[["master_ccl_id", "ccl_name"]], on="master_ccl_id", validate="m:1"
        )
        if (len(lines), len(e)) != (907, 770):
            raise ValueError("Reference lines")
        with book.open("v20.data.per_cpd_post_qc.txt") as f:
            table = pd.read_csv(
                f,
                sep="\t",
                usecols=[
                    "experiment_id",
                    "master_cpd_id",
                    "cpd_avg_pv",
                    "cpd_conc_umol",
                ],
            )
    if (
        len(table) != 6171005
        or table.duplicated(["experiment_id", "master_cpd_id", "cpd_conc_umol"]).any()
        or not np.isfinite(table.to_numpy()).all()
    ):
        raise ValueError("Check wells")
    drug = cpd[
        ["key", "master_cpd_id", "cpd_name", "broad_cpd_id", "inchikey", "cpd_smiles"]
    ]
    v = table[table.master_cpd_id.isin(drug.master_cpd_id)].merge(
        drug[["key", "master_cpd_id"]], on="master_cpd_id", validate="m:1"
    )
    v = v.merge(e, on="experiment_id", validate="m:1")
    if not (v.cpd_conc_umol.gt(0).all() and not v.ccl_name.eq("").any()):
        raise ValueError("Invalid data")
    v["dose"] = v.cpd_conc_umol
    v["pct"] = 100 * v.cpd_avg_pv
    by = ["key", "dose"]
    totals = v.groupby(by).agg(
        rows=("pct", "size"),
        experiments=("experiment_id", "nunique"),
        records=("master_cpd_id", lambda s: "|".join(map(str, sorted(set(s))))),
    )
    q = v.groupby(by + ["master_ccl_id", "ccl_name"]).pct.median().reset_index()
    summary = q.groupby(by).agg(
        ptc=("pct", "median"),
        ptc_under=("pct", lambda x: x.lt(80).sum()),
        n_ptc=("pct", "count"),
    )
    result = totals.join(summary)
    for line, name, field in [(35, "A549", "lung_ptc"), (1201, "THP1", "bone_ptc")]:
        sub = q[q.master_ccl_id.eq(line)]
        if set(sub.ccl_name) != {name}:
            raise ValueError("Incorrect assay cell line")
        result = result.join(sub.set_index(by).pct.rename(field))
    result = result.reset_index().assign(screen="CTRP")
    return drug, result, q


def repeated(nci, files, chosen, keep):
    identity = read(nci / "matched.csv")
    ns = identity.loc[identity.key.eq(AZA), "NSC"]
    old = read_nci(nci / "old.csv")
    selected = old[old.NSC.isin(ns)].copy()
    shared = (
        selected.groupby(["CELLNAME", "dose"])[["M_GIPRCNT", "M_PTC"]]
        .median()
        .reset_index()
        .rename(columns={"CELLNAME": "cell"})
    )
    lines = chosen[["cell", "row_name", "normalized"]]
    obs = shared.merge(lines, on="cell", validate="m:1")
    meta = read(files / "20237763")
    a = meta.loc[meta.name.eq("azacitidine")].copy()
    if len(a) != 16 or {
        catalogue.parent_key(s.strip()) for v in a.smiles for s in v.split(",")
    } != {keep.set_index("key").loc[AZA, "inchikey"]}:
        raise ValueError("Check material")
    m = pd.read_csv(
        files / "20237757",
        index_col=0,
        float_precision="round_trip",
        usecols=lambda c: c == "Unnamed: 0" or c in set(a.column_name),
    )
    m = m.loc[~m.index.str.endswith("_FAILED_STR")]
    records = []
    for entry in a.itertuples():
        x = np.exp2(m[entry.column_name]) * 100
        if not x.index.is_unique:
            raise ValueError("Duplicate cell")
        b = x.reindex(lines.row_name)
        records.append(
            {
                "screen": entry.screen_id,
                "dose": entry.dose,
                "broad_id": entry.broad_id,
                "n": x.count(),
                "median": x.median(),
                "under": x.lt(80).sum(),
                "common_n": b.count(),
                "common_median": b.median(),
                "common_under": b.lt(80).sum(),
            }
        )
        if entry.dose == 10:
            obs[entry.screen_id] = obs.row_name.map(x)
    return pd.DataFrame(records), obs[obs.dose.eq(10)].sort_values("cell")


def early(files, roster):
    from functools import cache

    @cache
    def standard(t):
        keys = {
            catalogue.parent_key(s.strip())
            for s in t.split(",")
            if s.strip() and s.strip() != "NA"
        }
        return (
            next(iter(keys))
            if len(keys) == 1
            and "" not in keys
            and all(s.strip() and s.strip() != "NA" for s in t.split(","))
            else ""
        )

    meta = pd.read_csv(files / "20237763", keep_default_na=False)
    with rdBase.BlockLogs():
        meta["inchikey"] = meta.smiles.map(standard)
    m = meta.merge(roster, on="inchikey", validate="m:1")
    grid = sorted(10.0 / 4**i for i in range(8))
    m["dose_grid"] = [
        next((d for d in grid if abs(x / d - 1) <= 0.001), None) for x in m.dose
    ]
    samples = pd.read_csv(files / "20237757", index_col=0, float_precision="round_trip")
    samples = samples[~samples.index.str.endswith("_FAILED_STR")]
    assert samples.shape == (481, 13008)
    rows = []
    for (k, level), series in m.groupby(["key", "dose_grid"]):
        selected = series.screen_id.eq("MTS010")
        if not selected.any() or selected.all():
            continue
        fields = {"key": k, "dose": level, "screen": "earlier PRISM"}
        for tag, block in [("", series[~selected]), ("repeat_", series[selected])]:
            values = np.exp2(samples[block.column_name].median(axis=1)) * 100
            fields.update(
                {
                    tag + "types": "|".join(sorted(set(block.screen_id))),
                    tag + "ids": "|".join(sorted(set(block.broad_id))),
                    tag + "n_ptc": values.count(),
                    tag + "ptc": values.median(),
                    tag + "lung_ptc": values["ACH-000681"],
                    tag + "under": values.lt(80).sum(),
                }
            )
        rows.append(fields)
    return pd.DataFrame(rows)


def run(root, files, check):
    verify(root, INPUTS)
    verify(files, FILES)
    data = {}
    for key in ("LUNG", "BONE", "NEURON"):
        p = Path(os.environ[key]) / "research/treatment"
        t = read(p / "extended/enrolled.csv")
        data[p] = t[t.group.isin(["original", "added"])][["key", "inchikey"]]
    roster = pd.concat(data.values()).drop_duplicates()
    if not (roster.inchikey.is_unique and roster.key.is_unique):
        raise ValueError("Parent")
    compounds, panels, q = ctrp(files / "archive.zip", roster)
    lines = read(
        Path(os.environ["LUNG"]) / "research/treatment/growth_panels/cells.csv"
    )
    other_runs = early(files, roster)
    raw, z = repeated(root, files, lines, roster)
    print(
        "CTRP",
        len(compounds),
        panels.key.nunique(),
        len(panels),
        panels.rows.sum(),
        flush=True,
    )
    for folder, inventory in data.items():
        out = folder / "growth_panels"
        for f, df in [
            ("ct_drugs", compounds),
            ("ctrp", panels),
            ("earlier", other_runs),
        ]:
            output(out / (f + ".csv"), df[df.key.isin(inventory.key)], check)
        if folder.parents[1] == Path(os.environ["BONE"]):
            output(out / "retest.csv", raw, check)
            output(out / "same_lines.csv", z, check)
            output(out / "aza_ctrp.csv", q[q.key.eq(AZA)], check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("nci", type=Path)
    p.add_argument("prism", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.nci, args.prism, args.check)
