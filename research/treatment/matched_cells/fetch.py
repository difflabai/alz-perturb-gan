"""Build the shared roster directly from public LINCS data, optionally fetch RNA."""

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

from fixed import LIMIT, ROOT

sys.path.insert(0, str(ROOT / "individual_wells"))
from download import extract
from roster import LINCS, REPOS, catalogue, check, read

ROSTER = "2c332cf974ff437f9f16e864db83cc51cd3e7b60f18979d29263db21e1d0df36"


def roster(cache, pin, workers):
    exactset = set()
    for root in REPOS.values():
        fam = read(root / "growth_transfer/families.csv")
        m = read(root / "missing_reports/medicines.csv")
        t = read(root / "borrow_cells/features_100.csv.gz")
        q = fam[fam.key.isin(set(m.key) | set(t.key))]
        exactset.update(q.inchikey)
    lookup = catalogue.library()
    lookup = lookup[lookup.key.isin(exactset)][["pert_id", "key"]].rename(
        columns={"key": "inchikey"}
    )
    if set(lookup.inchikey) != exactset:
        raise ValueError("Parent library")
    check(pin)
    cache.mkdir(parents=True, exist_ok=True)
    cols = [
        "pert_id",
        "cell_iname",
        "pert_time",
        "pert_time_unit",
        "pert_dose",
        "pert_dose_unit",
        "pert_type",
        "qc_pass",
        "project_code",
        "rna_plate",
        "rna_well",
        "sample_id",
    ]
    pieces = []
    for x in pd.read_csv(
        pin, dtype=str, keep_default_na=False, sep="\t", chunksize=150000, usecols=cols
    ):
        dose = pd.to_numeric(x.pert_dose, errors="coerce")
        t = x[
            x.pert_type.eq("trt_cp")
            & x.pert_dose_unit.eq("uM")
            & pd.to_numeric(x.pert_time, errors="coerce").eq(24)
            & x.pert_time_unit.eq("h")
            & x.qc_pass.eq("1")
            & dose.gt(0)
            & dose.le(LIMIT)
        ]
        t = t.drop(
            columns=[
                "pert_type",
                "pert_dose_unit",
                "pert_time",
                "pert_time_unit",
                "qc_pass",
            ]
        ).copy()
        t["pert_dose"] = dose.loc[t.index]
        pieces.append(t)
    a = (
        pd.concat(pieces, ignore_index=True)
        .merge(lookup, on="pert_id", validate="m:1")
        .sort_values("sample_id")
    )
    wanted = a.sample_id.to_list()
    if (
        not a.sample_id.is_unique
        or hashlib.sha256("\n".join(wanted).encode()).hexdigest() != ROSTER
    ):
        raise ValueError("identifier")
    a.to_csv(cache / "keyed.csv.gz", index=False)
    print(len(a), a.cell_iname.nunique(), a.pert_id.nunique(), flush=True)
    if not workers:
        return
    check(LINCS / "geneinfo_beta.txt")
    g = read(LINCS / "geneinfo_beta.txt", sep="\t")
    symbols = read(REPOS["copd"] / "mechanisms/direction.csv").gene.to_list()
    g = g[g.feature_space.eq("landmark")].set_index("gene_symbol").loc[symbols]
    if len(g) != 978 or not g.gene_id.is_unique:
        raise ValueError("Landmark genes")
    extract(
        cache, "instances", wanted, symbols, g.gene_id.astype(str).to_list(), workers
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("pin", type=Path)
    p.add_argument("--workers", type=int, default=0, help="Download data if positive")
    roster(**vars(p.parse_args()))
