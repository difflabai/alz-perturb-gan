"""Post hoc review of exact drug names in the PRISM treatment metadata."""

import argparse
from pathlib import Path

import pandas as pd
from extract import ROOT, STUDY, identity, source


def name_key(text):
    return " ".join(text.lower().replace("-", " ").split())


def audit(cache, dest):
    catalog = pd.read_csv(ROOT / "coverage.csv")
    if STUDY == "alz":
        panel = catalog[catalog.joint_hits_among_five_neighbors.gt(0)].copy()
    else:
        panel = catalog[catalog.group.notna()].copy()
    if STUDY == "copd":
        panel = pd.concat(
            [
                panel,
                pd.DataFrame(
                    [{"name": "amlexanox", "group": "external mouse comparator"}]
                ),
            ],
            ignore_index=True,
        )
    rows = []
    for stage in ["primary", "secondary"]:
        values, treatments, lines = source(cache, stage)
        matrix = pd.read_csv(values, index_col=0)
        meta = pd.read_csv(treatments).query("dose == 2.5").copy()
        meta["normalized"] = meta.name.fillna("").map(name_key)
        lines = pd.read_csv(lines).set_index("row_name")
        lines = lines.loc[lines.passed_str_profiling.eq(True)]
        lines = lines.loc[lines.index.intersection(matrix.index)]
        for drug in panel.itertuples():
            base = {
                "name": drug.name,
                "group": drug.group,
                "stage": stage,
                "catalog_parent": drug.point,
            }
            matches = meta[meta.normalized.eq(name_key(drug.name))]
            if matches.empty:
                rows.append({**base, "status": "no exact name at dose"})
            for sample in matches.itertuples():
                key = identity(sample.smiles)[0]
                if pd.notna(drug.point) and key is not None:
                    status = (
                        "same full parent"
                        if drug.point == key
                        else "different full parent"
                    )
                else:
                    status = "parent identity unresolved"
                if STUDY == "copd":
                    selection = lines.ccle_name.eq("A549_LUNG")
                    need = 1
                elif STUDY == "osteo":
                    selection = lines.secondary_tissue.eq("osteosarcoma")
                    need = 3
                else:
                    selection = (
                        lines.primary_tissue.notna()
                        & ~lines.primary_tissue.isin(
                            ["central_nervous_system", "peripheral_nervous_system"]
                        )
                    )
                    need = 100
                v = matrix.loc[lines.index[selection], sample.column_name].dropna()
                rows.append(
                    {
                        **base,
                        "status": status,
                        "sample": sample.column_name,
                        "prism_parent": key,
                        "prism_name": sample.name,
                        "lines_measured": len(v),
                        "log2_abundance": v.median() if len(v) >= need else None,
                    }
                )
    pd.DataFrame(rows).to_csv(dest, index=False, float_format="%.12g")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "name_records.csv")
    args = p.parse_args()
    audit(args.cache, args.out)
