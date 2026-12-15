"""Check historical releases and added sci-Plex matches without pooling data."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from register import HERE, ROOT, TARGET, highest, output, read, write

FILES = {
    "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz": "b78284478d62029f600d4397334c538d363123110affd2454bf0055bd0678e01",
    "GSE92742_Broad_LINCS_sig_info.txt.gz": "19da29c0ee12ddf27f9698cd0da40beaff58657dcde9d382aae068737e831299",
    "GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz": "000171e8ce17cb00a3e80a907d97f0bc4218077eb4cb2ac03f4e0f9f4f2e5493",
    "GSE92742_Broad_LINCS_pert_info.txt.gz": "b1945b3fde51021865b12269929cc78ccf2665be27f53a4da9336e4ddcf4b42f",
}


def historical(path, assess, study):
    def source(kind, columns):
        (filename,) = [n for n in FILES if kind in n and n.startswith(study)]
        p = path / filename
        if hashlib.sha256(p.read_bytes()).hexdigest() != FILES[filename]:
            raise ValueError(filename)
        return pd.read_csv(p, sep="\t", low_memory=False, usecols=columns)

    info = source(
        "sig_info",
        ["cell_id", "sig_id", "pert_id", "pert_type", "pert_itime", "pert_idose"],
    )
    hit = info[
        (info.cell_id == TARGET)
        & (info.pert_type == "trt_cp")
        & (info.pert_itime == "24 h")
        & info.pert_idose.str.lower().str.endswith((" um", " µm"))
    ].copy()
    hit["dose"] = hit.pert_idose.str.split(" ").str[0].astype(float)
    hit = hit[hit.dose.gt(0) & hit.dose.le(10)]
    p = source("pert_info", ["pert_id", "inchi_key"]).rename(
        columns={"inchi_key": "inchikey"}
    )
    a = hit.merge(p, on="pert_id", validate="m:1").merge(
        assess, on="inchikey", validate="m:1"
    )
    b = a[a.dose.le(a.peak)].copy()
    b["dataset"] = study
    return {
        "all_rows": len(hit),
        "linked_rows": len(a),
        "rows_in_range": len(b),
        "drugs_in_range": b.key.nunique(),
        "pairs": sum(highest(g.dose.tolist()) is not None for _, g in b.groupby("key")),
    }, b


def independent(cache, listed):
    sys.path.insert(0, str(ROOT / "levels"))
    from register_study import observations, structure

    _, wells = observations(cache)
    a = wells[~wells.vehicle].copy()
    by_id = a.groupby("key", observed=True).catalog_number.nunique()
    by_product = a.groupby("catalog_number", observed=True).key.nunique()
    materials = (
        a[["key", "catalog_number", "material", "SMILES"]]
        .drop_duplicates()
        .merge(listed[listed.group == "added"], on="key", validate="m:1")
    )
    rows = []
    for r in materials.itertuples():
        lines = a[a.catalog_number == r.catalog_number]
        exact = structure(r.SMILES)
        unique = bool(by_id[r.key] == 1 and by_product[r.catalog_number] == 1)
        same = lines[lines.cell_line == TARGET]
        doses = sorted(set(same.dose_value.astype(float) / 1000))
        eligible = bool(
            unique
            and exact == r.inchikey
            and pd.notna(r.peak)
            and highest([v for v in doses if v <= r.peak])
        )
        rows.append(
            {
                "name": r.name,
                "id": r.key,
                "material": r.material,
                "product": r.catalog_number,
                "deposited_parent": exact,
                "requested_parent": r.inchikey,
                "unique": unique,
                "line": TARGET,
                "levels": doses,
                "missing_target_comparison": pd.notna(r.peak),
                "new_pair": eligible,
            }
        )
    return sorted(rows, key=lambda r: (r["id"], r["product"]))


def run(cache, check):
    panel = read(ROOT / "extended/enrolled.csv")
    fixed = read(HERE / "plan.csv")
    pending = fixed[fixed.focus != "observed"]
    listed = panel[panel.group.isin(["added", "original"])][
        ["key", "name", "group", "inchikey"]
    ].merge(pending[["key", "peak"]], how="left", on="key", validate="1:1")
    data = {"cell": TARGET}
    items = []
    for study in ["GSE70138", "GSE92742"]:
        data[study], a = historical(
            cache / "legacy", listed[listed.peak.notna()], study
        )
        items.append(a)
    s = pd.concat(items, ignore_index=True)
    write(
        HERE / "legacy.csv",
        s[
            [
                "dataset",
                "key",
                "name",
                "peak",
                "dose",
                "cell_id",
                "sig_id",
                "pert_id",
                "inchikey",
            ]
        ].sort_values(["dataset", "key", "sig_id"]),
        check,
    )
    data["sciplex_added"] = independent(cache, listed)
    output(
        HERE / "extra.json",
        (
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode(),
        check,
    )
    print(TARGET, len(s), [(r["name"], r["new_pair"]) for r in data["sciplex_added"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.cache, args.check)
