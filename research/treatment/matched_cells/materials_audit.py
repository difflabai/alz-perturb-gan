"""Match LINCS parents, checking earlier chemical records for ambiguous forms."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from fixed import GROUP, LIMIT, LINE, ROOT, STUDY, VALID, emit, read, stamp, universe

CELL_ID = "d26a08f7f290f6a94bff593cdea4dcfc3fe17177e05593cd381cb65aebc63fc2"


def parents(x, lincs, legacy):
    sys.path.insert(0, str(ROOT / "wider_plates"))
    from materials import current, history, older

    labels = x[["pert_id", "inchikey"]].drop_duplicates().sort_values("pert_id")
    if not labels.pert_id.is_unique:
        raise ValueError("Ambiguous key")
    ids = dict(labels.values)
    cards, fields = current(ids, lincs / "compoundinfo_beta.txt")
    prior = older(cards, fields, legacy)
    rows = []
    for i, k in ids.items():
        rows.append(
            {
                "pert_id": i,
                "inchikey": k,
                **cards[i],
                "decision": history.status(cards[i], prior[i], k),
                "old": "/".join(sorted({z["parent"] for z in prior[i]})),
            }
        )
    return pd.DataFrame(rows)


def cell_ids(lincs):
    p = lincs / "cellinfo_beta.txt"
    if stamp(p) != CELL_ID:
        raise ValueError("Cell definitions")
    c = read(p, sep="\t")[["cell_iname", "cellosaurus_id"]]
    c["id"] = c.cellosaurus_id.where(c.cellosaurus_id.ne(""), c.cell_iname)
    c["line"] = c.groupby("id").cell_iname.transform("min")
    return c.set_index("cell_iname").line


def reject(m):
    own = m.line.eq(LINE)
    blocked = set(m.loc[own, "rna_plate"])
    use = ~own & ~m.rna_plate.isin(blocked)
    if LINE == "NPC":
        use &= m.line.ne("NEU")
    return use


def roster(cache, lincs, legacy, check):
    a = read(cache / "keyed.csv.gz")
    v = universe()
    x = a[a.pert_dose.le(LIMIT)].merge(
        v[["key", "inchikey", "fold"]], on="inchikey", validate="m:1"
    )
    if (
        not x.sample_id.is_unique
        or x.groupby(["rna_plate", "rna_well"])[["key", "pert_dose", "cell_iname"]]
        .nunique()
        .max()
        .max()
        > 1
    ):
        raise ValueError("Mixed treatments")
    x["line"] = x.cell_iname.map(cell_ids(lincs))
    if x.line.isna().any() or x.groupby("rna_plate").project_code.nunique().max() > 1:
        raise ValueError("Identity")
    mat = parents(x, lincs, legacy)
    emit("materials.csv", mat, check)
    x["source"] = reject(x)
    x["hold"] = ~x.pert_id.map(mat.set_index("pert_id").decision).isin(VALID)
    x["blocked"] = x.groupby(GROUP).hold.transform("max")
    x = x.sort_values("sample_id")
    x.to_csv(cache / f"{STUDY}-detections.csv.gz", index=False, float_format="%.17g")
    z = x.groupby(
        GROUP + ["rna_plate", "project_code", "source", "blocked"], as_index=False
    ).agg(detections=("sample_id", "size"), wells=("rna_well", "nunique"))
    if z.detections.sum() != len(x):
        raise ValueError("Lost detections")
    cols = [
        "key",
        "pert_dose",
        "line",
        "rna_plate",
        "project_code",
        "source",
        "blocked",
        "detections",
        "wells",
    ]
    emit("plates.csv.gz", z[cols], check)
    print(
        STUDY, len(x), len(mat), x.line.nunique(), x.hold.sum(), x.blocked.sum(), len(z)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("cache", "lincs", "legacy"):
        p.add_argument(name, type=Path)
    p.add_argument("--check", action="store_true")
    roster(**vars(p.parse_args()))
