"""Exploratory checks for the shared layout of the three OP3 donor plates."""

import argparse

import numpy as np
import pandas as pd

from donor_io import CACHE, cutoff, read, save, study, validate
from measure import add_score, log_cpm


def background(t):
    """Compare against other active drugs. The original vehicle score stays separate."""
    val = t.direct
    rows = []
    for _, r in t.iterrows():
        others = t[t.id != r.id]
        col = others[others.col == r.col]
        row = others[others.row == r.row]
        if min(len(col), len(row)) < 2:
            raise ValueError("no position comparison")
        rows.append(
            {
                "id": r.id,
                "rank_plate": 1 + (val > r.direct).sum(),
                "size": len(t),
                "rank_row": 1 + (row.direct > r.direct).sum(),
                "size_row": len(row) + 1,
                "rank_column": 1 + (col.direct > r.direct).sum(),
                "size_column": len(col) + 1,
                "vs_row": r.direct - row.direct.median(),
                "vs_column": r.direct - col.direct.median(),
            }
        )
    return pd.DataFrame(rows)


def score():
    a = read("paired_controls.csv.gz")
    drugs = a[(a.panel == "myeloid") & (a.kind == "test")].copy()
    if (
        not (
            drugs.level.eq(1).all() and drugs.groupby("drug").unit.nunique().eq(3).all()
        )
        or drugs.duplicated(["drug", "unit"]).any()
    ):
        raise ValueError("design")
    drugs["well"] = drugs.id.str.rsplit("_", n=1).str[-1]
    drugs["row"] = drugs.well.str[0]
    drugs["col"] = drugs.well.str[1:].astype(int)
    if not drugs.groupby("drug").well.nunique().eq(1).all():
        raise ValueError("layout")
    f = drugs[drugs.eligible].copy().reset_index(drop=True)
    with np.load(CACHE / "blood_landmarks.npz", allow_pickle=False) as z:
        x, total, genes = z["values"], z["total"], z["genes"]
        index = pd.Series(
            np.arange(len(x)), index=pd.MultiIndex.from_arrays([z["panel"], z["ids"]])
        ).loc["myeloid"]
    a0, b = index.loc[f.id].to_numpy(), index.loc[f.vehicle].to_numpy()
    delta = log_cpm(x[a0], total[a0]) - log_cpm(x[b], total[b])
    scored = add_score(f, delta, genes, "library")
    # Remove broad changes shared with the other test compounds on the same plate.
    adj = delta.copy()
    for _, g in scored.groupby("plate"):
        for i in g.index:
            adj[i] -= np.median(delta[g.index[g.index != i]], axis=0)
    alt = add_score(f, adj, genes, "background")
    scored["adjusted"] = alt.direct
    scored["adjusted_pg"] = alt.particle
    check = read("OP3_scores.csv.gz")
    c = check[
        (check.kind == "test") & (check.variant == "main") & (check.panel == "myeloid")
    ]
    np.testing.assert_allclose(
        scored.set_index("id").loc[c.id, "direct"], c.direct, rtol=1e-10
    )
    ranks = pd.concat([background(g) for _, g in scored.groupby("plate")])
    return drugs[["drug", "unit", "id"]].merge(
        scored.merge(ranks, on="id", validate="1:1"),
        on=["id", "drug", "unit"],
        how="left",
        validate="1:1",
    )


def table(f):
    links = read("planned.csv").query("screen=='OP3'")[["drug", "name", "key"]]
    items = []
    rule = cutoff()
    for drug, g in f.groupby("drug"):
        q = g.dropna(subset=["direct"])
        r = {"drug": drug, "units": len(q)}
        for col in [
            "direct",
            "particle",
            "adjusted",
            "adjusted_pg",
            "vs_row",
            "vs_column",
        ]:
            target = 0 if col.startswith("vs_") else rule
            r[col + "_count"] = int(q[col].gt(target).sum())
            r[col + "_median"] = q[col].median() if len(q) else None
        items.append(r)
    return pd.DataFrame(items).merge(links, on="drug", how="left", validate="1:1")


def run(prepare, check):
    validate()
    if prepare:
        save("layout_wells.csv.gz", score(), check)
    t = table(read("layout_wells.csv.gz"))
    save("layout.csv", t, check)
    full = t[t.units == 3]
    print(
        study(), len(full), {k: sum(full[k] == 3) for k in full if k.endswith("_count")}
    )
    print(
        full[full.direct_count == 3][
            [
                "drug",
                "particle_count",
                "adjusted_count",
                "adjusted_pg_count",
                "vs_row_count",
                "vs_column_count",
            ]
        ].to_csv(index=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    run(args.prepare, not args.write)
