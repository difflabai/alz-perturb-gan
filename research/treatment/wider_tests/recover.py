"""Recover public signatures on resolved parent IDs, including actual cell-line doses."""

import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from roster import ANCHOR, CODE, HERE, D, emit, read

sys.path.insert(0, str(CODE / "lincs"))
import catalogue
import extract
from signature import mean_lines, nearest, unit

PANEL = {
    "formation": ["COL1A1", "SPARC", "SP7", "SPP1", "BGLAP", "IBSP", "ALPL", "GJA1"],
    "breakdown": [
        "CTSK",
        "CALCR",
        "SIGLEC15",
        "ACP5",
        "DCSTAMP",
        "OCSTAMP",
        "TNFRSF11A",
        "MMP9",
    ],
}


def projects():
    return [
        Path(os.environ[key]) / "research/treatment/wider_tests"
        for key in ("LUNG", "BONE", "NEURON")
    ]


def create(folder):
    if D != "copd":
        raise ValueError("Extract from the shared lung project")
    folder.mkdir(parents=True, exist_ok=True)
    v = pd.concat([read(p / "compounds.csv") for p in projects()], ignore_index=True)
    ids = v.key.unique()
    lib = catalogue.library()
    lib = lib[lib.key.isin(ids)].copy()
    lib.to_csv(folder / "links.csv", index=False)
    meta = catalogue.info()
    meta = meta[
        (meta.pert_time == 24) & meta.qc_pass.eq(1) & meta.pert_dose.between(0.1, 20)
    ]
    z = meta.merge(lib[["key", "pert_id"]], on="pert_id", validate="m:1")
    path = Path(os.environ["LINCS"]) / "cp_coeff_mat.gctx"
    with h5py.File(path, "r") as h:
        all_ids = h["0/META/COL/id"][:].astype(str).ravel()
        genes = h["0/META/ROW/id"][:].astype(str).ravel()
        if (
            len(set(genes)) != 12327
            or len(set(all_ids)) != 718157
            or len(all_ids) != 718157
        ):
            raise ValueError("Invalid axes")
        z["row"] = pd.Index(all_ids).get_indexer(z.sig_id)
        z = z.sort_values("row").reset_index(drop=True)
        if not z.sig_id.is_unique:
            raise ValueError("Duplicate signatures")
        z.to_csv(folder / "meta.csv", index=False)
        row = z.loc[z.row.ge(0), "row"].to_numpy()
        print(len(ids), len(lib), len(row), z.key.nunique(), flush=True)
        extract.verify(path)
        x = extract.select(h["0/DATA/0/matrix"], row)
    np.save(folder / "values.npy", x)
    np.save(folder / "genes.npy", genes)
    np.save(folder / "rows.npy", row)
    print(x.shape, flush=True)


def assemble(folder, check=False):
    v = read(HERE / "compounds.csv")
    p = read(folder / "links.csv")
    t = read(folder / "meta.csv")
    p = p[p.key.isin(v.key)]
    t = t[t.key.isin(v.key)].copy()
    cols = [
        "key",
        "sig_id",
        "pert_id",
        "cell_iname",
        "pert_dose",
        "row",
        "qc_pass",
        "pert_time",
    ]
    genes = np.load(folder / "genes.npy")
    rec = catalogue.read("geneinfo_beta.txt").set_index("gene_symbol")
    lm = np.isin(genes, rec.index[rec.feature_space == "landmark"])
    if lm.sum() != 978:
        raise ValueError("Changed landmarks")
    x = np.load(folder / "values.npy", mmap_mode="r")
    rows = np.load(folder / "rows.npy")
    i = pd.Index(rows).get_indexer(t.row)
    if not np.array_equal(i >= 0, t.row.ge(0)):
        raise ValueError("Cache drift")
    t["index"] = i
    a = t[t["index"].ge(0)].copy()
    valid = []
    for k in range(0, len(a), 2000):
        y = x[a["index"].iloc[k : k + 2000].to_numpy()]
        valid.extend(
            (np.isfinite(y).all(1) & (np.linalg.norm(y[:, lm], axis=1) > 0)).tolist()
        )
    a["valid"] = valid
    t["available"] = t.sig_id.isin(a.sig_id)
    t["usable"] = t.sig_id.isin(a[a.valid].sig_id)
    z = nearest(t[t.usable], ANCHOR)
    m = (
        pd.DataFrame(
            [
                {
                    "panel": k,
                    "gene": g,
                    "feature": rec.loc[g, "feature_space"] if g in genes else "absent",
                }
                for k, items in PANEL.items()
                for g in items
            ]
        )
        if D == "osteo"
        else None
    )
    if m is not None:
        emit("markers.csv", m, check)
    groups = z.groupby("key", sort=True)
    cov = []
    vec = []
    for key, tg in groups:
        for mode, mask in [
            ("all", tg.distance >= 0),
            ("near", tg.distance <= 1),
            ("tight", tg.distance <= np.log2(1.25) + 1e-11),
            ("exact", tg.distance == 0),
        ]:
            w = tg[mask]
            if not len(w):
                continue
            code, lines = pd.factorize(w.cell_iname, sort=True)
            values = x[w["index"].to_numpy()]
            row = {
                "key": key,
                "pool": mode,
                "profiles": len(w),
                "lines": len(lines),
                "lowest": w.pert_dose.min(),
                "highest": w.pert_dose.max(),
                "factor": 2 ** w.distance.min(),
                "at_target": w[w.distance == 0].cell_iname.nunique(),
            }
            direction = unit(mean_lines(unit(values[:, lm]), code))
            if not np.isclose(np.linalg.norm(direction), 1.0):
                raise ValueError("Empty profile")
            if m is not None:
                expanded = unit(mean_lines(unit(values), code))
                for panel, block in m[m.feature != "absent"].groupby("panel"):
                    for kind, mask in [
                        ("all", block.feature != "absent"),
                        ("best", block.feature != "inferred"),
                        ("measured", block.feature == "landmark"),
                    ]:
                        hit = np.isin(genes, block.loc[mask, "gene"])
                        if hit.any():
                            row[panel + "_" + kind] = -expanded[hit].mean()
            vec.append(
                dict(key=key, pool=mode, **dict(zip(genes[lm], direction, strict=True)))
            )
            cov.append(row)
    a = pd.DataFrame(cov)
    b = pd.DataFrame(vec)
    c = v[["key", "name", "listed", "test", "previous"]].copy()
    c["linked"] = v.key.isin(p.key)
    c["qc"] = v.key.isin(t.key)
    c["present"] = v.key.isin(t[t.available].key)
    for mode in ["all", "near", "tight", "exact"]:
        c[mode] = v.key.isin(a[a.pool == mode].key)
    if (
        (c.tight & ~c.near).any()
        or (c.exact & ~c.tight).any()
        or not (c["linked"] >= c.qc).all()
        or (c["near"] & ~c["all"]).any()
        or (c.exact & ~c.near).any()
    ):
        raise ValueError("Bad coverage")
    emit("links.csv", p, check)
    emit("sources.csv.gz", t[cols + ["available", "usable"]], check)
    emit(
        "selected.csv.gz",
        z[cols + ["distance"]].sort_values(["key", "cell_iname", "sig_id"]),
        check,
    )
    emit("coverage.csv", c, check)
    emit("amounts.csv", a, check)
    emit("vectors.csv.gz", b, check)
    print(
        D,
        c[c.test][["linked", "qc", "present", "all", "near", "exact"]].sum().to_dict(),
        "training",
        c[~c.test][["all", "near", "exact"]].sum().to_dict(),
        "invalid",
        sum(t.available & ~t.usable),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.extract:
        create(args.cache)
    assemble(args.cache, args.check)
