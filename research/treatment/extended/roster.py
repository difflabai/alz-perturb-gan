"""Collect every eligible target-cell exposure. Read no gene response or growth value."""

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from rdkit import rdBase

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LUNG = Path(os.environ["LUNG"]) / "research/treatment"
sys.path[:0] = [
    str(p)
    for p in (ROOT / "repurpose", ROOT / "coverage", LUNG / "lincs", LUNG / "reach")
]

# isort: off
import catalogue
import market
import reference
import peak
# isort: on

SOURCE = "be65749aa1dbcc68d0930f8ac18126cec5c2bc2c0f232f11e8530dad4ba0585c"
LINES = {"copd": "A549", "osteo": "THP1", "alz": "NPC"}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def encode(t, compressed=False):
    raw = t.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    return gzip.compress(raw, mtime=0) if compressed else raw


def registry(cache):
    with rdBase.BlockLogs():
        lib = catalogue.library()
    info = catalogue.info()
    with h5py.File(Path(os.environ["LINCS"]) / "cp_coeff_mat.gctx") as f:
        ids = f["0/META/COL/id"][:].astype(str).ravel()
        assert len(ids) == len(set(ids)) == 718157
    use = info[
        info.sig_id.isin(ids)
        & (info.qc_pass == 1)
        & (info.pert_time == 24)
        & info.pert_dose.gt(0)
        & info.pert_dose.le(10)
        & info.cell_iname.isin(LINES.values())
    ].copy()
    source = Path(os.environ["TARGETS"]) / "drug_molecule/00000000.parquet"
    if digest(source) != SOURCE:
        raise ValueError("Changed catalog")
    o = pd.read_parquet(
        source,
        columns=[
            "id",
            "parentId",
            "canonicalSmiles",
            "name",
            "inchiKey",
            "drugType",
            "maximumClinicalStage",
        ],
    )
    q = o[
        (o.parentId.isna() | o.parentId.eq(o.id))
        & o.drugType.eq("Small molecule")
        & o.canonicalSmiles.notna()
    ].copy()
    q = q[q.inchiKey.notna() & ~q.inchiKey.duplicated(keep=False)]
    data = use.merge(lib, on="pert_id", how="left", validate="m:1").merge(
        q, left_on="key", right_on="inchiKey", how="left", validate="m:1"
    )
    missing = data[data.key.isna()][["cell_iname", "pert_id", "sig_id", "pert_dose"]]
    x = data[data.key.notna()].copy()
    x = x.rename(columns={"key": "inchikey", "maximumClinicalStage": "stage"})
    x["key"] = x.id.fillna(x.inchikey)
    x["name"] = x.name.str.lower().fillna(x.cmap_name)
    sel = [
        "cell_iname",
        "key",
        "name",
        "inchikey",
        "stage",
        "pert_id",
        "cmap_name",
        "sig_id",
        "pert_dose",
        "nsample",
        "is_hiq",
        "tas",
    ]
    x = x[sel].sort_values("sig_id").reset_index(drop=True)
    assert x.sig_id.is_unique and x.key.nunique() == x.inchikey.nunique()
    (cache / "signatures.csv.gz").write_bytes(encode(x, True))
    (cache / "excluded.csv.gz").write_bytes(encode(missing, True))
    q = x[["key", "name", "inchikey"]].drop_duplicates("key").sort_values("key")
    (cache / "parents.csv").write_bytes(encode(q))
    return q


def peaks(cache, parents, compilation):
    # Exact clinical and e-Drug3D matches only. Reuse the original identity exclusions.
    t, _ = peak.outcomes(compilation)
    panel = parents.rename(columns={"inchikey": "full"}).assign(
        study="expanded", panel="rna", previous_test=False
    )
    panel["connection"] = panel.full.str[:14]
    first = peak.one_per_entry(peak.match(panel, t)).set_index("key")
    catalog = reference.extract(cache)
    additional = []
    for a in parents.itertuples():
        rows = catalog[a.inchikey]
        if len(rows) != 1:
            continue
        row = rows[0]
        raw = reference.number(row["Cmax"])
        unit = reference.UNITS.get(row["Cmax_unit"])
        bound = reference.number(row["PPB(percentage)"])
        if not unit or not raw or raw <= 0 or bound is None or not 0 <= bound < 100:
            continue
        additional.append(
            {
                "key": a.key,
                "id_2": row["#ID"],
                "name_2": row["Name"],
                "total_2": raw * unit,
                "binding_2": bound,
                "peak_2": raw * unit * (100 - bound) / 100,
            }
        )
    second = pd.DataFrame(additional).set_index("key")
    out = (
        first[["full", "status", "total", "unbound"]]
        .rename(columns={"total": "total_1", "unbound": "peak_1", "status": "source_1"})
        .join(second, validate="1:1")
    )
    (cache / "exposure.csv").write_bytes(encode(out.reset_index()))


def read(path):
    return pd.read_csv(
        path, float_precision="round_trip", keep_default_na=False, na_values=[""]
    )


def pair(xs, bound):
    levels = sorted([v for v in xs if v <= bound], reverse=True)
    if not levels:
        return np.nan, np.nan
    return levels[0], next((v for v in levels if v <= levels[0] / 2), np.nan)


def select(cache, products):
    study = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
    line = LINES[study]

    def data(stem):
        t = read(cache / (stem + ".csv.gz"))
        return t[t.cell_iname == line].drop(columns="cell_iname").reset_index(drop=True)

    s = data("signatures")
    x = (
        s[["key", "name", "inchikey", "stage"]]
        .drop_duplicates("key")
        .sort_values("key")
        .reset_index(drop=True)
    )
    old = pd.read_csv(ROOT / "repurpose/universe.csv", keep_default_na=False).set_index(
        "key"
    )
    check = x.set_index("key").loc[old.index]
    assert check.inchikey.equals(old.inchikey)
    x["old_role"] = x.key.map(old.role)
    x["has_10"] = x.key.isin(s.loc[s.pert_dose.eq(10), "key"])
    named = x[x.stage.notna()]
    listed = market.listing(products, named)
    states = listed.groupby("key").country.agg(lambda a: "|".join(sorted(set(a))))
    x["listing"] = x.key.map(states).fillna("")
    if (x.old_role.eq("listed") & x.listing.eq("")).any():
        raise ValueError("Old listing lost")
    x["group"] = np.select(
        [x.old_role.eq("listed"), x.listing.ne(""), x.stage.eq("APPROVAL")],
        ["original", "added", "history"],
        default="other",
    )
    x = x.merge(read(cache / "exposure.csv"), on="key", validate="1:1")
    assert x.inchikey.equals(x.full)
    x = x.drop(columns="full")
    x["peak"] = x.peak_1.fillna(x.peak_2)
    v = s.groupby("key").pert_dose.unique()
    x["levels"] = x.key.map(v.map(len))
    x["possible"] = x.key.map(v.map(lambda y: max(y) >= 2 * min(y)))
    for label in ("", "_1", "_2"):
        values = [pair(v[k], p) for k, p in zip(x.key, x["peak" + label])]
        x["high" + label], x["low" + label] = zip(*values)
    assert len(x) == s.key.nunique()
    for stem, t in [
        ("enrolled", x),
        ("signatures", s),
        ("excluded", data("excluded")),
        ("products", listed),
    ]:
        (
            HERE
            / (
                stem + ".csv.gz"
                if stem in ("signatures", "excluded")
                else stem + ".csv"
            )
        ).write_bytes(encode(t, stem in ("signatures", "excluded")))
    print(
        x.groupby("group")
        .agg(
            total=("key", "size"),
            ten=("has_10", "sum"),
            paired=("possible", "sum"),
            estimates=("peak", "count"),
            assessable=("low", "count"),
        )
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("products", type=Path)
    p.add_argument("--compilation", type=Path)
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.refresh:
        registry(args.cache)
    if args.compilation:
        peaks(args.cache, read(args.cache / "parents.csv"), args.compilation)
    select(args.cache, args.products)
