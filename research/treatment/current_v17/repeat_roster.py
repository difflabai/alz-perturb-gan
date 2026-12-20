"""Assign the drug, amount, exposure and split without using RNA or growth scores."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "repeated"
D = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
PLAN = {
    "osteo": "e1b0a656160cb99b08a715a016e52ecbd7a538a3",
    "copd": "d079bdb1d91e7180f0b984cfb8df3aed874308fd",
    "alz": "d261b21fc4e1953961d46dad6cbb71ae5872387e",
}[D]
OLD = "individual_wells/"
ADD = "wider_plates/"
DOSE = "pert_dose"
LEVEL = ["key", DOSE]
PLATE = [*LEVEL, "rna_plate"]
MODES = ["main", "highest", "high", "low"]
ID = ["key", "name", "inchikey", "block", "origin", "stage", "peak", "rule", "set"]


def read(name, cols=None):
    return pd.read_csv(
        ROOT / name,
        float_precision="round_trip",
        usecols=cols,
        keep_default_na=False,
        na_values=[""],
    )


def save(name, x, check):
    f = OUT / name
    if isinstance(x, pd.DataFrame):
        t = x.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()
    elif isinstance(x, bytes):
        t = x
    else:
        t = (json.dumps(x, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    if f.suffix == ".gz":
        t = gzip.compress(t, mtime=0)
    if check:
        if t != f.read_bytes():
            raise ValueError(f"Changed {f}")
    else:
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_bytes(t)


def groups():
    a = read("extended/enrolled.csv", ["key", "name", "inchikey", "group", "stage"])
    u = read("parent_levels/current.csv", ["key", "free_peak_min_uM"])
    w = read(ADD + "drugs.csv.gz", ["key", "main_peak", "calibration"])
    v = read("active_parent/decisions.csv", ["key", "min_free", "identity"]).set_index(
        "key"
    )
    if (
        not a.key.is_unique
        or not a.inchikey.is_unique
        or not a.inchikey.str.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]").all()
        or set(u.key) & set(w.key)
        or set(u.key) | set(w.key) != set(a.key)
        or not set(v.index) <= set(u.key)
        or not v.index.is_unique
    ):
        raise ValueError("Ambiguous identity")
    a["block"] = a.inchikey.str[:14]
    a["origin"] = np.where(a.key.isin(u.key), "listed", "wider")
    a["peak"] = a.key.map(u.set_index("key").free_peak_min_uM).fillna(
        a.key.map(w.set_index("key").main_peak)
    )
    a["rule"] = np.where(a.origin == "listed", "parent", "wider primary")
    b = a.key.isin(v.index)
    a.loc[b, "peak"] = np.minimum(a.peak[b], a.key[b].map(v.min_free))
    a.loc[b, "rule"] = "active review"
    a.loc[a.key.isin(v[v.identity.str.contains("unresolved")].index), "peak"] = np.nan
    a.loc[~(a.peak > 0), "peak"] = np.nan
    a["set"] = np.where(a.key.isin(w.key[w.calibration == 1]), "development", "test")
    return a


def amounts():
    use = LEVEL + ["plates"]
    start = read(OLD + "levels.csv.gz", [*use, "role"])
    dev = start[start.role == "development"]
    wide = read(ADD + "levels.csv.gz", [*use, "held"])
    a = groups()
    if (
        set(dev.key) != set(a.key[a.set == "development"])
        or not dev.key.is_unique
        or not dev[DOSE].eq(10).all()
    ):
        raise ValueError("Wrong calibration")
    held = a.key.isin(wide.key[wide.held != 0])

    a.loc[held, "set"] = "withheld"
    w = pd.concat([start[start.role == "listed"][use], wide[use]], ignore_index=True)
    if (
        w.duplicated(LEVEL).any()
        or set(w.key) != set(a.key)
        or not (w[[DOSE, "plates"]] > 0).all().all()
    ):
        raise ValueError("Dose manifest")
    w = w.merge(a[ID], on="key", validate="m:1")
    return w.sort_values(LEVEL, ignore_index=True)


def selections(x):
    w = x[x.set == "test"]
    a = w[["key"]].drop_duplicates().copy()

    def highest(z):
        return z.groupby("key")[DOSE].max()

    repeat = w[w.plates >= 2]
    a["main"] = a.key.map(highest(repeat[repeat[DOSE] <= 10]))
    a["highest"] = a.key.map(highest(repeat))
    high = highest(w[w[DOSE] <= w.peak])
    low = highest(w[w[DOSE] <= w.key.map(high) / 2])
    a["high"] = a.key.map(high)
    a["low"] = a.key.map(low)
    return a


def roster():
    x = amounts()
    a = selections(x).set_index("key")
    for k in MODES:
        x[k] = x[DOSE].eq(x.key.map(a[k])).astype(int)
    return x


def panel(x, drugs):
    panel = x[(x.high + x.low > 0) & x.key.isin(x.key[x.low > 0])].copy()
    m = (
        drugs[["inchiKey", "canonicalSmiles"]]
        .rename(columns={"inchiKey": "inchikey", "canonicalSmiles": "smiles"})
        .dropna()
        .drop_duplicates()
    )
    single = m[~m.inchikey.duplicated(keep=False) & m.smiles.ne("")]
    p = panel.merge(single, how="left", on="inchikey", validate="m:1")
    p["side"] = np.where(p.high == 1, "high", "low")
    p["tag"] = p.key + "@" + p.side
    if not p.tag.is_unique or not p.groupby("key").size().eq(2).all():
        raise ValueError("Incomplete pair")
    p["name"] = p.name.str.strip()
    if p.name.isna().any() or p.name.str.contains(r"[\n\r]").any():
        raise ValueError("Missing or multi-line name")
    return p[
        ["key", "name", "inchikey", DOSE, "plates", "side", "tag", "smiles"]
    ].sort_values("tag", ignore_index=True)


def main(check):
    from human_targets.resources import read as source

    a = roster()
    p = panel(a, source("drug_molecule", ["inchiKey", "canonicalSmiles"]))
    save("allocation.csv.gz", a, check)
    save("pairs.csv", p, check)
    print(
        D,
        len(a),
        a.groupby("set").size().to_dict(),
        a[MODES].sum().to_dict(),
        len(p.dropna()) // 2,
        "exact",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    main(ap.parse_args().check)
