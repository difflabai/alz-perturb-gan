"""Assemble only the observation visible to the forecaster on each turn."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
UNIT = ["key", "pert_dose"]
ROW = UNIT + ["rna_plate"]
VIEWS = [
    "Fingerprint",
    "Three neighbors",
    "ChemBERTa",
    "Assay networks",
    "CellGemma drug",
    "CellGemma measured",
    "CellGemma generated",
    "Other cells",
    "Linked measured",
    "Linked generated",
    "Full measured",
    "Full generated",
]
SLOTS = VIEWS + ["log level", "direct", "separate", "adjusted"]
SEEDS = [22, 251]
GEN = [6, 9, 11, 14]
SUB = [5, 8, 10, 13]
META = ["name", "family", "old_family", "inchikey"]


def read(file, **args):
    return pd.read_csv(
        HERE / file,
        **args,
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
        float_precision="round_trip",
    )


def dump(file, x, check):
    raw = (
        x.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()
        if isinstance(x, pd.DataFrame)
        else (
            json.dumps(x, sort_keys=True, allow_nan=False, ensure_ascii=False, indent=2)
            + "\n"
        ).encode()
    )
    path = HERE / file
    z = file.endswith(".gz")
    if check:
        if (gzip.decompress(path.read_bytes()) if z else path.read_bytes()) != raw:
            raise ValueError("output changed " + file)
    else:
        path.write_bytes(gzip.compress(raw, mtime=0) if z else raw)


def sha(file):
    return hashlib.sha256((HERE / file).read_bytes()).hexdigest()


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def panels():
    families = read("../growth_transfer/families.csv", usecols=["key", *META])
    train = read("../target_check/train.csv", usecols=["key", "fold", *VIEWS])
    held = read("../repurpose/rankings.csv", usecols=["key", "role", *VIEWS])
    fit = train.merge(families, on="key", validate="1:1")
    test = (
        held[held.role == "listed"]
        .drop(columns="role")
        .merge(families, on="key", validate="1:1")
    )
    if (
        len(fit) != len(train)
        or fit.groupby("family").fold.nunique().max() != 1
        or set(fit.fold) != set(range(5))
    ):
        raise ValueError("folds")
    if test.key.nunique() != len(held[held.role == "listed"]) or not all(
        np.isfinite(f[VIEWS]).all().all() for f in [fit, test]
    ):
        raise ValueError("views")
    return fit, test, families


def select(dev):
    if dev:
        file = "../wider_plates/"
        levels = read(file + "levels.csv.gz", usecols=[*UNIT, "plates", "held"])
        levels = levels[levels.held.eq(0)].drop(columns="held")
        more = []
    else:
        file = "../equal_repeats/"
        levels = read(file + "levels.csv.gz", usecols=[*UNIT, "plates", "within"])
        more = ["project"]
    elig = levels.plates.ge(2) & levels.pert_dose.gt(0) & levels.pert_dose.le(10)
    pick = levels.loc[elig].copy()
    p = read(
        file + "plates.csv.gz",
        usecols=[
            *ROW,
            "direct",
            "separate",
            "adjusted_direct",
            "controls",
            "rank",
            *more,
        ],
    )
    p = p.merge(pick, on=UNIT, how="inner", validate="m:1")
    if (
        p.duplicated(ROW).any()
        or not p.groupby(UNIT).key.transform("size").eq(p.plates).all()
        or p.groupby(UNIT).ngroups != len(pick)
    ):
        raise ValueError("missing or duplicate plates")
    if (
        not p.rna_plate.map(lambda s: digest("well-review-20261216|" + s))
        .eq(p["rank"])
        .all()
    ):
        raise ValueError("plate identifier")
    if not p.controls.lt(4).eq(p.adjusted_direct.isna()).all():
        raise ValueError("solvent controls")
    p["adjusted"] = p.adjusted_direct.fillna(p.direct)
    p["log level"] = np.log10(p.pert_dose)
    return p.sort_values([*UNIT, "rank", "rna_plate"], ignore_index=True)


def development():
    fit, _, _ = panels()
    tr = (
        select(True)
        .merge(fit, on="key", validate="m:1")
        .sort_values([*UNIT, "rank", "rna_plate"], ignore_index=True)
    )
    if (
        set(tr[tr.pert_dose == 10].key) != set(fit.key)
        or not np.isfinite(tr[SLOTS]).all().all()
    ):
        raise ValueError("development roster")
    total = tr.groupby(UNIT).direct.transform("sum")
    tr["target"] = (total - tr.direct) / (tr.plates - 1)
    return tr


def testing():
    fit, held, ids = panels()
    a = select(False)
    te = a.merge(ids, on="key", how="left", validate="m:1").merge(
        held[["key", *VIEWS]], on="key", how="left", validate="m:1"
    )
    te["common"] = te.key.isin(held.key)
    for col in ["key", "family", "inchikey", "old_family"]:
        if set(fit[col].dropna()) & set(te[col].dropna()) or (
            col != "old_family" and te[col].isna().any()
        ):
            raise ValueError("overlap or incomplete " + col)
    z = read(
        "../target_check/inputs.csv", usecols=["key", "family", *VIEWS]
    ).sort_values("key")
    h = te[te.common & te.pert_dose.eq(10)].drop_duplicates("key").sort_values("key")
    if (
        not z.key.tolist() == h.key.tolist()
        or not z.family.tolist() == h.family.tolist()
    ):
        raise ValueError("common roster")
    np.testing.assert_array_equal(h[VIEWS].to_numpy(), z[VIEWS].to_numpy())
    if not np.isfinite(te.loc[te.common, SLOTS]).all().all() or te.project.isna().any():
        raise ValueError("test inputs")
    return te.sort_values([*UNIT, "rank", "rna_plate"], ignore_index=True)


def mass(x):
    n = x.groupby("key").pert_dose.transform("nunique")
    weights = 1 / (n * x.plates)
    np.testing.assert_allclose(weights.groupby(x.key).sum(), 1)
    return weights.to_numpy()


def cutoff():
    c = read("../individual_wells/cutoffs.csv")
    return c[c.view.eq("direct")].cutoff.item()


if __name__ == "__main__":
    for z in [development(), testing()]:
        print(
            STUDY,
            z.key.nunique(),
            z.family.nunique(),
            z.groupby(UNIT).ngroups,
            len(z),
            round(mass(z).sum()),
        )
