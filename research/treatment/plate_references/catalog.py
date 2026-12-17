"""Use chemical, well and plate identifiers to match observations before scoring."""

import csv
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
TARGET = {"copd": "A549", "osteo": "THP1", "alz": "NPC"}[STUDY]
SEEDS = (22, 251)
FEATURES = [
    "Raw",
    "Raw pattern",
    "Solvent",
    "Solvent pattern",
    "Reference",
    "Reference pattern",
    "Both",
    "Both pattern",
    "Direct references",
    "Direct and solvent",
    "Three neighbors",
    "CellGemma measured",
    "CellGemma generated",
    "Other cells",
    "Full measured",
    "THP-1 transfer",
]
TECH = 10
SELECT = [0, 2, 4, 6, 8, 9, 10, 11, 13, 14, 15]
SWAPS = {1: 0, 3: 2, 5: 4, 7: 6, 12: 11}
SCORES = ["direct", "separate", "adjusted_direct", "adjusted_separate"]
UNIT = ["key", "pert_dose", "rna_plate"]
MODELS = [
    "With THP-1",
    "Without THP-1",
    "ParticleGAN • with • 22",
    "ParticleGAN • with • 251",
    "ParticleGAN • without • 22",
    "ParticleGAN • without • 251",
    "Measured swap • with • 22",
    "Measured swap • with • 251",
]


def read(path, cols=None):
    return pd.read_csv(
        ROOT / path,
        usecols=cols,
        low_memory=False,
        keep_default_na=False,
        float_precision="round_trip",
    )


def save(path, data, check=False):
    path = HERE / path
    if isinstance(data, pd.DataFrame):
        raw = data.to_csv(
            index=False, float_format="%.17g", lineterminator="\n"
        ).encode()
    else:
        raw = (
            json.dumps(
                data, sort_keys=True, allow_nan=False, indent=2, ensure_ascii=False
            )
            + "\n"
        ).encode()
    if check:
        b = path.read_bytes()
        if path.suffix == ".gz":
            b = gzip.decompress(b)
        if b != raw:
            raise ValueError("Changed " + path.name)
    else:
        path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def digest(path):
    return hashlib.sha256((HERE / path).read_bytes()).hexdigest()


@lru_cache(None)
def order(plate):
    return hashlib.sha256(("well-review-20261216|" + plate).encode()).hexdigest(), plate


def variant(plate):
    pieces = plate.split("_")
    if len(pieces) < 4 or pieces[2] != "24H":
        return ""
    name = pieces[1]
    if name == TARGET or (
        TARGET == "NPC" and (name.startswith("NPC.") or name == "FIBRNPC")
    ):
        return name
    return ""


def panel():
    b = read(
        "borrow_cells/features_100.csv.gz", ["key", "family", "fold", *FEATURES[TECH:]]
    )
    f = read("growth_transfer/families.csv", ["key", "family", "role", "inchikey"])
    u = read("repurpose/universe.csv", ["key", "inchikey", "name", "role"])
    u = u.merge(f, validate="1:1", on=["key", "inchikey"], suffixes=["_original", ""])
    result = b.merge(u, on=["key", "family"], validate="1:1")
    if (
        len(result) != len(b)
        or not (result.fold.eq(-1) == result.role.eq("listed")).all()
        or not (result.fold.ge(0) == result.role.eq("development")).all()
        or result.groupby("family").fold.nunique().max() > 1
    ):
        raise ValueError("Identity or held family mismatch")
    assert set(result.fold) == set(range(-1, 5))
    return result


def inventory(b, training):
    # Read only layout, family, plate metadata, exposure limits and growth. No expression scores here.
    pop = b[b.fold.ge(0) if training else b.fold.lt(0)]
    source = "wider_plates" if training else "quality"
    file = "wider_plates" if training else "individual_wells"
    w = read(
        source + "/wells.csv.gz",
        [*UNIT, "pert_id", "project_code", "rna_well", "qc_pass"],
    )
    w = w[w.key.isin(pop.key) & w.qc_pass.eq(1)]
    material = (
        "wider_plates/materials.csv.gz" if training else "available_peaks/material.csv"
    )
    col = "original" if training else "expected"
    z = w.merge(
        read(material, ["key", "pert_id", col, "decision"]),
        how="left",
        on=["key", "pert_id"],
        validate="m:1",
    ).merge(pop[["key", "inchikey", "fold", "family"]], on="key", validate="m:1")
    if (
        not z.inchikey.eq(z[col]).all()
        or z.rna_well.eq("").any()
        or z.rna_plate.eq("").any()
        or z.project_code.eq("").any()
        or len(z) != len(w)
    ):
        raise ValueError("Source mismatch")
    z["held"] = ~z.decision.isin(["consistent", "supported by earlier structure"])
    z["hold_unit"] = z.groupby(UNIT[:2]).held.transform("max")
    if z.groupby("rna_plate").project_code.nunique().max() != 1:
        raise ValueError("Ambiguous project")
    q = z.groupby(UNIT, as_index=False).agg(
        fold=("fold", "first"),
        family=("family", "first"),
        project=("project_code", "first"),
        held=("hold_unit", "first"),
        positions=("rna_well", lambda s: "|".join(sorted(set(s)))),
    )
    plates = read(file + "/plates.csv.gz", [*UNIT, "rank", "controls"])
    a = q.merge(plates, on=UNIT, validate="1:1")
    if (
        len(a) != len(q)
        or len(a) != plates.key.isin(pop.key).sum()
        or not (a["rank"] == a.rna_plate.map(lambda p: order(p)[0])).all()
        or (a.groupby("rna_plate").controls.nunique() > 1).any()
    ):
        raise ValueError("Missing measurements or plate order")
    a["cell"] = a.rna_plate.map(variant)
    a["fit"] = False
    a["clear"] = False
    if not training:
        checks = read(
            "parent_levels/current.csv", ["key", "gap", "free_peak_min_uM"]
        ).set_index("key")
        a["held"] |= a.key.map(checks.gap).eq("material")
        a["fit"] = a.pert_dose <= pd.to_numeric(
            a.key.map(checks.free_peak_min_uM).replace("", np.nan)
        )
        a = a.merge(
            read(file + "/levels.csv.gz", [*UNIT[:2], "growth"]),
            on=UNIT[:2],
            validate="m:1",
        )
        a["clear"] = a.growth.eq("clear")
    a = a[a.pert_dose.gt(0) & a.pert_dose.le(10) & ~a.held & a.cell.ne("")].copy()
    if a.key.isna().any():
        raise ValueError("Keys missing")
    return a.sort_values(
        ["pert_dose", "cell", "key", "rank", "rna_plate"], ignore_index=True
    )


def signals(layout, training, allowed=None):
    # Parse only the requested drug/level/plate values.
    want = (
        set(layout[UNIT].itertuples(index=False, name=None))
        if allowed is None
        else allowed
    )
    out = {}
    name = "wider_plates" if training else "individual_wells"
    with gzip.open(ROOT / name / "plates.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            k = (r["key"], float(r["pert_dose"]), r["rna_plate"])
            if k not in want:
                continue
            if k in out:
                raise ValueError("Duplicate signal")
            v = np.array([float(r[c]) if r[c] else np.nan for c in SCORES])
            if (
                not np.isfinite(v[:2]).all()
                or (np.isfinite(v[2:]) != (int(r["controls"]) >= 4)).any()
            ):
                raise ValueError("Invalid controls")
            out[k] = v
    if set(out) != want:
        raise ValueError("Missing scores")
    return out
