"""Build the roster, then process controls and development or reserved wells."""

import argparse

import numpy as np
import pandas as pd

from image_common import (
    DATA,
    DOSE,
    HERE,
    IMAGE,
    MAPS,
    ROOT,
    SPECIAL,
    digest,
    hashkey,
    load_panel,
    read,
    save,
)

ARCHIVE = "4425c6b90f978247229ad65fd4d086359efc897cc6dc5b6ae675bb7d357bc851"
FAMILIES = "edb87818e6e30d087472b3bc217dea8c79d34d825556af4f0748285225869a03"


def layout():
    meta = read(MAPS / "barcode_platemap.csv")
    meta.columns = ["plate", "layout", "batch", "date"]
    blocks = []
    for path in sorted((MAPS / "platemap").glob("*.txt")):
        x = read(path, sep="\t")
        if (
            len(x) != 384
            or not x.well_position.is_unique
            or not x.plate_map_name.eq(path.stem).all()
            or not x.solvent.eq("DMSO").all()
        ):
            raise ValueError("Unexpected source map")
        blocks.append(x)
    wells = pd.concat(blocks, ignore_index=True)
    wells = wells.rename(
        columns={
            "plate_map_name": "layout",
            "well_position": "well",
            "broad_sample": "sample_id",
            "mmoles_per_liter": "stock",
        }
    )
    if (
        len(meta) != 140
        or not meta.plate.is_unique
        or set(wells.layout) != set(meta.layout)
        or not wells.sample_id.isna().equals(wells.stock.isna())
    ):
        raise ValueError("Plate alignment")
    return meta, wells


def records():
    parts = []
    for path in sorted((DATA / "metadata/moa/clue").glob("repurposing_samples_*.txt")):
        x = read(path, sep="\t", encoding="latin-1", comment="!")
        x["date"] = path.stem[-8:]
        parts.append(x)
    if len(parts) != 4:
        raise ValueError("Need four sample records")
    data = pd.concat(parts, ignore_index=True)
    if data.duplicated(["broad_id", "date"]).any():
        raise ValueError("Duplicate sample")
    return data


def material(row, versions, lookup):
    series = np.sort(row.stock.to_numpy(float))[::-1]
    if len(series) != 6 or row.layout.nunique() != 1:
        raise ValueError("Expected one six-level stock")
    standard = np.allclose(series, DOSE, atol=1e-6, rtol=0)
    if versions is None:
        return {"decision": "no exact record"}
    rec = {
        "versions": len(versions),
        "first": versions.date.min(),
        "last": versions.date.max(),
        "structures": versions.InChIKey.nunique(),
        "purity": versions.purity.min(),
        "standard": standard,
        "reported": "|".join(sorted(versions.InChIKey.astype(str).unique())),
    }
    if rec["structures"] != 1 or versions.InChIKey.isna().any():
        return {**rec, "decision": "conflicting records"}
    code = versions.InChIKey.iloc[0]
    if code not in lookup.index:
        return {**rec, "decision": "no exact panel match"}
    rec.update(lookup.loc[code].to_dict(), inchikey=code)
    if not versions.qc_incompatible.eq(0).all() or not versions.purity.ge(80).all():
        choice = "quality"
    elif not standard:
        choice = "different levels"
    elif rec["role"] == "related":
        choice = "related family"
    else:
        choice = "include"
    return {**rec, "decision": choice}


def register(check):
    src = ROOT / "growth_transfer/families.csv"
    if digest(src) != FAMILIES or digest(DATA / "archive.tar.gz") != ARCHIVE:
        raise ValueError("Changed archive or roster")
    meta, wells = layout()
    lookup = read(src).set_index("inchikey")[["key", "name", "role", "family"]]
    s = records()
    versions = {k: v for k, v in s.groupby("broad_id")}
    result = []
    for sample, rows in wells.groupby("sample_id"):
        if sample not in SPECIAL:
            rec = material(rows, versions.get(sample), lookup)
            result.append(dict(sample_id=sample, layout=rows.layout.iloc[0], **rec))
    roster = pd.DataFrame(result)
    if len(roster) != 1568:
        raise ValueError("Changed layout")
    use = roster.decision.eq("include") & roster.role.eq("development")
    fam = sorted(roster.family[use].unique(), key=hashkey)
    roster["order"] = (
        roster.family.map(dict(zip(fam, range(len(fam)), strict=True)))
        .fillna(-1)
        .astype(int)
    )
    roster["fold"] = np.where(roster.order.ge(0), roster.order % 5, -1)
    save("materials.csv", roster, check)
    panel = load_panel()
    paths = sorted(IMAGE.glob("*/*_cell_count.csv"))
    audit = []
    for path in paths:
        x = read(path, usecols=["Image_Metadata_Plate", "Image_Metadata_Well"])
        if (
            not x.Image_Metadata_Well.is_unique
            or not x.Image_Metadata_Plate.eq(path.parent.name).all()
        ):
            raise ValueError("Image record moved")
        audit.append(
            {"plate": path.parent.name, "wells": len(x), "sha256": digest(path)}
        )
    if len(paths) != 136 or {a["plate"] for a in audit} - set(meta.plate):
        raise ValueError("Unknown plate")
    inventory = meta.merge(pd.DataFrame(audit), on="plate", how="left", validate="1:1")
    save("plates.csv", inventory, check)
    print(len(panel), "eligible,", len(fam), "development families")


def observed(panel):
    # An archive file contains a full plate. Do not retain counts for a hidden chemical.
    import csv

    _, layout_rows = layout()
    plates = read(HERE / "plates.csv")
    paths = {f.parent.name: f for f in IMAGE.glob("*/*_cell_count.csv")}
    use = layout_rows[
        layout_rows.sample_id.isna()
        | layout_rows.sample_id.isin(SPECIAL)
        | layout_rows.sample_id.isin(panel.sample_id)
    ]
    wanted = use.groupby("layout").well.agg(set)
    vals = []
    for r in plates[plates.wells.notna()].itertuples():
        if digest(paths[r.plate]) != r.sha256:
            raise ValueError("Source plate changed")
        take = wanted.get(r.layout, set())
        with paths[r.plate].open(encoding="utf-8", newline="") as f:
            for rec in csv.DictReader(f):
                well = rec["Image_Metadata_Well"]
                if well in take:
                    vals.append(
                        (r.plate, r.layout, well, r.batch, float(rec["cell_count"]))
                    )
    x = pd.DataFrame(vals, columns=["plate", "layout", "well", "batch", "cells"])
    x = x.merge(
        use[["layout", "well", "sample_id", "stock"]],
        on=["layout", "well"],
        validate="m:1",
    )
    if len(x) != len(vals) or not np.isfinite(x.cells).all() or (x.cells < 0).any():
        raise ValueError("Invalid count")
    x["position"] = (x.well.str[1:].astype(int) - 1) % 6
    blank = x[x.sample_id.isna()]
    solvent = blank.groupby("plate").cells.agg(["median", "size"])
    ok = solvent["size"].ge(20) & solvent["median"].gt(0)
    x["background"] = x.plate.map(solvent["median"].where(ok))
    x["ratio"] = x.cells / x.background
    pos = blank.groupby(["plate", "position"]).cells.agg(["median", "size"])
    x = x.join(
        pos["median"]
        .where(pos["size"].eq(4) & pos["median"].gt(0))
        .rename("pos_control"),
        on=["plate", "position"],
    )
    x["pos_ratio"] = x.cells / x.pos_control
    controls = x[x.sample_id.isna() | x.sample_id.isin(SPECIAL)].copy()
    controls["sample_id"] = controls.sample_id.fillna("DMSO")
    rows = x.merge(panel[["sample_id", "key"]], on="sample_id", validate="m:1")
    rows["step"] = np.argmin(abs(rows.stock.to_numpy()[:, None] - DOSE), axis=1)
    rows["level"] = DOSE[rows.step]
    if rows.duplicated(["key", "plate", "step"]).any() or not np.allclose(
        rows.stock, rows.level, atol=1e-6, rtol=0
    ):
        raise ValueError("Image level mismatch")
    return rows, controls


def summarize(wells):
    t = wells.copy()
    for field, name, cut in [
        ("ratio", "low", 0.8),
        ("ratio", "severe", 0.7),
        ("pos_ratio", "position_low", 0.8),
    ]:
        t[name] = t[field].lt(cut).where(t[field].notna(), np.nan).astype(float)
    agg = (
        t.groupby(["key", "step", "level"])
        .agg(
            n=("ratio", "count"),
            batches=("batch", "nunique"),
            ratio=("ratio", "median"),
            lowest=("ratio", "min"),
            highest=("ratio", "max"),
            below=("low", "sum"),
            severe=("severe", "sum"),
            pos_n=("pos_ratio", "count"),
            positions=("position_low", "sum"),
            pos_ratio=("pos_ratio", "median"),
        )
        .reset_index()
    )
    for name, count, metric, crit, amount in [
        ("warning", "n", "ratio", 0.8, "below"),
        ("warning70", "n", "ratio", 0.7, "severe"),
        ("adjusted", "pos_n", "pos_ratio", 0.8, "positions"),
    ]:
        flag = (agg[metric] < crit) & (2 * agg[amount] > agg[count])
        agg[name] = np.where(agg[count] < 2, -1, flag.astype(int))
    agg["every"] = np.where(agg.n < 2, -1, agg.highest.lt(0.8).astype(int))
    agg["three"] = np.where(agg.n < 3, -1, agg.warning)
    return agg


def process(stage, check):
    if stage == "register":
        return register(check)
    if stage == "listed":
        from rank_images import verify

        verify()
    panel = load_panel()
    subset = panel[panel.role.eq("development").eq(stage == "development")]
    rows, ctrl = observed(subset)
    save("controls.csv.gz", ctrl, check or stage == "listed")
    save(stage + "_wells.csv.gz", rows, check)
    agg = summarize(rows)
    if len(agg) != 6 * len(subset):
        raise ValueError("Missing entire group")
    save(stage + ".csv", agg, check)
    print(
        stage, len(subset), "drugs", len(rows), "wells", agg.n.value_counts().to_dict()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("register", "development", "listed"))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    process(a.stage, a.check)
