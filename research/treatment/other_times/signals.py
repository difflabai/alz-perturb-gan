"""Measure alternative time points with the existing drug and disease references."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [
    str(ROOT / p) for p in ("individual_wells", "wider_plates", "repurpose")
]
from project import group, project, views
from review import growth
from roster import REPOS, read
from tables import emit, frame, rank

STUDY = next(k for k, v in REPOS.items() if v.resolve() == ROOT)
PINS = {
    "instances": "cd010a0429f8600c5b398c045ffece4f5a09dae86f114dd94416cfb29215d16e",
    "controls": "ac026070e29fbce7dc9325a474fd8ac3535954fa31a10c93d2714bcc7fdc4537",
}
VIEWS = ("direct", "separate")
KEY = ["key", "pert_time", "pert_dose"]


def inputs(folder, name, wanted, genes):
    with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
        x = f["values"]
        if (
            x.shape != (len(f["ids"]), 978)
            or x.dtype != np.float32
            or hashlib.sha256(x.tobytes()).hexdigest() != PINS[name]
        ):
            raise ValueError("expression archive")
        if not np.isfinite(x).all() or (x == -666).any():
            raise ValueError("unavailable data")
        ids = pd.Index(f["ids"])
        if not ids.is_unique or not wanted.is_unique:
            raise ValueError("identity")
        np.testing.assert_array_equal(genes, f["genes"])
        indices = ids.get_indexer(wanted)
        if min(indices) < 0:
            raise ValueError("unmatched sample")
        return x[indices].astype(np.float64)


def directions(x, d):
    score = views(x, d)
    if STUDY != "alz":
        from other_views import axis

        score = score.join(axis(x, d, STUDY))
    return score


def solvent(c, y, d):
    names = ["pert_time", "rna_plate"]
    ctrl, u = group(c, y, [*names, "rna_well"])
    base, centre = group(ctrl, u, names)
    n = ctrl.groupby("rna_plate").size()
    ctrl = ctrl.join(views(u, d))
    ctrl["plate_size"] = ctrl.rna_plate.map(n)
    if not base.rna_plate.is_unique:
        raise ValueError("times merged")
    return ctrl, base, centre, n


def summarize(w, x, ctrl, d):
    # First average technical detections for the same well. Each plate then gets equal weight.
    if len(w) != len(x) or not w.qc_pass.eq(1).all() or not w.sample_id.is_unique:
        raise ValueError("well order")
    _, base, centre, num = ctrl
    by = [*KEY, "rna_plate"]
    wells, u = group(w, x, [*by, "rna_well"])
    p, z = group(wells, u, by)
    p = p.join(w.groupby(by).size().rename("detections"), on=by)
    p = p.join(wells.groupby(by).size().rename("wells"), on=by)
    p = p.join(directions(z, d))
    p["controls"] = p.rna_plate.map(num).fillna(0).astype(int)
    valid = p.controls.ge(4)
    lookup = pd.Index(base.rna_plate).get_indexer(p.loc[valid, "rna_plate"])
    if (lookup < 0).any() or not valid.any():
        raise ValueError("no solvent")
    adjusted = z[valid] - centre[lookup]
    for field in VIEWS:
        p["adjusted_" + field] = np.nan
        p.loc[valid, "adjusted_" + field] = project(adjusted, d[field].to_numpy())
    p["rank"] = p.rna_plate.map(rank)
    levels, v = group(p, z, KEY)
    levels = levels.join(directions(v, d))
    b, u = group(p[valid].reset_index(drop=True), adjusted, KEY)
    full = p.groupby(KEY).controls.min().ge(4)
    b = b.join(views(u, d, "adjusted_"))
    b = b[full.loc[b.set_index(KEY).index].to_numpy()]
    levels = levels.merge(b, on=KEY, how="left", validate="1:1")
    later = p.groupby(KEY)["rank"].transform("min").ne(p["rank"])
    rest, r = group(p, z, KEY, later)
    levels = levels.merge(
        rest.join(views(r, d, "later_")), on=KEY, how="left", validate="1:1"
    )
    p = p.sort_values([*KEY, "rank", "rna_plate"])
    q = p.groupby(KEY).agg(
        plates=("rna_plate", "size"),
        wells=("wells", "sum"),
        detections=("detections", "sum"),
        min_direct=("direct", "min"),
        min_separate=("separate", "min"),
        min_controls=("controls", "min"),
        min_adjusted=("adjusted_direct", "min"),
        min_adjusted_pg=("adjusted_separate", "min"),
        first=("direct", "first"),
        first_pg=("separate", "first"),
    )
    q.loc[q.min_controls.lt(4), ["min_adjusted", "min_adjusted_pg"]] = np.nan
    if STUDY != "alz":
        q["other_yes"] = p.groupby(KEY).consistent.sum()
    levels = levels.merge(q, on=KEY, validate="1:1")
    if int(levels.detections.sum()) != len(w) or not levels.later_direct.isna().equals(
        levels.plates.eq(1)
    ):
        raise ValueError("grouping")
    if not levels.adjusted_direct.isna().equals(levels.min_controls.lt(4)):
        raise ValueError("adjustment")
    return p, levels


def healthier(levels, items):
    # Main and wider panels have separate growth ledgers. Keep test provenance.
    fields = ["key", "pert_dose"]
    anchors = levels[fields].drop_duplicates()
    listed = frame(ROOT / "growth_panels/prism.csv").assign(
        identity="full", screen="PRISM secondary"
    )
    wider = frame(ROOT / "wider_plates/growth.csv.gz")
    k = items[items.panel.eq("listed")].key
    all_growth = pd.concat([listed[listed.key.isin(k)], wider[~wider.key.isin(k)]])
    joined = growth(all_growth, anchors, STUDY == "copd")
    joined = joined.rename(columns={"panel": "panel_growth"})
    return levels.merge(joined, on=fields, how="left", validate="m:1").merge(
        items, on="key", validate="m:1"
    )


def cutoffs(levels, ctrl):
    known = frame(ROOT / "individual_wells/cutoffs.csv").set_index("view")
    rows = []
    for hours, f in levels.groupby("pert_time", sort=True):
        drug = f[f.panel.eq("development") & f.pert_dose.eq(10)]
        c = ctrl.loc[ctrl.pert_time.eq(hours)]
        if len(drug) != drug.key.nunique():
            raise ValueError("calibration")
        for field in VIEWS:
            cut = known.loc[field, "cutoff"]
            alt = (
                max(0.05, float(np.quantile(drug[field], 0.90)))
                if len(drug) >= 50
                else np.nan
            )
            rows.append(
                {
                    "hours": hours,
                    "view": field,
                    "development": len(drug),
                    "old_cutoff": cut,
                    "time_cutoff": alt,
                    "solvent_wells": len(c),
                    "solvent_plates": c.rna_plate.nunique(),
                    "above_old": c[field].gt(cut).sum(),
                    "above_time": c[field].gt(alt).sum()
                    if np.isfinite(alt)
                    else np.nan,
                    "plate_level_units": f.plates.sum(),
                    "levels": len(f),
                    "single_plate": f.plates.eq(1).sum(),
                    "unadjusted": f.min_controls.lt(4).sum(),
                }
            )
    return pd.DataFrame(rows)


def run(cache, check):
    d = frame(ROOT / "repurpose/contrasts.csv.gz")
    c = read(HERE / "solvents.csv.gz")
    w = read(HERE / "wells.csv.gz")
    if not c.qc_pass.eq(1).all() or set(c.sample_id) & set(w.sample_id):
        raise ValueError("solvent roster")
    ctrl = solvent(c, inputs(cache, "controls", c.sample_id, d.gene), d)
    info = w[["key", "name", "inchikey", "panel", "group"]].drop_duplicates()
    if not info.key.is_unique or not info.inchikey.is_unique:
        raise ValueError("repeated drug")
    p, levels = summarize(w, inputs(cache, "instances", w.sample_id, d.gene), ctrl, d)
    data = healthier(levels, info)
    for file, table in [
        ("controls.csv.gz", ctrl[0]),
        ("plates.csv.gz", p),
        ("levels.csv.gz", data),
        ("cutoffs.csv", cutoffs(data, ctrl[0])),
    ]:
        emit(HERE / file, table, check)
    print(STUDY, len(w), len(p), len(levels), len(info), len(ctrl[0]))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cache", type=Path)
    a.add_argument("--write", action="store_true")
    args = a.parse_args()
    run(args.cache, not args.write)
