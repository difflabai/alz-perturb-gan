"""Reduce the registered wells to one profile per RNA plate and per level."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SHARED = Path(os.environ["LUNG"]) / "research" / "treatment"
sys.path[:0] = [str(SHARED / "individual_wells"), str(SHARED / "repurpose")]
from locked_wells import verify
from other_views import axis
from project import group, project, treatment, views
from review import growth
from roster import REPOS, read
from tables import LEVEL, emit, frame, rank

PINS = {
    "instances": "fce216d91fb687effe8f8a13945a980887ac9f736fece78465fa20cfac495c2e",
    "controls": "67a7117e7b27afe3fe906cb2b363145b2987dca0bf78bf929b99eda5d65620f1",
}
PRISM = "209e65bd0d47009771c9a29159058c862d845e61eb5ce907b6fe2a83dd98a867"
VALID = {"consistent", "supported by earlier structure"}


def matrix(cache, label, expected):
    with np.load(cache / (label + ".npz"), allow_pickle=False) as arch:
        x, ids, g = arch["values"], arch["ids"], arch["genes"]
    if x.dtype != np.float32 or hashlib.sha256(x.tobytes()).hexdigest() != PINS[label]:
        raise ValueError("Changed expression matrix")
    if not np.isfinite(x).all() or (x == -666).any():
        raise ValueError("Invalid values")
    if (
        x.shape != (len(ids), 978)
        or len(set(g)) != 978
        or sorted(expected) != list(ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Changed IDs")
    return x, pd.Index(ids), g


def take(arch, wanted, genes):
    x, ids, g = arch
    np.testing.assert_array_equal(g, genes)
    ix = ids.get_indexer(wanted)
    if not wanted.is_unique or min(ix) < 0:
        raise ValueError("Missing sample")
    return x[ix].astype(np.float64)


def plate_views(c, y, d):
    ctrl, u = group(c, y, ["rna_plate", "rna_well"], c.qc_pass.eq(1))
    base, centre = group(ctrl, u, ["rna_plate"])
    n = ctrl.groupby("rna_plate").size()
    ctrl = ctrl.join(views(u, d))
    ctrl["plate_size"] = ctrl.rna_plate.map(n)
    return ctrl, base, centre, n


def scores(study, x, d):
    table = views(x, d)
    if study != "alz":
        table = table.join(axis(x, d, study))
    return table


def split(w, x, ctrl, d, study):
    _, base, centre, n = ctrl
    passing = w.qc_pass.eq(1)
    p, z = treatment(w, x, passing)
    p = p.join(scores(study, z, d))
    p["controls"] = p.rna_plate.map(n).fillna(0).astype(int)
    good = p.controls.ge(4)
    ix = pd.Index(base.rna_plate).get_indexer(p.loc[good, "rna_plate"])
    if min(ix) < 0:
        raise ValueError("Missing controls")
    corrected = z[good] - centre[ix]
    for col in ("direct", "separate"):
        p["adjusted_" + col] = np.nan
        p.loc[good, "adjusted_" + col] = project(corrected, d[col].to_numpy())
    p["rank"] = p.rna_plate.map(rank)
    levels, a = group(p, z, LEVEL)
    levels = levels.join(scores(study, a, d))
    count = p.groupby(LEVEL).size()
    b, y = group(p[good].reset_index(drop=True), corrected, LEVEL)
    valid = p[good].groupby(LEVEL).size()
    complete = valid.eq(count.loc[valid.index])
    adj = b.join(views(y, d, "adjusted_"))[complete.to_numpy()]
    levels = levels.merge(adj, on=LEVEL, how="left", validate="1:1")
    later = p.groupby(LEVEL)["rank"].transform("min").ne(p["rank"])
    rest, r = group(p, z, LEVEL, later)
    levels = levels.merge(
        rest.join(views(r, d, "later_")), on=LEVEL, how="left", validate="1:1"
    )
    p = p.sort_values([*LEVEL, "rank", "rna_plate"])
    q = p.groupby(LEVEL).agg(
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
        best_profile=("most", "max"),
        worst_profile=("least", "min"),
    )
    q.loc[q.min_controls.lt(4), ["min_adjusted", "min_adjusted_pg"]] = np.nan
    if study != "alz":
        q["other_yes"] = p.groupby(LEVEL).consistent.sum()
    levels = levels.merge(q, on=LEVEL, validate="1:1")
    if int(levels.detections.sum()) != int(
        passing.sum()
    ) or not levels.later_direct.isna().equals(levels.plates.eq(1)):
        raise ValueError("aggregation error")
    return p, levels


def study_scores(study, inst, sol, growth_rows, check):
    root = REPOS[study]
    verify(root / "individual_wells")
    folder = root / "wider_plates"
    d = frame(root / "repurpose/contrasts.csv.gz")
    w = read(folder / "wells.csv.gz")
    c = read(folder / "solvents.csv.gz")
    identity = read(folder / "materials.csv.gz")
    pair = identity[["key", "pert_id", "decision"]]
    assigned = w[["key", "pert_id", "sample_id", "pert_dose", "qc_pass"]].merge(
        pair, on=["key", "pert_id"], how="left", validate="m:1"
    )
    if assigned.decision.isna().any() or not assigned.sample_id.equals(w.sample_id):
        raise ValueError("missing material")
    held = assigned[~assigned.decision.isin(VALID) & assigned.qc_pass.eq(1)][
        LEVEL
    ].drop_duplicates()
    ctrl = plate_views(c, take(sol, c.sample_id, d.gene), d)
    emit(folder / "controls.csv.gz", ctrl[0], check)
    plates, levels = split(w, take(inst, w.sample_id, d.gene), ctrl, d, study)
    levels = levels.merge(held.assign(held=1), on=LEVEL, how="left", validate="1:1")
    levels["held"] = levels.held.fillna(0).astype(int)
    if len(held) != int(levels.held.sum()):
        raise ValueError("untracked material")
    old = frame(root / "extended/concentrations.csv.gz")
    old = old[old.key.isin(w.key)].copy()
    match = levels.merge(
        old[LEVEL + ["score", "records", "growth", "anchor"]].rename(
            columns={"growth": "old_growth", "anchor": "old_anchor"}
        ),
        on=LEVEL,
        how="outer",
        validate="1:1",
        indicator=True,
    )
    if not match._merge.eq("both").equals(match.score.notna() & match.plates.notna()):
        raise ValueError("unusable combination")
    if not set(match.key) == set(w.key):
        raise ValueError("unmatched drugs")
    measured = growth_rows[growth_rows.key.isin(w.key)].copy()
    emit(folder / "growth.csv.gz", measured, check)
    matched = growth(measured, match, study == "copd")
    seen = matched.old_growth.notna()
    if not matched.loc[seen, "old_growth"].equals(matched.loc[seen, "growth"]):
        raise ValueError("growth mismatch")
    np.testing.assert_array_equal(
        matched.loc[seen, "old_anchor"].to_numpy(),
        matched.loc[seen, "anchor"].to_numpy(),
    )
    matched = matched.rename(columns={"_merge": "availability"}).sort_values(LEVEL)
    emit(folder / "plates.csv.gz", plates, check)
    emit(folder / "levels.csv.gz", matched, check)
    print(
        study,
        len(plates),
        len(levels),
        len(held),
        matched.availability.value_counts().to_dict(),
        flush=True,
    )


def run(cache, gfile, check):
    if hashlib.sha256(gfile.read_bytes()).hexdigest() != PRISM:
        raise ValueError("growth source")
    growth_rows = frame(gfile)

    def all_samples(label):
        return [
            x
            for root in REPOS.values()
            for x in read(root / "wider_plates" / (label + ".csv.gz")).sample_id
        ]

    inst = matrix(cache, "instances", all_samples("wells"))
    sol = matrix(cache, "controls", all_samples("solvents"))
    for study in REPOS:
        study_scores(study, inst, sol, growth_rows, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("growth", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.cache, args.growth, args.check)
