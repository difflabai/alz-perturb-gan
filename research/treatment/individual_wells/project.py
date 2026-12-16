"""Project individual L1000 observations onto the fixed disease directions."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from roster import REPOS, read
from tables import LEVEL, VIEWS, emit, frame, rank, reference, tables

PINS = {
    "instances": "2f0a16f5885ee91a48aa3ec022e746337c58c1e81a2691d4791b344fbf1b81c3",
    "profiles": "6d90d8b41b31ab525df684ae4a4b39bf147d6ae2886199e5ca6fe4682f9ad3c4",
    "controls": "67a7117e7b27afe3fe906cb2b363145b2987dca0bf78bf929b99eda5d65620f1",
}
PLATE = [*LEVEL, "rna_plate"]


def matrix(cache, which, wanted, genes):
    with np.load(cache / (which + ".npz"), allow_pickle=False) as data:
        x = data["values"]
        if hashlib.sha256(x.tobytes()).hexdigest() != PINS[which]:
            raise ValueError("Input matrix changed " + which)
        if x.dtype != np.float32 or not np.isfinite(x).all() or (x == -666).any():
            raise ValueError("Check expression values")
        np.testing.assert_array_equal(genes, data["genes"])
        index = pd.Index(data["ids"]).get_indexer(wanted)
        if index.min() < 0 or not wanted.is_unique:
            raise ValueError("Changed ids")
        return x[index].astype(np.float64)


def project(x, axis):
    columns = np.isfinite(axis)
    y = axis[columns]
    y = y - y.mean()
    v = x[:, columns]
    v = v - v.mean(axis=1, keepdims=True)
    if not np.linalg.norm(y) > 0:
        raise ValueError("Empty contrast")
    result = -(v @ y) / (np.linalg.norm(y) * np.linalg.norm(v, axis=1))
    if not np.isfinite(result).all():
        raise ValueError("Bad profile")
    return result


def views(y, direction, prefix=""):
    return pd.DataFrame(
        {prefix + v: project(y, direction[v].to_numpy()) for v in VIEWS}
    )


def group(data, x, by, mask=None):
    if len(data) != len(x):
        raise ValueError("Misaligned")
    subset = pd.DataFrame(x)
    for col in by:
        subset[col] = data[col].to_numpy()
    if mask is not None:
        subset = subset[np.asarray(mask)]
    avg = subset.groupby(by, sort=True).mean()
    out = avg.index.to_frame(index=False)
    return out, avg.to_numpy()


def treatment(w, x, m):
    fields = ["rna_plate", "rna_well"]
    if w.groupby(fields)[LEVEL].nunique().max().max() > 1:
        raise ValueError("Conflicting treatments")
    wells, v = group(w, x, [*PLATE, "rna_well"], m)
    plate, z = group(wells, v, PLATE)
    counts = (
        w.loc[m]
        .groupby(PLATE)
        .agg(
            detections=("sample_id", "size"),
            wells=("rna_well", "nunique"),
            least=("profile_pass", "min"),
            most=("profile_pass", "max"),
        )
    )
    plate = plate.join(counts, on=PLATE, validate="1:1")
    if len(wells) != plate.wells.sum() or plate.detections.sum() != int(m.sum()):
        raise ValueError("Loss in aggregation")
    return plate, z


def projections(study, root, cache, check):
    from locked_wells import verify

    verify(root / "individual_wells")
    contrast = frame(root / "repurpose/contrasts.csv.gz")
    flat = read(cache / "wells.csv")
    w = flat[flat.study.eq(study)].copy().reset_index(drop=True)
    ctl = read(cache / "solvents.csv")
    c = ctl[ctl.study.eq(study)].copy().reset_index(drop=True)
    orig = read(root / "quality/wells.csv.gz")
    pd.testing.assert_frame_equal(
        w[w.role.eq("listed")][orig.columns], orig, check_exact=True
    )
    parents = reference(root)
    if set(w.key) != set(parents.key):
        raise ValueError("Different parent roster")
    if not c.qc_pass.isin([0, 1]).all() or not w.qc_pass.isin([0, 1]).all():
        raise ValueError("Invalid sample")
    if len(w.merge(c, on=["rna_plate", "rna_well"])):
        raise ValueError("Repeated sample across conditions")

    out = root / "individual_wells"
    y = matrix(cache, "controls", c.sample_id, contrast.gene)
    ctrl, U = group(c, y, ["rna_plate", "rna_well"], c.qc_pass.eq(1))
    ctrl = ctrl.join(views(U, contrast))
    base, centres = group(ctrl, U, ["rna_plate"])
    n = ctrl.groupby("rna_plate").size()
    ctrl["plate_size"] = ctrl.rna_plate.map(n)
    emit(out / "solvent_wells.csv.gz", ctrl, check)
    del y, U

    x = matrix(cache, "instances", w.sample_id, contrast.gene)
    m = w.qc_pass.eq(1)
    deriv = w.copy()
    for col in VIEWS:
        deriv[col] = np.nan
        deriv.loc[m, col] = project(x[m], contrast[col].to_numpy())
    emit(out / "well_scores.csv.gz", deriv, check)
    p, Z = treatment(w, x, m)
    p = p.join(views(Z, contrast))
    p["controls"] = p.rna_plate.map(n).fillna(0).astype(int)
    valid = p.controls.ge(4)
    lookup = pd.Index(base.rna_plate).get_indexer(p.loc[valid, "rna_plate"])
    if lookup.min() < 0:
        raise ValueError("Missing solvent")
    change = Z[valid] - centres[lookup]
    for col in VIEWS:
        p["adjusted_" + col] = np.nan
        p.loc[valid, "adjusted_" + col] = project(change, contrast[col].to_numpy())
    p["rank"] = p.rna_plate.map(rank)
    emit(out / "plates.csv.gz", p.sort_values([*LEVEL, "rank", "rna_plate"]), check)
    levels, A = group(p, Z, LEVEL)
    levels = levels.join(views(A, contrast))
    good_count = p.groupby(LEVEL).size()
    b, B = group(p[valid].reset_index(drop=True), change, LEVEL)
    # Subtract solvent only for a complete set of plates at a level.
    have = p[valid].groupby(LEVEL).size()
    ok = have.eq(good_count.loc[have.index])
    b = b.join(views(B, contrast, "adjusted_"))[ok.to_numpy()]
    levels = levels.merge(b, on=LEVEL, how="left", validate="1:1")
    for status, name in [(1, "accepted"), (0, "rejected")]:
        a, Y = treatment(w, x, m & w.profile_pass.eq(status))
        selected, vals = group(a, Y, LEVEL)
        selected[name + "_plates"] = a.groupby(LEVEL).size().to_numpy()
        selected[name] = project(vals, contrast.direct.to_numpy())
        levels = levels.merge(selected, on=LEVEL, how="left", validate="1:1")
    later = p.groupby(LEVEL)["rank"].transform("min").ne(p["rank"])
    remain, values = group(p, Z, LEVEL, later)
    levels = levels.merge(
        remain.join(views(values, contrast, "later_")),
        on=LEVEL,
        how="left",
        validate="1:1",
    )

    s = (
        w.drop_duplicates("sig_id")[[*LEVEL, "sig_id", "profile_pass"]]
        .copy()
        .reset_index(drop=True)
    )
    profiles = matrix(cache, "profiles", s.sig_id, contrast.gene)
    accepted = s.profile_pass.eq(1)
    for col in VIEWS:
        s[col] = np.nan
        s.loc[accepted, col] = project(profiles[accepted], contrast[col].to_numpy())
    emit(out / "profiles.csv.gz", s, check)
    xkeys, avg = group(s, profiles, LEVEL, accepted)
    xkeys = xkeys.join(views(avg, contrast, "combined_"))
    levels = levels.merge(xkeys, on=LEVEL, how="outer", validate="1:1").sort_values(
        LEVEL
    )
    emit(out / "averages.csv.gz", levels, check)
    tables(out, check)
    print(study, len(p), len(levels), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for tag, path in REPOS.items():
        projections(tag, path, args.cache, args.check)
