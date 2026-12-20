"""Open held plates, audit old projections and test repeated levels before growth."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from repeat_measures import (
    ALL,
    PLATE,
    collect,
    frozen,
    group,
    material,
    scores,
    solvent,
    verify_legacy,
)
from repeat_roster import ADD, DOSE, LEVEL, OLD, OUT, D, read, roster, save


def cohort(allocation, src, folder, old, axes):
    p, z = collect(allocation, src, folder, old, later=True)
    c = read(folder / "solvents.csv") if src == OLD else read(ADD + "solvents.csv.gz")
    c = c[c.study == D].copy()
    if c.empty or not c.qc_pass.isin([0, 1]).all():
        raise ValueError("Wrong solvent input")
    names, count, centre = solvent(folder, c, old.index)
    np.testing.assert_array_equal(p.controls, p.rna_plate.map(count).fillna(0))
    use = p.controls >= 4
    ix = pd.Index(names).get_indexer(p.loc[use, "rna_plate"])
    if min(ix) < 0:
        raise ValueError("Missing controls")
    v = z[use] - centre[ix]
    adj = read(
        src + "plates.csv.gz", PLATE + ["adjusted_direct", "adjusted_separate"]
    ).rename(columns={"adjusted_direct": "direct", "adjusted_separate": "separate"})
    verify_legacy(p.loc[use].reset_index(drop=True), v, old, adj)
    scored = p.join(scores(z, old.index, axes))
    solvent_scores = scores(v, old.index, axes)
    for k in ALL:
        scored.loc[use, "adjusted_" + k] = solvent_scores[k].to_numpy()
    test = scored.role.ne("calibration")
    by, means = group(scored[test], z[test], LEVEL)
    levels = by.join(scores(means, old.index, axes))
    later = scored.role.eq("later")
    b, u = group(scored[later], z[later], LEVEL)
    levels = levels.merge(
        b.join(scores(u, old.index, axes).add_prefix("later_")),
        on=LEVEL,
        how="left",
        validate="1:1",
    )
    return scored[test], levels


def lowest(t):
    z = t.groupby(LEVEL)
    a = z[ALL].min().add_prefix("min_")
    b = z[["adjusted_" + k for k in ALL]].min().add_prefix("min_")
    b.loc[z.controls.min() < 4] = np.nan
    return (
        a.join(b)
        .join(z.controls.min().rename("min_controls"))
        .join(z.most.min().rename("profile_support"))
        .reset_index()
    )


def compare(x, cut, methods, prefix=""):
    a = x.copy()
    valid = a.plates >= 2
    for k in methods:
        a[prefix + k + "_average"] = a[k] > cut[k]
        a[prefix + k + "_repeat"] = (
            valid & a[prefix + k + "_average"] & (a["min_" + k] > cut[k])
        )
        a[prefix + k + "_adjusted"] = valid & (a["min_adjusted_" + k] > cut[k])
    return a


def level_tables(x, plates, full):
    first = read(OUT / "first.csv.gz")
    f = plates[plates.order == 1].set_index(LEVEL).sort_index()
    saved = first.set_index(LEVEL).sort_index()
    pd.testing.assert_index_equal(f.index, saved.index)
    pd.testing.assert_series_equal(f.rna_plate, saved.rna_plate)
    np.testing.assert_allclose(f[ALL], saved[ALL], rtol=0, atol=1e-12)
    v = x[x.set == "test"].merge(full, on=LEVEL, validate="1:1")
    if len(v) != len(f) or not v.plates.ge(2).equals(v.later_direct.notna()):
        raise ValueError("Repeat accounting")
    a = v.merge(lowest(plates), on=LEVEL, validate="1:1")
    a = a.merge(saved[ALL].add_prefix("first_").reset_index(), on=LEVEL, validate="1:1")
    cut = read(OUT / "cutoffs.csv").set_index("method").cut
    a = compare(a, cut, ALL)
    g = LEVEL + ["growth", "anchor", "panel", "A549", "lines"]
    labels = [read(src + "levels.csv.gz", g) for src in (OLD, ADD)]
    labels[0] = labels[0][labels[0].key.isin(x.key[x.origin == "listed"])]
    growth = pd.concat(labels, ignore_index=True)
    a = a.merge(growth, on=LEVEL, validate="1:1", how="left")
    if len(a) != len(f) or not a.growth.isin(["warning", "unknown", "clear"]).all():
        raise ValueError("Missing growth flags")
    return a.sort_values(LEVEL, ignore_index=True)


def pair_table(z):
    cols = ["key", "name", "origin", "block", "peak", "rule", "inchikey", "stage"]
    both = z[z.high == 1].set_index("key")
    q = z[z.low == 1].set_index("key")
    h = both.loc[q.index]
    if (
        not h.index.is_unique
        or not q.index.is_unique
        or not (q[DOSE] <= h[DOSE] / 2).all()
        or not (h[DOSE] <= h.peak).all()
    ):
        raise ValueError("Pair assignment failed")
    t = h.reset_index()[cols].set_index("key")
    cut = read(OUT / "cutoffs.csv").set_index("method").cut
    for level, b in [("high", h), ("low", q)]:
        t = t.join(
            b[
                [
                    DOSE,
                    "plates",
                    "growth",
                    "anchor",
                    "min_controls",
                    "profile_support",
                    "panel",
                    "A549",
                    "lines",
                ]
            ].add_prefix(level + "_")
        )
    t["replicated"] = (h.plates >= 2) & (q.plates >= 2)
    t["solvents"] = (h.min_controls >= 4) & (q.min_controls >= 4)
    t["growth_warning"] = h.growth.eq("warning") | q.growth.eq("warning")
    t["growth_known"] = ~(h.growth.eq("unknown") | q.growth.eq("unknown"))
    t["two_anchors"] = (
        h.anchor.notna() & q.anchor.notna() & ~np.isclose(h.anchor, q.anchor)
    )
    t["growth_clear"] = h.growth.eq("clear") & q.growth.eq("clear") & t.two_anchors
    extras = {}
    for k in ALL:
        for axis in ["first_", "later_", "", "min_", "min_adjusted_"]:
            extras[axis + k] = np.minimum(h[axis + k], q[axis + k])
        for stage in ("average", "repeat", "adjusted"):
            extras[k + "_" + stage] = h[k + "_" + stage] & q[k + "_" + stage]
    t = t.join(pd.DataFrame(extras))
    for pre in ["", "air_"] if D == "copd" else [""]:
        one, two = pre + "direct", pre + "generated"
        t[pre + "margin"] = np.minimum(t[one] - cut[one], t[two] - cut[two])
        t[pre + "first_margin"] = np.minimum(
            t["first_" + one] - cut[one], t["first_" + two] - cut[two]
        )
        t[pre + "min_margin"] = np.minimum(
            t["min_" + one] - cut[one], t["min_" + two] - cut[two]
        )
        t[pre + "joint_average"] = t[one + "_average"] & t[two + "_average"]
        t[pre + "joint_repeat"] = t[one + "_repeat"] & t[two + "_repeat"]
        t[pre + "vehicle"] = (
            t[pre + "joint_repeat"] & t[one + "_adjusted"] & t[two + "_adjusted"]
        )
        t[pre + "follow"] = t[pre + "vehicle"] & t.growth_clear
    return t.reset_index().sort_values(
        ["first_margin", "key"], ascending=[False, True], ignore_index=True
    )


def run(listed, wide, check):
    frozen()
    x = roster()
    save("allocation.csv.gz", x, True)
    old, axes = material()
    p, a = cohort(x, OLD, listed, old, axes)
    b, c = cohort(x, ADD, wide, old, axes)
    plates = pd.concat([p, b], ignore_index=True).sort_values(
        [*LEVEL, "order"], ignore_index=True
    )
    v = level_tables(x, plates, pd.concat([a, c], ignore_index=True))
    y = pair_table(v)
    for n, frame in [("plates", plates), ("levels", v), ("exposure", y)]:
        save(n + ".csv.gz", frame, check)
    print(D, len(plates), len(v), len(y), len(y[y.replicated]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("listed", type=Path)
    p.add_argument("wide", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
