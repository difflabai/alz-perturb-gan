"""Create model inputs and training labels. Never join listed outcomes here."""

import argparse

import numpy as np

from fixed import (
    FEATURES,
    HERE,
    LEVEL,
    LINE,
    STUDY,
    emit,
    frame,
    universe,
)

PAIR = ["key", "purpose", "low", "high", "scope"]
METHODS = ["first_direct", "later_direct", "first_separate", "later_separate"]


def aggregate(z):
    if not z[["pert_dose", *METHODS]].notna().all().all():
        raise ValueError("Missing reading")
    g = PAIR + ["line"]
    if (
        not z.groupby(g).pert_dose.nunique().eq(2).all()
        or z.duplicated(g + ["pert_dose"]).any()
        or not (
            (z.pert_dose.eq(z.low) | z.pert_dose.eq(z.high)) & z.low.mul(2).le(z.high)
        ).all()
        or z.line.eq(LINE).any()
        or (z.plates < 2).any()
    ):
        raise ValueError("Invalid source")
    if z.duplicated(["key", "line", "scope", "purpose", "pert_dose"]).any():
        raise ValueError("Multiple copies")
    # Weakest reading within a line. Average or take the median *across* lines.
    a = z.groupby(g, as_index=False)[METHODS].min()
    a["min_direct"] = a[METHODS[:2]].min(axis=1)
    a["min_pg"] = a[METHODS[2:]].min(axis=1)
    a["positive"] = a.min_direct.gt(0)
    cut = frame("individual_wells/cutoffs.csv").set_index("view").cutoff
    a["cleared"] = a.min_direct.gt(cut.direct)
    a["joint"] = a.cleared & a.min_pg.gt(cut.separate)
    t = (
        a.groupby(PAIR)
        .agg(
            n=("line", "size"),
            Median=("min_direct", "median"),
            Mean=("min_direct", "mean"),
            Max=("min_direct", "max"),
            First=("first_direct", "mean"),
            Rest=("later_direct", "mean"),
            Generated=("min_pg", "mean"),
            cleared=("cleared", "sum"),
            joint=("joint", "sum"),
            positive=("positive", "sum"),
        )
        .reset_index()
    )
    t["Share positive"] = t.positive / t.n
    if t.duplicated(["key", "purpose", "scope"]).any():
        raise ValueError("Ambiguous task")
    return t


def target(rows, development):
    if (
        not (rows.fold.ge(0) if development else rows.fold.eq(-1)).all()
        or not rows.status.eq("entered").all()
    ):
        raise ValueError("Unknown split")
    file = ("wider_plates" if development else "individual_wells") + "/levels.csv.gz"
    cols = (
        LEVEL
        + [
            "plates",
            "growth",
            "first",
            "later_direct",
            "first_pg",
            "later_separate",
            "adjusted_direct",
            "direct",
            "anchor",
            "panel",
        ]
        + ["held" if development else "role"]
    )
    s = frame(file, usecols=cols)
    if development:
        s = s[s.held.eq(0)]
    else:
        s = s[s.role.eq("listed")]
    t = rows[["key"]].reset_index(drop=True)
    for label in ["low", "high"]:
        want = rows[["key", label]].rename(columns={label: "pert_dose"})
        z = want.merge(s, on=LEVEL, validate="1:1", how="left")
        if not t.key.equals(z.key) or not z.plates.ge(2).all():
            raise ValueError("Missing endpoint")
        for col in [
            "first",
            "later_direct",
            "first_pg",
            "later_separate",
            "adjusted_direct",
            "direct",
            "plates",
            "growth",
            "anchor",
            "panel",
        ]:
            t[label + "_" + col] = z[col]
    for field, features in [
        ("minimum", ["first", "later_direct"]),
        ("generated", ["first_pg", "later_separate"]),
        ("solvent", ["adjusted_direct"]),
        ("average", ["direct"]),
    ]:
        t[field] = t[[p + "_" + f for p in ["low", "high"] for f in features]].min(
            axis=1, skipna=False
        )
    if not np.isfinite(t[["minimum", "generated", "average"]]).all().all():
        raise ValueError("Nonfinite labels")
    return t


def inputs(check=False):
    z = frame(HERE / "lines.csv.gz")
    raw = aggregate(z)
    emit("sources.csv", raw, check)
    t = raw[raw.purpose.eq("benchmark") & raw.scope.eq("all")]
    g = frame(HERE / "cohort.csv")
    g = g[g.status.eq("entered")].sort_values("key").reset_index(drop=True)
    u = g[["key", "family", "fold", "low", "high", "lines"]].merge(
        t, on=["key", "low", "high"], how="left", validate="1:1"
    )
    if not u.n.eq(u.lines).all() or u.n.lt(3).any():
        raise ValueError("Ineligible match")
    h = universe()
    u = u.merge(
        h[["key", "family", "fold", *FEATURES[:10]]],
        on=["key", "family", "fold"],
        validate="1:1",
    )
    dev = g[g.fold.ge(0)]
    y = target(dev, True)
    u = u.merge(y[["key", "minimum"]], on="key", how="left", validate="1:1").rename(
        columns={"minimum": "label"}
    )
    if (
        len(u) != len(g)
        or not u.key.is_monotonic_increasing
        or not u.label.isna().equals(u.fold.eq(-1))
        or not np.isfinite(u[FEATURES]).all().all()
    ):
        raise ValueError("Wrong features")
    u = u[["key", "family", "fold", "low", "high", "n", "Max", *FEATURES, "label"]]
    emit("features.csv", u, check)
    print(
        STUDY, len(u), len(dev), u.label.isna().sum(), u[u.fold.eq(-1)].family.nunique()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    inputs(**vars(p.parse_args()))
