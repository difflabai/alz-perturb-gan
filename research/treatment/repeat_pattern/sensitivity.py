"""Examine plate order, plate omissions and agreement within finer cell labels."""

import argparse

import numpy as np
import pandas as pd

from assess_repeats import MAIN, SAME, SG, N, load, resample
from data import BASE, BIN, KEY, STUDY, UNIT, read, write
from lock import BLOOD, FAVORITES, HIGH, panels

LABEL = "cell_mfc_name"
METHODS = FAVORITES


def joins(df, labels):
    s = df.merge(
        labels[["rna_plate", LABEL, "project_code"]],
        on="rna_plate",
        how="left",
        validate="m:1",
    )
    if s[LABEL].isna().any() or not s.project.eq(s.project_code).all():
        raise ValueError("Label match")
    return s


def all_cells(labels, verify):
    wells = read(
        "../equal_repeats/plates.csv.gz",
        usecols=["project", "direct", "separate", *KEY[:-1]],
    )
    wells = joins(wells, labels)
    levels = read(
        "../equal_repeats/levels.csv.gz",
        usecols=UNIT + ["growth", "name", "within", "plates", "positive", "result"],
    )
    tests = read("../equal_repeats/testing.csv", usecols=["key", "high_uM", "low_uM"])
    levels = levels[levels.within].merge(tests, on="key", validate="m:1")
    controls = read("../individual_wells/cutoffs.csv").set_index("view").cutoff
    matches = wells.merge(levels, on=UNIT, validate="m:1")
    matches["hit"] = matches.direct.gt(controls.direct)
    matches["agree"] = matches.hit & matches.separate.gt(controls.separate)
    g = matches.groupby(UNIT)
    if (
        not g.hit.transform("sum").eq(matches.positive).all()
        or not g.hit.transform("size").eq(matches.plates).all()
    ):
        raise ValueError("plate count")
    rows = []
    for _, group in matches.groupby(UNIT):
        one = group.iloc[0]
        for label, f in group.groupby(LABEL):
            rows.append(
                {
                    "key": one.key,
                    "name": one["name"],
                    "level": one.pert_dose,
                    "selection": "higher"
                    if one.pert_dose == one.high_uM
                    else "lower"
                    if one.pert_dose == one.low_uM
                    else "other",
                    "result": one.result,
                    "growth": one.growth,
                    "label": label,
                    "plates": len(f),
                    "projects": f.project.nunique(),
                    "positive": int(f.hit.sum()),
                    "agree": int(f.agree.sum()),
                    "mean_score": f.direct.mean(),
                    "all_labels": group[LABEL].nunique(),
                    "total_plates": len(group),
                    "total_positive": int(one.positive),
                }
            )
    tall = pd.DataFrame(rows)
    write("within_by_label.csv", tall, verify)
    output = []
    for (k, name), df in tall.groupby(["key", "name"]):
        top = df[df.selection == "higher"].set_index("label")
        low = df[df.selection == "lower"].set_index("label")
        common = top.index.intersection(low.index)
        repeated = [
            i for i in common if min(top.at[i, "plates"], low.at[i, "plates"]) >= 2
        ]
        direct = [
            i
            for i in repeated
            if min(top.at[i, "positive"], low.at[i, "positive"]) >= 2
        ]
        agreed = [i for i in direct if min(top.at[i, "agree"], low.at[i, "agree"]) >= 2]
        clear = [
            i for i in direct if top.at[i, "growth"] == low.at[i, "growth"] == "clear"
        ]
        output.append(
            {
                "key": k,
                "name": name,
                "levels": df.level.nunique(),
                "labels": df.label.nunique(),
                "multiple_labels": df.all_labels.gt(1).any(),
                "two_hits_somewhere": df.total_positive.ge(2).any(),
                "two_hits_same": df.positive.ge(2).any(),
                "pair": bool(len(top) and len(low)),
                "common": len(common),
                "repeated": len(repeated),
                "direct": len(direct),
                "agreed": len(agreed),
                "clear": len(clear),
            }
        )
    summary = pd.DataFrame(output)
    write("by_label.csv", summary, verify)
    print(
        STUDY,
        "within",
        len(summary),
        int(summary.pair.sum()),
        int(summary.repeated.gt(0).sum()),
        int(summary.direct.gt(0).sum()),
        int(summary.clear.gt(0).sum()),
    )


def all_pairs(x):
    a = x.reset_index(drop=True).copy()
    a["first"] = np.arange(len(a))
    right = a[[*BIN, "first", LABEL, "rna_plate", "direct", "hit"]].rename(
        columns={k: "next_" + k for k in ["first", LABEL, "rna_plate", "direct", "hit"]}
    )
    rows = a.merge(right, on=BIN, validate="m:m")
    rows = rows[rows.rna_plate.ne(rows.next_rna_plate)].reset_index(drop=True)
    assert len(rows) == (x.available - 1).sum()
    assert not rows.single.any()
    group = rows.groupby(BIN, sort=True)
    rows["cell_equal"] = rows[LABEL].eq(rows["next_" + LABEL])
    rows["mixed"] = group.cell_equal.transform("nunique").eq(2)
    rows["plus"] = rows.hit & rows.next_hit
    return rows


def fast_weights(v):
    # Reassign equal weight per drug, level within drug and plate side within level.
    a = v.groupby("key").pert_dose.transform("nunique")
    b = v.groupby(UNIT).side.transform("nunique")
    c = v.groupby(BIN).next_direct.transform("size")
    return 1 / (a * b * c)


def errors(p):
    w = fast_weights(p)
    np.testing.assert_allclose(w.groupby(p.key).sum(), 1.0)
    return (
        p[METHODS]
        .sub(p.next_direct, axis=0)
        .pow(2)
        .mul(w, axis=0)
        .groupby([p.family, p.key])
        .sum()
    )


def comparisons(s, panel):
    rows = []
    for focus, groups in [("eligible", s), ("matched", s[s.mixed])]:
        for mode, x in [
            ("all", groups),
            ("same", groups[groups.cell_equal]),
            ("different", groups[~groups.cell_equal]),
        ]:
            if x.empty:
                continue
            k = errors(x)
            families = k.index.get_level_values(0)
            mat = resample(families)
            diffs = mat @ (k[[BASE]].to_numpy() - k.to_numpy())
            lo, hi = (
                np.quantile(diffs, [0.025, 0.975], axis=0)
                if families.nunique() > 1
                else np.full((2, len(METHODS)), np.nan)
            )
            for j, m in enumerate(METHODS):
                rows.append(
                    {
                        "panel": panel,
                        "subset": focus,
                        "labels": mode,
                        "drugs": len(k),
                        "pairs": len(x),
                        "compounds_with_repeat": x[x.plus].key.nunique(),
                        "method": m,
                        "mse": k[m].mean(),
                        "gain": k[BASE].mean() - k[m].mean(),
                        "low": lo[j],
                        "high": hi[j],
                    }
                )
    return rows


def omit(p, panel):
    # Work with weighted pair errors while removing all occurrences on both ends.
    d = p[[*BIN, "rna_plate", "next_rna_plate", "next_direct", BASE, "Profile"]].copy()
    d["base"] = (d[BASE] - d.next_direct) ** 2
    d["new"] = (d["Profile"] - d.next_direct) ** 2
    rows = []
    for lab in sorted(d.rna_plate.unique()):
        keep = d[(d.rna_plate != lab) & (d.next_rna_plate != lab)]
        if keep.empty:
            continue
        w = fast_weights(keep)
        a = np.average(keep.base, weights=w)
        b = np.average(keep.new, weights=w)
        rows.append(
            {
                "panel": panel,
                "omit": lab,
                "drugs": keep.key.nunique(),
                "pairs": len(keep),
                "reference": a,
                "profile": b,
                "gain": a - b,
                "reduction": 1 - b / a,
            }
        )
    return rows


def draws(z, n, seed):
    # All drugs share draw-specific plate priorities. Sides chosen per drug.
    df = z.sort_values(["key", "side", "rna_plate"]).reset_index(drop=True)
    keys = np.sort(df.key.unique())
    it = pd.Categorical(df.rna_plate)
    rng = np.random.default_rng(seed)
    u = rng.random((n, len(it.categories)))
    first = np.full((n, len(keys)), -1)
    second = first.copy()
    for j, (_, x) in enumerate(df.groupby("key")):
        selected = (
            rng.integers(2, size=n)
            if x.side.nunique() == 2
            else np.full(n, x.side.iloc[0])
        )
        for k, g in x.groupby("side"):
            ix = np.flatnonzero(selected == k)
            assert len(g) >= 2
            o = np.argsort(u[ix, :][:, it.codes[g.index]], axis=1, kind="stable")[:, :2]
            sub = g.index.to_numpy()[o]
            first[ix, j] = sub[:, 0]
            second[ix, j] = sub[:, 1]
    assert (first >= 0).all() and (second >= 0).all() and (first != second).all()
    for f in BIN:
        np.testing.assert_array_equal(df[f].to_numpy()[first], df[f].to_numpy()[second])
    return df, first, second


def reorder(z, verify):
    g, i, j = draws(z, N, SG)
    hit = g.hit.to_numpy()[i]
    both = hit & g.hit.to_numpy()[j]
    positive = hit.sum(axis=1)
    repeated = both.sum(axis=1)
    rows = []
    for plan, cost in [
        ("ten", np.full(N, 10)),
        ("positive ten", np.minimum(10, positive)),
        ("positive half", (positive + 1) // 2),
    ]:
        for model in METHODS:
            score = g[model].to_numpy()[i]
            if plan != "ten":
                score = np.where(hit, score, -np.inf)
            order = np.argsort(-score, axis=1, kind="stable")
            picked = np.arange(len(g.key.unique()))[None, :] < cost[:, None]
            kept = (picked & np.take_along_axis(both, order, axis=1)).sum(axis=1)
            if model == "First":
                raw = kept
            gap = kept - raw
            lo, hi = np.quantile(gap, [0.025, 0.975])
            rows.append(
                {
                    "panel": HIGH,
                    "plan": plan,
                    "method": model,
                    "drugs": g.key.nunique(),
                    "replays": N,
                    "first_positive": positive.mean(),
                    "capacity": cost.mean(),
                    "repeat": repeated.mean(),
                    "kept": kept.mean(),
                    "missed": (repeated - kept).mean(),
                    "kept_fraction": kept.sum() / repeated.sum()
                    if repeated.sum()
                    else None,
                    "missed_any": (kept < repeated).mean(),
                    "wins": (gap > 0).mean(),
                    "ties": (gap == 0).mean(),
                    "losses": (gap < 0).mean(),
                    "difference": gap.mean(),
                    "p025": lo,
                    "p975": hi,
                }
            )
    write("orders.csv", pd.DataFrame(rows), verify)


def run(verify):
    _, t, _ = load()
    labels = read("cell_labels.csv")
    assert labels.cell_mfc_name.nunique() == (9 if STUDY == "alz" else 1)
    all_cells(labels, verify)
    match = []
    leave = []
    for panel, x in panels(joins(t[t.common & ~t.single], labels)):
        p = all_pairs(x)
        match.extend(comparisons(p, panel))
        if panel in [HIGH, BLOOD]:
            leave.extend(omit(p, panel))
        if panel == HIGH:
            reorder(x, verify)
    frame = pd.DataFrame(match)
    default = frame[(frame.subset == "eligible") & (frame.labels == "all")]
    earlier = read("counts.csv")
    base = earlier[
        (earlier.roster == MAIN) & (earlier.pairing == SAME) & (earlier.side == "both")
    ]
    a = default.merge(base, on=["panel", "method"], validate="1:1")
    assert len(a) == len(default)
    np.testing.assert_allclose(a.mse_x, a.mse_y, atol=1e-15)
    write("specific.csv", frame, verify)
    write("omit.csv", pd.DataFrame(leave), verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
