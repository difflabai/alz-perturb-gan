"""Check reported concentrations against the measured longitudinal data."""

import argparse

import numpy as np
import pandas as pd

from compare import classify, local
from panels import CODE, INDEX, STUDY, dump, read
from score import check, series


def ratio(x, y):
    return np.maximum(x / y, y / x)


def detail(x):
    y = x.copy()
    y["signals"] = y[[c + "_late" for c in CODE]].apply(
        lambda r: "|".join(c for c in CODE if r[c + "_late"]), axis=1
    )
    y["emerging"] = y[[c + "_new" for c in CODE]].apply(
        lambda r: "|".join(c for c in CODE if r[c + "_new"]), axis=1
    )
    return y[
        [
            "key",
            "name",
            "spid",
            "level",
            "repeats",
            "match",
            "qc",
            "base_qc",
            "late",
            "new",
            "miss24",
            "at24",
            "early",
            "both",
            "signals",
            "emerging",
        ]
    ]


def proposals(t):
    p = read("../active_parent/plans.csv")
    p = p[p.kept]
    allrows = []
    options = []
    for r in p.itertuples():
        a = t[t.key.eq(r.key) & t.level.le(r.min_free)].copy()
        a["dh"] = ratio(a.level, r.new_high)
        a["dl"] = ratio(a.level, r.new_low)
        q = a[a[["dh", "dl"]].min(axis=1).le(2)].assign(
            proposed_high=r.new_high, proposed_low=r.new_low, limit=r.min_free
        )
        options.append(q)
        for tol in [1.25, 2.0]:
            cands = []
            h = a[a.dh <= tol]
            l = a[a.dl <= tol]
            for i in h.itertuples():
                for j in l[l.spid.eq(i.spid) & (2 * l.level <= i.level)].itertuples():
                    order = (
                        max(i.dh, j.dl),
                        i.dh * j.dl,
                        i.match != "exact",
                        i.qc != "pass",
                        -min(i.repeats, j.repeats),
                        i.level,
                        j.level,
                        i.spid,
                    )
                    cands.append((order, i, j))
            u = a[a.dh.le(tol) | a.dl.le(tol)]
            props = {
                "key": r.key,
                "name": r.name,
                "method": r.support,
                "required": r.min_free,
                "proposed_high": r.new_high,
                "proposed_low": r.new_low,
                "tolerance": tol,
                "comparisons": r.comparisons,
                "particle": r.pg_comparisons,
                "series": len(a),
                "at_high": len(h),
                "at_low": len(l),
                "one": len(u) > 0,
                "high_warn": h.late.any(),
                "low_warn": l.late.any(),
                "any_late": u.late.any(),
                "any_new": u.new.any(),
                "any_paired_late": any(i.late or j.late for o, i, j in cands),
                "any_repeat": any(
                    bool(set(i.signals.split("|")) & set(j.signals.split("|")) - {""})
                    for o, i, j in cands
                ),
                "paired": bool(cands),
                "candidates": len(cands),
            }
            if cands:
                score, i, j = min(cands, key=lambda item: item[0])
                props.update(
                    spid=i.spid,
                    high=i.level,
                    low=j.level,
                    distance=score[0],
                    qc=i.qc,
                    match=i.match,
                    late_high=i.late,
                    late_low=j.late,
                    new_high=i.new,
                    new_low=j.new,
                )
            allrows.append(props)
    fields = [
        "spid",
        "high",
        "low",
        "distance",
        "qc",
        "match",
        "late_high",
        "late_low",
        "new_high",
        "new_low",
    ]
    df = pd.DataFrame(allrows)
    return df.reindex(columns=[k for k in df if k not in fields] + fields), pd.concat(
        options, ignore_index=True
    )


def connect(t):
    x = read(
        "../equal_repeats/levels.csv.gz",
        usecols=["key", "pert_dose", "positive", "n", "growth", "direct", "separate"],
    )
    x = x[x.n.ge(2)].copy()
    x["rna"] = x.positive.ge(2)
    x["reassuring"] = x.rna & x.growth.eq("clear")
    k = t.merge(x, on="key", validate="m:m")
    k["distance"] = ratio(k.level, k.pert_dose)
    k = k[k.distance.le(1.25)]
    k = k.merge(
        read("medicines.csv")[["key", "floor", "ceiling", "update", "upper"]],
        on="key",
        validate="m:1",
    )
    for label in ["floor", "ceiling", "update", "upper"]:
        k["within_" + label] = k.level.le(k[label]) & k.pert_dose.le(k[label])
    k["exact"] = k.distance.eq(1)
    return k.sort_values([*INDEX, "distance", "pert_dose"], ignore_index=True)


def previous():
    u = read(
        "../outside_growth/predictions_100.csv.gz",
        usecols=["key", "level", "prism_level", "prism_median", "ParticleGAN repeat"],
    )
    v = read("../outside_growth/cohorts.csv")
    a = detail(classify(series(), 30)).merge(
        u.rename(columns={"level": "original"}), on="key", validate="m:m"
    )
    y = a.merge(v[["key", "free_peak_min_uM"]], on="key", validate="m:1")
    y["distance"] = ratio(y.level, y.original)
    y = y[y.distance.le(1.25)].copy()
    y["exact"] = y.distance.eq(1)
    y["range"] = y.level.le(y.free_peak_min_uM) & y.original.le(y.free_peak_min_uM)
    y["near_growth"] = ratio(y.level, y.prism_level).le(1.25)
    return y.sort_values([*INDEX, "distance", "original"], ignore_index=True)


def run(compare):
    check()
    t = detail(classify(local(), 30))
    p, o = proposals(t)
    w = connect(t)
    v = previous()
    rows = []
    for typ, data, source, col in [
        ("gene", w, "pert_dose", "within_floor"),
        ("growth predictions", v, "original", "range"),
    ]:
        for trial, part in [("all", data), ("blood", data[data[col]])]:
            for link, g in [("near", part), ("exact", part[part.exact])]:
                rows.append(
                    {
                        "source": typ,
                        "scope": trial,
                        "match": link,
                        "drugs": g.key.nunique(),
                        "pairs": len(g[["key", source]].drop_duplicates()),
                        "late": g[g.late].key.nunique(),
                        "new": g[g.new].key.nunique(),
                        "late_and_rna": g[g.late & g.rna].key.nunique()
                        if typ == "gene"
                        else np.nan,
                        "late_and_clear": g[g.late & g.reassuring].key.nunique()
                        if typ == "gene"
                        else np.nan,
                    }
                )
    for f, x in [
        ("plans.csv", p),
        ("nearby.csv", o),
        ("gene_links.csv.gz", w),
        ("growth_links.csv.gz", v),
        ("links.csv", pd.DataFrame(rows)),
    ]:
        dump(f, x, compare)
    print(
        STUDY,
        p.groupby("tolerance")[["one", "paired", "any_late", "any_repeat"]]
        .sum()
        .to_dict(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
