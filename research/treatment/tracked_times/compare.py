"""Assess measured time courses without substituting a forecast for a late reading."""

import argparse

import pandas as pd

from panels import CODE, INDEX, STUDY, TIMES, assigned, dump, read
from score import check, series

WAVES = ["early", "late", "new", "miss24", "transient", "at24", "both", "bothnew"]
LIMITS = ["all", "floor", "ceiling", "update", "upper"]
SAMPLE = ["key", "spid"]


def inputs():
    u = assigned()[
        ["key", "name", "result", "free_peak_min_uM", "free_peak_max_uM"]
    ].rename(columns={"free_peak_min_uM": "floor", "free_peak_max_uM": "ceiling"})
    t = read("../active_parent/levels.csv")
    t = t[t.kind.isin(["estimated free", "measured free"])]
    ids = t.groupby("key", as_index=False).agg(
        update=("free_min_uM", "min"), upper=("free_max_uM", "max")
    )
    return u.merge(ids, on="key", how="left", validate="1:1")


def local():
    v = series()
    x = v.merge(inputs(), on=["name", "key"], validate="m:1")
    if len(x) != len(
        v[v.studies.str.split("|", regex=False).map(lambda g: STUDY in g)]
    ):
        raise ValueError("different keys")
    return x.sort_values(INDEX, ignore_index=True)


def classify(v, cut):
    a = v.copy()
    for ch in CODE:
        k = ch + "_"
        b, c, m, x, y = [a[k + str(t)] >= cut for t in TIMES]
        a[k + "early"] = b & c
        a[k + "late"] = x & y
        a[k + "new"] = ~(b | c) & x & y
        a[k + "miss24"] = a[k + "new"] & ~m
        a[k + "transient"] = b & c & ~(x | y)
        a[k + "at24"] = m
    for l in ["h", "l"]:
        for tag in ["late", "new"]:
            a[l + "_" + ("both" if tag == "late" else "bothnew")] = (
                a[l + "g_" + tag] & a[l + "f_" + tag]
            )
    for tag in WAVES:
        cols = [c for c in a if c.endswith("_" + tag)]
        if len(cols) != (2 if tag.startswith("both") else 4):
            raise ValueError(tag)
        a[tag] = a[cols].any(axis=1)
    return a


def paired(x):
    # Compare the extremes only within one sample and one test.
    if x.empty:
        return set()
    v = x.groupby(SAMPLE)["level"].agg(["min", "max"])
    return set(v[v["max"] >= 2 * v["min"]].index)


def measures(w):
    base = paired(w)
    rows = []
    out = {}
    for tag in WAVES:
        parts = {}
        for col in [c for c in w if c.endswith("_" + tag)]:
            p = paired(w[w[col]])
            if not p <= base:
                raise ValueError("pair")
            parts[col] = p
            rows.append(
                {
                    "check": col,
                    "any": w.loc[w[col], "key"].nunique(),
                    "paired": len({k for k, s in p}),
                }
            )
        out[tag] = set().union(*parts.values())
    return base, out, rows


def stats(w, meta):
    cases = set(w.key)
    base, sets, rows = measures(w)
    names = lambda a: {k for k, sid in a}
    hits = sets["late"]
    q = w[w.result.eq("Too little data")]
    totals = dict(
        **meta,
        medicines=len(cases),
        incomplete=q.key.nunique(),
        samples=w.spid.nunique(),
        levels=len(w),
        pairs=len(names(base)),
        pairs_incomplete=len(names(base) & set(q.key)),
        disagree=len(names(hits) & names(base - hits)),
    )
    for tag in WAVES:
        totals[tag] = w.loc[w[tag], "key"].nunique()
        totals[tag + "_pair"] = len(names(sets[tag]))
        totals[tag + "_missing"] = len(names(sets[tag]) & set(q.key))
    return totals, [dict(**meta, **r) for r in rows]


def subset(v, scope):
    return v if scope == "all" else v[v.level.le(v[scope])]


def variants(v):
    return [
        ("full", v),
        ("exact", v[v.match.eq("exact")]),
        ("certificate", v[v.qc.eq("pass")]),
        ("strict", v[v.match.eq("exact") & v.qc.eq("pass")]),
        ("replicated", v[v.repeats.ge(2)]),
    ]


def profiles(v):
    a = inputs()
    for lim in LIMITS:
        x = subset(v, lim)
        p, s, _ = measures(x)
        a[lim + "_observed"] = a.key.isin(x.key)
        a[lim + "_pair"] = a.key.isin([k for k, sid in p])
        a[lim + "_conflict"] = a.key.isin(
            {k for k, i in s["late"]} & {k for k, i in p - s["late"]}
        )
        for tag in WAVES:
            a[lim + "_" + tag] = a.key.isin(x.loc[x[tag], "key"])
            a[lim + "_" + tag + "_pair"] = a.key.isin([k for k, sid in s[tag]])
    return a


def evidence(v):
    details = []
    for (k, i), x in v.groupby(SAMPLE):
        for code in CODE:
            h = x[x[code + "_late"]]
            if h.empty:
                continue
            n = h[h[code + "_new"]]
            w = h.iloc[0]
            details.append(
                {
                    "key": k,
                    "name": w["name"],
                    "spid": i,
                    "endpoint": code,
                    "sample": w.qc,
                    "match": w.match,
                    "lower": w.floor,
                    "upper": w.ceiling,
                    "updated": w["update"],
                    "min_late": h.level.min(),
                    "max_late": h.level.max(),
                    "min_new": n.level.min(),
                    "max_new": n.level.max(),
                    "late": len(h),
                    "new": len(n),
                    "between": x[x.level.between(h.level.min(), h.level.max())][
                        code + "_late"
                    ]
                    .eq(False)
                    .sum(),
                    "within": h.level.le(w.floor).sum(),
                    "both": h[code[0] + "_both"].sum(),
                    "new_within": n.level.le(w.floor).sum(),
                }
            )
    return pd.DataFrame(details)


def run(compare):
    check()
    t = local()
    stats_all = []
    checks = []
    for cut in [30, 50]:
        a = classify(t, cut)
        if cut == 30:
            dump("medicines.csv", profiles(a), compare)
            dump("warnings.csv", evidence(a), compare)
            dump("readings.csv.gz", a, compare)
        for label, x in variants(a):
            for lim in LIMITS:
                s, r = stats(
                    subset(x, lim), {"cut": cut, "version": label, "scope": lim}
                )
                stats_all.append(s)
                checks += r
    dump("counts.csv", pd.DataFrame(stats_all), compare)
    dump("checks.csv", pd.DataFrame(checks), compare)
    print(STUDY, t.key.nunique(), len(t))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
