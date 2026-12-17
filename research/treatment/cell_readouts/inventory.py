"""Count drugs, repeatable signals and overlap with measured RNA in paired data."""

import argparse

import numpy as np
import pandas as pd

from compare import MMP, PRIMARY, RANGES, RULES, inputs
from panels import STUDY, dump, read, verify

COVER = "Too little data"
LARGE = ["panel", "key", "spid"]


def fit(z, which):
    x = z if which == "all" else z[z.maximum.le(z[which])]
    if not len(x):
        return x
    x = x.copy()
    for col in ["extra_level", "additional_level"]:
        if which != "all":
            if STUDY == "alz":
                x.loc[x.panel.eq(PRIMARY) & x[col].gt(x[which]), "support"] = False
            if STUDY == "osteo":
                x.loc[x.panel.eq(PRIMARY) & x[col].gt(x[which]), "conflict"] = False
    return x


def select(x, version):
    if version == "full":
        return x
    if version == "raw":
        return x[x.raw]
    if version == "exact":
        return x[x.match.eq("exact")]
    if version == "certificate":
        return x[x.qc.eq("pass")]
    if version == "related":
        return x[x.qc.ne("pass") & x.base_qc.eq("pass")]
    if version == "unknown":
        return x[x.qc.ne("pass") & x.base_qc.ne("pass")]
    raise ValueError(version)


def span(t, flag=None):
    z = t if flag is None else t[t[flag]]
    if not len(z):
        return pd.DataFrame(
            index=pd.MultiIndex.from_arrays([[], [], []], names=LARGE),
            columns=["hi", "lo", "mate_hi", "mate_lo"],
        )
    return z.groupby(LARGE).agg(
        hi=("level", "max"),
        lo=("level", "min"),
        mate_hi=("companion", "max"),
        mate_lo=("companion", "min"),
    )


def pair_eligible(t, flag=None):
    d = span(t, flag)
    return d.hi.ge(2 * d.lo) & d.mate_hi.ge(2 * d.mate_lo)


def selections(t):
    # Highest eligible concentration and highest level no more than half
    # that high for each channel. No response used in these steps.
    y = t.sort_values([*LARGE, "level"])
    a = y.drop_duplicates(LARGE, keep="last")
    cols = [
        "level",
        "companion",
        "maximum",
        "repeats",
        "flag",
        "healthy",
        "positive",
        "support",
        "conflict",
        "first",
        "second",
        "third",
    ]
    b = y.merge(
        a[[*LARGE, "level", "companion"]],
        on=LARGE,
        suffixes=("", "_top"),
        validate="m:1",
    )
    b = b[
        b.level.mul(2).le(b.level_top) & b.companion.mul(2).le(b.companion_top)
    ].drop_duplicates(LARGE, keep="last")
    tags = [
        "name",
        "qc",
        "base_qc",
        "match",
        "verified",
        "raw",
        "floor",
        "ceiling",
        "new_min",
        "new_max",
        "result",
    ]
    s = a[[*LARGE, *tags, *cols]].merge(
        b[[*LARGE, *cols]], on=LARGE, suffixes=("_high", "_low"), validate="1:1"
    )
    s["both"] = s.positive_high & s.positive_low
    s["flag_both"] = s.flag_high & s.flag_low
    s["support_both"] = s.support_high & s.support_low
    s["two_wells"] = s.repeats_high.ge(2) & s.repeats_low.ge(2)
    s["conflict_any"] = s.conflict_high | s.conflict_low
    s["tested"] = s["match"].eq("exact")
    s["certified"] = s.qc.eq("pass")
    s["least"] = s[["repeats_high", "repeats_low"]].min(axis=1)
    s["total"] = s.repeats_high + s.repeats_low
    s = s.sort_values(
        [
            "panel",
            "key",
            "tested",
            "certified",
            "least",
            "total",
            "level_high",
            "level_low",
            "spid",
        ],
        ascending=[1, 1, 0, 0, 0, 0, 0, 0, 1],
        ignore_index=True,
    )
    s["chosen"] = ~s.duplicated(["panel", "key"])
    return s


def evidence(t):
    a = t.copy()
    a["healthy_fail"] = a.healthy.eq(False) & a.flag
    a["replicated"] = a.positive & a.repeats.ge(2)
    out = span(a)
    for label in [
        "positive",
        "flag",
        "support",
        "conflict",
        "healthy_fail",
        "replicated",
    ]:
        out[label] = pair_eligible(a, label).reindex(out.index, fill_value=False)
    out["pair"] = pair_eligible(a)
    p = span(a, "positive")
    ix = a.merge(p[["hi", "lo"]].reset_index(), on=LARGE, validate="m:1")
    within = ix[ix.level.ge(ix.lo) & ix.level.le(ix.hi)]
    gaps = within.groupby(LARGE).positive.all()
    out["unbroken"] = out.positive & gaps.reindex(out.index, fill_value=False)
    # Neighbours must be distinct and consecutive in the actual measured
    # series. Also test the two nearest levels directly below each ceiling.
    b = a.sort_values(LARGE + ["level"])
    by = b.groupby(LARGE)
    prev = by[["level", "companion", "positive"]].shift(1)
    near = b.positive & prev.positive.eq(True)
    ok = near & b.level.ge(prev.level * 2) & b.companion.ge(prev.companion * 2)
    b = b.assign(
        near=near, adjacent=ok, nearest=ok & by.cumcount(ascending=False).eq(0)
    )
    for key in ("near", "adjacent", "nearest"):
        out[key] = b.groupby(LARGE)[key].any().reindex(out.index, fill_value=False)
    return out.reset_index()


def report(d, t):
    rows = []
    for panel, g in t.groupby("panel"):
        a = d[d.panel.eq(panel)]
        for mode in RULES:
            x = select(g, mode)
            y = select(a, mode)
            pos = x[x.positive]
            r = evidence(x)

            def n(q):
                return q.key.nunique()

            p = r[r.pair]
            j = p.groupby("key").positive.nunique()
            rows.append(
                {
                    "panel": panel,
                    "version": mode,
                    "verified": g.verified.all(),
                    "medicines": n(x),
                    "unresolved": n(x[x.result.eq(COVER)]),
                    "materials": x.spid.nunique(),
                    "observations": len(x),
                    "exact_level": n(x[x.exact_level]),
                    "flags": n(x[x.flag]),
                    "positive": n(pos),
                    "support": n(x[x.support]),
                    "conflict": n(x[x.conflict]),
                    "pairs": n(p),
                    "open_pairs": n(y[y.result.eq(COVER)]),
                    "pairs_flags": n(r[r.flag]),
                    "pairs_positive": n(r[r.positive]),
                    "pairs_support": n(r[r.support]),
                    "pairs_conflict": n(r[r.conflict]),
                    "pairs_low": n(r[r.healthy_fail]),
                    "pairs_repeated": n(r[r.replicated]),
                    "pairs_continuous": n(r[r.unbroken]),
                    "any_neighbours": n(r[r.near]),
                    "adjacent_twice": n(r[r.adjacent]),
                    "top_neighbours": n(r[r.nearest]),
                    "disagree": j.gt(1).sum(),
                    "choice": n(y[y.chosen & y.both]) if mode == "full" else np.nan,
                }
            )
    return rows


def rna(t):
    g = read(
        "../equal_repeats/levels.csv.gz",
        usecols=["key", "pert_dose", "n", "positive", "growth", "direct", "separate"],
    )
    g = g[g.n.ge(2)].rename(columns={"positive": "rna_hits"})
    cols = [
        "panel",
        "key",
        "name",
        "spid",
        "level",
        "maximum",
        "minimum",
        "positive",
        "floor",
        "ceiling",
        "new_min",
        "new_max",
        "verified",
        "result",
    ]
    q = t[cols].merge(g, on="key", validate="m:m")
    q["distance"] = np.maximum(q.maximum / q.pert_dose, q.pert_dose / q.minimum)
    q = (
        q[q.distance.le(1.25)]
        .sort_values([*LARGE, "level", "distance", "pert_dose"])
        .drop_duplicates(LARGE + ["level"])
    )
    q["repeated"] = q.rna_hits.ge(2)
    q["clear"] = q.growth.eq("clear") & q.repeated
    q["joint"] = q.positive & q.clear
    q["exact"] = q.distance.eq(1)
    for k in RANGES[1:]:
        q["within_" + k] = q.maximum.le(q[k]) & q.pert_dose.le(q[k])
    return q


def profiles(t, s, c):
    v = inputs()
    for key in ["all", "floor", "ceiling", "new_min", "new_max"]:
        z = fit(t, key)
        for label, g in [
            ("local", z[z.panel.eq(PRIMARY)]),
            ("shared", z[z.panel.eq(MMP)]),
        ]:

            def add(tag, x, label=label, key=key):
                v[label + "_" + key + "_" + tag] = v.key.isin(x.key).astype(int)

            a = s[s.panel.eq(PRIMARY if label == "local" else MMP) & s["scope"].eq(key)]
            b = c[c.panel.eq(PRIMARY if label == "local" else MMP) & c.scope.eq(key)]
            add("observed", g)
            add("signal", g[g.positive])
            add("flag", g[g.flag])
            add("pair", a)
            add("chosen", a[a.chosen & a.both])
            add("two", b[b.positive])
            add("support", b[b.support])
    return v


def run(check):
    verify()
    t = read("observations.csv.gz")
    pool = []
    stats = []
    facts = []
    for k in RANGES:
        z = fit(t, k)
        a = selections(z)
        pool.append(a.assign(scope=k))
        stats.extend(dict(scope=k, **r) for r in report(a, z))
        facts.append(evidence(z).assign(scope=k))
    s = pd.concat(pool, ignore_index=True)
    c = pd.concat(facts, ignore_index=True)
    v = profiles(t, s, c)
    q = rna(t)
    if s[s.chosen].duplicated(["panel", "key", "scope"]).any():
        raise ValueError("chosen sample")
    for file, a in [
        ("choices.csv.gz", s),
        ("samples.csv.gz", c),
        ("medicines.csv", v),
        ("overlap.csv.gz", q),
        ("counts.csv", pd.DataFrame(stats)),
    ]:
        dump(file, a, check)
    print(STUDY, len(v), len(s), len(q))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
