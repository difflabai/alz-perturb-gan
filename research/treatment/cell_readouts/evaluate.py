"""Score every original top ten and compare screening options at planned levels."""

import argparse
import json

import numpy as np
import pandas as pd

from compare import MMP, PRIMARY
from panels import HERE, STUDY, dump, read, verify


def orders():
    q = read("../repurpose/rankings.csv")
    methods = q.columns[4:].tolist()
    q = q[q.role.eq("listed")]
    ref = json.loads((HERE / "../../rounds/2026-12-15-products/picks.json").read_text())
    if len(methods) != 33 or set(methods) != set(ref):
        raise ValueError("original methods")
    ranks = {}
    for name in methods:
        keys = q.sort_values(name, ascending=False, kind="stable").key.tolist()
        if keys[:10] != ref[name]:
            raise ValueError("original picks")
        ranks[name] = keys
    return ranks


def compare(order, t):
    scores = []
    for panel in [MMP, PRIMARY]:
        for scope in ["all", "floor", "ceiling", "new_min", "new_max"]:
            g = t[t.chosen & t.panel.eq(panel) & t.scope.eq(scope)].set_index("key")
            for name, keys in order.items():
                known = [k for k in keys if k in g.index]
                for method, k in [
                    ("fixed", keys[:10]),
                    ("matched", known[:10] if len(known) >= 20 else []),
                ]:
                    ids = [i for i in k if i in known]
                    a = g.loc[ids]
                    scores.append(
                        {
                            "panel": panel,
                            "scope": scope,
                            "mode": method,
                            "method": name,
                            "ranked": len(keys),
                            "eligible": len(known),
                            "eligible_both": g.loc[known].both.sum(),
                            "chosen": len(k),
                            "tested": len(ids),
                            "flagged": a.flag_both.sum() if ids else np.nan,
                            "both": a.both.sum() if ids else np.nan,
                            "extra": a.support_both.sum() if ids else np.nan,
                            "neither": a.positive_high.eq(False)
                            .mul(a.positive_low.eq(False))
                            .sum()
                            if ids
                            else np.nan,
                            "picks": "|".join(k),
                            "observed": "|".join(ids),
                            "hits": "|".join(a.index[a.both]),
                        }
                    )
    return pd.DataFrame(scores)


def match(g, r, fold):
    version = "current" if r.kept else "historical"
    hi, lo, limit = (
        (r.new_high, r.new_low, r.min_free)
        if r.kept
        else (r.fixed_high, r.fixed_low, r.earlier_low)
    )
    opt = {
        "key": r.key,
        "name": r["name"],
        "version": version,
        "plan": r.after,
        "tolerance": fold,
        "high": hi,
        "low": lo,
        "limit": limit,
        "available": g.spid.nunique(),
        "matched": False,
    }
    if r.kept and (not 0 < lo <= hi / 2 or not hi <= limit):
        raise ValueError("plans")
    choices = []
    for sid, z in g[g.level.le(limit)].groupby("spid"):
        z = z.copy()
        for level, tag in [(hi, "h"), (lo, "l")]:
            z[tag] = np.maximum(z.level / level, level / z.level)
        for a in z[z.h.le(fold)].itertuples():
            for b in z[z.l.le(fold)].itertuples():
                if b.level * 2 > a.level:
                    continue
                score = (
                    max(a.h, b.l),
                    a.h + b.l,
                    a.level,
                    b.level,
                    a.match != "exact",
                    a.qc != "pass",
                    -min(a.repeats, b.repeats),
                    sid,
                )
                choices.append((score, a, b))
    if not choices:
        return opt
    s, a, b = min(choices, key=lambda x: x[0])
    return dict(
        opt,
        spid=a.spid,
        matched=True,
        worst=s[0],
        paired_high=a.level,
        paired_low=b.level,
        ratio_high=a.first,
        ratio_low=b.first,
        ATP_high=a.second,
        ATP_low=b.second,
        red_high=a.third,
        red_low=b.third,
        check=a.qc,
        material=a.match,
        both=a.positive and b.positive,
        either=a.positive or b.positive,
        ATP_low_signal=not a.healthy or not b.healthy,
        any_sample=any(u.positive and v.positive for _, u, v in choices),
    )


def table(g):
    main = read("../active_parent/plans.csv")
    return pd.DataFrame(
        [
            match(g[g.key.eq(r.key)], r, fold)
            for _, r in main.iterrows()
            for fold in [2.0, 1.25]
        ]
    )


def linked(t):
    # Restrict signal links to observed levels. Never interpolate across assay grids.
    rows = []
    for panel, g in t.groupby("panel"):
        for bound in ["all", "floor", "ceiling", "new_min", "new_max"]:
            v = g if bound == "all" else g[g["within_" + bound]]
            for kind, w in [("exact", v[v.exact]), ("near", v)]:

                def n(q):
                    return q.key.nunique()

                rows.append(
                    {
                        "panel": panel,
                        "verified": g.verified.all(),
                        "scope": bound,
                        "match": kind,
                        "medicines": n(w),
                        "unresolved": n(w[w.result.eq("Too little data")]),
                        "same_level": w[["key", "level"]].drop_duplicates().shape[0],
                        "positive": n(w[w.positive]),
                        "rna": n(w[w.repeated]),
                        "rna_clear": n(w[w.clear]),
                        "both": n(w[w.positive & w.repeated]),
                        "joint": n(w[w.joint]),
                    }
                )
    return pd.DataFrame(rows)


def run(check):
    verify()
    t = read("choices.csv.gz")
    scores = compare(orders(), t)
    z = read("observations.csv.gz")
    plans = table(z[z.panel.eq(MMP)])
    links = linked(read("overlap.csv.gz"))
    for file, s in [
        ("rankings.csv", scores),
        ("proposals.csv", plans),
        ("links.csv", links),
    ]:
        dump(file, s, check)
    print(
        STUDY,
        len(scores),
        plans[plans.matched & plans.version.eq("current")]
        .groupby("tolerance")
        .size()
        .to_dict(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
