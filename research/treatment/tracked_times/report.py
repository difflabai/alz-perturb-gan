"""Prepare the reader tables and the exact time points shown in the chart."""

import argparse
import json

import pandas as pd

from compare import paired
from panels import CODE, HERE, STUDY, TIMES, dump, read
from score import BASIC, GEN, check


def examples(t, h):
    x = t[t.key.eq(h["id"]) & t.level.round(5).eq(h["at"])]
    if len(x) != 1:
        raise ValueError("example")
    r = x.iloc[0]
    if not (r[h["code"] + "_new"] and r["name"] == h["drug"] and r.level <= r.floor):
        raise ValueError("example rule")
    return pd.DataFrame(
        [
            {
                "drug": r["name"],
                "spid": r.spid,
                "test": h["code"],
                "uM": r.level,
                "hour": i,
                "points": r[h["code"] + "_" + str(i)],
                "cutoff": 30,
            }
            for i in TIMES
        ]
    )


def follow(t):
    v = t[t.level.le(t.floor)]
    rows = []
    for key, g in v.groupby("key"):
        choices = paired(g)
        if not choices:
            continue
        u = g.iloc[0]
        fresh = set()
        late = set()
        both = set()
        multiple = set()
        channels = []
        direct = []
        for c in CODE:
            y = g[g[c + "_new"]]
            z = paired(y)
            if z:
                channels.append(c)
                if y[y.qc.eq("pass") & y.match.eq("exact")].shape[0] > 0 and paired(
                    y[y.qc.eq("pass") & y.match.eq("exact")]
                ):
                    direct.append(c)
            if len(z) > 1:
                multiple.add(c)
            fresh |= z
            late |= paired(g[g[c + "_late"]])
            both |= paired(g[g[c[0] + "_bothnew"]])
        if not late:
            continue
        higher = g[g.new]
        first = sorted([sp for k, sp in fresh])
        rows.append(
            {
                "name": u["name"],
                "key": key,
                "result": u.result,
                "limit": u.floor,
                "samples": len(choices),
                "late_samples": len(late),
                "new_samples": len(fresh),
                "at_two": bool(fresh),
                "channels": "|".join(channels),
                "same_in_two_samples": "|".join(sorted(multiple)),
                "with_quality": "|".join(direct),
                "samples_with_new": "|".join(first),
                "disagree": bool(choices - late),
                "two_methods": bool(both),
                "earliest_level": higher.level.min(),
                "latest_level": higher.level.max(),
                "updated": u["update"],
            }
        )
    return pd.DataFrame(rows).sort_values("name", ignore_index=True)


def models():
    a = read("scores.csv.gz")
    b = read("rankings.csv.gz")
    q = a[
        a.scope.isin(["all", "blood", "3.1 uM"])
        & a.method.isin(
            BASIC
            + GEN
            + [
                "CellGemma measured",
                "CellGemma generated",
                "CellGemma prefix",
                "Ridge views",
                "Concentration",
                "Tree all",
                "Ridge measured",
                "25 Ridge early",
                "50 Ridge early",
                "75 Ridge early",
            ]
        )
    ].copy()
    x = q.merge(
        q[q.method.eq("Carry 16")][["endpoint", "scope", "mse"]].rename(
            columns={"mse": "reference"}
        ),
        on=["endpoint", "scope"],
        validate="m:1",
    )
    x["reduction"] = 100 * (1 - x.mse / x.reference)
    x = x.rename(columns={"drugs": "tested_medicines"})
    x = x.merge(
        b.drop(columns=["keys", "levels", "found"]),
        on=["endpoint", "scope", "method"],
        validate="1:1",
        how="left",
    )
    if not x[x.scope.eq("all") & x.method.isin(GEN)].reduction.lt(0).all():
        raise ValueError("model text")
    return x


def run(compare):
    check()
    t = read("readings.csv.gz")
    h = json.loads((HERE / "story.json").read_text())
    x = read("counts.csv")
    j = x[x.scope.eq("floor") & x.version.eq("full") & x.cut.eq(30)].iloc[0]
    if (
        j.pairs != h["counts"][1]
        or j.new_pair != h["counts"][2]
        or j.pairs_incomplete != h["counts"][3]
        or t.key.nunique() != h["counts"][0]
    ):
        raise ValueError("story count")
    f = follow(t)
    if f.at_two.sum() != j.new_pair:
        raise ValueError("warnings")
    dump("examples.csv", examples(t, h), compare)
    dump("follow.csv", f, compare)
    dump("methods.csv", models(), compare)
    print(STUDY, len(f), f.at_two.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
