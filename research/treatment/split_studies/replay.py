"""Use exact counts of all possible orders of observed plates. No new donors are implied."""

import argparse
import math
from itertools import permutations

import numpy as np
import pandas as pd

from common import OPEN, emit, inputs


def ways(n, k):
    return math.comb(n, k) if n >= k else 0


def events(n, m, h, d, start, end):
    assert n >= start + end and m + max(h, d) <= n
    a = ways(n, start) * ways(n - start, end)
    b = ways(m, start) * ways(n - start, end)
    c = ways(m, start) * ways(h, end)
    e = ways(m, start) * ways(d, end)
    return a, b, c, e


def across(g, start, end):
    total = stopped = flip = direct = 0
    for left, right in permutations(g, 2):
        n, m, _, _ = left
        n2, _, h, d = right
        total += ways(n, start) * ways(n2, end)
        stopped += ways(m, start) * ways(n2, end)
        flip += ways(m, start) * ways(h, end)
        direct += ways(m, start) * ways(d, end)
    return total, stopped, flip, direct


def observed(x, y):
    keys = ["key", "dose"]
    per_project = x.groupby(keys + ["project"]).agg(
        n=("rna_plate", "size"),
        miss=("miss", "sum"),
        hit=("both_positive", "sum"),
        direct=("d", "sum"),
    )
    vals = per_project.to_numpy(int)
    rows = []
    for (key, dose), ids in per_project.groupby(level=keys).indices.items():
        v = vals[ids]
        n, m, h, d = v.sum(axis=0)
        for a, b in [(1, 1), (1, 2), (2, 1), (2, 2)]:
            if n < a + b:
                continue
            for mode, p in [
                ("all", events(n, m, h, d, a, b)),
                ("different projects", across(v, a, b)),
            ]:
                total, stopped, flip, direct = p
                if not total:
                    continue
                assert 0 <= flip <= direct <= stopped <= total
                rows.append(
                    {
                        "key": key,
                        "dose": dose,
                        "mode": mode,
                        "first": a,
                        "later": b,
                        "opportunities": total,
                        "miss": stopped,
                        "later_both": flip,
                        "later_direct": direct,
                        "stopped": stopped / total,
                        "flipped": flip / total,
                        "changed": direct / total,
                    }
                )
    return pd.DataFrame(rows).merge(
        y[keys + ["name", "result", "within", "strong"]], on=keys, validate="m:1"
    )


def summarize(z):
    rows = []
    for scope, mask in [
        ("all", z.key.ne("")),
        ("10", z.dose.eq(10)),
        ("lower", z.dose.lt(10)),
        ("blood", z.within),
        ("incomplete", z.result.eq(OPEN)),
        ("incomplete in range", z.within & z.result.eq(OPEN)),
    ]:
        for (mode, a, b), g in z[mask].groupby(["mode", "first", "later"]):
            # Give each drug equal weight, then each of its eligible levels.
            summary = g.groupby("key")[["stopped", "flipped", "changed"]].mean().mean()
            p = summary.stopped
            rows.append(
                {
                    "scope": scope,
                    "mode": mode,
                    "first": a,
                    "later": b,
                    "drugs": g.key.nunique(),
                    "levels": len(g),
                    "with_miss": g[g.miss > 0].key.nunique(),
                    "can_flip": g[g.later_both > 0].key.nunique(),
                    "can_change": g[g.later_direct > 0].key.nunique(),
                    "orders": g.opportunities.sum(),
                    "misses": g.miss.sum(),
                    "opposite": g.later_both.sum(),
                    "direct": g.later_direct.sum(),
                    "stop_rate": p,
                    "both_after_miss": summary.flipped / p if p else np.nan,
                    "direct_after_miss": summary.changed / p if p else np.nan,
                }
            )
    return pd.DataFrame(rows)


def run(check):
    _, x, y = inputs()
    obs = observed(x, y)
    tab = summarize(obs)
    emit("orders.csv.gz", obs, check)
    emit("replay.csv", tab, check)
    print(
        tab[
            (tab["first"] == 2)
            & (tab.later == 2)
            & tab.scope.isin(["all", "incomplete in range"])
        ][
            [
                "mode",
                "scope",
                "drugs",
                "with_miss",
                "can_flip",
                "can_change",
                "both_after_miss",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
