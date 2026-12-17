"""Choose complete series, fixed dose pairs and lists using metadata alone."""

import json
from itertools import combinations

import numpy as np
import pandas as pd

from common import BASE, TEST, read
from scores import GROUP

SCENARIOS = {
    "paired": ("U2", "HEP"),
    "near": ("U2", "HEP"),
    "liver": ("HEP", "T"),
    "U2": ("U2",),
    "HEP": ("HEP",),
    "MCF": ("MCF",),
    "T": ("T",),
    "T_lower_labels": ("T",),
}


def schedule(wells):
    rows = wells[wells.type.eq(TEST) & wells.stage.isin(["development", "listed"])]
    group = rows.groupby(GROUP, sort=True)
    keys = [
        "key",
        "name",
        "role",
        "stage",
        "family",
        "dtxsid",
        "position",
        "specified",
        "qc",
        "match",
    ]
    assert (group[keys].nunique() == 1).all().all()
    levels = (
        group[keys]
        .first()
        .assign(planned=group.plate.nunique(), wells=group.size())
        .reset_index()
    )
    levels["series"] = levels.groupby(["site", "stock"]).planned.transform("sum")
    levels.insert(0, "id", np.arange(1, len(levels) + 1))
    return levels


def match_panel(data, panel):
    sites = SCENARIOS[panel]
    s = data[
        (data.specified | (panel == "T_lower_labels"))
        & (data.dose <= 10)
        & (data.dose > 0)
    ]
    keep = ["key", "dtxsid", "stock", "position", "series", "dose", "id"]
    a = s.loc[s.site.eq(sites[0]), keep].rename(columns={k: k + "1" for k in keep[2:]})
    if len(sites) == 1:
        a = a.assign(stock2="", dose2=a.dose1, id2=0, series2=0)
    else:
        b = s.loc[s.site.eq(sites[1]), keep].rename(
            columns={k: k + "2" for k in keep[2:]}
        )
        m = a.merge(b, on=["key", "dtxsid"])
        if panel in ("paired", "near"):
            m = m[m.position1.eq(m.position2)]
        small = m[["dose1", "dose2"]].min(axis=1)
        large = m[["dose1", "dose2"]].max(axis=1)
        a = m[large <= small * (1.01 if panel == "near" else 1)]
    a = a.assign(
        panel=panel,
        filled=a.series1 + a.series2,
        high=a[["dose1", "dose2"]].max(axis=1),
        second=a[["dose1", "dose2"]].min(axis=1),
    )
    return a.sort_values(
        [
            "key",
            "high",
            "second",
            "filled",
            "series1",
            "stock1",
            "stock2",
            "id1",
            "id2",
        ],
        ascending=[True, False, False, False, False, True, True, True, True],
    ).reset_index(drop=True)


def alternatives(x):
    # Ordered by higher level, lower level, total readings, then sample IDs.
    result = []
    for _, g in x.groupby(["key", "dtxsid", "stock1", "stock2"]):
        for hi, lo in combinations(g.itertuples(), 2):
            if 2 * lo.dose1 <= hi.dose1 and 2 * lo.dose2 <= hi.dose2:
                result.append(
                    {
                        "key": hi.key,
                        "dtxsid": hi.dtxsid,
                        "stock1": hi.stock1,
                        "stock2": hi.stock2,
                        "high1": hi.dose1,
                        "high2": hi.dose2 if hi.id2 else np.nan,
                        "low1": lo.dose1,
                        "low2": lo.dose2 if hi.id2 else np.nan,
                        "h1": hi.id1,
                        "h2": hi.id2,
                        "l1": lo.id1,
                        "l2": lo.id2,
                        "high": hi.high,
                        "second": hi.second,
                        "low": lo.high,
                        "other": lo.second,
                        "filled": hi.filled,
                        "series1": hi.series1,
                    }
                )
    return pd.DataFrame(result)


def choose(tables, current):
    caps = current.set_index("key")
    choices = []
    for scenario, x in tables.items():
        f = alternatives(x)
        if f.empty:
            continue
        f = f.sort_values(
            [
                "key",
                "high",
                "second",
                "low",
                "other",
                "filled",
                "series1",
                "stock1",
                "stock2",
                "h1",
                "h2",
            ],
            ascending=[True] + [False] * 6 + [True] * 4,
        )
        for rule, col in [
            ("lower", "free_peak_min_uM"),
            ("upper", "free_peak_max_uM"),
            ("any", ""),
        ]:
            cap = (
                pd.to_numeric(f.key.map(caps[col]), errors="coerce").clip(upper=10)
                if col
                else 10
            )
            z = f.assign(ceiling=cap)
            pick = z[z.high.le(cap)].drop_duplicates("key")
            choices.append(pick.assign(panel=scenario, rule=rule))
    return pd.concat(choices, ignore_index=True).drop(
        columns=["high", "low", "second", "other", "filled", "series1"]
    )


def proposals(tables):
    frozen = json.loads(
        (BASE.parent / "rounds/2026-12-15-products/picks.json").read_text()
    )
    ranks = read("../repurpose/rankings.csv")
    ranks = ranks[ranks.role.eq("listed")]
    assert len(frozen) == 33 and set(frozen) == set(ranks.columns[4:])

    def top(g, m):
        assert g[m].notna().all()
        return g.sort_values([m, "key"], ascending=[False, True]).key.iloc[:10].tolist()

    assert all(top(ranks, m) == keys for m, keys in frozen.items())
    pick = {"original": frozen}
    subsets = []
    for label in ["paired", "T"]:
        x = tables[label]
        sub = x[x.high.eq(10) & x.key.isin(ranks.key)].drop_duplicates("key")
        subset = ranks[ranks.key.isin(sub.key)]
        assert len(subset) == len(sub) >= 10
        pick[label] = {m: top(subset, m) for m in frozen}
        subsets.append(
            sub[["panel", "key", "dtxsid", "stock1", "stock2", "id1", "id2"]]
        )
    return pd.concat(subsets, ignore_index=True), pick


def calibration(s):
    d = s[s.stage.eq("development") & s.dose.between(8, 12.5) & s.specified].copy()
    d["distance"] = np.maximum(d.dose / 10, 10 / d.dose)
    return (
        d.sort_values(["site", "key", "distance", "dose", "stock"])
        .drop_duplicates(["site", "key"])
        .drop(columns="distance")
    )
