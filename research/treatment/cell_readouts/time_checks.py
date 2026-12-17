"""Audit the time labels in the earlier second-lab analysis."""

import argparse
import sys

import numpy as np
import pandas as pd

from panels import ROOT, STUDY, dump, read

sys.path.insert(0, str(ROOT / "outside_growth"))
from assess import anchor, assess, label
from bridge import roster
from same_cells import align, line
from summarize import common, records, select


def definitions():
    t = read("timing.csv")
    used = read("../outside_growth/controls.csv")
    base = set(used[used.keep].aeid)
    if len(base) != 41 or not base.issubset(t.aeid):
        raise ValueError("assay roster")
    longer = base & set(t[t.window.eq("longer")].aeid)
    return {
        "Original": base,
        "Without 799": base - {799},
        "Longer": longer,
        "Longer Glo": longer & set(t[t.method.eq("Glo")].aeid),
        "Confirmed 24h": base & set(t[t.period_hours.eq("24")].aeid),
    }


def plans(t, window, ids):
    p = read("../active_parent/plans.csv")
    rows = []
    for r in p[p.kept & p.new_second_high.notna()].itertuples():
        a = select(t[t.key.eq(r.key)], r.support)

        def scores(v, g=a):
            return {
                (x.spid, x.aeid, line(x.cell)): x.reading
                for x in g[g.level.eq(v)].itertuples()
            }

        h, l = scores(r.new_second_high), scores(r.new_second_low)
        same = align(h, l)
        if window == "Original":
            if len(same) != r.new_second_n:
                raise ValueError("original lines " + r.name)
            if any(
                sum(u[s] < -20 for u in same)
                != getattr(r, "new_" + s + "_line_warnings")
                for s in ("high", "low")
            ):
                raise ValueError("original warning " + r.name)
        detail = {
            s: (float(np.median([u[s] for u in same])) if same else np.nan)
            for s in ["high", "low"]
        }
        rows.append(
            dict(
                key=r.key,
                name=r.name,
                support=r.support,
                window=window,
                tests=len(ids),
                level_high=r.new_second_high,
                level_low=r.new_second_low,
                original_lines=r.new_second_n,
                lines=len(same),
                shared="|".join(str(z["cell"]) for z in same),
                methods="|".join(z["endpoints"] for z in same),
                paired=len(same) >= 3,
                warning=int(min(detail.values()) < -20) if len(same) >= 3 else np.nan,
                **detail,
            )
        )
    return rows


def performance(t, window, ids):
    base = read("../outside_growth/predictions_100.csv.gz")
    z = anchor(base, read("../outside_growth/cohorts.csv"), roster())
    raw = read("../growth_transfer/weights_100.csv")
    runs = []
    records = []
    if len(ids):
        _, target = common(t, "all")
        full = label(z, target)
    else:
        full = z.copy()
        full["available"] = False
        full["flag20"] = np.nan
        full["activity"] = np.nan
        full["lines"] = np.nan
    for scope, data in [("all", full), ("blood", full[full.within])]:
        meta = {
            "scope": scope,
            "endpoint": "flag20",
            "window": window,
            "assays": len(ids),
        }
        records.append(
            dict(
                **meta,
                original=len(data),
                original_drugs=data.key.nunique(),
                matched=int(data.available.sum()),
                drugs=data[data.available].key.nunique(),
                warnings=int(data.loc[data.available, "flag20"].sum()),
            )
        )
        rows, _, _ = assess(data, raw.method.to_list(), meta)
        runs += rows
    return runs, records


def check_scores(t):
    f = read("../outside_growth/scores.csv.gz")
    a = f[
        f.study.eq("joint")
        & f.version.eq("all")
        & f.fraction.eq(100)
        & f.endpoint.eq("flag20")
    ].copy()
    k = ["scope", "method"]
    cols = [
        "levels",
        "parents",
        "alerts",
        "affected",
        "checked",
        "hits",
        "brier",
        "average_precision",
    ]
    q = t[t.window.eq("Original")]
    if len(q) != len(a):
        raise ValueError("expected evaluations")
    pd.testing.assert_frame_equal(
        q.set_index(k)[cols].sort_index(),
        a.set_index(k)[cols].sort_index(),
        check_dtype=False,
        rtol=1e-10,
        atol=1e-12,
    )


def run(check):
    x = records()
    t = x[x.panel.eq("common")]
    rows = []
    estimates = []
    summary = []
    for window, ids in definitions().items():
        v = t[t.aeid.isin(ids)]
        rows += plans(v, window, ids)
        a, b = performance(v, window, ids)
        estimates += a
        summary += b
    s = pd.DataFrame(estimates)
    check_scores(s)
    dump("time_scores.csv", s, check)
    dump(
        "time_plans.csv",
        pd.DataFrame(
            rows,
            columns=[
                "key",
                "name",
                "support",
                "window",
                "tests",
                "level_high",
                "level_low",
                "original_lines",
                "lines",
                "shared",
                "methods",
                "paired",
                "warning",
                "high",
                "low",
            ],
        ),
        check,
    )
    dump("time_summary.csv", pd.DataFrame(summary), check)
    print(STUDY, len(rows), len(s), len(t))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
