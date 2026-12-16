"""Score measured results by line, donor and drug without merging time points."""

import argparse
from itertools import product

import numpy as np
import pandas as pd

from donor_io import HI, KEYS, LO, MINIMUM, PANELS, cutoff, read, save, study, validate

GROUP = KEYS + ["panel", "variant"]
SHARED = ["name", "drug", "match", "kind", "result", LO, HI]
ARCHIVES = {"GSE119291": ["A549", "neural"], "OP3": ["myeloid"]}


def count_calls(vals, cut):
    a = np.asarray(vals, float)
    if len(a) == 0 or not np.isfinite(a).all():
        raise ValueError("empty response")
    return {
        "positive": int(sum(a > 0)),
        "above": int(sum(a > cut)),
        "median": np.median(a),
        "low": min(a),
        "high": max(a),
    }


def grouped(cases, rule):
    rows = []
    for names, f in cases.groupby(GROUP, sort=True):
        # Equal weight for each well within a donor, each donor within an experiment.
        if f.id.duplicated().any() or f.unit.isna().any():
            raise ValueError("duplicate well")
        q = f.groupby("unit")[["direct", "particle", "relative_share"]].mean()
        first = count_calls(q.direct, rule)
        second = count_calls(q.particle, rule)
        n = len(q)
        enough = n >= MINIMUM[names[-2]]
        a = dict(zip(GROUP, names, strict=True)) | {
            "units": n,
            "wells": len(f),
            "plates": f.plate.nunique(),
            "genes": f.genes.unique().item(),
            "enough": enough,
        }
        a.update(first)
        a.update({"pg_" + k: v for k, v in second.items()})
        a.update(
            both=int(((q.direct > rule) & (q.particle > rule)).sum()),
            all_above=bool(enough and first["above"] == n),
            two_thirds=bool(enough and 3 * first["above"] >= 2 * n),
            both_all=bool(enough and first["above"] == second["above"] == n),
        )
        if "cells" in f and f.cells.notna().any():
            a.update(
                cells=int(f.cells.sum()),
                least_cells=int(f.cells.min()),
                share=q.relative_share.median(),
                share_low=int((q.relative_share < 0.8).sum()),
            )
        rows.append(a)
    return pd.DataFrame(rows)


def profiles():
    p = read("planned.csv")
    v = pd.concat([read(k + "_scores.csv.gz") for k in ARCHIVES], ignore_index=True)
    controls = v[v.kind.eq("vehicle")].copy()
    cases = v[v.kind.ne("vehicle")].merge(
        p[KEYS + ["name", "drug", "kind"]],
        on=["screen", "drug", "level", "kind"],
        how="left",
        validate="m:1",
    )
    if cases.key.isna().any():
        raise ValueError("unmatched assays")
    rule = cutoff()
    c = grouped(cases, rule).merge(p[KEYS + SHARED], on=KEYS, validate="m:1")
    a = []
    for labels, g in controls.groupby(["screen", "panel", "variant"]):
        a.append(
            dict(zip(["screen", "panel", "variant"], labels, strict=True))
            | {
                "wells": len(g),
                "units": g.unit.nunique(),
                "plates": g.plate.nunique(),
                "above_pg": g.particle.gt(rule).sum(),
            }
            | count_calls(g.direct, rule)
        )
    return c, pd.DataFrame(a)


def nearest(value, options, limit):
    if not len(options):
        return None
    factor, k = min((max(q / value, value / q), q) for q in options)
    return k if factor <= limit else None


def nearby(known, k, level):
    d = known[known.key.eq(k) & known.score.notna()]
    value = nearest(level, d.pert_dose.to_numpy(), 2)
    if value is None:
        return {}
    row = d[d.pert_dose == value].iloc[0]
    return {
        "old_level": value,
        "old_direct": row.score,
        "old_hit": bool(row.score > cutoff()),
        "old_growth": row.growth,
        "old_records": row.records,
    }


def reviewed(df, k, x):
    f = df[df.key.eq(k) & df.tier.eq("group")]
    if f.empty:
        return {}
    return {
        "groups": len(f),
        "group_low": int(f.free_min_uM.ge(x).sum()),
        "group_high": int(f.free_max_uM.ge(x).sum()),
        "review_min": f.free_min_uM.min(),
        "review_max": f.free_max_uM.max(),
    }


def combined(result, main):
    p = read("planned.csv")[KEYS + SHARED]
    known = read("../extended/concentrations.csv.gz")
    refs = read("../source_check/checked.csv")
    if known.duplicated(["key", "pert_dose"]).any():
        raise ValueError("old observations")
    z = []
    for _, r in p.iterrows():
        code = r.screen
        # Do not pool one cell line with donor evidence.
        panel = "myeloid" if code == "OP3" else ("A549" if main == "A549" else "neural")
        obj = r.to_dict() | {
            "panel": panel,
            "primary": bool(main == panel),
            "time_h": 24 if code == "OP3" else 6,
            "cutoff": cutoff(),
        }
        q = result[
            (result.screen == code) & (result.level == r.level) & (result.key == r.key)
        ]
        first = q[(q.variant == "main") & (q.panel == panel)]
        obj.update(nearby(known, r.key, r.level))
        obj.update(reviewed(refs, r.key, r.level))
        for src, k in [(LO, "under_low"), (HI, "under_high")]:
            obj[k] = (
                bool(r.level <= r[src]) if pd.notna(r[src]) and r[src] > 0 else None
            )
        obj["missing"] = first.empty
        if len(first):
            u = first.iloc[0]
            if len(first) != 1:
                raise ValueError("not one donor summary")
            obj.update(u.drop(labels=[*KEYS, *SHARED, "panel", "variant"]).to_dict())
            alt = q[
                (q.variant == ("plate" if code == "OP3" else "robust"))
                & (q.panel == panel)
            ]
            rep = q[
                q.variant.eq("main")
                & q.panel.eq("T" if code == "OP3" else "other lines")
            ]
            if len(alt) != 1:
                raise ValueError("missing alternative")
            h = alt.iloc[0]
            obj.update(
                alt_units=h.units,
                alt_above=h.above,
                alt_direct=h["median"],
                alt_both_all=h.both_all,
            )
            if len(rep):
                other = rep.iloc[0]
                obj.update(
                    other_units=other.units,
                    other_above=other.above,
                    other_direct=other["median"],
                )
                if other.enough:
                    obj["broad"] = bool(
                        other.all_above
                        if code == "OP3"
                        else other.above * 2 > other.units
                    )
            obj["repeated"] = bool(panel != "A549" and u.all_above)
            obj["agreed"] = bool(
                obj["repeated"] and u.both_all and h.both_all and h.units == u.units
            )
            obj["within_all"] = bool(
                obj["under_low"] and obj.get("group_low", 0) == obj.get("groups", 0)
            )
            obj["follow"] = bool(
                main == panel
                and obj["agreed"]
                and obj.get("broad") is False
                and obj["within_all"]
            )
        z.append(obj)
    return pd.DataFrame(z)


def gap_tests(bench, main):
    plans = read("../missing_levels/comparisons.csv")
    rows = []
    for _, r in plans.iterrows():
        for scope, limit in product(
            list(dict.fromkeys([main, "myeloid"])), [1.25, 2.0]
        ):
            g = bench[
                (bench.key == r.key)
                & (bench.panel == scope)
                & bench.enough.eq(True)
                & ~bench.missing
            ]
            high = nearest(r.high_uM, g.level.to_numpy(), limit)
            low = nearest(r.low_uM, g.level.to_numpy(), limit)
            n = len({v for v in (low, high) if v is not None})
            rows.append(
                {
                    "key": r.key,
                    "name": r["name"],
                    "panel": scope,
                    "limit": limit,
                    "planned_high": r.high_uM,
                    "planned_low": r.low_uM,
                    "near_high": high,
                    "near_low": low,
                    "distinct": n,
                    "both": n == 2,
                }
            )
    return pd.DataFrame(rows)


def coverage(bench):
    plans = read("planned.csv")
    base = plans.merge(bench, how="left", on=KEYS, suffixes=("_planned", ""))
    groups = []
    for tag, g in base.groupby("panel"):
        eligible = g[g.enough.eq(True)]
        supported = eligible[eligible.under_low.eq(True)]
        flagged = eligible[eligible.all_above.eq(True)]
        groups.append(
            {
                "panel": tag,
                "linked": g.key.nunique(),
                "linked_levels": len(g),
                "observed": g[~g.missing].key.nunique(),
                "eligible": eligible.key.nunique(),
                "levels": len(eligible),
                "under": supported.key.nunique(),
                "under_levels": len(supported),
                "incomplete": eligible[
                    eligible.result == "Too little data"
                ].key.nunique(),
                "incomplete_under": supported[
                    supported.result == "Too little data"
                ].key.nunique(),
                "positive": eligible[eligible.positive == eligible.units].key.nunique(),
                "cleared": flagged.key.nunique(),
                "cleared_under": flagged[flagged.under_low.eq(True)].key.nunique(),
                "two_thirds": eligible[eligible.two_thirds.eq(True)].key.nunique(),
                "agreed": eligible[eligible.agreed.eq(True)].key.nunique(),
                "follow": eligible[eligible.follow.eq(True)].key.nunique(),
            }
        )
    return pd.DataFrame(groups)


def run(check):
    validate()
    main = PANELS[study()]
    result, vehicle = profiles()
    save("profiles.csv", result, check)
    save("controls.csv", vehicle, check)
    bench = combined(result, main)
    save("levels.csv", bench, check)
    save("proposed.csv", gap_tests(bench, main), check)
    c = coverage(bench)
    save("coverage.csv", c, check)
    print(study(), c.to_dict("records"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    run(not ap.parse_args().write)
