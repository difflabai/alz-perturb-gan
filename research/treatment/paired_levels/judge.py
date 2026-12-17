"""Replay a fixed selection on each panel and keep missing tests visible."""

import argparse
import json
from itertools import combinations
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from choose import (
    HERE,
    PREVIOUS,
    PRIMARY,
    ROUND,
    STUDY,
    TRAIN,
    WIDER,
    emit,
    frame,
    stamp,
)
from learn import BASE, FINAL, K

if HERE == PREVIOUS:
    raise ValueError("Output paths")
import evaluate as previous
import features
import growth_audit


def observe(z, check):
    out = []
    for group, tag in [(PRIMARY, "cap"), (WIDER, "all")]:
        rows = z[z.panel == group].sort_values("key", ignore_index=True)
        if not rows.fold.eq(-1).all() or not rows.key.is_unique:
            raise ValueError("Wrong split")
        t = features.target(rows.assign(status="entered"), False)
        u = rows.merge(t, on="key", validate="1:1")
        cuts = frame("individual_wells/cutoffs.csv").set_index("view").cutoff
        u["pass_direct"] = u.minimum.gt(cuts.direct)
        u["pass_generated"] = u.generated.gt(cuts.separate)
        u["positive_target"] = u.minimum.gt(0)
        u["within"] = u.free_peak.ge(u.high)
        if group == PRIMARY and not u.within.all():
            raise ValueError("Out of range")
        u["growth"] = np.select(
            [
                u.high_growth.eq("warning") | u.low_growth.eq("warning"),
                u.high_growth.eq("clear") & u.low_growth.eq("clear"),
            ],
            ["warning", "clear"],
            default="unknown",
        )

        def save(f, t, verify, tag=tag):
            emit(tag + "_" + f, t, verify)

        with patch.object(growth_audit, "emit", save):
            u = growth_audit.audit(u, check)
        u["joint"] = u.pass_generated & u.pass_direct
        u["both"] = u.joint & u.growth.eq("clear") & u.within
        out.append(u)
    t = pd.concat(out, ignore_index=True)
    old = frame(PREVIOUS / "outcomes.csv").set_index("key").sort_index()
    orig = t[(t.panel == WIDER) & t.previous].set_index("key").sort_index()
    if not orig.index.equals(old.index):
        raise ValueError("Lost original rows")
    for name in [
        "minimum",
        "high",
        "low",
        "generated",
        "growth",
        "pass_direct",
        "within",
        "extra_clear",
    ]:
        pd.testing.assert_series_equal(old[name], orig[name], check_exact=True)
    return t


def order(rows, pred):
    if not rows.key.is_unique:
        raise ValueError("Duplicated label")
    return pred.loc[rows.key].reset_index(drop=True)


def summary(rows, systems, subset):
    if len(rows) != len(systems) or not rows.key.is_monotonic_increasing:
        raise ValueError("Misaligned comparison")
    stats = []
    slots = []
    names = {}
    n = len(rows)
    y = rows.minimum.to_numpy()
    if n < 1:
        return [], [], []
    rhos = (
        previous.correlations(systems.to_numpy(), y)
        if n > 1
        else np.full(len(systems.columns), np.nan)
    )
    for j, m in enumerate(systems):
        order = np.argsort(-systems[m].to_numpy(), kind="stable")
        pick = rows.iloc[order[:K]]
        labels = {"panel": rows.panel.iloc[0], "subset": subset, "rule": m}
        names[m] = set(pick.key)
        stats.append(
            dict(
                **labels,
                n=n,
                families=rows.family.nunique(),
                available=min(n, K),
                hits_total=int(rows.pass_direct.sum()),
                repeat5=int(pick.head(5).pass_direct.sum()),
                repeat10=int(pick.pass_direct.sum()),
                positive10=int(pick.positive_target.sum()),
                joint10=int(pick.joint.sum()),
                both10=int(pick.both.sum()),
                warning10=int(pick.growth.eq("warning").sum()),
                growth_unknown10=int(pick.growth.eq("unknown").sum()),
                warnings_among_hits=int(
                    (pick.pass_direct & pick.growth.eq("warning")).sum()
                ),
                families_hit=pick[pick.pass_direct].family.nunique(),
                rho=rhos[j],
                chance10=hypergeom.sf(
                    pick.pass_direct.sum() - 1, n, rows.pass_direct.sum(), len(pick)
                ),
            )
        )
        slots.append(
            pick[
                [
                    "key",
                    "name",
                    "family",
                    "low",
                    "high",
                    "minimum",
                    "pass_direct",
                    "pass_generated",
                    "growth",
                    "within",
                    "both",
                    "previous",
                    "lab",
                ]
            ].assign(**labels, rank=np.arange(1, len(pick) + 1))
        )
    overlaps = []
    for a, b in combinations([*BASE, *FINAL, "Six ridge"], 2):
        overlaps.append(
            {
                "panel": rows.panel.iloc[0],
                "subset": subset,
                "left": a,
                "right": b,
                "shared": len(names[a] & names[b]),
                "different_each": len(names[a] - names[b]),
            }
        )
    return stats, slots, overlaps


def bounds(rows, systems):
    labels = [*BASE, *FINAL, "Six ridge", "Direct swap 22", "Direct swap 251"]
    raw = systems[labels].to_numpy()
    y = rows.minimum.to_numpy()
    result = []
    if len(rows) < 2:
        return result
    r = previous.correlations(raw, y)
    pooled = []
    for i in previous.family_draws(rows.family.to_numpy()):
        if np.unique(y[i]).size < 2:
            continue
        values = raw[i]
        ok = values.max(axis=0) > values.min(axis=0)
        c = previous.correlations(values, y[i])
        pooled.append(np.where(ok, c, np.nan))
    if not pooled:
        return result
    out = np.array(pooled)
    for k, v in enumerate(labels):
        for ref in [
            None,
            *(
                [*BASE, "Six ridge", "Direct swap " + v.split()[-1]]
                if v in FINAL
                else []
            ),
        ]:
            nums = out[:, k] if ref is None else out[:, k] - out[:, labels.index(ref)]
            nums = nums[np.isfinite(nums)]
            if not len(nums):
                continue
            lo, hi = np.quantile(nums, [0.025, 0.975])
            result.append(
                {
                    "panel": rows.panel.iloc[0],
                    "rule": v,
                    "against": ref if ref else "absolute",
                    "value": r[k] if ref is None else r[k] - r[labels.index(ref)],
                    "low": lo,
                    "high": hi,
                    "draws": len(nums),
                }
            )
    return result


def decide(table, intervals):
    main = table[(table.panel == PRIMARY) & (table.subset == "all")].set_index("rule")
    delta = intervals[
        (intervals.panel == PRIMARY)
        & intervals.rule.isin(FINAL)
        & intervals.against.isin(BASE)
    ]
    criteria = {
        "enough_families": main.families.min() >= 30,
        "both_positive": len(delta) == len(BASE) * len(FINAL) and (delta.low > 0).all(),
        "two_extra": main.loc[FINAL, "repeat10"].min()
        >= 2 + main.loc[BASE, "repeat10"].max(),
        "two_families": main.loc[FINAL, "families_hit"].min() >= 2,
        "warnings": main.loc[FINAL, "warning10"].max()
        <= main.loc[BASE, "warning10"].min(),
    }
    return {
        "advance": bool(all(criteria.values())),
        "criteria": {k: bool(v) for k, v in criteria.items()},
    }


def availability(z, t):
    q = z[z.panel == PRIMARY][
        [
            "key",
            "name",
            "family",
            "previous",
            "lab",
            "planned",
            "changes_list",
            "free_peak",
            "high",
            "low",
            "lines",
        ]
    ].copy()
    u = t[t.panel == WIDER].set_index("key")
    for k in ["low", "high", "within", "pass_direct", "growth"]:
        q["uncapped_" + k] = q.key.map(u[k])
    a = t[t.panel == PRIMARY].set_index("key")
    for k in ["pass_direct", "growth", "both"]:
        q[k] = q.key.map(a[k])
    q["previously_in_range"] = q.previous & q.uncapped_within.eq(True)
    q["changed"] = q.high.notna() & (
        ~q.high.eq(q.uncapped_high) | ~q.low.eq(q.uncapped_low)
    )
    q["added_without_predictor"] = q.high.notna() & ~q.previous
    q["recovered_by_cap"] = q.high.notna() & q.changed & q.previous
    if not (
        q.previously_in_range.astype(int)
        + q.added_without_predictor.astype(int)
        + q.recovered_by_cap.astype(int)
    ).equals(q.high.notna().astype(int)):
        raise ValueError("Overlapping gains")
    if q[q.high.notna()].uncapped_high.isna().any():
        raise ValueError("Unknown pair")
    q["gap"] = np.select(
        [q.high.notna(), q.uncapped_high.isna(), q.free_peak.isna()],
        ["covered", "no repeated common pair", "need verified peak"],
        default="no pair under peak",
    )
    return q


def independent(u):
    src = frame(HERE / "features.csv")
    a = src[
        (src.scope == "other projects") & (src.panel != TRAIN) & (src.n >= 3)
    ].merge(
        u[["panel", "key", "minimum", "pass_direct"]],
        on=["panel", "key"],
        validate="1:1",
    )
    a["correct_sign"] = a.Median.gt(0).eq(a.minimum.gt(0))
    return a[
        [
            "panel",
            "key",
            "low",
            "high",
            "n",
            "Median",
            "minimum",
            "correct_sign",
            "pass_direct",
        ]
    ]


def run(check=False):
    locked = json.loads((HERE / "freeze.json").read_text())
    if any(stamp(HERE / k) != v for k, v in locked.items()):
        raise ValueError("Changed ranking")
    z = frame(HERE / "coverage.csv")
    x = observe(z[z.lines.gt(0) & z.panel.ne(TRAIN)], check)
    a = availability(z, x)
    emit("all_drugs.csv", a, check)
    emit("other_projects.csv", independent(x), check)
    emit("outcomes.csv", x, check)
    pred = frame(HERE / "predictions.csv.gz")
    stats, slots, overlap, intervals = [], [], [], []
    for name, t in x.groupby("panel"):
        u = t.reset_index(drop=True)
        m = pred[pred.panel == name].set_index("key")
        if not u.key.tolist() == m.index.tolist() or not np.array_equal(
            u.family, m.family
        ):
            raise ValueError("Order drift")
        scores = m.drop(columns=["family", "previous", "panel"])
        if name == PRIMARY and len(u) >= K:
            if previous.picks(scores.reset_index()) != json.loads(
                (ROUND / "picks.json").read_text()
            ):
                raise ValueError("Shortlist")
            emit(
                ROUND / "outcomes.csv",
                pd.DataFrame(
                    {"id": u.key, "outcome": np.where(u.pass_direct, "pass", "fail")}
                ),
                check,
            )
        intervals.extend(bounds(u, order(u, scores)))
        for sub, case in [
            ("all", u),
            ("previous", u[u.previous]),
            ("added", u[~u.previous]),
            ("changed levels", u[u.key.isin(a[a.changed].key)]),
            ("original gaps", u[u.lab.eq("Too little data")]),
        ]:
            if not len(case):
                continue
            v, r, s = summary(case, order(case, scores), sub)
            stats += v
            slots += r
            overlap += s
    stat = pd.DataFrame(stats)
    limits = pd.DataFrame(intervals)
    slots = pd.concat(slots, ignore_index=True)
    old = frame(HERE / "lists.csv")
    check_slots = slots[slots.subset.eq("all")][["panel", "rule", "key", "rank"]]
    if len(
        old.merge(check_slots, on=["panel", "rule", "key", "rank"], validate="1:1")
    ) != len(old) or len(old) != len(check_slots):
        raise ValueError("Changed slots")
    emit("results.csv", stat, check)
    emit("intervals.csv", limits, check)
    emit("slots.csv.gz", slots, check)
    emit("overlap.csv", pd.DataFrame(overlap), check)
    emit("decision.json", decide(stat, limits), check)
    print(
        STUDY,
        x.groupby("panel")
        .agg({"pass_direct": "sum", "both": "sum", "key": "size"})
        .to_string(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
