"""Lock exact pair choices without reading gene scores. Each line gets one vote."""

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

from fixed import (
    GROUP,
    HERE,
    LEVEL,
    LIMIT,
    LINE,
    ROOT,
    STUDY,
    datafiles,
    emit,
    frame,
    read,
    stamp,
    universe,
)


def choices(support, cap=LIMIT, target=None, desired=None, tolerance=1):
    if pd.isna(cap) or cap <= 0:
        return []
    doses = sorted(
        [
            v
            for v in support
            if v <= min(cap, LIMIT) and (target is None or v in target)
        ],
        reverse=True,
    )
    pairs = []
    for hi in doses:
        for lo in doses:
            if lo * 2 > hi:
                continue
            gap = (
                1
                if desired is None
                else max(
                    hi / desired[1], desired[1] / hi, lo / desired[0], desired[0] / lo
                )
            )
            if gap > tolerance:
                continue
            common = sorted(support[hi] & support[lo])
            if common:
                pairs.append((gap, lo, hi, common))
    return sorted(pairs, key=lambda item: (item[0], -item[2], -item[1]))


def lock(pairs):
    z = next((item for item in pairs if len(item[3]) >= 3), None)
    if not z:
        return {"low": np.nan, "high": np.nan, "lines": 0}
    return {"low": z[1], "high": z[2], "lines": len(z[3])}


def counts(pairs):
    return max([0, *[len(t[3]) for t in pairs]])


def panel():
    m = universe()
    caps = frame(
        "parent_levels/current.csv", usecols=["key", "reference", "free_peak_min_uM"]
    )
    caps["free_peak_min_uM"] = caps.free_peak_min_uM.where(caps.free_peak_min_uM.gt(0))
    p = frame(
        "active_parent/plans.csv",
        usecols=["key", "kept", "new_low", "new_high", "min_free"],
    )
    p = p[p.kept].copy()
    g = m.merge(caps, on="key", how="left", validate="1:1").merge(
        p, on="key", how="left", validate="1:1"
    )
    if (
        not g.planned.eq(1).equals(g.kept.eq(True))
        or not (p.new_high <= p.min_free).all()
    ):
        raise ValueError("Different plan")
    if (
        g.loc[g.free_peak_min_uM.notna(), "reference"]
        .isin(["total upper bound", "none"])
        .any()
    ):
        raise ValueError("Bound in caps")
    return g


def levels():
    t = read(HERE / "plates.csv.gz")
    t = t[~t.blocked]
    source = t[t.source]
    if set(source.rna_plate) & set(t[t.line.eq(LINE)].rna_plate) or LINE in set(
        source.line
    ):
        raise ValueError("Target leakage")
    if t.duplicated(GROUP + ["rna_plate"]).any():
        raise ValueError("Duplicate plate")
    y = t[t.line.eq(LINE)].groupby(LEVEL).size().rename("count").reset_index()
    x = frame("individual_wells/levels.csv.gz", usecols=[*LEVEL, "plates", "role"])
    a = frame("wider_plates/levels.csv.gz", usecols=[*LEVEL, "plates", "held"])
    target = pd.concat(
        [
            a[a.held.eq(0)][[*LEVEL, "plates"]],
            x[x.role.eq("listed")][[*LEVEL, "plates"]],
        ]
    )
    o = y.merge(target, on=LEVEL, validate="1:1")
    if not o["count"].equals(o.plates):
        raise ValueError("Target disagreement")
    target = defaultdict(set)
    for k, d, n in o[["key", "pert_dose", "plates"]].values:
        if n >= 2:
            target[k].add(d)
    support = defaultdict(lambda: defaultdict(set))
    single = defaultdict(lambda: defaultdict(set))
    for (k, d, l), n in source.groupby(GROUP).size().items():
        single[k][d].add(l)
        if n >= 2:
            support[k][d].add(l)
    return target, support, single


def study(check=False):
    emit("inputs.json", {f: stamp(ROOT / f) for f in datafiles()}, check)
    data = panel()
    target, sources, single = levels()
    rows = []
    for m in data.itertuples():
        k = m.key
        s = sources[k]
        t = target[k]
        common = choices(s, target=t)
        pair = lock(common)
        status = "entered"
        if m.fold == -2:
            status = "no archived predictors"
        elif not t or 2 * min(t) > max(t):
            status = "no repeated target pair"
        elif not common:
            status = "no shared repeated pair"
        elif not pair["lines"]:
            status = "fewer than three other lines"
        row = dict(
            key=k,
            name=m.name,
            fold=m.fold,
            family=m.family,
            status=status,
            target_levels=len(t),
            max_shared=counts(common),
            **pair,
        )
        if m.fold < 0:
            cap = m.free_peak_min_uM
            blood = choices(s, cap)
            within = choices(s, cap, t)
            row.update(
                lab=m.lab,
                free_peak=cap,
                reference=m.reference,
                planned=int(m.planned),
                changes_list=int(m.unresolved_list_difference),
                single_lines=counts(choices(single[k], cap)),
                max_lines=counts(blood),
                target_also=counts(within),
            )
            row.update({"blood_" + col: v for col, v in lock(blood).items()})
            if m.planned == 1:
                plan = (m.new_low, m.new_high)
                row.update(
                    plan_low=m.new_low,
                    plan_high=m.new_high,
                    plan_cap=m.min_free,
                    exact_once=counts(choices(single[k], m.min_free, desired=plan)),
                    exact=counts(choices(s, m.min_free, desired=plan)),
                    nearby=counts(choices(s, m.min_free, desired=plan, tolerance=1.25)),
                )
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("key")
    emit("cohort.csv", df, check)
    print(STUDY, df[df.status.eq("entered")].groupby("fold").size().to_dict())
    w = df[df.lab.eq("Too little data")]
    print(
        "gaps",
        len(w),
        "with cap",
        w.free_peak.notna().sum(),
        "both once",
        w.single_lines.gt(0).sum(),
        "twice",
        w.max_lines.gt(0).sum(),
        "3+",
        w.blood_lines.gt(0).sum(),
        "also target",
        w.target_also.ge(3).sum(),
        "changes",
        w[w.changes_list.eq(1)].blood_lines.gt(0).sum(),
    )
    print(
        "planned",
        w.planned.sum(),
        "exact",
        w.loc[w.exact.gt(0), "name"].tolist(),
        "nearby",
        w.loc[w.nearby.gt(0), "name"].tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    study(**vars(p.parse_args()))
