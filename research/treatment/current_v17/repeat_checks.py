"""Retrospective sensitivity checks on plate sharing, support and concentration."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr

from repeat_measures import ALL, CORE
from repeat_roster import DOSE, LEVEL, OUT, D, read, save
from repeat_test import load


def compare(key, z, cut):
    rows = []
    for k in ALL:
        t = z.sort_values(["first_" + k, "key"], ascending=[False, True])
        top = t.head(10)
        hits = t.later_direct > cut.direct
        r = int(hits.sum())
        h = int((top.later_direct > cut.direct).sum())
        rows.append(
            {
                "check": key,
                "method": k,
                "n": len(t),
                "signals": r,
                "slots": len(top),
                "hits": h,
                "rho": spearmanr(t["first_" + k], t.later_direct).statistic
                if len(t) > 1
                else None,
                "growth_low": top.growth.eq("warning").sum(),
                "growth_clear": top.growth.eq("clear").sum(),
                "growth_missing": top.growth.eq("unknown").sum(),
                "within": top.peak.ge(top[DOSE]).sum(),
                "absent_peak": top.peak.isna().sum(),
            }
        )
    return rows


def matched(z, plates, cut):
    # Recreate an exact laboratory block using dose and complete plate membership.
    # Compare only different connectivity blocks, matched for concentration and plates.
    pp = plates[plates.order.ge(1)].merge(z[LEVEL + ["main"]], on=LEVEL, validate="m:1")
    base = pp[pp.main.eq(1)]
    sets = base.groupby("key").rna_plate.agg(tuple).rename("members")
    q = z[z.main == 1].join(sets, on="key", validate="1:1")
    q = q.sort_values("key", ignore_index=True)
    if not q.plates.eq(q.members.map(len)).all():
        raise ValueError("Wrong plate grouping")
    schedule = []
    for (dose, group), t in q.groupby([DOSE, "members"]):
        if len(t) < 2:
            continue
        # Equal validation of every rankable same-dose comparison.
        i, j = np.triu_indices(len(t), 1)
        family = t.block.to_numpy()
        y = t.later_direct.to_numpy()
        use = (family[i] != family[j]) & (y[i] != y[j])
        i, j = i[use], j[use]
        if not len(i):
            continue
        ii, jj = t.index.to_numpy()[i], t.index.to_numpy()[j]
        record = {
            "dose": dose,
            "members": "|".join(group),
            "n": len(np.unique(np.r_[ii, jj])),
            "pairs": len(i),
            "eligible": len(t),
        }
        for name in ALL:
            a = t["first_" + name].to_numpy()
            delta = (a[i] - a[j]) * np.sign(y[i] - y[j])
            record[name] = float(np.mean((delta > 0) + 0.5 * (delta == 0)))
        schedule.append(record)
    table = pd.DataFrame(schedule)
    totals = []
    for name in ALL:
        totals.append(
            {
                "method": name,
                "groups": len(table),
                "drugs": table.n.sum(),
                "pairs": table.pairs.sum(),
                "equal_drug": np.average(table[name], weights=table.n),
                "equal_pair": np.average(table[name], weights=table.pairs),
                "equal_group": table[name].mean(),
            }
        )
    result = []
    for label, mask in [
        ("all", q.main == 1),
        ("passing profiles", q.profile_support == 1),
        ("solvents", q.min_controls >= 4),
        ("at least three", q.plates >= 3),
        ("two", q.plates == 2),
        ("listed", q.origin == "listed"),
        ("wider", q.origin == "wider"),
        ("10 uM", q[DOSE] == 10),
        ("below 10", q[DOSE] < 10),
        ("within peak", q[DOSE] <= q.peak),
        ("growth clear", q.growth == "clear"),
        ("growth low", q.growth == "warning"),
        ("growth missing", q.growth == "unknown"),
    ]:
        result += compare(label, q[mask], cut)
    return table, pd.DataFrame(totals), pd.DataFrame(result)


def independent(z, plates, exposure, cut):
    use = z[(z.high + z.low == 1) & z.key.isin(exposure.key[exposure.replicated])]
    a = plates.merge(use[LEVEL], on=LEVEL, validate="m:1")
    if a.duplicated(LEVEL + ["rna_plate"]).any():
        raise ValueError("Repeated plate")
    first = a[a.order == 1]
    repeated = a[a.order > 1].merge(
        first[["key", "rna_plate"]].drop_duplicates().assign(overlap=True),
        on=["key", "rna_plate"],
        how="left",
        validate="m:1",
    )
    same = set(repeated.key[repeated.overlap.eq(True)])
    count = repeated[repeated.overlap.isna()].groupby("key")[DOSE].nunique()
    x = exposure[exposure.replicated].copy()
    x["shared_plate"] = x.key.isin(same)
    x["fresh_plates_at_both"] = x.key.isin(count.index[count == 2])
    x["first_pass"] = x.first_direct > cut.direct
    x["later_pass"] = x.later_direct > cut.direct
    x["profile_pass"] = x.low_profile_support.eq(1) & x.high_profile_support.eq(1)
    return x


def review(x, cut):
    cell = read(OUT / "cell_scores.csv")
    y = x.merge(
        cell.groupby("key")[CORE[:4]].min().add_prefix("cell_").reset_index(),
        on="key",
        how="left",
        validate="1:1",
    )
    y = y.sort_values("key")
    z = y[y.cell_direct.notna()].copy()
    names = [
        "first_direct",
        "first_projected",
        "first_generated",
        "first_blend",
        *["cell_" + k for k in CORE[:4]],
    ]
    board = []
    for s, t in [
        ("all exact", z),
        ("separate plates", z[~z.shared_plate]),
        ("all profiles", z[z.profile_pass]),
        ("clear growth", z[z.growth_clear]),
    ]:
        if len(t) < 2:
            continue
        successes = int(t.later_pass.sum())
        for method in names:
            arrange = t.sort_values([method, "key"], ascending=[False, True])
            if s == "all exact":
                y[method + "_rank"] = y.key.map(
                    dict(zip(arrange.key, range(1, len(t) + 1), strict=True))
                )
            q = arrange.head(10)
            k = int(q.later_pass.sum())
            board.append(
                {
                    "scope": s,
                    "method": method,
                    "n": len(t),
                    "available": successes,
                    "choices": len(q),
                    "found": k,
                    "expected": len(q) * successes / len(t),
                    "tail": hypergeom.sf(k - 1, len(t), successes, len(q)),
                    "every_plate": int(q.direct_repeat.sum()),
                    "joint": int(q.joint_repeat.sum()),
                    "rho": spearmanr(t[method], t.later_direct).statistic,
                }
            )
    cols = [
        "key",
        "name",
        "high_pert_dose",
        "low_pert_dose",
        "peak",
        "rule",
        "high_plates",
        "low_plates",
        "profile_pass",
        "shared_plate",
        "fresh_plates_at_both",
        "first_pass",
        "later_pass",
        "direct_repeat",
        "joint_repeat",
        "vehicle",
        "growth_warning",
        "growth_known",
        "growth_clear",
        "follow",
        "first_direct",
        "later_direct",
        "min_direct",
        "direct",
        "generated",
        "min_generated",
    ] + [n + "_rank" for n in names]
    return y[cols], pd.DataFrame(board)


def single(x, cut):
    mask = (x.peak >= x[DOSE]) & x.direct_repeat & x.generated_repeat
    return x[mask][
        [
            "key",
            "name",
            "peak",
            "rule",
            DOSE,
            "high",
            "low",
            "plates",
            "direct",
            "generated",
            "min_direct",
            "min_generated",
            "direct_adjusted",
            "generated_adjusted",
            "growth",
            "panel",
            "A549",
            "anchor",
            "profile_support",
        ]
    ]


def run(check, with_cell):
    x = load("levels")
    p = load("plates")
    t = load("exposure")
    cut = read(OUT / "cutoffs.csv").set_index("method").cut
    groups, summary, report = matched(x, p, cut)
    for k, z in [
        ("same_plates.csv", groups),
        ("same_summary.csv", summary),
        ("support.csv", report),
        ("in_range.csv", single(x, cut)),
    ]:
        save(k, z, check)
    pairs = independent(x, p, t, cut)
    print(
        D,
        len(groups),
        summary.drugs.iloc[0],
        len(pairs),
        int(pairs.shared_plate.sum()),
        int(pairs.fresh_plates_at_both.sum()),
    )
    if with_cell:
        a, b = review(pairs, cut)
        save("two_levels.csv", a, check)
        save("two_checks.csv", b, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--with-cell", action="store_true")
    run(**vars(p.parse_args()))
