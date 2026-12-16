"""Look for active levels at separate observation times. No dose interpolation."""

import argparse
import sys

import numpy as np
import pandas as pd

from local_data import GAP, KEY, ROOT, STUDY, cuts, early, emit, later, read


def sources():
    # Use the full source ledger and its supersession rules. Retain zero lower
    # bounds in the ledger, but do not let them authorize a measured level.
    sys.path.insert(0, str(ROOT / "what_changes"))
    import replay as earlier

    now = earlier.index(earlier.read("parent_levels/current.csv"))
    ledger = earlier.sources(now)
    tops = earlier.lists()
    lines = []
    for key, r in sorted(now.items()):
        values = ledger[key] if r["gap"] != "material" else []
        base = {
            "key": key,
            "name": r["name"],
            "panel": "listed",
            "outcome": r["result"],
            "gap": r["gap"],
            "reuse": int(r["growth_for_follow_up"]),
            "lists": sum(key in l for l in tops.values()),
        }
        level = earlier.lab.optional(r["free_peak_min_uM"]) if values else None
        positive = [x[2] for x in values if x[2] > 0]
        floor = min(positive, default=None)
        for kind, small in (
            ("original", level),
            ("lowest positive", floor),
            ("half lowest", floor / 2 if floor else None),
        ):
            lines.append(dict(**base, basis=kind, record="", active="", limit=small))
        for group, name, a, b, active in values:
            lines.append(
                dict(**base, basis=group, record=name, active=int(active), limit=a)
            )
    for r in read("../wider_plates/drugs.csv.gz").itertuples():
        for label in ["main", "alternative", "additional"]:
            value = getattr(r, label + "_peak")
            if pd.notna(value):
                lines.append(
                    {
                        "key": r.key,
                        "name": r.name,
                        "panel": "wider",
                        "outcome": "",
                        "gap": "",
                        "reuse": "",
                        "lists": "",
                        "basis": label,
                        "record": "",
                        "active": "",
                        "limit": value,
                    }
                )
    return pd.DataFrame(lines)


def flags(x):
    x = x.copy()
    table = read("cutoffs.csv").pivot(
        index="hours", columns="view", values="time_cutoff"
    )
    for view, prefix, first, minimum in [
        ("direct", "d", "first", "min_adjusted"),
        ("separate", "p", "first_pg", "min_adjusted_pg"),
    ]:
        cut = cuts()[view]
        timed = x.pert_time.map(table[view])
        x[prefix] = x[view].gt(cut)
        x[prefix + "_adjusted"] = (
            x["adjusted_" + view].gt(cut).where(x.min_controls.ge(4))
        )
        x[prefix + "_adjusted_all"] = (
            x[minimum].gt(cut).where(x.min_controls.ge(4) & x.plates.ge(2))
        )
        x[prefix + "_split"] = (x[first].gt(cut) & x["later_" + view].gt(cut)).where(
            x.plates.ge(2)
        )
        x[prefix + "_every"] = x["min_" + view].gt(cut).where(x.plates.ge(2))
        x[prefix + "_timed"] = x[view].gt(timed).where(timed.notna())
        x[prefix + "_repeat"] = x[prefix] & x[prefix + "_every"].eq(True)
    x["both"] = x.d & x.p
    x["repeat_both"] = x.d_repeat & x.p_repeat
    x["secondary"] = x.consistent if STUDY != "alz" else np.nan
    x["secondary_every"] = (
        x.other_yes.eq(x.plates).where(x.plates.ge(2)) if STUDY != "alz" else np.nan
    )
    x["controls"] = x.min_controls.ge(4)
    x["replicates"] = x.plates.ge(2)
    x["growth_clear"] = x.growth.eq("clear")
    x["growth_missing"] = x.growth.eq("unknown")
    x["growth_warning"] = x.growth.eq("warning")
    x["supported"] = (
        x.repeat_both
        & x.growth_clear
        & x.d_adjusted.eq(True)
        & x.p_adjusted.eq(True)
        & x.d_adjusted_all.eq(True)
        & x.p_adjusted_all.eq(True)
    )
    if STUDY != "alz":
        x["supported"] &= x.secondary.eq(True) & x.secondary_every.eq(True)
    for k in ["d", "p"]:
        x["supported"] &= ~x[k + "_timed"].eq(False)
    return x


def joined():
    x = flags(early())
    y = later()
    y["d"] = y.direct.gt(cuts()["direct"])
    y["p"] = y.separate.gt(cuts()["separate"])
    y["both"] = y.d & y.p
    y["repeat_both"] = y.both & y.repeat_direct & y.repeat_pg
    y["growth_clear"] = y.growth.eq("clear")
    observed = x.merge(
        y.rename(columns={k: "h24_" + k for k in y if k not in KEY}),
        how="left",
        on=KEY,
        validate="m:1",
    )
    observed["matched"] = observed.h24_direct.notna()
    if not (
        observed.loc[observed.matched, "growth"].values
        == observed.loc[observed.matched, "h24_growth"].values
    ).all():
        raise ValueError("growth changed at matched levels")
    observed["both_times"] = observed.both & observed.h24_both.eq(True)
    observed["repeated_times"] = observed.repeat_both & observed.h24_repeat_both.eq(
        True
    )
    return observed


def choose(x, cap):
    eligible = (
        x[x.pert_dose.le(cap)].sort_values("pert_dose", ascending=False)
        if pd.notna(cap) and cap > 0
        else x.iloc[:0]
    )
    if eligible.empty:
        return eligible, eligible
    second = eligible[eligible.pert_dose.le(eligible.pert_dose.iloc[0] / 2)]
    return eligible, pd.concat([eligible.iloc[:1], second.iloc[:1]])


CHECKS = [
    "d",
    "p",
    "both",
    "d_repeat",
    "p_repeat",
    "repeat_both",
    "controls",
    "replicates",
    "d_split",
    "p_split",
    "d_adjusted",
    "p_adjusted",
    "secondary",
    "growth_clear",
    "growth_missing",
    "growth_warning",
    "supported",
    "matched",
    "both_times",
    "repeated_times",
]


def describe(t):
    return {f: int(t[f].eq(True).sum()) for f in CHECKS}


def evaluate(limits, x):
    groups = {key: g for key, g in x.groupby(["key", "pert_time"])}
    hours = sorted(x.pert_time.unique())
    zero = x.iloc[:0]
    empty = describe(zero)
    rows = []
    detailed = []
    for r in limits.itertuples(index=False):
        for h in hours:
            data = groups.get((r.key, h), zero)
            allowed, picks = choose(data, r.limit) if not data.empty else (zero, zero)
            pair = len(picks) == 2
            if not allowed.empty and (r.basis == "original" or r.panel == "wider"):
                assignment = allowed.copy()
                assignment["basis"] = r.basis
                assignment["limit"] = r.limit
                assignment["selected"] = assignment.index.isin(picks.index)
                assignment["outcome"] = r.outcome
                assignment["gap"] = r.gap
                detailed.append(assignment)
            metrics = describe(allowed) if len(allowed) else empty
            chosen = describe(picks) if pair else empty
            anchors = picks.anchor.dropna()
            row = dict(
                **r._asdict(),
                hours=h,
                observed=len(data),
                levels=len(allowed),
                pair=int(pair),
                high=picks.pert_dose.iloc[0] if len(picks) else np.nan,
                low=picks.pert_dose.iloc[1] if pair else np.nan,
                **metrics,
            )
            row.update({"pair_" + k: int(v == 2) for k, v in chosen.items()})
            row["same_growth"] = (
                int(anchors.nunique() == 1) if pair and len(anchors) == 2 else np.nan
            )
            row["pair_any_warning"] = int(bool(chosen["growth_warning"]))
            row["pair_any_missing"] = int(bool(chosen["growth_missing"]))
            rows.append(row)
    return pd.DataFrame(rows), pd.concat(detailed, ignore_index=True)


def summarize(results):
    rows = []
    for (h, p), g in results.groupby(["hours", "panel"]):
        for group, s in (
            [
                ("all", g),
                ("missing", g[g.outcome.eq(GAP)]),
                ("growth plan", g[g.reuse.eq(1)]),
            ]
            if p == "listed"
            else [("outside", g)]
        ):
            for label, m in [
                ("original", s.basis.eq("original")),
                ("lowest positive", s.basis.eq("lowest positive")),
                ("half lowest", s.basis.eq("half lowest")),
                ("current groups", s.active.eq(1)),
                ("other groups", s.active.eq(0)),
                ("any estimate", ~s.basis.isin(["lowest positive", "half lowest"])),
                ("main", s.basis.eq("main")),
                ("alternative", s.basis.eq("alternative")),
                ("additional", s.basis.eq("additional")),
            ]:
                if not m.any():
                    continue
                f = (
                    s[m]
                    .groupby("key")
                    .agg(
                        {
                            k: "max"
                            for k in [
                                "observed",
                                "levels",
                                "pair",
                                "limit",
                                *CHECKS,
                                *["pair_" + k for k in CHECKS],
                                "pair_any_warning",
                                "pair_any_missing",
                                "same_growth",
                            ]
                        }
                    )
                )
                rows.append(
                    dict(
                        hours=h,
                        group=group,
                        basis=label,
                        drugs=len(f),
                        with_limit=int(f.limit.gt(0).sum()),
                        measured=int(f.observed.gt(0).sum()),
                        inside=int(f.levels.gt(0).sum()),
                        one=int(f.levels.eq(1).sum()),
                        pairs=int(f.pair.sum()),
                        **{
                            k: int(f[k].gt(0).sum())
                            for k in f.columns
                            if k not in ["levels", "observed", "pair", "limit"]
                        },
                    )
                )
    return pd.DataFrame(rows)


def plain_table(inside):
    def yes(v):
        return "unavailable" if pd.isna(v) else "yes" if bool(v) else "no"

    rows = []
    for r in inside[inside.basis.eq("original")].itertuples():
        rows.append(
            {
                "Medicine": r.name,
                "Hours": r.pert_time,
                "Level in lab (uM)": r.pert_dose,
                "Free blood peak estimate (uM)": r.limit,
                "Plates": r.plates,
                "Gene target met": yes(r.d),
                "ParticleGAN target met": yes(r.p),
                "Gene target met on every plate (at least two)": yes(r.d_every),
                "ParticleGAN target met on every plate (at least two)": yes(r.p_every),
                "Gene target after solvent correction": yes(r.d_adjusted),
                "Gene target at 24 hours": yes(r.h24_d),
                "ParticleGAN target at 24 hours": yes(r.h24_p),
                "Growth near this level": r.growth,
                "Overall result in original search": r.outcome,
                "Drug ID": r.key,
            }
        )
    return pd.DataFrame(rows).sort_values(["Medicine", "Hours", "Level in lab (uM)"])


def plate_checks(levels):
    rows = []
    for (h, group), x in levels.groupby(["pert_time", "panel"]):
        for view, k in [("direct", "d"), ("separate", "p")]:
            yes = x[k]
            repeat = x.replicates
            adjust = x.controls
            timed = x[k + "_timed"].notna()
            rows.append(
                {
                    "hours": h,
                    "panel": group,
                    "view": view,
                    "levels": len(x),
                    "hits": yes.sum(),
                    "repeated": repeat.sum(),
                    "single_hits": (yes & ~repeat).sum(),
                    "split_hits": (yes & x[k + "_split"].eq(True)).sum(),
                    "every_hits": (yes & x[k + "_every"].eq(True)).sum(),
                    "adjusted": adjust.sum(),
                    "adjusted_hits": (yes & x[k + "_adjusted"].eq(True)).sum(),
                    "missing_adjustment_hits": (yes & ~adjust).sum(),
                    "after_time_cutoff": (yes & x[k + "_timed"].eq(True)).sum()
                    if timed.any()
                    else np.nan,
                    "new_with_time_cutoff": (~yes & x[k + "_timed"].eq(True)).sum()
                    if timed.any()
                    else np.nan,
                    "warnings": (yes & x.growth_warning).sum(),
                    "unknown_growth": (yes & x.growth_missing).sum(),
                    "clear": (yes & x.growth_clear).sum(),
                }
            )
    return pd.DataFrame(rows)


def run(check):
    x = joined()
    levels = sources()
    all_limits, active = evaluate(levels, x)
    totals = summarize(all_limits)
    emit("limits.csv.gz", all_limits, check)
    emit("in_range.csv", active, check)
    emit("medicines.csv", plain_table(active), check)
    emit("plate_checks.csv", plate_checks(x), check)
    emit("available.csv", totals, check)
    emit("matched.csv.gz", x[x.matched].copy(), check)
    print(
        STUDY,
        len(x),
        len(x[x.matched]),
        len(active),
        int(all_limits.pair_d.sum()),
        int(all_limits.pair_p.sum()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
