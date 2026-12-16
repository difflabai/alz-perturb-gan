"""Find what an extra plate can actually add for every drug at the current limit."""

import argparse
import itertools

import numpy as np
import pandas as pd

from sampling import KEY, STUDY, cuts, emit, passes, read

GAP = "Too little data"
MIXED = "Depends on the study"
DEFAULT = [
    "n",
    "positive",
    "projects",
    "project_count",
    "both",
    "controls",
    "supported",
    "support_codes",
    "growth",
    "anchor",
    "direct",
    "low",
    "two",
]


def choose(g):
    allowed = g[g.within].sort_values("pert_dose", ascending=False)
    if not len(allowed):
        return []
    h = allowed.iloc[0]
    lower = allowed[allowed.pert_dose.le(h.pert_dose / 2)]
    return [h] if not len(lower) else [h, lower.iloc[0]]


def needs(group, identity, known):
    if not identity:
        return "Check drug identity", None, None, None
    if not known:
        return "Verify exposure", None, None, None
    missing = 2 - len(group)
    repeats = sum(g.n == 1 for g in group)
    extra = 2 * missing + repeats
    if not missing:
        label = "Repeat existing levels" if repeats else "Two plates at both levels"
    elif missing == 1:
        label = (
            "Add a second level and repeat the first"
            if repeats
            else "Add a second level"
        )
    else:
        label = "Add two levels"
    return label, missing, repeats, extra


def shared(a, b, plates, cut):
    x = plates[(a.key, a.pert_dose)]
    y = plates[(b.key, b.pert_dose)]
    z = x.merge(y, on="rna_plate", suffixes=("_a", "_b"), validate="1:1")
    same = z.direct_a.gt(cut) & z.direct_b.gt(cut)
    if not z.project_a.equals(z.project_b):
        raise ValueError("project")
    return {
        "common_plates": len(z),
        "common_hit": same.sum(),
        "two_shared": passes(same.sum(), len(z)),
        "common_projects": z.project_a.nunique(),
        "common_hits_projects": z.loc[same, "project_a"].nunique(),
    }


def annotate(g, plates, cut):
    row = {}
    for name, v in zip(["high", "low"], g, strict=False):
        row[name + "_uM"] = v.pert_dose
        row.update({name + "_" + key: v[key] for key in DEFAULT})
    if len(g) < 2:
        return row
    a, b = g
    if a.key != b.key or a.pert_dose < 2 * b.pert_dose:
        raise ValueError("separation")
    row.update(shared(a, b, plates, cut))
    row.update(
        {
            "two_repeated": int(a["repeat"] and b["repeat"]),
            "two_hits": int(a.two_strong and b.two_strong),
            "two_supported": int(a.support and b.support),
            "with_growth": int(a.growth_clear and b.growth_clear),
            "with_warning": int(a.growth_warning or b.growth_warning),
            "growth_missing": int(a.growth == "unknown" or b.growth == "unknown"),
            "different_codes": int(a.projects >= 2 and b.projects >= 2),
            "two_codes_repeat": int(a.two_projects and b.two_projects),
            "same_growth": int(a.anchor == b.anchor)
            if pd.notna(a.anchor) and pd.notna(b.anchor)
            else np.nan,
        }
    )
    return row


def design():
    current = read("../parent_levels/current.csv")
    work = read("../what_changes/agenda.csv")
    known = read("levels.csv.gz")
    p = read("plates.csv.gz")
    z = {key: t for key, t in known.groupby("key")}
    plates = {key: t[["rna_plate", "project", "direct"]] for key, t in p.groupby(KEY)}
    ids = set(work.key)
    if not ids.issubset(current.key):
        raise ValueError("Earlier agenda missing")
    d = cuts()["direct"]
    plan = []
    all_pairs = []
    for r in current.itertuples():
        x = z.get(r.key, known.iloc[:0])
        g = choose(x)
        verified = r.gap != "material"
        limit = r.free_peak_min_uM > 0
        status, add, repeat, readings = needs(g, verified, limit)
        open_result = r.result == GAP
        if not limit and g:
            raise ValueError("Unmeasured peak")
        rec = {
            "key": r.key,
            "name": r.name,
            "result": r.result,
            "gap": r.gap,
            "estimate_uM": r.free_peak_min_uM,
            "on_agenda": int(r.key in ids),
            "incomplete": int(open_result),
            "reusable": int(r.growth_for_follow_up),
            "observations": len(x),
            "in_range": int(x.within.sum()),
            "in_range_repeated": int((x.within & x["repeat"]).sum()),
            "selected": len(g),
            "some_positive": int(bool(len(g) and any(v.positive > 0 for v in g))),
            "zero_hits_at_one_level": int(any(v.positive == 0 for v in g)),
            "coverage": status,
            "new_levels": add,
            "extra_at_existing": repeat,
            "additional_plate_readings": readings,
        }
        rec.update(annotate(g, plates, d))
        plan.append(rec)
        # Extra diagnostic. No skipping a level in the selected analysis.
        possible = x[x.within & x.two_strong].sort_values("pert_dose", ascending=False)
        for i, j in itertools.combinations(range(len(possible)), 2):
            a, b = possible.iloc[i], possible.iloc[j]
            if a.pert_dose < 2 * b.pert_dose:
                continue
            pair = annotate([a, b], plates, d)
            pair["selected"] = int(
                len(g) == 2
                and a.pert_dose == g[0].pert_dose
                and b.pert_dose == g[1].pert_dose
            )
            all_pairs.append(dict(key=r.key, name=r.name, **pair))
    t = pd.DataFrame(plan)
    permitted = t[t.selected.eq(2)].copy()
    if not len(permitted):
        raise ValueError("No qualifying dose pairs")
    fields = [
        "key",
        "name",
        "selected",
        *annotate(choose(z[permitted.key.iloc[0]]), plates, d).keys(),
    ]
    tested = pd.DataFrame(all_pairs, columns=fields)
    if len(tested) and int(t.two_hits.sum()) != int(tested.selected.sum()):
        raise ValueError("Pair comparison")
    return t, tested


def summaries(t):
    out = []
    for label, mask in [
        ("listed", t.key.notna()),
        ("incomplete", t.incomplete.eq(1)),
        ("work list", t.on_agenda.eq(1)),
        ("incomplete in lists", t.on_agenda.eq(1) & t.incomplete.eq(1)),
        ("incomplete with growth plan", t.incomplete.eq(1) & t.reusable.eq(1)),
    ]:
        g = t[mask]
        for group, v in [("all", g), *g.groupby("coverage")]:
            fit = v.additional_plate_readings.notna()
            pair = v.selected.eq(2)
            out.append(
                {
                    "group": label,
                    "coverage": group,
                    "drugs": len(v),
                    "known": fit.sum(),
                    "with_level": v.selected.gt(0).sum(),
                    "one": v.selected.eq(1).sum(),
                    "with_pair": pair.sum(),
                    "repeated": v.two_repeated.sum(),
                    "two_projects": v.different_codes.sum(),
                    "shared": v.common_plates.ge(2).sum(),
                    "same_project": v.common_projects.ge(1).sum(),
                    "two_positives": v.two_hits.sum(),
                    "two_cross_project": v.two_codes_repeat.sum(),
                    "two_shared": v.common_hit.ge(2).sum(),
                    "support": v.two_supported.sum(),
                    "warnings": v.with_warning.sum(),
                    "growth_unknown": v.growth_missing.sum(),
                    "same_growth": v.same_growth.sum(),
                    "clear": v.with_growth.sum(),
                    "only_repeats": (
                        fit & v.extra_at_existing.gt(0) & v.new_levels.eq(0)
                    ).sum(),
                    "repeat_needed": (fit & v.extra_at_existing.gt(0)).sum(),
                    "new_level_needed": (fit & v.new_levels.gt(0)).sum(),
                    "current_negative": (v.zero_hits_at_one_level.eq(1) & fit).sum(),
                    "need_levels": v.new_levels.sum(min_count=1),
                    "extra_at_existing": v.extra_at_existing.sum(min_count=1),
                    "additional": v.additional_plate_readings.sum(min_count=1),
                }
            )
    return pd.DataFrame(out)


def download(t):
    def count(v):
        return "" if pd.isna(v) else int(v)

    a = []
    for r in t.itertuples():
        a.append(
            {
                "Medicine": r.name,
                "Original decision": r.result,
                "Technical coverage": r.coverage,
                "Levels measured in range": r.in_range,
                "Higher level (uM)": r.high_uM,
                "Plates at higher level": count(r.high_n),
                "Hits at higher level": count(r.high_positive),
                "Projects at higher level": count(r.high_projects),
                "Growth at higher level": r.high_growth,
                "Lower level (uM)": r.low_uM,
                "Plates at lower level": count(r.low_n),
                "Hits at lower level": count(r.low_positive),
                "Projects at lower level": count(r.low_projects),
                "Growth at lower level": r.low_growth,
                "Distinct plates shared by both levels": count(r.common_plates),
                "New levels needed for coverage": count(r.new_levels),
                "Repeats at measured levels needed for coverage": count(
                    r.extra_at_existing
                ),
                "Additional plate readings at minimum": count(
                    r.additional_plate_readings
                ),
                "On earlier work list": "yes" if r.on_agenda else "no",
                "Drug ID": r.key,
            }
        )
    return pd.DataFrame(a).sort_values("Medicine")


def run(check):
    t, pairs = design()
    out = summaries(t)
    emit("testing.csv", t, check)
    emit("all_signals.csv", pairs, check)
    emit("coverage.csv", out, check)
    agenda = t[t.on_agenda.eq(1)]
    emit("agenda.csv", agenda, check)
    emit("medicines.csv", download(t), check)
    print(
        STUDY,
        len(t),
        len(agenda),
        t.selected.eq(2).sum(),
        t.two_repeated.sum(),
        t.two_hits.sum(),
        t.two_supported.sum(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
