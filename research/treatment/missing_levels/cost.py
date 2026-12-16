"""Audit the gap before planning a second measurement. See PLAN.md for scope."""

import argparse
import json
from collections import Counter

from measurements import ROOT, emit, index, load, numeric, read
from minimum import BLOCKED, brute_single, cost
from windows import select


def conditions(points, view):
    for d, r in points.items():
        if view == "some":
            ok = True
        elif view == "direct":
            ok = r.direct
        elif view == "particle":
            ok = r.particle
        elif view == "joint":
            ok = r.agree
        elif view == "plates":
            ok = (
                r.agree
                and r.plates >= 2
                and r.repeated is not False
                and r.repeated_pg is not False
            )
        elif view == "sensitivity":
            ok = (
                r.agree
                and r.corroborated is not False
                and (r.repeated is None or (r.adjusted and r.adjusted_pg))
            )
        elif view == "growth":
            ok = r.agree and r.growth == "clear"
        elif view == "robust":
            ok = (
                r.agree
                and r.growth == "clear"
                and r.plates >= 2
                and r.corroborated is not False
                and (
                    r.repeated is None
                    or (r.repeated and r.repeated_pg and r.adjusted_repeat)
                )
            )
        else:
            raise ValueError(view)
        if ok:
            yield d


def minimum(doses, refs, verify=True):
    pos = [(v["free_min_uM"], v["free_max_uM"]) for v in refs]
    lower = min(numeric(lo) for lo, hi in pos)
    upper = max(numeric(hi) for lo, hi in pos)
    hi, lo = select(doses, lower)
    between = [x for x in doses if lower < x <= upper]
    stats = {
        "in_range": sum(d <= lower for d in doses),
        "original_high": hi,
        "original_low": lo,
        "higher_estimate_adds": len(between),
        "pair_fixed_fail": int(any(d and not doses[d].direct for d in [hi, lo])),
        "high_failed": int(hi is not None and not doses[hi].direct),
        "high_fails_everywhere": int(
            bool(hi) and not any(doses[x].direct for x in [*between, hi])
        ),
        "at_ceiling": int(hi == min(10, lower)),
        "low_overshadowed": int(
            hi is not None
            and any(2 * d <= hi and doses[d].direct and d != lo for d in doses)
        ),
    }
    seen = {}
    for view in [
        "some",
        "direct",
        "particle",
        "joint",
        "plates",
        "sensitivity",
        "growth",
        "robust",
    ]:
        good = frozenset(conditions(doses, view))
        if good not in seen:
            capped = cost(doses, good, pos)
            uncapped = cost(doses, good, pos, None)
            if verify and (
                capped[2] != brute_single(doses, good, min(10, lower))
                or uncapped[2] != brute_single(doses, good, lower)
            ):
                raise ValueError("Boundary mismatch")
            seen[good] = capped, uncapped
        (fixed, flexible, at_low), (no_cap, other, _old) = seen[good]
        stats[view] = fixed
        stats[view + "_variable"] = flexible
        if view in {"direct", "joint", "robust", "some"}:
            stats[view + "_lower"] = at_low
            stats[view + "_no_cap"] = no_cap
            stats[view + "_variable_no_cap"] = other
        if view in {"joint", "direct", "particle", "robust"}:
            stats["good_" + view] = sum(d <= lower for d in good)
    return stats


def explain(result):
    if result["joint"] == BLOCKED:
        return (
            "top reading fixed"
            if result["at_ceiling"]
            else "different pairs by estimate"
        )
    if result["joint"] == 1:
        return "one to pursue a match"
    if result["joint"] == 0:
        return "gene match already"
    if result["some"] == 0:
        return "pair already missed"
    if result["some"] == 1:
        return "one to compare, two to pursue a match"
    return "two to compare"


def choices():
    roster = json.loads(
        (ROOT.parent / "rounds/2026-12-15-products/picks.json").read_text()
    )
    if len(roster) != 33 or any(
        len(set(v)) != 10 or len(v) != 10 for v in roster.values()
    ):
        raise ValueError("Changed shortlist")
    slots = index(read("exposure_gaps/slots.csv"))
    if set().union(*roster.values()) != slots.keys():
        raise ValueError("Wrong union")
    for k, v in slots.items():
        if int(v["in_lists"]) != sum(k in ids for ids in roster.values()):
            raise ValueError("Changed picks")
    return roster, slots


def growth(row):
    if row["warnings_near_plan"]:
        return "conflicting growth"
    if row["new_high_uM"]:
        return "new plan"
    if row["current_plan"]:
        return "earlier plan"
    return ""


def plans(k, stages, screen):
    if k in stages:
        if screen["new_high_uM"]:
            raise ValueError("Unexpected second plan")
        r = stages[k]
        required = [numeric(v) for v in r["selected_missing_uM"].split("|")]
        if len(set(required)) != len(required) or len(required) != int(
            r["missing_gene_levels"]
        ):
            raise ValueError("New levels")
        hi, lo = numeric(r["high_gene_uM"]), numeric(r["low_gene_uM"])
        if not set(required) <= {lo, hi}:
            raise ValueError("Pair not covered")
        return hi, lo, set(required)
    if screen["new_high_uM"]:
        hi, lo = numeric(screen["new_high_uM"]), numeric(screen["new_low_uM"])
        return hi, lo, {hi, lo}
    return None


def check_plan(doses, plan, refs):
    hi, lo, wanted = plan
    if 2 * lo > hi or not 0 < lo < hi <= 10:
        raise ValueError("Bad planned amount")
    lower = min(float(v["free_min_uM"]) for v in refs)
    upper = max(float(v["free_max_uM"]) for v in refs)
    if hi > lower:
        raise ValueError("Plan fails lower limit")
    full = set(doses) | wanted
    planned = (hi, lo)
    primary = select(full, lower)
    at_high = select(full, upper)
    fixed = primary == planned and at_high == planned
    levels = planned if fixed else primary
    old_miss = [d for d in levels if d in doses and not doses[d].agree]
    return {
        "high": hi,
        "low": lo,
        "missing_in_pair": len({hi, lo} - set(doses)),
        "was_missing": len(wanted),
        "still_needed": len(wanted - set(doses)),
        "keeps_pair": int(fixed),
        "high_at_min": primary[0],
        "low_at_min": primary[1],
        "high_at_max": at_high[0],
        "low_at_max": at_high[1],
        "prior_gene_miss": int(bool(old_miss)),
        "old_levels_selected": len(set(levels) & set(doses)),
        "all_old_two_plates": int(
            all(doses[d].plates >= 2 for d in levels if d in doses)
        )
        if set(levels) & set(doses)
        else "",
        "planned_gene_match_possible": int(fixed and not old_miss),
    }


def action(r, org):
    if r["gap"] == "material":
        return "form"
    if not r["free_peak_min_uM"]:
        return "no peak"
    if float(r["free_peak_min_uM"]) == 0:
        return "no positive lower estimate"
    return explain(org)


def run(check):
    cohort, refs, data = load()
    names, slots = choices()
    screens = index(read("growth_panels/coverage.csv"))
    stages = index(read("exposure_gaps/measurements.csv"))
    collected = []
    plan_checks = []
    core = []
    for k, r in sorted(cohort.items(), key=lambda z: z[1]["name"]):
        if r["result"] != "Too little data":
            continue
        sc = screens[k]
        slot = slots.get(k, {})
        plan = plans(k, stages, sc)
        label = growth(sc)
        if bool(label) != bool(plan):
            raise ValueError(("Wrong plan", k, label, plan))
        head = {
            "name": r["name"],
            "key": k,
            "gap": r["gap"],
            "free_min": r["free_peak_min_uM"],
            "free_max": r["free_peak_max_uM"],
            "source": r["reference"],
            "growth_plan": label,
            "lists": int(slot.get("in_lists", 0)),
            "pg_first": int(slot.get("first_pg", 0)),
            "pg_repeat": int(slot.get("repeat_pg", 0)),
        }
        by = {}
        if r["gap"] != "material" and float(r["free_peak_min_uM"] or 0) > 0:
            for mode in ["profile", "wells"]:
                doses = data[mode, k]
                by[mode] = minimum(doses, refs[k])
                collected.append(
                    {**head, "view": mode, "question": explain(by[mode]), **by[mode]}
                )
                if plan:
                    info = check_plan(doses, plan, refs[k])
                    plan_checks.append({**head, "view": mode, **info})
        elif plan:
            raise ValueError("Plan without boundary")
        main = by.get("profile", {})
        why = action(r, main)
        core.append(
            {
                **head,
                "question": why,
                "need_pair": main.get("some"),
                "need_gene_match": main.get("joint"),
                "with_checks": main.get("robust"),
                "higher_miss": main.get("high_failed"),
                "match_variable": main.get("joint_variable"),
                "without_cap": main.get("joint_no_cap"),
                "any_pair_wells": by.get("wells", {}).get("some"),
                "match_wells": by.get("wells", {}).get("joint"),
                "with_checks_wells": by.get("wells", {}).get("robust"),
            }
        )
    emit("gaps.csv", core, check)
    emit("minimum.csv", collected, check)
    emit("planned.csv", plan_checks, check)
    models = []
    for name, picks in names.items():
        subset = [r for r in core if r["key"] in picks]
        indicators = Counter(cohort[k]["result"] for k in picks)
        out = {
            "method": name,
            "miss": indicators["Fell short"],
            "mixed": indicators["Depends on the study"],
            "open": len(subset),
            "needs_identity": sum(r["gap"] == "material" for r in subset),
            "needs_blood": sum(
                r["question"] in {"no peak", "no positive lower estimate"}
                for r in subset
            ),
            "one_for_pair": sum(r["need_pair"] == 1 for r in subset),
            "two_for_pair": sum(r["need_pair"] == 2 for r in subset),
            "one_for_gene": sum(r["need_gene_match"] == 1 for r in subset),
            "two_for_gene": sum(r["need_gene_match"] == 2 for r in subset),
            "blocked": sum(r["need_gene_match"] == BLOCKED for r in subset),
            "growth_plan": sum(
                r["growth_plan"] in {"earlier plan", "new plan"} for r in subset
            ),
        }
        if (
            sum(
                out[k]
                for k in (
                    "miss",
                    "mixed",
                    "needs_identity",
                    "needs_blood",
                    "one_for_gene",
                    "two_for_gene",
                    "blocked",
                )
            )
            != 10
        ):
            raise ValueError("Bad method panel")
        models.append(out)
    emit("methods.csv", models, check)
    print(Counter(r["question"] for r in core))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
