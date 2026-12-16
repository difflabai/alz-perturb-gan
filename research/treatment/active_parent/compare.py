"""Stress test frozen plans, then allow the menu to change. No new activity predictions."""

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "outside_growth"))
import designs as d

sys.path.insert(0, str(ROOT / "what_changes"))
import focus
import replay as r

from exposures import review

ALL = "all reviewed groups"
SOME = "some groups"
DEPENDS = "within range only"
LOW = "above every estimate"
OTHER = "existing level intervenes"
INSUFFICIENT = "free level unknown"
NO = "no comparable peak"


def support(q, samples):
    a, b = float(q["high"]), float(q["low"])
    result = {}
    if q["origin"] == "Sanger":
        result[q["screens"]] = a
    else:
        for name in q["tests_fit"].split("|"):
            levels = [obs for obs in samples[name] if obs["dose"] in (a, b)]
            if len(levels) != 2 or any(
                d.PANEL.observed(x) != d.PANEL.KEPT for x in levels
            ):
                raise ValueError(name)
            result[name] = max(a, *(x["upper"] for x in levels))
    if any(x > float(q["design_limit"]) for x in result.values()) or not result:
        raise ValueError("rounding")
    return result


def build(q, samples, grids, mode, limit):
    a, b = float(q["high"]), float(q["low"])
    ceiling = min(float(q["design_limit"]), limit)
    names = support(q, samples)
    fits = sorted(n for n, t in names.items() if t <= ceiling)
    if not fits:
        return
    block = {}
    if mode:
        if q["origin"] == "Sanger":
            return
        pool = d.blocks(grids[mode].get(q["key"], {}), a, b, ceiling, 1.25)
        if not pool:
            return
        block = d.assess_pair(pool)
    req = max(min(names.values()), block.get("at_high", 0))
    return {
        "high": a,
        "low": b,
        "required": req,
        "screen_high": min(names.values()),
        "screens": "|".join(fits),
        "n": len(fits),
        "origin": q["origin"],
        "plan": q["plan"],
        "second_high": block.get("at_high"),
        "second_low": block.get("at_low"),
        "second_n": block.get("common_lines"),
        "warning": block.get("warning"),
        "high_line_warnings": block.get("high_line_warnings"),
        "low_line_warnings": block.get("low_line_warnings"),
    }


def frozen(menu, choices, samples, grids, mode, previous):
    def matches(q):
        return (float(q["high"]), float(q["low"]), q["tests_fit"]) == (
            float(menu["high_uM"]),
            float(menu["low_uM"]),
            menu["screen"],
        )

    q = min(
        (q for q in choices if matches(q)),
        key=lambda q: (q["prior"] != "True", q["origin"]),
    )
    choice = build(q, samples, grids, mode, math.inf)
    if not choice:
        raise ValueError(q)
    if mode:
        for end in ["high", "low"]:
            if not focus.same(previous[f"matched_{end}_uM"], choice["second_" + end]):
                raise ValueError("previous growth")
    return choice


def compatible(views, p, a, b):
    # Can the whole interval (or any subinterval) select this pair? Selection is
    # monotone in the ceiling. The earliest possible ceiling must cover both labs.
    pair = (p["high"], p["low"])
    start = max(p["required"], a)
    some = start <= b and all(d.menu.compatible(pair, v, start, start) for v in views)
    all_fit = p["required"] <= a and all(
        d.menu.compatible(pair, v, a, b) for v in views
    )
    return all_fit, some


def check(views, p, groups):
    per = []
    for g in groups:
        a, b = g["free_min_uM"], g["free_max_uM"]
        hi, lo = g["total_max_uM"], g["total_min_uM"]
        x = {
            "code": g["code"],
            "kind": g["kind"],
            "limit_lo": a,
            "limit_hi": b,
            "required_pct_min": None,
            "required_pct_max": None,
            "required_over_low": None,
            "required_over_high": None,
            "all_fit": None,
            "any_fit": None,
            "covers_low": None,
            "covers_high": None,
            "profile_at_low": None,
            "profile_at_high": None,
            "wells_at_low": None,
            "wells_at_high": None,
        }
        if hi is not None:
            x.update(
                required_pct_min=p["required"] / hi * 100,
                required_pct_max=p["required"] / lo * 100,
            )
        if a is not None:
            all_fit, some = compatible(views, p, a, b)
            x.update(
                all_fit=all_fit,
                any_fit=some,
                covers_low=p["required"] <= a,
                covers_high=p["required"] <= b,
                required_over_low=p["required"] / a if a else None,
                required_over_high=p["required"] / b if b else None,
            )
            for view, series in zip(r.VIEWS, views):
                for tag, limit in [("low", a), ("high", b)]:
                    at = d.menu.select(set(series) | {p["high"], p["low"]}, limit)
                    x[view + "_at_" + tag] = "|".join(
                        str(value) for value in at if value in series
                    )
        per.append(x)
    scored = [x for x in per if x["all_fit"] is not None]
    if not scored:
        status = INSUFFICIENT if any(x["kind"] == "total only" for x in per) else NO
    elif all(x["all_fit"] for x in scored):
        status = ALL
    elif any(x["all_fit"] for x in scored):
        status = SOME
    elif any(x["any_fit"] for x in scored):
        status = DEPENDS
    elif any(x["covers_high"] for x in scored):
        status = OTHER
    else:
        status = LOW
    return status, per


def revise(views, p, choices, samples, grids, mode, groups):
    ranges = [
        (g["free_min_uM"], g["free_max_uM"])
        for g in groups
        if g["free_min_uM"] is not None
    ]
    if not ranges:
        return
    limit = min(x[0] for x in ranges)
    alternatives = []
    for q in choices:
        v = build(q, samples, grids, mode, limit)
        if v and all(compatible(views, v, a, b)[0] for a, b in ranges):
            alternatives.append(v)

    def order(v):
        return (
            (v["high"], v["low"]) != (p["high"], p["low"]),
            -v["n"],
            v["high"],
            -v["low"],
            v["screens"],
            v["origin"],
            int(v["plan"]),
        )

    return min(alternatives, key=order, default=None)


def recorded(series, a, b):
    # Include all pairs selected inside the interval and any leading section with no pair.
    picks = []
    first = math.inf
    for high, low, end in r.select_intervals(series):
        first = min(first, high)
        if r.overlaps(high, end, a, b):
            picks.append(
                dict(
                    high=high,
                    low=low,
                    **{
                        ref: r.verdict(series[high], series[low], ref)
                        for ref in ("direct", "particle", "agree")
                    },
                )
            )
    if a < first:
        picks.insert(
            0,
            {
                "high": None,
                "low": None,
                "direct": r.NOPAIR,
                "particle": r.NOPAIR,
                "agree": r.NOPAIR,
            },
        )
    if not picks:
        raise ValueError("empty interval")
    return picks


def sweep(key, data, groups):
    rows = []
    for g in groups:
        a, b = g["free_min_uM"], g["free_max_uM"]
        if a is None:
            continue
        for view in r.VIEWS:
            for z in recorded(data[view, key], a, b):
                rows.append(
                    dict(code=g["code"], view=view, free_low=a, free_high=b, **z)
                )
    return rows


def hits(keys, incomplete, methods, policy):
    rows = []
    for scope, sub in [
        ("all", methods),
        ("different sets", dict.fromkeys(map(frozenset, methods.values()))),
        ("with ParticleGAN", methods),
    ]:
        if scope == "different sets":
            sub = dict(enumerate(sub))
        pairs = focus.contrasts(sub, incomplete)
        if scope == "with ParticleGAN":
            pairs = [x for x in pairs if x[0] in r.RANKINGS or x[1] in r.RANKINGS]
        touched = sum(bool((l | u) & keys) for _, _, l, u in pairs)
        settled = sum(bool(l | u) and (l | u) <= keys for _, _, l, u in pairs)
        rows.append(
            {
                "study": r.STUDY,
                "policy": policy,
                "scope": scope,
                "tests": len(keys),
                "comparisons": len(pairs),
                "open": sum(bool(l | u) for _, _, l, u in pairs),
                "touched": touched,
                "fully_covered": settled,
            }
        )
    return rows


def run(check_outputs):
    parents, bykey = review()
    current, data = r.inputs()
    now = r.index(r.local("all.csv"))
    old = r.index(r.read("outside_growth/next.csv"))
    plans = focus.menu()
    names = r.lists()
    touched = set.union(*names.values())
    incomplete = {k for k in touched if now[k]["result"] != r.MISS}
    choices = defaultdict(list)
    for q in r.read("outside_growth/menu.csv.gz"):
        if focus.flag(q, "qualifies"):
            choices[q["key"]].append(q)
    _, screens = d.PANEL.load()
    grids = dict(d.groups())
    materials = defaultdict(set)
    for item in r.read("available_peaks/material.csv"):
        k = item["key"]
        if k in parents:
            if item["expected"] != parents[k]["inchikey"]:
                raise ValueError("identity")
            materials[k].add(item["decision"])
    if choices.keys() != plans.keys() or plans.keys() - parents.keys():
        raise ValueError("missing choices")
    comparisons, across, details, observed = [], [], [], []
    for k in sorted(parents.keys() & current.keys(), key=lambda k: parents[k]["name"]):
        row = current[k]
        if parents[k]["name"] != row["name"] or not materials[k]:
            raise ValueError(k)
        lead = {"study": r.STUDY, "key": k, "name": row["name"]}
        groups = bykey[k]
        views = [data[side, k] for side in r.VIEWS]
        free = [g for g in groups if g["free_min_uM"] is not None]
        if free and any(g["kind"] == "total only" for g in groups):
            raise ValueError("mixed completeness")
        total = [g for g in groups if g["total_min_uM"] is not None]
        obs = sweep(k, data, groups)
        observed.extend({**lead, **entry} for entry in obs)

        def states(v, obs=obs):
            return "|".join(
                x
                for x in r.ORDER
                if any(o["view"] == v and o["agree"] == x for o in obs)
            )

        profile = [o for o in obs if o["view"] == "profile"]
        earlier = row["result"]
        ranking = [m for m, v in names.items() if k in v]
        info = dict(
            **lead,
            plan=k in plans,
            result=earlier,
            identity="|".join(sorted(materials[k])),
            lists=len(ranking),
            particle=bool(set(r.RANKINGS) & set(ranking)),
            earlier_low=row["free_peak_min_uM"],
            earlier_high=row["free_peak_max_uM"],
            total_groups=len(total),
            free_groups=len(free),
            max_total=max((g["total_max_uM"] for g in total), default=None),
            min_free=min((g["free_min_uM"] for g in free), default=None),
            max_free=max((g["free_max_uM"] for g in free), default=None),
            profile=states("profile"),
            wells=states("wells"),
            all_direct_short=all(o["direct"] in r.FAILED for o in profile)
            if profile
            else None,
            any_direct_clear=any(o["direct"] == r.POSSIBLE for o in profile)
            if profile
            else None,
            all_have_pair=all(o["agree"] != r.NOPAIR for o in profile)
            if profile
            else None,
        )
        across.append(info)
        if k not in plans:
            continue
        t = plans[k]
        mode = (
            "strict"
            if focus.flag(t, "strict")
            else "all"
            if focus.flag(t, "matched_pair")
            else ""
        )
        if old[k]["inchikey"] != parents[k]["inchikey"] or earlier != r.GAP:
            raise ValueError("test roster")
        plan = frozen(t, choices[k], screens[k], grids, mode, old[k])
        status, checks = check(views, plan, groups)
        revised = revise(views, plan, choices[k], screens[k], grids, mode, groups)
        if status == ALL and (
            not revised
            or (plan["high"], plan["low"]) != (revised["high"], revised["low"])
        ):
            raise ValueError("lost unchanged option")
        details.extend({**lead, **entry} for entry in checks)
        method = "no alternative"
        if not free:
            method = "unresolved"
        if revised:
            if status == ALL:
                method = "unchanged"
            elif (plan["high"], plan["low"]) == (revised["high"], revised["low"]):
                method = "different growth support"
            else:
                method = "change pair"
        contrasts = hits({k}, incomplete, names, "individual")
        comparisons.append(
            {
                **info,
                "support": mode or "one lab",
                "earlier_tissue_note": t["tissue_caution"],
                "original_status": t["status"],
                **{"fixed_" + a: b for a, b in plan.items()},
                "assessment": status,
                "entire_groups": sum(x["all_fit"] is True for x in checks),
                "possible_groups": sum(x["any_fit"] is True for x in checks),
                "even_total_low": bool(total and info["max_total"] < plan["required"])
                if total
                else None,
                "after": method,
                "kept": bool(revised),
                **{"new_" + a: revised[a] if revised else None for a in plan},
                "comparisons": contrasts[0]["touched"],
                "pg_comparisons": contrasts[2]["touched"],
            }
        )
    coverage = []
    for pool, condition in [
        ("any", lambda x: True),
        ("strict", lambda x: x["support"] == "strict"),
    ]:
        for scope, can in [
            ("before", lambda x: True),
            ("fixed", lambda x: x["assessment"] == ALL),
            ("revised", lambda x: x["kept"]),
        ]:
            keep = {
                x["key"] for x in comparisons if condition(x) and can(x) and x["lists"]
            }
            coverage.extend(hits(keep, incomplete, names, pool + " " + scope))
    excluded = [
        {"study": r.STUDY, "key": k, "name": v["name"], "reason": v["status"]}
        for k, v in sorted(old.items())
        if k not in plans
    ]

    def emit(filename, rows, fields=None):
        return r.lab.emit(BASE / filename, rows, check_outputs, fields)

    emit("levels.csv", [g for a in bykey.values() for g in a])
    emit("plans.csv", comparisons)
    emit("decisions.csv", across)
    emit("by_group.csv", details)
    emit("observed.csv", observed)
    emit("lists.csv", coverage)
    emit("excluded.csv", excluded, ["study", "key", "name", "reason"])
    print(
        r.STUDY,
        len(across),
        len(comparisons),
        Counter(x["assessment"] for x in comparisons),
        Counter(x["after"] for x in comparisons),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    run(not parser.parse_args().write)
