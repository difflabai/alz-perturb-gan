"""Enumerate the exact dose choices and contrast them with picking after seeing the scores."""

import argparse
from itertools import combinations
from math import inf

from measurements import STUDY, emit, index, load, read

NONE, FAIL, WARN, GAP, CLEAR = (
    "no pair",
    "gene change fell short",
    "growth warning",
    "growth missing",
    "both checks possible",
)
ORDER = (NONE, FAIL, WARN, GAP, CLEAR)
VIEWS = ("direct", "particle", "agree")


def growth(h, l):
    calls = {h.growth, l.growth}
    if "warning" in calls:
        return WARN
    if "unknown" in calls:
        return GAP
    return CLEAR


def verdict(h, l, view):
    return growth(h, l) if getattr(h, view) and getattr(l, view) else FAIL


def best(rows, view):
    return max((verdict(h, l, view) for h, l in rows), key=ORDER.index, default=NONE)


def select(doses, top):
    h = max((x for x in doses if x <= top), default=None)
    l = max((x for x in doses if 2 * x <= h), default=None) if h is not None else None
    return h, l


def points(doses):
    ordered = sorted(doses)
    for low, high in combinations(ordered, 2):
        if 2 * low <= high:
            yield doses[high], doses[low]


def inside(h, l, ranges, doses):
    nxt = min((d for d in doses if d > h.dose), default=inf)
    return any(h.dose <= end and start < nxt for start, end in ranges) and select(
        doses, h.dose
    ) == (h.dose, l.dose)


def all_two(h, l):
    return min(h.plates, l.plates) >= 2


def marked(v):
    return "" if v is None else int(v)


def require(*v):
    # Missing information cannot disguise an observed failure.
    if any(t is False for t in v):
        return False
    return None if any(t is None for t in v) else all(v)


def flags(h, l):
    agree = h.agree and l.agree
    plates = all_two(h, l)
    rep = require(h.repeated, l.repeated, h.repeated_pg, l.repeated_pg)
    adjusted = require(h.adjusted, l.adjusted, h.adjusted_pg, l.adjusted_pg)
    strict = require(rep, h.adjusted_repeat, l.adjusted_repeat)
    other = require(h.corroborated, l.corroborated)
    return {
        "agree": int(agree),
        "two_plates": int(plates),
        "repeat": marked(rep),
        "solvent": marked(adjusted),
        "repeat_both": marked(strict),
        "other": marked(other),
        "separate_growth": marked(
            h.anchor != l.anchor if h.anchor and l.anchor else None
        ),
        "strict_lab": int(
            agree
            and plates
            and rep is not False
            and strict is not False
            and (strict is True or (h.repeated is l.repeated is None))
            and (other is True or (h.corroborated is l.corroborated is None))
            and growth(h, l) == CLEAR
            and h.anchor != l.anchor
        ),
    }


def describe(rows):
    tags = [flags(h, l) for h, l in rows]
    return {
        "pairs": len(rows),
        **{s: best(rows, s) for s in VIEWS},
        "gene_agreement": sum(x["agree"] for x in tags),
        "agree_and_growth": sum(
            h.agree and l.agree and growth(h, l) == CLEAR for h, l in rows
        ),
        "agree_replicated": sum(x["two_plates"] and x["agree"] for x in tags),
        "agree_other": sum(x["other"] == 1 and x["agree"] for x in tags)
        if STUDY != "alz"
        else "",
        "strict_lab": sum(x["strict_lab"] for x in tags),
    }


def details(assay, row, doses, refs):
    ranges = [(float(x["free_min_uM"]), float(x["free_max_uM"])) for x in refs]
    broad = [(float(x["free_min_uM"]), float(x["total_max_uM"])) for x in refs]
    lower = min((lo for lo, hi in ranges), default=None)
    r = {
        "name": row["name"],
        "key": row["key"],
        "view": assay,
        "decision": row["result"],
        "gap": row["gap"],
    }
    pairs = list(points(doses))
    eligible = [(h, l) for h, l in pairs if select(doses, h.dose)[1] == l.dose]
    possible = [(h, l) for h, l in eligible if not refs or inside(h, l, broad, doses)]
    selections = [(h, l) for h, l in eligible if inside(h, l, ranges, doses)]
    out = {
        **r,
        "levels": len(doses),
        "active_sources": len(ranges),
        "within_lower": sum(x <= lower for x in doses) if lower is not None else "",
    }
    for policy, vals in [
        ("rule", eligible),
        ("any", pairs),
        ("through_total", possible),
        ("observed", selections),
    ]:
        out.update({policy + "_" + k: v for k, v in describe(vals).items()})
    upper = max((hi for lo, hi in ranges), default=None)
    for tag, key in [
        ("direct", "direct"),
        ("particle", "particle"),
        ("agree", "agree"),
    ]:
        out["any_within_max_" + tag] = (
            sum(
                h.dose <= upper and getattr(h, key) and getattr(l, key)
                for h, l in pairs
            )
            if upper is not None
            else ""
        )
    out["any_in_lower"] = (
        sum(h.dose <= lower and h.agree and l.agree for h, l in pairs)
        if lower is not None
        else ""
    )
    out["all_plate_agree"] = (
        sum(flags(h, l)["repeat"] == 1 for h, l in pairs) if assay == "wells" else ""
    )
    out["all_plate_adjusted"] = (
        sum(flags(h, l)["repeat_both"] == 1 for h, l in pairs)
        if assay == "wells"
        else ""
    )
    out["both_adjusted"] = (
        sum(flags(h, l)["solvent"] == 1 for h, l in pairs) if assay == "wells" else ""
    )
    records = []
    for h, l in pairs:
        t = flags(h, l)
        if not (t["solvent"] or (h.direct and l.direct) or (h.particle and l.particle)):
            continue
        skipped = [p for d, p in doses.items() if l.dose < d <= h.dose / 2]
        intervening = [p for d, p in doses.items() if l.dose < d < h.dose]
        records.append(
            {
                **r,
                "high_uM": h.dose,
                "low_uM": l.dose,
                "prior_rule": int(not skipped),
                "inside_some_estimate": int(inside(h, l, ranges, doses))
                if refs
                else "",
                "both_in_lower": int(h.dose <= lower) if lower is not None else "",
                "skipped_eligible": len(skipped),
                "eligible_misses": sum(not p.agree for p in skipped),
                "intervening_misses": sum(not p.agree for p in intervening),
                "high": h.score,
                "low": l.score,
                "high_particle": h.pg_score,
                "low_particle": l.pg_score,
                "high_plates": h.plates,
                "low_plates": l.plates,
                "direct": int(h.direct and l.direct),
                "particle": int(h.particle and l.particle),
                **t,
                "growth": growth(h, l),
                "growth_high": h.anchor,
                "growth_low": l.anchor,
            }
        )
    return out, records


def run(check):
    cohort, refs, data = load()
    old = index(read("media_limits/limits.csv"))
    summary = []
    hits = []
    for k, row in sorted(cohort.items(), key=lambda e: e[1]["name"]):
        if row["gap"] == "material":
            continue
        for mode in ["profile", "wells"]:
            z, h = details(mode, row, data[mode, k], refs[k])
            if mode == "profile":
                for col, former in [
                    ("rule_direct", "any_ceiling"),
                    ("rule_particle", "any_ceiling_particle"),
                    ("through_total_direct", "best_possible"),
                    ("through_total_particle", "best_particle"),
                ]:
                    if z[col] != old[k][former]:
                        raise ValueError(
                            ("changed decision", k, col, z[col], old[k][former])
                        )
            summary.append(z)
            hits.extend(h)
    emit("windows.csv", summary, check)
    emit("sensitivity.csv", hits, check)
    print(len(summary), "screens", len(hits), "pairs with at least one favorable view")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
