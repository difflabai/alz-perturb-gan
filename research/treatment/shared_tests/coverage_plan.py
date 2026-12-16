"""Count unknowns once per unshared choice and solve the finite coverage problem."""

from collections import defaultdict
from itertools import combinations

from eligibility import FREEZE, PG, STUDY, checkarg, index, inputs, number, rows, save

MISS = "Fell short"
UNKNOWN = "Too little data"
MIXED = "Depends on the study"


def optimal(coverage):
    """Minimum cardinality. Maximize total affected differences then use ID order."""
    keys = sorted(k for k, v in coverage.items() if v)
    if len(keys) > 22:
        raise ValueError("Use a larger exact solver before expanding the scope")
    universe = set().union(*coverage.values())
    best = None
    for n in range(len(keys) + 1):
        for chosen in combinations(keys, n):
            if set().union(*(coverage[k] for k in chosen)) != universe:
                continue
            value = (-sum(len(coverage[k]) for k in chosen), chosen)
            if best is None or value < best:
                best = value
        if best is not None:
            return best[1]
    raise AssertionError("all choices must cover all available tests")


def unresolved(picks, open_keys):
    result = {}
    through = defaultdict(set)
    for ref in PG:
        for m, ys in picks.items():
            if m == ref:
                continue
            a, b = set(picks[ref]), set(ys)
            left = (a - b) & open_keys
            right = (b - a) & open_keys
            for tag, keys in [("reference", left), ("other", right)]:
                for k in keys:
                    through[k].add((ref, m, tag))
            result[ref, m] = left, right
    return result, through


def limits(a, b, measured):
    # If the drugs in measured all fall short, unevaluated choices still range from zero to one.
    # If instead all favor just one side, how many successes would a strict win require?
    p, q = len(a - measured), len(b - measured)
    return {
        "reference_tests": len(a & measured),
        "other_tests": len(b & measured),
        "both_sides": int(bool(a & measured and b & measured)),
        "if_all_miss_low": -q,
        "if_all_miss_high": p,
        "reference_needs": q + 1,
        "reference_can_win": int(len(a & measured) > q),
        "other_needs": p + 1,
        "other_can_win": int(len(b & measured) > p),
        "settled": int(not (p or q)),
    }


def validate(picks, choices, plans, now, wider):
    if set(choices) != set().union(*map(set, picks.values())):
        raise ValueError("Original slots")
    for k, c in choices.items():
        r = now[k]
        if (
            r["result"] != c["verdict"]
            or c["name"] != r["name"]
            or c["verdict"] not in {MISS, MIXED, UNKNOWN}
        ):
            raise ValueError("Outcome mismatch")
    for k, p in plans.items():
        r = now[k]
        if (
            p["study"] != STUDY
            or p["cell"] != FREEZE["target_line"]
            or p["inchikey"] != wider[k]["inchikey"]
            or p["name"] != r["name"]
            or r["result"] != UNKNOWN
        ):
            raise ValueError("wrong test " + k)
        if (
            not (
                0
                < 2 * number(p["low_uM"])
                <= number(p["high_uM"])
                <= number(r["free_peak_min_uM"])
            )
            or p["missing_gene_readings"] != "2"
            or not p["growth_at_both"]
        ):
            raise ValueError("wrong concentrations")
        if set(filter(None, p["top_tens"].split("|"))) != {
            m for m in picks if k in picks[m]
        }:
            raise ValueError("wrong shortlist")


def summarize(label, keys, pairs, through, plans):
    subset = set(keys)
    change = sum(len(through[k]) for k in keys)
    positions = set().union(*(through[k] for k in keys))
    items = [limits(a, b, subset) for a, b in pairs.values()]
    affected = sum(x["reference_tests"] + x["other_tests"] > 0 for x in items)
    left = sum(len(a) + len(b) for a, b in pairs.values()) - change
    if sum(x["if_all_miss_high"] - x["if_all_miss_low"] for x in items) != left:
        raise ValueError("wrong narrowing")
    return {
        "strategy": label,
        "drugs": len(keys),
        "gene_levels": 2 * len(keys) if subset <= plans.keys() else "",
        "sides": len(positions),
        "reference_sides": sum(side == "reference" for _, _, side in positions),
        "other_sides": sum(side == "other" for _, _, side in positions),
        "comparisons_touched": affected,
        "both_sides": sum(x["both_sides"] for x in items),
        "reduction": change,
        "remaining": left,
        "could_establish_reference_win": sum(x["reference_can_win"] for x in items),
        "could_establish_other_win": sum(x["other_can_win"] for x in items),
        "fully_covered": sum(x["settled"] for x in items),
    }


def joined(keys, now):
    return "|".join(sorted(now[k]["name"] for k in keys))


def details(pairs, picks, allkeys, chosen, now, check):
    previous = index(
        rows("plasma_review/model_bounds.csv"), ("reference", "comparison")
    )
    output = []
    for (ref, m), (a, b) in pairs.items():
        prev = previous[ref, m]
        shared = len(set(picks[ref]) & set(picks[m]))
        if (shared, -len(b), len(a)) != tuple(
            int(prev[x]) for x in ("shared", "low", "high")
        ):
            raise ValueError("Original bounds")
        row = {
            "reference": ref,
            "comparison": m,
            "shared": shared,
            "low": -len(b),
            "high": len(a),
            "reference_open": joined(a, now),
            "other_open": joined(b, now),
            "reference_reachable": joined(a & allkeys, now),
            "other_reachable": joined(b & allkeys, now),
        }
        for tag, subset in [("all", allkeys), ("smallest", chosen)]:
            row.update({tag + "_" + k: v for k, v in limits(a, b, subset).items()})
        output.append(row)
    save("bounds.csv", output, check)


def design(check):
    _, wider, picks = inputs()
    choices = index(rows("plasma_review/choices.csv"))
    now = index(rows("plasma_review/current.csv"))
    plans = index(rows("missing_levels/comparisons.csv"))
    validate(picks, choices, plans, now, wider)
    open_keys = {k for k, r in choices.items() if r["verdict"] != MISS}
    pairs, through = unresolved(picks, open_keys)
    for k, r in choices.items():
        if len(through[k]) != int(r["unresolved_differences"]):
            raise ValueError("Difference " + k)
    active = {k: through[k] for k in plans if through[k]}
    chosen = set(optimal(active))
    allkeys = set(plans)
    reach = set(active)
    names = lambda k: (now[k]["name"], k)
    weights = lambda k: (-len(through[k]), k)
    equal = set(sorted(plans, key=names)[: len(chosen)])
    targets = set().union(*(a | b for a, b in pairs.values()))
    uses = [
        ("prior", set()),
        ("alphabetical", equal),
        ("alphabetical among relevant", set(sorted(reach, key=names)[: len(chosen)])),
        ("most differences", set(sorted(reach, key=weights)[: len(chosen)])),
        ("smallest", chosen),
        ("all relevant", reach),
        ("all growth covered", allkeys),
        ("all unresolved", targets),
    ]
    save(
        "strategies.csv",
        [summarize(label, subset, pairs, through, plans) for label, subset in uses],
        check,
    )
    details(pairs, picks, allkeys, chosen, now, check)
    rows_out = []
    for place, k in enumerate(sorted(targets, key=weights), start=1):
        r = now[k]
        p = plans.get(k, {})
        ref = sum(s == "reference" for _, _, s in through[k])
        counter = len(through[k]) - ref
        cols = {
            "key": k,
            "name": r["name"],
            "gap": r["gap"] or r["result"],
            "lists": choices[k]["in_lists"],
            "first": choices[k]["first_pg"],
            "repeat": choices[k]["repeat_pg"],
            "differences": len(through[k]),
            "ref_count": ref,
            "other_count": counter,
            "equal_cost_order": place,
            "fixed_high": choices[k]["fixed_higher"],
            "growth_covered": int(k in allkeys),
            "smallest": int(k in chosen),
            "high_uM": p.get("high_uM", ""),
            "low_uM": p.get("low_uM", ""),
            "growth": p.get("growth_at_both", ""),
            "in_methods": "|".join(m for m in picks if k in picks[m]),
        }
        rows_out.append(cols)
    save("information.csv", rows_out, check)
    save("subset.csv", [r for r in rows_out if r["smallest"]], check)
    print(STUDY, len(open_keys), len(active), len(chosen), joined(chosen, now))
    return chosen


if __name__ == "__main__":
    design(checkarg())
