"""Name all outstanding measurements, then cover small sets of complete differences."""

import argparse
from collections import Counter

from focus import contrasts, flag
from replay import GAP, MIXED, RANKINGS, STUDY, emit, index, lists, local, read


def menu():
    old = index(read("parent_levels/gaps.csv"))
    rows = index(local("agenda.csv"))
    allowed = set()
    for k, row in rows.items():
        if row["result"] == MIXED:
            continue
        g = old[k]
        if (g["with_checks"], g["with_checks_wells"]) not in {
            ("", ""),
            ("blocked", "blocked"),
            ("2", "2"),
        }:
            raise ValueError("Check designs separately for wells and profiles")
        if g["with_checks"] == "2":
            allowed.add(k)
    return rows, allowed


def one(left, right, x, y, rows, allowed):
    z = x | y
    names = lambda ids: "|".join(sorted(rows[k]["name"] for k in ids))
    usable = {k for k in z if rows[k]["gene_readings"]}
    other = {k for k in z if rows[k]["result"] == MIXED}
    gap = z - other
    if any(rows[k]["result"] != GAP for k in gap) or not usable <= allowed:
        raise ValueError("unexpected outcome")
    return {
        "left": left,
        "right": right,
        "unsettled": len(z),
        "left_only": names(x),
        "right_only": names(y),
        "low": -len(y),
        "high": len(x),
        "includes_pg": int(bool({left, right} & set(RANKINGS))),
        "can_cover": int(bool(z) and z <= allowed),
        "open_gaps": len(gap),
        "unsettled_mixed": names(other),
        "missing_level_or_identity": names(
            {k for k in gap if not rows[k]["with_checks"]}
        ),
        "blocked": names({k for k in gap if rows[k]["with_checks"] == "blocked"}),
        "two_new_levels": names(z & allowed),
        "minimum_new_gene_readings": 2 * len(z) if z <= allowed else "",
        "can_reuse_growth": names(usable),
        "check_growth_again": names((z & allowed) - usable),
        "stricter_support": names({k for k in usable if flag(rows[k], "strict")}),
    }


def cover(sets, allowed, rows, limit=10):
    # Any useful selection has a subset equal to a union of complete differences.
    # All unneeded drugs can be dropped without reducing the count.
    full = Counter(
        frozenset(x | y) for _, _, x, y in sets if x | y and x | y <= allowed
    )
    possible = {frozenset()}
    for s in sorted(full, key=lambda v: (len(v), sorted(v))):
        possible.update({v | s for v in possible if len(v | s) <= limit})
    best = {}
    total = sum(full.values())
    for v in sorted(possible, key=lambda s: sorted(rows[k]["name"] for k in s)):
        settled = sum(c for u, c in full.items() if u <= v)
        n = len(v)
        reuse = sum(bool(rows[k]["gene_readings"]) for k in v)
        for budget in range(n, limit + 1):
            score = (settled, -n, reuse)
            if budget not in best or score > best[budget][0]:
                best[budget] = score, v
    for budget, (score, keys) in sorted(best.items()):
        yield {
            "allow_up_to": budget,
            "distinct_medicines": len(keys),
            "gene_readings": 2 * len(keys),
            "comparisons_covered": score[0],
            "total_theoretically_coverable": total,
            "comparisons_considered": len(sets),
            "with_prior_growth": score[2],
            "without_growth_plan": len(keys) - score[2],
            "selected": "|".join(sorted(rows[k]["name"] for k in keys)),
            "keys": "|".join(sorted(keys)),
        }


def run(check):
    entries, allowed = menu()
    pairs = contrasts(lists(), set(entries))
    all_pairs = [one(*c, entries, allowed) for c in pairs]
    by_size = sorted(
        all_pairs,
        key=lambda r: (
            not r["unsettled"],
            not r["can_cover"],
            r["unsettled"],
            not r["includes_pg"],
            r["left"],
            r["right"],
        ),
    )
    emit("differences.csv.gz", by_size, check)
    emit(
        "closest.csv",
        [r for r in by_size if r["can_cover"] and r["unsettled"] <= 2],
        check,
    )
    pg = [p for p in pairs if set(p[:2]) & set(RANKINGS)]
    compare_pg = [
        p for p in pg if sum(not m.startswith("ParticleGAN") for m in p[:2]) == 1
    ]
    candidates = []
    for scope, sets in [
        ("all", pairs),
        ("involving ParticleGAN", pg),
        ("final runs against controls", compare_pg),
    ]:
        candidates.extend(
            [{"scope": scope, **v} for v in cover(sets, allowed, entries)]
        )
    emit("settle.csv", candidates, check)
    print(STUDY, len(allowed), sum(v["can_cover"] for v in by_size), candidates[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
