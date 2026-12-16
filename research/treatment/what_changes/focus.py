"""Find small panels covering disagreements on incomplete choices, without imputing results."""

import argparse
from collections import defaultdict
from itertools import combinations
from math import isclose

from replay import GAP, MISS, RANKINGS, STUDY, emit, index, lists, local, read


def flag(r, label):
    return r.get(label) == "True"


def same(x, y):
    return isclose(float(x), float(y), rel_tol=1e-12, abs_tol=0)


def menu():
    saved = index(read("outside_growth/next.csv"))
    designs = defaultdict(list)
    for q in read("outside_growth/menu.csv.gz"):
        if flag(q, "qualifies"):
            if (
                q["key"] not in saved
                or float(q["high"]) > float(q["design_limit"]) + 1e-15
                or (2 * float(q["low"]) > float(q["high"]) + 1e-15)
            ):
                raise ValueError(q)
            designs[q["key"]].append(q)
    out = {}
    for k, p in saved.items():
        if flag(p, "other_growth_pair") != bool(designs[k]):
            raise ValueError("eligibility")
        if not designs[k]:
            continue
        possible = designs[k]
        if p["high_uM"]:
            possible = [
                q
                for q in possible
                if same(q["high"], p["high_uM"]) and same(q["low"], p["low_uM"])
            ]
        if not possible:
            raise ValueError(k)
        v = min(
            possible,
            key=lambda q: (
                not flag(q, "prior"),
                -int(q["tests"]),
                float(q["high"]),
                -float(q["low"]),
                q["tests_fit"],
                q["origin"],
            ),
        )
        if flag(p, "strict") and (not flag(p, "same_test") or not p["high_uM"]):
            raise ValueError("strict")
        out[k] = {
            "cell": p["cell"],
            "screen": v["tests_fit"],
            "matched_pair": p["same_test"],
            "strict": p["strict"],
            "status": p["status"],
            "tissue_caution": p["tissue_caution"],
            "original": flag(v, "prior"),
            "high_uM": v["high"],
            "low_uM": v["low"],
            "lowest_estimate_uM": v["smallest"],
            "planning_limit_uM": v["design_limit"],
            "gene_readings": 2,
        }
    return out


def contrasts(sets, open_keys):
    pairs = []
    for left, right in combinations(sets, 2):
        x, y = sets[left], sets[right]
        pairs.append((left, right, (x - y) & open_keys, (y - x) & open_keys))
    return pairs


def prepare(keys, pairs):
    # Each bit represents a different list comparison. Shared drugs cancel.
    mask = {k: 0 for k in keys}
    potential = {k: 0 for k in keys}
    all_open = blocked = 0
    for i, (_, _, l, r) in enumerate(pairs):
        diff = l | r
        if not diff:
            continue
        bit = 1 << i
        all_open |= bit
        if diff - keys:
            blocked |= bit
        for k in diff & keys:
            mask[k] |= bit
            if (k in l and not r) or (k in r and not l):
                potential[k] |= bit
    return mask, potential, all_open, blocked


def front(options, context, pairs, names, policy, scope):
    keys = set(options)
    mask, potential, all_open, blocked = prepare(keys, pairs)
    if any(mask[k] == 0 for k in keys):
        # An option can be absent from both reference runs, or shared by both.
        keys = {k for k in keys if mask[k]}
    for n in range(len(keys) + 1):
        best = None
        count = tied = 0
        for pick in combinations(sorted(keys, key=names.get), n):
            selected = set(pick)
            touch = 0
            one = 0
            unseen = blocked
            for k in pick:
                touch |= mask[k]
                one |= potential[k]
            for k in keys - selected:
                unseen |= mask[k]
            complete = (all_open & ~unseen).bit_count()
            score = (
                touch.bit_count(),
                complete,
                sum(flag(options[k], "strict") for k in pick),
                sum(mask[k].bit_count() for k in pick),
            )
            count += 1
            if best is None or score[0] > best[0]:
                tied = 0
            if best is None or score[0] >= best[0]:
                tied += 1
            if best is None or score > best:
                best = score
                winning = pick
                easy = one.bit_count()
        yield {
            "scope": scope,
            "panel": policy,
            "methods": context,
            "pairs": len(pairs),
            "with_open_differences": all_open.bit_count(),
            "feasible_choices": len(keys),
            "medicines": n,
            "gene_readings": 2 * n,
            "sets_checked": count,
            "sets_tied_for_reach": tied,
            "touches": best[0],
            "covers_all_open": best[1],
            "single_success_could_lead": easy,
            "strict": best[2],
            "total_disagreements_covered": best[3],
            "selected": "|".join(names[k] for k in winning),
            "keys": "|".join(winning),
        }


def run(check):
    rows = index(local("all.csv"))
    menus = lists()
    gaps = index(read("parent_levels/gaps.csv"))
    touched = set.union(*menus.values())
    names = {k: r["name"] for k, r in rows.items()}
    fixed = {k for k, r in rows.items() if r["result"] == MISS}
    incomplete = {k for k in touched if k not in fixed}
    lookup = menu()
    eligible = {k: v for k, v in lookup.items() if k in incomplete}
    if {k for k in lookup if k in touched} != eligible.keys():
        raise ValueError("not an unresolved case")
    if {k for k in gaps if int(gaps[k]["lists"])} != {
        k for k in incomplete if rows[k]["result"] == GAP
    }:
        raise ValueError("gaps")
    pairs = contrasts(menus, incomplete)
    pg = [p for p in pairs if p[0] in RANKINGS or p[1] in RANKINGS]
    unique = {}
    for v in menus.values():
        unique.setdefault(frozenset(v), v)
    distinct = contrasts(dict(enumerate(unique.values())), incomplete)
    scopes = {
        "all lists": pairs,
        "distinct tens": distinct,
        "involving ParticleGAN": pg,
    }
    agenda = []
    empty = dict.fromkeys(next(iter(lookup.values())), "")
    for k in sorted(incomplete, key=names.get):
        r = rows[k]
        plan = eligible.get(k, empty)
        if r["result"] == GAP:
            g = gaps[k]
        else:
            g = {}
        rank = [m for m, t in menus.items() if k in t]
        if "|".join(rank) != r["top_tens"]:
            raise ValueError("top tens")
        item = dict(
            study=STUDY,
            key=k,
            name=r["name"],
            result=r["result"],
            gap=r["gap"],
            held_readings=r["condition"],
            levels=r["profile_levels"],
            wells_levels=r["wells_levels"],
            exclude_primary=r["exclude_primary"],
            exclude_consistent=r["exclude_consistent"],
            with_checks=g.get("with_checks", ""),
            question=g.get("question", ""),
            methods=len(rank),
            top_tens=r["top_tens"],
            **plan,
        )
        for group, c in [("all", pairs), ("distinct", distinct), ("pg", pg)]:
            item[group + "_touched"] = sum(k in x | y for _, _, x, y in c)
            item[group + "_fully_covered"] = sum(x | y == {k} for _, _, x, y in c)
        if item["all_touched"] != len(rank) * (len(menus) - len(rank)):
            raise ValueError("single")
        agenda.append(item)
    emit("agenda.csv", agenda, check)
    emit(
        "options.csv",
        sorted(
            [r for r in agenda if r["gene_readings"]],
            key=lambda r: (
                not flag(r, "strict"),
                not flag(r, "matched_pair"),
                -r["all_touched"],
                r["name"],
            ),
        ),
        check,
    )
    panels = []
    for label, keys in [
        ("all incomplete", incomplete),
        (
            "unpaired or mixed only",
            {k for k in incomplete if rows[k]["exclude_primary"] == "0"},
        ),
    ]:
        for context, c in scopes.items():
            for mode in ("strict", "matched_pair", "all"):
                opts = {
                    k: q
                    for k, q in eligible.items()
                    if k in keys and (mode == "all" or flag(q, mode))
                }
                panels.extend(front(opts, context, c, names, mode, label))
    emit("panels.csv", panels, check)
    print(STUDY, len(agenda), len(eligible), len(panels))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
