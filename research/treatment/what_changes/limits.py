"""Finite bounds for each pair of saved lists. Each drug counts at most once."""

import argparse
import json
from collections import Counter
from itertools import combinations

from replay import (
    CYCLES,
    MISS,
    MIXED,
    POSSIBLE,
    RANKINGS,
    ROOT,
    STUDY,
    UNKNOWN,
    emit,
    index,
    lists,
    local,
    read,
)

EARLIER = "keep previous misses"
REOPEN = "reconsider previous misses"


def audit(rows, menus):
    path = ROOT.parent / "rounds/2026-12-15-products/picks.json"
    ranked = [r for r in read("repurpose/rankings.csv") if r["role"] == "listed"]
    picks = json.loads(path.read_text())
    for method in menus:
        expected = [
            r["key"] for r in sorted(ranked, key=lambda r: -float(r[method]))[:10]
        ]
        if picks[method] != expected:
            raise ValueError(("selection changed", method))
    old = index(read("parent_levels/choices.csv"))
    if set(old) != set.union(*menus.values()):
        raise ValueError("old list")
    for k, r in old.items():
        if (r["verdict"], r["name"], int(r["in_lists"])) != (
            rows[k]["result"],
            rows[k]["name"],
            sum(k in v for v in menus.values()),
        ):
            raise ValueError("old choice")
    open_keys = {k for k, v in rows.items() if v["result"] != MISS}
    fixed = {
        r["key"]
        for r in read("parent_levels/single_status.csv")
        if r["current"] == "fixed miss"
    }
    planned = {k for k, r in old.items() if r["plan_needs"]}
    expected = {
        (r["reference"], r["comparison"]): r
        for r in read("parent_levels/model_bounds.csv")
    }
    if set(expected) != {(l, r) for l in RANKINGS for r in menus} or fixed - open_keys:
        raise ValueError("old comparisons")
    for (ref, m), v in expected.items():
        x, y = menus[ref], menus[m]
        low, high = bounds(x, y, open_keys)
        a, b = bounds(x, y, open_keys - fixed)
        true = {
            "shared": len(x & y),
            "known_misses": len(y - open_keys),
            "possible": len(y & open_keys),
            "study_dependent": sum(rows[k]["result"] == MIXED for k in y),
            "low": low,
            "high": high,
            "if_fixed_low": a,
            "if_fixed_high": b,
            "planned": len(y & planned),
            "unshared_planned": len((x ^ y) & planned),
        }
        if any(int(v[key]) != value for key, value in true.items()):
            raise ValueError((ref, m, v, true))
    return fixed


def bounds(x, y, pool):
    return -len((y - x) & pool), len((x - y) & pool)


def tally(l, r):
    if l < 0 or r < 0:
        raise ValueError("Counts must be nonnegative")
    return {
        "low": -r,
        "high": l,
        "unshared_open": l + r,
        "can_lead": "either"
        if min(l, r) > 0
        else "left"
        if l
        else "right"
        if r
        else "tie",
        "min_results_left_ahead": r + 1 if l else "",
        "min_results_right_ahead": l + 1 if r else "",
    }


def compare(left, right, menus, pool):
    x, y = menus[left], menus[right]
    low, high = bounds(x, y, pool)
    return dict(
        left=left,
        right=right,
        shared=len(x & y),
        shared_open=len(x & y & pool),
        left_open=len(x & pool),
        right_open=len(y & pool),
        **tally(high, -low),
    )


def scenarios(rows, fixed):
    same = {
        r["key"]
        for r in local("possible.csv")
        if r["direct"] == POSSIBLE
        and r["wells_same_rule"] == "True"
        and r["at_two_levels_direct"] == "True"
        and all(r["wells_" + s + "_growth"] == "clear" for s in ("high", "low"))
    }
    for assumption in [EARLIER, REOPEN]:
        candidate = {
            k for k, r in rows.items() if r["result"] != MISS or assumption == REOPEN
        }
        mixed = {k for k, r in rows.items() if r["result"] == MIXED}
        yield assumption, "before", candidate
        if assumption == EARLIER:
            yield assumption, "hold_first_result", candidate - fixed
        for mode in CYCLES:
            yield (
                assumption,
                mode,
                {k for k in candidate if rows[k]["exclude_" + mode] == "0"} | mixed,
            )
        # Narrower question. Can blood alone reveal a success in the archived views?
        # A missing pair remains untested and cannot supply such a success.
        for mode, choices in [
            ("blood_only", {POSSIBLE}),
            ("also_allow_missing_growth", {POSSIBLE, UNKNOWN}),
        ]:
            yield (
                assumption,
                mode,
                {k for k in candidate if rows[k].get("profile_rule_direct") in choices},
            )
        yield assumption, "blood_agree_samples", candidate & same


def summarize(lines):
    counts = Counter(r["can_lead"] for r in lines)
    return {
        "comparisons": len(lines),
        "ties": counts["tie"],
        "left_only": counts["left"],
        "right_only": counts["right"],
        "either": counts["either"],
        "unresolved_differences": sum(r["unshared_open"] for r in lines),
        "one_result_enough": sum(r["unshared_open"] == 1 for r in lines),
        "one_could_give_lead": sum(
            1 in (r["min_results_right_ahead"], r["min_results_left_ahead"])
            for r in lines
        ),
    }


def run(check):
    rows = index(local("all.csv"))
    menus = lists()
    fixed = audit(rows, menus)
    every = set.union(*menus.values())
    summaries = []
    outputs = []
    cards = []
    pg = []
    for assumption, mode, pool in scenarios(rows, fixed):
        state = {"assumption": assumption, "rule": mode}
        for method, keys in menus.items():
            elig = keys & pool
            cards.append(
                {
                    **state,
                    "method": method,
                    "open": len(elig),
                    "medicines": "|".join(sorted(rows[k]["name"] for k in elig)),
                }
            )
        for method in ("all", *RANKINGS):
            pairs = (
                list(combinations(menus, 2))
                if method == "all"
                else [(method, m) for m in menus if m != method]
            )
            details = [{**state, **compare(x, y, menus, pool)} for x, y in pairs]
            if method == "all":
                outputs.extend(details)
                selections = {frozenset(s & pool) for s in menus.values()}
                if sum(v["unshared_open"] for v in details) != sum(
                    sum(k in z for z in menus.values())
                    * sum(k not in z for z in menus.values())
                    for k in (pool & every)
                ):
                    raise ValueError("Difference total")
            else:
                pg.extend(details)
            summaries.append(
                {
                    **state,
                    "reference": method,
                    "open_in_lists": len(every & pool),
                    "open_total": len(pool),
                    "distinct_open_lists": len(selections),
                    **summarize(details),
                }
            )
    for f, values in [
        ("bounds.csv.gz", outputs),
        ("models.csv", cards),
        ("particle.csv.gz", pg),
        ("summary.csv", summaries),
    ]:
        emit(f, values, check)
    print(STUDY, len(outputs), len(pg), len(summaries))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
