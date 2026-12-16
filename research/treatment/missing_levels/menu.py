"""Which two new concentrations would work across both versions of the assay?"""

import argparse
import sys
from collections import Counter, defaultdict
from itertools import combinations

from measurements import ROOT, STUDY, emit, grouped, index, load, local, read
from windows import select

sys.path.insert(0, str(ROOT / "growth_panels"))
import panels


def unique_level(d, previous):
    return all(panels.ratio(d, x) > 1.1 for x in previous)


def compatible(pair, doses, lo, hi):
    high, low = pair
    if not 0 < 2 * low <= high <= min(10, lo) or hi < lo:
        return False
    # Both selected doses are nondecreasing in the ceiling.
    measured = set(doses) | set(pair)
    return select(measured, lo) == pair == select(measured, hi)


def inspect_pair(samples, proposed, levels, lo, hi, other):
    a, b = proposed
    measurements = {d for ds in levels for d in ds}
    fresh = all(unique_level(x, measurements) for x in proposed)
    selected = all(compatible(proposed, ds, lo, hi) for ds in levels)
    warn = {v["screen"] for d in proposed for v in panels.conflicts(samples, d)}
    return {
        "distinct": int(fresh),
        "chosen_in_both": int(selected),
        "warning": "|".join(sorted(warn)),
        "eligible": int(selected and fresh and not warn),
        "half_peak": int(a <= lo / 2),
        "other_estimates": int(
            all(compatible(proposed, measurements, x, y) for x, y in other)
        ),
        # An additional measured level between the pair can itself miss even if it would not be selected.
        "missed_between": int(
            any(b < d < a and not x.agree for ds in levels for d, x in ds.items())
        ),
    }


def menu(samples, levels, lo, hi, other):
    options = defaultdict(list)
    for screen in (panels.PRISM, *panels.SCREENS):
        valid = [
            r
            for r in samples[screen]
            if max(r["dose"], r["upper"]) <= min(10, lo)
            and panels.observed(r) == panels.KEPT
        ]
        for low, high in combinations(valid, 2):
            a, b = high["dose"], low["dose"]
            if 2 * b <= a:
                options[(a, b)].append((screen, max(high["upper"], low["upper"])))
    for pair, support in sorted(options.items()):
        d = inspect_pair(samples, pair, levels, lo, hi, other)
        d["half_peak"] *= int(any(v <= lo / 2 for s, v in support))
        d["other_estimates"] *= int(
            any(all(v <= x for x, y in other) for s, v in support)
        )
        yield dict(
            high=pair[0],
            low=pair[1],
            screens="|".join(s for s, v in support),
            n_screens=len(support),
            **d,
        )


def best(rows):
    active = [r for r in rows if r["eligible"]]
    return min(
        active,
        key=lambda r: (-r["old_pair"], -r["n_screens"], r["high"], -r["low"]),
        default={},
    )


def caution(r):
    if r["key"] in panels.BLOCKED:
        return panels.BLOCKED[r["key"]]
    if r["name"] == "warfarin" and STUDY == "copd":
        return "trial concern"
    if r["name"] == "amiloride":
        return "verify peak units"
    if r["growth_plan"] == "conflicting growth":
        return "warning at earlier levels"
    return ""


def sanger():
    """Record warnings in the later Sanger check without changing the old menu."""
    signal = {"copd": "A549", "osteo": "THP1", "alz": None}[STUDY]
    answer = defaultdict(list)
    for row in read("growth_transfer/sanger_results.csv.gz"):
        if row["identity"] != "exact" or int(row["n"]) < 100:
            continue
        values = [float(row["ptc"])]
        if signal:
            values.append(float(row[signal]) if row[signal] else None)
        if row["control"] not in ("NC-0", "NC-1"):
            raise ValueError(row["control"])
        if panels.outcome(*values) == panels.WARNING:
            answer[row["key"]].append((float(row["level"]), row["source"]))
    return answer


def concern(levels, high, low):
    return "|".join(
        sorted(
            {
                name
                for d, name in levels
                if any(panels.ratio(d, x) <= 2 for x in (high, low))
            }
        )
    )


def pending(pool):
    return [
        p
        for p in pool
        if p["eligible"] and p["other_estimates"] and p["half_peak"] and not p["hold"]
    ]


def compare(pool):
    kept = pending(pool)
    greater = [p for p in kept if not p["sanger_warning"]]
    clear = [p for p in greater if not p["missed_between"]]
    choice = best(clear)
    return {
        "fits_both": len(kept),
        "after_sanger": len(greater),
        "no_intervening_miss": len(clear),
        "comparison_high": choice.get("high", ""),
        "comparison_low": choice.get("low", ""),
        "comparison_screen": choice.get("screens", ""),
        "two_screens": int(any(p["n_screens"] > 1 for p in clear)),
    }


def run(check):
    warnings = sanger()
    _now, _refs, levels = load()
    _old, raw = panels.load()
    refs = grouped(read("media_limits/sources.csv"))
    plans = index([v for v in local("planned.csv") if v["view"] == "profile"])
    enrolled = index(
        [
            r
            for r in read("extended/enrolled.csv")
            if r["group"] in {"added", "original"}
        ]
    )
    options = []
    concise = []
    for row in local("gaps.csv"):
        if row["need_pair"] == "":
            continue
        k = row["key"]
        prior = plans.get(k)
        old = (float(prior["high"]), float(prior["low"])) if prior else None
        other = [
            (float(v["free_min_uM"]), float(v["free_max_uM"]))
            for v in refs[k]
            if v["active"] == "0"
        ]
        lo = float(row["free_min"])
        hi = float(row["free_max"])
        grids = [levels[m, k] for m in ("profile", "wells")]
        header = {
            n: row[n]
            for n in ("key", "name", "growth_plan", "lists", "pg_first", "pg_repeat")
        }
        header.update(
            inchikey=enrolled[k]["inchikey"],
            hold=caution(row),
            peak_low=lo,
            peak_high=hi,
            alternative_limits=len(other),
        )
        pool = []
        for r in menu(raw[k], grids, lo, hi, other):
            item = {**header, **r, "old_pair": int(old == (r["high"], r["low"]))}
            item["sanger_warning"] = concern(warnings[k], r["high"], r["low"])
            pool.append(item)
        options.extend(pool)
        pick = best(pool)
        ok = [p for p in pool if p["eligible"]]
        old_works = bool(pick and pick["old_pair"])
        original = [p for p in pool if p["old_pair"]]
        if (
            prior
            and not original
            and prior["was_missing"] == "2"
            and row["growth_plan"] != "conflicting growth"
        ):
            raise ValueError("Growth pair unclear " + k)
        if old_works:
            change = "keep"
        elif pick and prior:
            change = "change"
        elif pick:
            change = "additional"
        elif prior:
            change = "hold"
        else:
            change = "no pair"
        concise.append(
            dict(
                **header,
                prior_high=old[0] if old else "",
                prior_low=old[1] if old else "",
                replace_lower=int(
                    bool(
                        old
                        and any(p["high"] == old[0] and p["low"] != old[1] for p in ok)
                    )
                ),
                old_selected=original[0]["chosen_in_both"] if original else "",
                old_separate=original[0]["distinct"] if original else "",
                pairs=len(pool),
                valid=len(ok),
                at_half=sum(r["half_peak"] for r in ok),
                with_other_estimates=sum(r["other_estimates"] for r in ok),
                withstand_both=sum(r["other_estimates"] and r["half_peak"] for r in ok),
                choice=change,
                **compare(pool),
                **{
                    n: pick.get(n, "")
                    for n in [
                        "high",
                        "low",
                        "n_screens",
                        "screens",
                        "other_estimates",
                        "half_peak",
                        "missed_between",
                    ]
                },
            )
        )
    emit("options.csv", options, check)
    emit("same_pair.csv", concise, check)
    print(Counter(r["choice"] for r in concise))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
