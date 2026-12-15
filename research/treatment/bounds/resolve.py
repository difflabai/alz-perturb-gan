"""Which named, quality-controlled drug measurements can change the decision?"""

import argparse
import csv
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BEFORE = HERE.parent / "extended"
sys.path.insert(0, str(HERE.parent / "coverage"))
import audit

MISS = "Fell short"
UNKNOWN = "Too little data"
MIXED = "Depends on the study"
FAIL = {audit.RNA, audit.WARN}
PAIR = {*FAIL, audit.GAP, audit.PASS}
OLD = ["first reference", "second reference"]
RECHECK = "full identity"
REPORT = "clinical review"
ONCO = "product table"


def inputs():
    cohort = {
        r["key"]: r
        for r in audit.read(BEFORE / "enrolled.csv")
        if r["group"] in ("original", "added")
    }
    previous = {r["key"]: r for r in audit.read(BEFORE / "current.csv")}
    if cohort.keys() != previous.keys():
        raise ValueError("Review listings")
    refs = defaultdict(list)

    def add(r, source, label, lo, hi, active=True):
        x = cohort[r["key"]]
        if x["name"] != r["name"] or x["inchikey"] != r["inchikey"]:
            raise ValueError("Parent changed")
        if not (math.isfinite(hi) and 0 <= lo <= hi):
            raise ValueError("Invalid range")
        refs[r["key"]].append((source, label, lo, hi, active))

    for r in cohort.values():
        for i, source in enumerate(OLD, 1):
            peak = r[f"peak_{i}"]
            if peak:
                add(r, source, str(i), float(peak), float(peak), not refs[r["key"]])
    for r in audit.read(HERE / "identity.csv"):
        if r["accept"] != "True":
            continue
        if not (
            float(r["parent_count"]) == 1
            and r["relation"] == "="
            and r["copied"] == "False"
            and r["agrees"] == "True"
        ):
            raise ValueError("Review ambiguous identity")
        peak = float(r["peak"])
        assert math.isclose(
            peak, float(r["total_uM"]) * (1 - float(r["ppb"]) / 100), rel_tol=1e-6
        )
        add(r, RECHECK, r["row"], peak, peak)
    for i, r in enumerate(audit.read(HERE / "clinical.csv"), 2):
        scale = {"ng/mL": 1 / float(r["parent_MW"]), "uM": 1}[r["peak_units"]]
        a = float(r["peak_low"]) * scale * (100 - float(r["ppb_upper_pct"])) / 100
        b = float(r["peak_high"]) * scale * (100 - float(r["ppb_lower_pct"])) / 100
        add(r, REPORT, str(i), a, b, r["active"] == "True")
    for r in audit.read(HERE / "products.csv"):
        if r["status"] != "accept":
            continue
        assert (
            r["brand_match"] == "True"
            and abs(float(r["mw_calculated"]) - float(r["mw_reported"])) <= 0.1
        )
        total = float(r["total_uM"])
        assert math.isclose(
            total * float(r["mw_reported"]), float(r["ng_ml"]), rel_tol=0.01
        )
        add(
            r,
            ONCO,
            r["row"],
            total * (1 - float(r["binding_upper"])),
            total * (1 - float(r["binding_lower"])),
        )
    for k, records in refs.items():
        active = [s for s, _, _, _, used in records if used]
        if records and len(active) != 1 and set(active) != {REPORT}:
            raise ValueError(f"Conflicting sources for {k}")
    return cohort, previous, refs


def profiles():
    meta = json.loads((BEFORE / "summary.json").read_text())
    cutoff = meta["threshold"]
    with gzip.open(BEFORE / "signals.csv.gz", "rt") as f:
        pg = {
            (r["key"], float(r["pert_dose"])): float(r["separate"])
            for r in csv.DictReader(f)
        }
    data = defaultdict(list)
    with gzip.open(BEFORE / "concentrations.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            k = r["key"]
            d = float(r["pert_dose"])
            p = pg[k, d]
            v = float(r["score"])
            if (v > cutoff) != (r["outcome"] == "pass") or not math.isfinite(p):
                raise ValueError("Check assay")
            data[k].append(dict(r, dose=d, pg="pass" if p > cutoff else "fail"))
    return data


def span(steps, lo, hi):
    if lo > hi:
        raise ValueError("Inverted interval")
    return [audit.lookup(steps, lo)] + [s for s in steps if lo < s[0] <= hi]


def include(steps, pg, ident, ref):
    source, label, lo, hi, active = ref
    result = []
    for threshold, upper, lower, call in span(steps, lo, hi):
        message = {
            **ident,
            "source": source,
            "row": label,
            "active": int(active),
            "peak_min": lo,
            "peak_max": hi,
            "level_boundary": threshold,
            "high": upper["dose"] if upper else "",
            "low": lower["dose"] if lower else "",
            "result": call,
            "pg_result": pg[threshold],
        }
        result.append(message)
    return result


def missing(steps, peak):
    """Lower bound on new gene profiles under the fixed peak and 10 µM ceiling.

    Assumes a new concentration could have both a positive profile and a
    clear growth measurement. Never uses this hypothetical to fill a result.
    """
    current, a, _, call = audit.lookup(steps, peak)
    if call in PAIR:
        return "assessed" if call != audit.GAP else "growth missing"
    if a is None:
        return "two levels"
    if a["outcome"] == "pass" and a["growth"] == "clear":
        return "one lower"
    # Check if a new level above current can pair with an earlier good reading.
    # A lower choice changes only at twice a measured level.
    highest = min(10, peak)
    for d in [highest, *[2 * s[0] for s in steps if current < 2 * s[0] <= highest]]:
        if d <= current:
            continue
        partner = audit.lookup(steps, d / 2)[1]
        if partner and partner["outcome"] == "pass" and partner["growth"] == "clear":
            return "one higher"
    return "two levels"


def score():
    cohort, old, refs = inputs()
    profiles_by_key = profiles()
    summary = []
    scenarios = []
    for k, r in sorted(cohort.items()):
        ident = {"key": k, "name": r["name"]}
        data = profiles_by_key[k]
        steps = audit.windows(data)
        pg = {
            d: call
            for d, _, _, call in audit.windows([dict(x, outcome=x["pg"]) for x in data])
        }
        pair_levels = [d for d, _, low, _ in steps if low]
        clear = [d for d, _, _, call in steps if call == audit.PASS]
        unknown_growth = any(s[-1] == audit.GAP for s in steps)
        records = refs[k]
        clips = [entry for ref in records for entry in include(steps, pg, ident, ref)]
        scenarios.extend(clips)
        active = [row for row in clips if row["active"]]
        origin = active[0]["source"] if active else "none"
        calls = {row["result"] for row in active}
        last = old[k]["result"]
        decision = last
        if calls and calls <= FAIL:
            if last == MIXED:
                raise ValueError("Changed study review")
            decision = MISS
        elif audit.PASS in calls:
            if last != MIXED or not calls & FAIL:
                raise ValueError("Review a new positive result")
        elif last != UNKNOWN:
            raise ValueError("Lost previous evidence")
        if last != decision and origin in OLD:
            raise ValueError("Changed older result")
        lows = [row["peak_min"] for row in active]
        highs = [row["peak_max"] for row in active]
        single = bool(active) and min(lows) == max(highs)
        measured = sum(x["dose"] <= min(lows) for x in data) if single else None
        if decision == MIXED:
            priority = "study dependent"
        elif decision == MISS:
            priority = "assessed"
        elif single:
            priority = missing(steps, lows[0])
        elif not pair_levels:
            priority = "missing levels and peak"
        elif not clear and not unknown_growth:
            priority = "no qualifying window"
        elif not active:
            priority = "need peak"
        elif min(clear, default=math.inf) > max(highs):
            priority = "below every match"
        else:
            priority = "peak uncertain"
        summary.append(
            {
                **ident,
                "previous": last,
                "result": decision,
                "source": origin,
                "peak_min": min(lows) if active else "",
                "peak_max": max(highs) if active else "",
                "levels_in_range": "" if measured is None else measured,
                "possible_results": " | ".join(sorted(calls)),
                "readings": len(data),
                "lowest": steps[1][0],
                "first_possible_pair": min(pair_levels, default=""),
                "first_passing_peak": min(clear, default=""),
                "possible_without_growth": int(unknown_growth),
                "pg_possible_results": " | ".join(
                    sorted({row["pg_result"] for row in active})
                ),
                "pg_first_passing_peak": min(
                    (x for x, y in pg.items() if y == audit.PASS), default=""
                ),
                "alternative_pair": int(
                    any(
                        row["result"] in PAIR
                        for row in clips
                        if not row["active"] and row["source"] in OLD
                    )
                ),
                "priority": priority,
            }
        )
    return summary, scenarios


def build():
    scores, scenarios = score()
    print("Result", Counter(x["result"] for x in scores))
    print(
        "Resolved", Counter(x["source"] for x in scores if x["result"] != x["previous"])
    )
    print(
        "Unresolved", Counter(x["priority"] for x in scores if x["result"] == UNKNOWN)
    )
    return {"decisions.csv": audit.dump(scores), "ranges.csv": audit.dump(scenarios)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    for file, text in build().items():
        if a.check:
            if (HERE / file).read_text() != text:
                raise ValueError(file)
        else:
            (HERE / file).write_text(text)
