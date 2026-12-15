"""Audit the published decisions and measurement gaps, keeping all projects separate."""

import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "clinical_levels"))
from review import audit, opportunities, resolve

STUDY = json.loads((ROOT / "extended/summary.json").read_text())["study"]
NAMES = ("copd", "osteo", "alz")
OPEN = resolve.UNKNOWN
SUCCESS = audit.PASS
LOWEST = "free_peak_min_uM"
HIGHEST = "free_peak_max_uM"


def verify():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split()
        if hashlib.sha256((HERE / path).read_bytes()).hexdigest() != digest:
            raise ValueError(path)


def write(name, rows, check, columns=None):
    data = audit.dump(rows, columns)
    path = HERE / name
    if check:
        if path.read_text() != data:
            raise ValueError(f"Stale file {name}")
    else:
        path.write_text(data)


def read_inputs():
    verify()
    rows = {r["key"]: r for r in audit.read(ROOT / "clinical_levels/current.csv")}
    signals = resolve.profiles()
    roster = {
        r["key"]: r
        for r in audit.read(ROOT / "extended/enrolled.csv")
        if r["group"] in ("added", "original")
    }
    if not rows.keys() == roster.keys():
        raise ValueError("Roster")
    return rows, signals, roster


def points(data, field):
    return audit.windows([dict(x, outcome=x[field]) for x in data])


def hit(row):
    return row["outcome"] == "pass" and row["growth"] == "clear"


def grid():
    rows = audit.read(ROOT / "bounds/anchors.csv") + audit.read(
        ROOT / "clinical_levels/growth.csv"
    )
    bank = defaultdict(list)
    seen = set()
    for r in rows:
        item = (r["key"], float(r["anchor"]))
        if item in seen:
            raise ValueError("Duplicate anchor")
        seen.add(item)
        bank[r["key"]].append(r)
    return bank


def plans(record, existing, growth, lung):
    lo, hi = float(record[LOWEST]), float(record[HIGHEST])
    if not 0 <= lo <= hi:
        raise ValueError("Limits")
    candidates = []
    for r in growth:
        d = float(r["anchor"])
        if (
            0 < float(r["low"]) <= float(r["high"])
            and max(d, float(r["high"])) <= min(10, lo)
            and opportunities.screen(r, lung) == "clear"
            and all(max(d / t["dose"], t["dose"] / d) > 1.1 for t in existing)
        ):
            candidates.append(d)
    candidates.sort(reverse=True)
    for n in (1, 2):
        answer = []
        for proposed in combinations(candidates, n):
            windows = opportunities.add(existing, proposed)
            intervals = resolve.span(windows, lo, hi)
            if any(call != SUCCESS for _, _, _, call in intervals):
                continue
            pairs = {(a["dose"], b["dose"]) for _, a, b, _ in intervals}
            if len(pairs) != 1:
                continue
            pair = pairs.pop()
            _, a, b, _ = intervals[0]
            if not set(proposed).issubset(pair):
                continue
            if len({float(t.get("anchor") or t["dose"]) for t in (a, b)}) != 2:
                continue
            answer.append(
                {
                    "key": record["key"],
                    "name": record["name"],
                    "peak_low": lo,
                    "peak_high": hi,
                    "missing": n,
                    "requested": "|".join(map(str, proposed)),
                    "high": pair[0],
                    "low": pair[1],
                    "choice": len(answer) + 1,
                }
            )
        if answer:
            return answer
    return []


def fraction_check(row, steps, pg):
    lo, hi = float(row[LOWEST]), float(row[HIGHEST])
    minima = {}
    for name, predicate in [
        ("pair", lambda r: r[2] is not None),
        ("genes", lambda r: r[3] in {audit.GAP, audit.WARN, SUCCESS}),
        ("both", lambda r: r[3] == SUCCESS),
    ]:
        x = next((step[0] for step in steps if predicate(step)), None)
        minima["first_" + name] = x if x else ""
        minima["fraction_" + name] = min(hi / x, 1) if x else ""
    for frac in [1.0, 0.75, 0.5, 0.25, 0.1]:
        for prefix, windows in [("", steps), ("pg_", pg)]:
            possible = {
                call for _, _, _, call in resolve.span(windows, lo / frac, hi / frac)
            }
            minima[f"{prefix}available_{round(frac * 100)}"] = " | ".join(
                sorted(possible)
            )
    return minima


def every_pair(r, data, signals):
    ceiling = float(r[HIGHEST]) if r[HIGHEST] else None
    hits = sorted([t for t in data if t["outcome"] == "pass"], key=lambda t: t["dose"])
    for b, a in combinations(hits, 2):
        if 2 * b["dose"] > a["dose"]:
            continue
        between = [t for t in data if b["dose"] < t["dose"] < a["dose"]]
        sg = [signals[r["key"], t["dose"]] for t in (a, b)]
        consistent = ""
        if STUDY == "osteo":
            consistent = int(all(float(s["external"]) > 0.05 for s in sg))
        if STUDY == "copd":
            consistent = int(
                all(int(s["positive"]) >= 5 and float(s["median"]) > 0.05 for s in sg)
            )
        same = int(a["anchor"] == b["anchor"]) if a["anchor"] and b["anchor"] else ""
        yield {
            "key": r["key"],
            "name": r["name"],
            "current": r["result"],
            "ceiling": ceiling,
            "high": a["dose"],
            "low": b["dose"],
            "in_range": int(a["dose"] <= ceiling) if ceiling is not None else "",
            "intervening": len(between),
            "intervening_misses": sum(t["outcome"] == "fail" for t in between),
            "high_score": a["score"],
            "low_score": b["score"],
            "high_records": a["records"],
            "low_records": b["records"],
            "high_passing": a["passing"],
            "low_passing": b["passing"],
            "high_growth": a["growth"],
            "low_growth": b["growth"],
            "same_anchor": same,
            "growth_both": int(hit(a) and hit(b)),
            "distinct_growth": int(hit(a) and hit(b) and same == 0),
            "pg_both": int(a["pg"] == b["pg"] == "pass"),
            "other_pattern": consistent,
        }


def run(check):
    rows, data, _roster = read_inputs()
    bank = grid()
    old = {
        r["key"]: r
        for r in audit.read(ROOT / "bounds/opportunities.csv")
        if r["missing_profiles_at_anchors"]
    }
    review = []
    all_pairs = []
    scenarios = []
    options = []
    with gzip.open(ROOT / "extended/signals.csv.gz", "rt") as stream:
        scores = {(r["key"], float(r["pert_dose"])): r for r in csv.DictReader(stream)}
    for k, r in sorted(rows.items()):
        measured = data[k]
        all_pairs.extend(every_pair(r, measured, scores))
        if r["result"] != OPEN:
            continue
        steps = points(measured, "outcome")
        pg = points(measured, "pg")
        present = bool(r[HIGHEST])
        first = next((s[0] for s in steps if s[2]), None)
        matches = [s for s in steps if s[-1] == SUCCESS]
        info = {
            "key": k,
            "name": r["name"],
            "gap": r["gap"],
            "low_peak": r[LOWEST],
            "high_peak": r[HIGHEST],
        }
        if present:
            scenarios.append({**info, **fraction_check(r, steps, pg)})
        # A zero lower endpoint cannot support any positive test level. Only the two new
        # nonzero ranges need a fresh review of their separate growth observations.
        candidates = plans(r, measured, bank[k], STUDY == "copd") if present else []
        if k in old:
            if (
                not candidates
                or candidates[0]["requested"] != old[k]["unmeasured_levels"]
                or int(old[k]["alternative_pairs"]) != len(candidates)
            ):
                raise ValueError(f"Earlier plan changed {k}")
        elif candidates and r[LOWEST] == r[HIGHEST]:
            raise ValueError("Unexpected fixed peak")
        options.extend(candidates)
        review.append(
            {
                **info,
                "readings": len(measured),
                "lowest_test": steps[1][0],
                "first_pair": first,
                "could_clear_both": int(bool(matches)),
                "could_clear_both_pg": int(any(p[3] == SUCCESS for p in pg)),
                "needs_new_levels": int(not first),
                "missing_growth_possible": int(any(s[3] == audit.GAP for s in steps)),
                "earlier_plan": int(k in old),
                "additional_tests": candidates[0]["missing"] if candidates else "",
                "planned_levels": candidates[0]["requested"] if candidates else "",
                "choices": len(candidates),
            }
        )
    print(
        STUDY,
        "open",
        len(review),
        "missing pair",
        sum(r["needs_new_levels"] for r in review),
        "plans",
        Counter(r["additional_tests"] for r in review),
        "every pair",
        len(all_pairs),
        "open fits",
        sum(r["could_clear_both"] for r in review),
    )
    write("review.csv", review, check)
    write("any_pair.csv", all_pairs, check)
    write("sensitivity.csv", scenarios, check)
    write("options.csv", options, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
