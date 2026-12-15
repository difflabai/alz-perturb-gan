"""Price the remaining measurement gaps in independent growth readings."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from resolve import BEFORE, HERE, UNKNOWN, audit, profiles

SOURCE = "209e65bd0d47009771c9a29159058c862d845e61eb5ce907b6fe2a83dd98a867"


def source(path):
    import csv
    import gzip

    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Wrong PRISM archive")
    unresolved = {
        x["key"]
        for x in audit.read(HERE / "decisions.csv")
        if x["result"] == UNKNOWN and x["levels_in_range"] != ""
    }
    with gzip.open(path, "rt") as f:
        return [
            {k: v for k, v in row.items() if k != "THP1"}
            for row in csv.DictReader(f)
            if row["key"] in unresolved
        ]


def screen(r, lung):
    if (
        r["identity"] != "full"
        or r["screen"] != "PRISM secondary"
        or int(r["lines"]) < 100
    ):
        raise ValueError("Check identity or panel coverage")
    values = [r["panel"], *([r["A549"]] if lung else [])]
    if any(v and float(v) < 0.8 for v in values):
        return "warning"
    if not all(values):
        return "unknown"
    return "clear"


def add(steps, levels):
    """Best-case completion. Additional levels cannot supersede existing records at that dose."""
    if not set(levels).isdisjoint(t["dose"] for t in steps):
        raise ValueError("Already measured")
    return audit.windows(
        [*steps, *[{"dose": d, "growth": "clear", "outcome": "pass"} for d in levels]]
    )


def plan(r, existing, measurements, lung):
    peak = float(r["peak_min"])
    assert peak == float(r["peak_max"])
    # Keep the entire measured interval, including nominal and observed level, below the peak.
    within = [
        s
        for s in measurements
        if 0 < float(s["low"])
        and max(float(s["anchor"]), float(s["high"])) <= min(10.0, peak)
    ]
    clear = [s for s in within if screen(s, lung) == "clear"]
    candidates = sorted(
        [
            float(s["anchor"])
            for s in clear
            if all(
                max(float(s["anchor"]) / t["dose"], t["dose"] / float(s["anchor"]))
                > 1.1
                for t in existing
            )
        ],
        reverse=True,
    )
    # Require distinct anchors for the high and low tests, using the fixed pair rule.
    options = []
    for n in (1, 2):
        for new in combinations(candidates, n):
            steps = add(existing, new)
            _, top, bot, call = audit.lookup(steps, peak)
            if call != audit.PASS:
                continue
            anchors = [float(t.get("anchor") or t["dose"]) for t in (top, bot)]
            if len(set(anchors)) != 2:
                continue
            if not set(new).issubset([top["dose"], bot["dose"]]):
                continue
            options.append((new, top["dose"], bot["dose"]))
        if options:
            break
    best = options[0] if options else None
    return {
        "key": r["key"],
        "name": r["name"],
        "peak": peak,
        "profiles_needed": r["priority"],
        "growth_levels": len(within),
        "growth_clear": len(clear),
        "alternative_pairs": len(options),
        "missing_profiles_at_anchors": len(best[0]) if best else "",
        "unmeasured_levels": "|".join(map(str, best[0])) if best else "",
        "hypothetical_high": best[1] if best else "",
        "hypothetical_low": best[2] if best else "",
    }


def build(rows):
    lung = json.loads((BEFORE / "summary.json").read_text())["study"] == "copd"
    data = profiles()
    anchors = defaultdict(list)
    for row in rows:
        screen(row, lung)
        anchors[row["key"]].append(row)
    results = []
    for r in audit.read(HERE / "decisions.csv"):
        if r["result"] != UNKNOWN or not r["levels_in_range"]:
            continue
        k = r["key"]
        x = plan(r, data[k], anchors[k], lung)
        results.append(x)
        if x["missing_profiles_at_anchors"] == 1 and r["priority"] == "two levels":
            raise ValueError("Impossible comparison")
    print(Counter(x["missing_profiles_at_anchors"] for x in results))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    data = source(a.input) if a.input else audit.read(HERE / "anchors.csv")
    for name, items in (("anchors.csv", data), ("opportunities.csv", build(data))):
        value = audit.dump(items)
        if a.check:
            if (HERE / name).read_text() != value:
                raise ValueError(name)
        else:
            (HERE / name).write_text(value)
