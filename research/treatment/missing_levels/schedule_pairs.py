"""A small portable table for comparing measurements, without sharing outcomes across cells."""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from measurements import ROOT, STUDY, emit, index, local, read

SITES = {"copd": "A549", "osteo": "THP1", "alz": "NPC"}


def table():
    picks = json.loads(
        (ROOT.parent / "rounds/2026-12-15-products/picks.json").read_text()
    )
    plans = index(read("exposure_gaps/measurements.csv"))
    added = index(read("growth_panels/proposed.csv"))
    prior_options = local("options.csv")
    alternatives = defaultdict(list)
    for a in prior_options:
        if a["hold"] or a["sanger_warning"] or a["missed_between"] == "1":
            continue
        if all(a[c] == "1" for c in ("half_peak", "eligible", "other_estimates")):
            alternatives[a["key"]].append(a)
    rows = []
    for p in local("same_pair.csv"):
        k = p["key"]
        pool = alternatives.pop(k, [])
        if int(p["no_intervening_miss"]) != len(pool):
            raise ValueError("Recheck menu")
        if not pool:
            continue
        if k not in plans and k not in added:
            raise ValueError("Recheck new plan")
        if k in plans and plans[k]["cell"] != SITES[STUDY]:
            raise ValueError("Wrong cell type")
        methods = [name for name, ids in picks.items() if k in ids]
        if len(methods) != int(p["lists"]):
            raise ValueError("Method count changed")
        high = p["comparison_high"]
        low = p["comparison_low"]
        matches = [a for a in pool if a["high"] == high and a["low"] == low]
        if len(matches) != 1 or p["comparison_screen"] != matches[0]["screens"]:
            raise ValueError("Missing pair")
        shared = min(
            (v for v in pool if int(v["n_screens"]) > 1),
            key=lambda x: (float(x["high"]), -float(x["low"])),
            default={},
        )
        if bool(shared) != bool(int(p["two_screens"])):
            raise ValueError("Growth backing")
        rows.append(
            {
                "study": STUDY,
                "cell": SITES[STUDY],
                "name": p["name"],
                "key": k,
                "inchikey": p["inchikey"],
                "missing_gene_readings": 2,
                "high_uM": high,
                "low_uM": low,
                "earlier_high_uM": p["prior_high"],
                "earlier_low_uM": p["prior_low"],
                "changed": 1 - int(matches[0]["old_pair"]),
                "nearby_warning_at_old_pair": int(
                    any(
                        r["key"] == k and r["old_pair"] == "1" and r["sanger_warning"]
                        for r in prior_options
                    )
                ),
                "growth_at_both": p["comparison_screen"],
                "pairs": len(pool),
                "two_screen_high_uM": shared.get("high", ""),
                "two_screen_low_uM": shared.get("low", ""),
                "two_screens": shared.get("screens", ""),
                "top_tens": "|".join(methods),
            }
        )
    if alternatives:
        raise ValueError("Incomplete schedule")
    return rows


def combined(rows, refresh=False):
    if not refresh:
        return local("cross_project.csv")
    import csv

    result = []
    for env, d in zip(("LUNG", "BONE", "NEURON"), SITES, strict=True):
        path = (
            Path(os.environ[env]) / "research/treatment/missing_levels/comparisons.csv"
        )
        data = rows
        if d != STUDY:
            with path.open(encoding="utf-8", newline="") as f:
                data = list(csv.DictReader(f))
        if not data or any(r["study"] != d or r["cell"] != SITES[d] for r in data):
            raise ValueError("Wrong source")
        result.extend(data)
    return result


def check_joint(rows, cross):
    cells = defaultdict(set)
    seen = {}
    if {r["study"] for r in cross} != SITES.keys():
        raise ValueError("Sites")
    if [{k: str(v) for k, v in r.items()} for r in rows] != [
        {k: str(v) for k, v in r.items()} for r in cross if r["study"] == STUDY
    ]:
        raise ValueError("Cross-project mismatch")
    for r in cross:
        k = r["key"]
        shared = (r["inchikey"], r["high_uM"], r["low_uM"])
        if seen.setdefault(k, shared) != shared:
            raise ValueError("Different drug or pair")
        if SITES[r["study"]] != r["cell"] or r["cell"] in cells[k]:
            raise ValueError("Duplicated comparison")
        cells[k].add(r["cell"])
    print(
        len(rows),
        "local comparisons,",
        len(cross),
        "overall,",
        Counter(map(len, cells.values())),
        "shared levels",
    )


def run(check, refresh, local_only):
    rows = table()
    emit("comparisons.csv", rows, check)
    if local_only:
        return
    cross = combined(rows, refresh)
    check_joint(rows, cross)
    emit("cross_project.csv", cross, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--local-only", action="store_true")
    a = p.parse_args()
    run(a.check, a.refresh, a.local_only)
