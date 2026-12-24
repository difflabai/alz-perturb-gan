"""Audit remaining name matches and isolate additional patient endpoints. Keep original cohorts intact."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import appraise
import extract
from registry import HERE, check, load, read_csv, save_csv, summary
from verify import unique

FOLDER = HERE / "extension"

CATEGORY = {
    "F": "Examined in first review",
    "N": "Nutrition or supplement",
    "M": "Other named medicines",
    "C": "Memantine or rivastigmine",
    "B": "Biologic or vaccine",
    "I": "Respiratory inhaled therapy",
    "S": "Bone therapies",
    "P": "Special route, care strategy or population",
    "X": "Other investigational or product-specific intervention",
}


def triage():
    remaining = {
        r["nct_id"]: r
        for r in read_csv(HERE / "tables/screen.csv")
        if r["product"] == "1" and r["title_hits"] and not r["names"]
    }
    reviewed = unique(read_csv(FOLDER / "map.csv"), "nct_id")
    check(reviewed.keys() == remaining.keys() and len(remaining) == 275, "Coverage gap")
    old = {r["nct_id"] for r in extract.tsv("groups.tsv")}
    spec = extract.tsv("extension/groups.tsv")
    selected = {r["nct_id"] for r in spec}
    check(not selected & old and selected <= remaining.keys(), "Study overlap")
    excluded = unique(extract.tsv("extension/excluded.tsv"), "nct_id")
    target = {n for n, r in reviewed.items() if r["category"] in ("N", "M")}
    check(excluded.keys() == target - selected, "Check all targeted interventions")
    for key, row in sorted(reviewed.items()):
        screen = remaining[key]
        cat = row["category"]
        check((key in old) == (cat == "F"), "First review overlap")
        if cat == "F":
            action = "See first extraction"
        elif key in selected:
            action = "Further extraction"
        elif key in excluded:
            action = excluded[key]["reason"]
        else:
            action = "Classified only"
        yield {
            "nct_id": key,
            "queries": screen["queries"],
            "enrollment": screen["enrollment"],
            "title_hits": screen["title_hits"],
            "primary": screen["primary"],
            "category": CATEGORY[cat],
            "comparison": row["comparison"],
            "review": action,
            "link": f"https://clinicaltrials.gov/study/{key}?tab=results",
        }


def check_arms(groups, indices, key):
    """Independently check active and comparator names for each module and endpoint."""
    active, control = extract.pair(groups, indices)
    terms = {
        "vpa": "valproate",
        "fish": "fish oil",
        "pilot": r"fish oil (?:and|plus) lip",
        "ecko": "phyloquinone",
        "mk4": "menatetrenone",
        "rsg2_add": "rsg xr 2mg",
        "rsg8_add": "rsg xr 8mg",
        "ralox": "raloxifene",
        "rsg2": "rsg xr 2 mg",
        "rsg8": "rsg xr 8 mg",
        "don_rsg": "donepezil 10",
        "dha": "docosahexaenoic",
        "amox": "amox[yi]cillin",
        "memory": "nutriceutical",
        "melatonin": "circadin",
        "combo": "lipoic acid and",
        "cilo": "cilostazol",
        "resveratrol": "resveratrol",
        "riluzole": "riluzole",
        "insulin": "insulin",
        "piog": "high risk piogli",
        "benfo": "benfotiamine",
        "rasag": "rasagiline",
        "elder": "elderberry",
        "glulisine": "insulin glulisine",
        "leep": "losartan",
        "mind": "nicotine",
        "nad": "nicotinamide",
        "agb": "agb101",
    }
    a, b = (g["title"].strip().lower() for g in (active, control))
    expected = {"mk4": "alfacalcidol", "piog": "high risk placebo"}.get(key, "placebo")
    check(
        re.match(terms[key], a) and b.startswith(expected) and "placebo" not in a,
        "Arm names do not match",
    )
    if key == "fish":
        check(a == "fish oil", "Combination assigned as oil alone")


def read_metric(trial, g, r):
    # Outcome positions can change between measures in the same study.
    selection = {**g, "outcome": r["outcome"] or g["outcome"]}
    v = extract.outcome(trial, selection, r)
    metric = trial["outcomeMeasuresModule"]["outcomeMeasures"][int(r["index"])]
    check_arms(metric["groups"], selection["outcome"], g["id"])
    block = metric["classes"][int(r["stratum"])]
    if g["nct_id"] == "NCT00428090" and r["endpoint"] == "dad":
        # The per-visit denominators appear only in a text heading.
        m = re.fullmatch(r"DAD, W24, n=(\d+,\d+,\d+,\d+)", block["title"])
        check(m and v["denominator"] == "overall", "Review visit N")
        people = list(map(int, m.group(1).split(",")))
        n, m = (people[int(i)] for i in selection["outcome"].split(":"))
        check(0 < n <= v["n_treated"] and 0 < m <= v["n_control"], "Subset sizes")
        v.update(n_treated=n, n_control=m, denominator="stratum_title")
    if r["measure"] == "events":
        check(
            "events" in metric["unitOfMeasure"].lower() and "difference_pp" not in v,
            "Event scale",
        )
    return v


def extraction(cache):
    fixed = unique(read_csv(HERE / "tables/registry.csv"), "nct_id")
    specs = extract.tsv("extension/outcomes.tsv")
    groups = unique(extract.tsv("extension/groups.tsv"), "id")
    appraise.index(specs)
    check(groups.keys() == {r["comparison"] for r in specs}, "Endpoint coverage")
    for k, g in groups.items():
        name = g["nct_id"]
        study = load(cache, name)
        check(
            all(str(v) == fixed[name][f] for f, v in summary(study).items()),
            "Registration changed",
        )
        results = study["resultsSection"]
        check_arms(results["participantFlowModule"]["groups"], g["flow"], k)
        check_arms(results["adverseEventsModule"]["eventGroups"], g["events"], k)
        for r in specs:
            if r["comparison"] != k:
                continue
            try:
                row = read_metric(results, g, r)
            except (ValueError, KeyError, IndexError) as error:
                raise ValueError(f"Check {k} {r['endpoint']}") from error
            yield {
                "nct_id": name,
                "comparison": k,
                "endpoint": r["endpoint"],
                "measure": r["measure"],
                "meaning": r["meaning"],
                **row,
            }
        for code, label, data in extract.safety_data(results, g):
            yield {
                "nct_id": name,
                "comparison": k,
                "endpoint": code,
                "measure": "people",
                "meaning": label,
                **data,
            }


def run(folder, cache=None):
    new = list(triage())
    save_csv(folder / "review.csv", new)
    print("Classified", len(new), Counter(r["category"] for r in new))
    if cache:
        rows = list(extraction(cache))
        appraise.index(rows)
        keys = list(dict.fromkeys(k for row in rows for k in row))
        save_csv(
            folder / "records.csv", [{k: r.get(k, "") for k in keys} for r in rows]
        )
        print(
            len({r["nct_id"] for r in rows}),
            "registrations,",
            len({r["comparison"] for r in rows}),
            "comparisons,",
            len(rows),
            "rows,",
            Counter(r["measure"] for r in rows),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=FOLDER)
    p.add_argument(
        "--cache", type=Path, help="Original trials directory to repeat extraction"
    )
    a = p.parse_args()
    run(a.tables, a.cache)
