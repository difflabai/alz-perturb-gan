"""Record the disposition for every targeted ingredient and every catalogue screen."""

import argparse
from collections import Counter

from cohort import enrolled, lab, read, save, scope


def run(check):
    roster = read("scope.csv")
    cohort = lab.index(lab.read("available_peaks/current.csv"))
    active = scope(cohort, roster)
    index = lab.index(read("search.csv"))
    en = enrolled()
    updates = lab.index(read("updates.csv"))
    studies = lab.grouped(read("literature.csv"))
    held = lab.index(read("reviewed.csv"))
    results = lab.index(read("results.csv"))
    assays = lab.grouped(read("activities.csv"))
    revised = lab.index(read("current.csv"))
    matching = lab.index(lab.read("media_limits/limits.csv"))
    listing = lab.index(roster)
    if held.keys() - listing.keys():
        raise ValueError("Unknown ingredient")
    rows = []
    for d in sorted(roster, key=lambda row: row["name"]):
        k = d["key"]
        if k not in active:
            continue
        info = cohort[k]
        now = revised[k]
        a = studies[k]
        ref = held.get(k, {})
        if ref and (ref["name"] != d["name"] or not ref["url"].startswith("https://")):
            raise ValueError("Recheck exclusion")
        change = updates.get(k, {})
        flag = "no observation added"
        if change:
            flag = (
                "new comparison"
                if now["result"] == "Fell short"
                else "narrowed range"
                if info["reference"] != "none"
                else "new limit"
            )
        elif a:
            flag = "sensitivity only"
        if a and k not in results:
            raise ValueError("Missing observation")
        ids = sorted(r["activity_id"] for r in assays[k])
        if len(ids) != int(index[k]["selected"]):
            raise ValueError("Missing ChEMBL IDs")
        rows.append(
            {
                "name": d["name"],
                "key": k,
                "priority": d["priority"],
                "pair_here": int(lab.STUDY in d["pair_missing_peak"].split("|")),
                "first_pair_uM": matching[k]["first_pair_uM"],
                "first_database": en[k]["source_1"],
                "previous": info["reference"],
                "adme": index[k]["adme"],
                "selected": len(ids),
                "activity_ids": "|".join(ids),
                "decision": flag,
                "source_ids": "|".join(r["source_id"] for r in a),
                "current": now["reference"],
                "result": now["result"],
                "other_check": ref.get("reason", ""),
                "url": ref.get("url", ""),
            }
        )
    save("inventory.csv", rows, check)
    print(len(rows), Counter(v["decision"] for v in rows if v["priority"] == "1"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
