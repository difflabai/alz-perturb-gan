"""Guard a wider registry lookup against alternate names of another ingredient."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

from identity import normal
from roster import index, ordered, read, save

FOLDER = "available_peaks/"
PIN = "be65749aa1dbcc68d0930f8ac18126cec5c2bc2c0f232f11e8530dad4ba0585c"
TERMS = ["key", "term", "other_id", "other_parent"]
HITS = ["trial", "key", "name", "hold", "other_terms", "protocol", "in_outcome_review"]


def conflicts(path):
    import pandas as pd

    if hashlib.sha256(path.read_bytes()).hexdigest() != PIN:
        raise ValueError("Unexpected Open Targets catalogue")
    cards = pd.read_parquet(path, columns=["id", "parentId", "name"])
    names = defaultdict(set)
    for r in cards.itertuples():
        if r.name:
            names[normal(r.name)].add((r.id, r.parentId or r.id))
    # Only the newly added synonym/brand expansion. Keep the original product
    # term search separate and never rely on this guard to establish treatment.
    for x in read("other_trials/aliases.csv"):
        k, t = x["key"], x["term"]
        for iid, parent in sorted(names[t]):
            if k not in {parent, iid}:
                yield {"key": k, "term": t, "other_id": iid, "other_parent": parent}


def split(key, terms, hold):
    return terms - hold[key], terms & hold[key]


def review():
    names = index(read("other_trials/aliases.csv"), "key", "term")
    hold = defaultdict(set)
    for item in read(FOLDER + "collisions.csv"):
        k, t = item["key"], item["term"]
        if (k, t) not in names or k == item["other_parent"]:
            raise ValueError(item)
        hold[k].add(t)
    selected = index(read("other_trials/frozen.csv"), "trial", "key")
    for row in read("other_trials/groups.csv.gz"):
        k, n = row["key"], row["trial"]
        kept, held = split(k, set(row["terms"].split("|")), hold)
        if not held:
            continue
        if (n, k) in selected or any(
            int(row[x]) for x in ["primary", "secondary", "earlier_comparison"]
        ):
            raise ValueError("Recheck selected comparison " + n)
        yield {
            "trial": n,
            "key": k,
            "name": row["name"],
            "hold": ordered(held),
            "other_terms": ordered(kept),
            "protocol": row["by_intervention"],
            "in_outcome_review": 0,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.source:
        save("collisions.csv", list(conflicts(a.source)), a.check, TERMS)
    rows = list(review())
    save("ambiguous.csv", rows, a.check, HITS)
    print(
        len(rows),
        "links held",
        sum(not r["other_terms"] for r in rows),
        "without another name",
        0,
        "in outcome review",
    )
