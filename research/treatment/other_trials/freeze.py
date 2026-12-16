"""Freeze trial, intervention and title links before downloading more outcomes."""

import argparse
from collections import Counter

from labels import readzip
from search import BASE, HERE, pack, rows


def eligible(r):
    return "ADULT" in r["age"].split("|") or "OLDER_ADULT" in r["age"].split("|")


def large(r):
    return (
        eligible(r)
        and int(r["enrollment"] or 0) >= 1000
        and r["arms"] == "2"
        and r["placebo"] == "1"
        and r["mask"] in {"DOUBLE", "TRIPLE", "QUADRUPLE"}
    )


def freeze():
    old = {
        (r["trial"], r["key"]): r for r in rows(BASE / "direct_trials/comparisons.csv")
    }
    plans = {
        r["key"]
        for r in rows(BASE / "growth_panels/coverage.csv")
        if r["new_high_uM"] or (r["current_plan"] and not r["warnings_near_plan"])
    }
    groups = readzip("groups")
    text = {(r["trial"], r["key"]): r for r in groups}
    dose = []
    controls = []
    for label, rec in sorted(old.items()):
        row = text.get(label, {})
        controls.append(
            {
                "trial": rec["trial"],
                "key": rec["key"],
                "name": rec["name"],
                "comparison": rec["counted"],
                "names": row.get("usual", 0),
                "aliases": row.get("by_intervention", 0),
                "groups": int(bool(row)),
                "title": int(bool(row.get("signals"))),
            }
        )
    for pair, row in sorted(text.items()):
        new = eligible(row) and bool(row["signals"]) and pair not in old
        if not (new or large(row)):
            continue
        dose.append(
            dict(
                **row,
                planned_lab=int(row["key"] in plans),
                titles=int(new),
                events=int(large(row)),
            )
        )
    return dose, controls


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    cohort, controls = freeze()
    for file, records in [("frozen.csv", cohort), ("known.csv", controls)]:
        f = HERE / file
        b = pack(records, ["trial", "key"])
        if args.check:
            if f.read_bytes() != b:
                raise ValueError(file)
        else:
            f.write_bytes(b)
    print(
        len(cohort), len(controls), Counter((r["titles"], r["events"]) for r in cohort)
    )


if __name__ == "__main__":
    main()
