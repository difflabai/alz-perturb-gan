"""Recompute measurement plans, repeat coverage and bounds on the original picks."""

import argparse
import csv
import gzip
import hashlib
import os
import sys
from collections import Counter
from pathlib import Path

from exposure import BASE, HERE, index, lab, resolve, review, verify

for path in (
    BASE.parent,
    BASE / "first_result",
    BASE / "quality",
    BASE / "common_levels",
):
    sys.path.insert(0, str(path))

import compare_levels as common
import decision
import download
import figures
import first
import repeat
import schedule


def source(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != review.opportunities.SOURCE:
        raise ValueError("Wrong growth archive")
    keys = index(HERE / "updates.csv")
    with gzip.open(path, "rt") as f:
        return [
            {k: v for k, v in r.items() if k != "THP1"}
            for r in csv.DictReader(f)
            if r["key"] in keys
        ]


def write(name, rows, check, columns=None):
    content = rows if isinstance(rows, str) else lab.dump(rows, columns)
    output = HERE / name
    if check:
        if not output.exists() or output.read_text() != content:
            raise ValueError(name)
    else:
        output.write_text(content)


def growth(args):
    if args.archive:
        write(
            "growth.csv",
            source(args.archive),
            args.check,
            list(lab.read(BASE / "bounds" / "anchors.csv")[0]),
        )
    current = index(HERE / "updates.csv")
    signals = resolve.profiles()
    bank = common.grid()
    for r in lab.read(HERE / "growth.csv"):
        if r["key"] not in current:
            raise ValueError("Unmatched growth")
        bank[r["key"]].append(r)
    extra = []
    for k, r in current.items():
        if r["result"] != resolve.UNKNOWN:
            continue
        meta = {**r, common.LOWEST: r["peak_min"], common.HIGHEST: r["peak_max"]}
        options = common.plans(meta, signals[k], bank[k], common.STUDY == "copd")
        for o in options:
            extra.append(
                {
                    "study": common.STUDY,
                    **o,
                    "references": 1,
                    "check_low": o["peak_low"],
                    "check_high": o["peak_high"],
                    "same_pair_all": 1,
                }
            )
    fields = list(lab.read(BASE / "common_levels" / "all_choices.csv")[0])
    write("added_options.csv", extra, args.check, fields)
    return bank


def combine(rebuild):
    if rebuild:
        combined = []
        for study, env in zip(common.NAMES, ("LUNG", "BONE", "NEURON"), strict=True):
            src = Path(os.environ[env]) / "research" / "treatment" / HERE.name
            for r in lab.read(src / "added_options.csv"):
                if r["study"] != study:
                    raise ValueError("Mismatched project")
                combined.append(r)
        return combined
    return lab.read(HERE / "new_plans.csv")


def table():
    old = index(BASE / "common_levels" / "current.csv")
    audit = index(HERE / "updates.csv")
    plans = index(HERE / "measurements.csv")
    for k, r in old.items():
        if k not in audit:
            continue
        a = audit[k]
        entry = {
            "audit": a,
            "new_exposure": True,
            "historical": False,
            "needs": plans.get(k, {}).get("missing_gene_levels", ""),
            "can_check": k in plans,
        }
        status, why = decision.revised(entry)
        r.update(
            result=status,
            reason=why,
            reference=a["source"],
            free_peak_min_uM=a["peak_min"],
            free_peak_max_uM=a["peak_max"],
            levels_in_range=a["levels_in_range"],
            test_result=a["possible_results"],
            missing_evidence=a["priority"],
            growth_for_follow_up=int(k in plans),
            gap=decision.gap(entry),
            additional_gene_levels=entry["needs"],
        )
    return list(old.values())


def evaluate(args, bank):
    old = BASE / "common_levels"
    additional = combine(args.combine)
    choices = lab.read(old / "all_choices.csv") + additional
    if [r for r in additional if r["study"] == common.STUDY] != lab.read(
        HERE / "added_options.csv"
    ):
        raise ValueError("Check the shared follow-ups")
    write("new_plans.csv", additional, args.check, list(choices[0]))
    write("all_choices.csv", choices, args.check)
    grid, examples = schedule.evaluate(choices)
    write("grid.csv", grid, args.check)
    write("coverage.svg", figures.options(HERE), args.check)
    for r in examples:
        r["size"] = str(r["size"])
    inputs = common.read_inputs()
    measurements = list(download.build(inputs, bank, choices, examples))
    write("measurements.csv", measurements, args.check)
    write("current.csv", table(), args.check)
    rows = index(HERE / "current.csv")
    data = inputs[1]
    first.verify()
    primary, partial, pairs = first.replay(rows, data)
    plans = first.schedule(rows, data, first.index(partial), folder=HERE)
    picks, _ = first.ranking()
    limits, slots = first.bounds(picks, rows, first.index(partial), first.index(plans))
    for r in plans:
        k = r["key"]
        r.update(
            early_lists=sum(k in keys for keys in picks.values()),
            first_pg=int(k in picks[first.PG]),
            repeat_pg=int(k in picks[first.REPEAT]),
        )
    for label, items in (
        ("partial", partial),
        ("pairs", pairs),
        ("stages", plans),
        ("bounds", limits),
        ("slots", slots),
    ):
        write(label + ".csv", items, args.check)
    quality, _, _ = repeat.review(
        repeat.load(),
        current=HERE / "current.csv",
        plans_file=HERE / "measurements.csv",
        evidence=HERE,
    )
    write("quality.csv", quality, args.check)
    resolved = {
        k for k, r in index(HERE / "updates.csv").items() if r["result"] == resolve.MISS
    }
    # Keep the study-dependent case out of the confirmed shortfalls.
    if __name__ == "__main__":
        print(
            common.STUDY,
            len(primary),
            "misses",
            sum(i["lower_saved"] for i in primary),
            "second readings saved",
            len(measurements),
            "follow-ups",
        )
        print(
            "Repeat coverage",
            Counter(
                r["repeat_check"] for r in quality if r["original"] == resolve.MISS
            ),
        )
        print("Open", Counter(r["gap"] for r in rows.values() if r["gap"]))
        print(
            "Newly assessed in top ten",
            {m: len(resolved & ids) for m, ids in picks.items() if resolved & ids},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--local", action="store_true")
    p.add_argument("--combine", action="store_true")
    args = p.parse_args()
    if args.check:
        verify()
    bank = growth(args)
    if not args.local:
        evaluate(args, bank)
