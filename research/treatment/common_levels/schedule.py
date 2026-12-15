"""Compute the coverage of shared lab levels from the recorded growth options."""

import argparse
import itertools
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from compare_levels import (
    HERE,
    NAMES,
    STUDY,
    audit,
    grid,
    plans,
    read_inputs,
    write,
)


def alternative(rows, data, listing):
    primary = audit.read(HERE / "options.csv")
    bank = grid()
    by_id = defaultdict(list)
    for r in primary:
        by_id[r["key"]].append(r)
    out = []
    for k, choices in sorted(by_id.items()):
        r = rows[k]
        extras = [float(listing[k][f]) for f in ("peak_1", "peak_2") if listing[k][f]]
        lo, hi = float(r["free_peak_min_uM"]), float(r["free_peak_max_uM"])
        new_lo = min([lo, *extras])
        new_hi = max([hi, *extras])
        proposed = plans(
            dict(r, free_peak_min_uM=new_lo, free_peak_max_uM=new_hi),
            data[k],
            bank[k],
            STUDY == "copd",
        )
        valid = {o["requested"] for o in proposed}
        for choice in choices:
            out.append(
                {
                    "study": STUDY,
                    **choice,
                    "references": max(1, len(extras)),
                    "check_low": new_lo,
                    "check_high": new_hi,
                    "same_pair_all": int(choice["requested"] in valid),
                }
            )
    return out


def combined(rebuild):
    if rebuild:
        rows = []
        for name, env in zip(NAMES, ["LUNG", "BONE", "NEURON"], strict=True):
            path = (
                Path(os.environ[env]) / "research/treatment/common_levels/choices.csv"
            )
            items = audit.read(path)
            assert all(r["study"] == name for r in items)
            rows.extend(items)
        return rows
    return audit.read(HERE / "all_choices.csv")


def choose(entries, levels):
    groups = {}
    for r in entries:
        if float(r["low"]) in levels and float(r["high"]) in levels:
            groups.setdefault((r["key"], r["study"]), r)
    return list(groups.values())


def evaluate(all_options):
    two = [r for r in all_options if int(r["missing"]) == 2]
    grid_levels = sorted({float(r[v]) for r in two for v in ("high", "low")})
    candidates = []
    selections = []
    for group in ("original", "alternate"):
        entries = [r for r in two if group == "original" or int(r["same_pair_all"])]
        for n in range(2, len(grid_levels) + 1):
            scores = []
            for levels in itertools.combinations(grid_levels, n):
                chosen = choose(entries, levels)
                ratios = [float(r["high"]) / float(r["peak_low"]) for r in chosen]
                groups = Counter(r["study"] for r in chosen)
                coverage = {
                    "check": group,
                    "size": n,
                    "levels": "|".join(map(str, levels)),
                    "covered": len(chosen),
                    "medicines": len({r["key"] for r in chosen}),
                    **{project: groups[project] for project in NAMES},
                    "within_fourfold": sum(0.25 <= v <= 1 for v in ratios),
                    "median_fraction": statistics.median(ratios) if ratios else 0,
                }
                scores.append((coverage, chosen))
            top = max(s["covered"] for s, _ in scores)
            # Keep all ties. For the downloadable examples only, choose closest to peak.
            best = max(
                scores,
                key=lambda z: (
                    z[0]["covered"],
                    z[0]["within_fourfold"],
                    z[0]["median_fraction"],
                ),
            )
            for s, chosen in scores:
                example = int(s == best[0])
                candidates.append(
                    dict(s, maximum=int(s["covered"] == top), example=example)
                )
                if example:
                    for r in chosen:
                        selections.append({"check": group, "size": n, **r})
    return candidates, selections


def run(args):
    rows, data, listing = read_inputs()
    local = alternative(rows, data, listing)
    write("choices.csv", local, args.check)
    if args.local:
        return
    all_options = combined(args.rebuild)
    assert [r for r in all_options if r["study"] == STUDY] == audit.read(
        HERE / "choices.csv"
    )
    write("all_choices.csv", all_options, args.check)
    scores, examples = evaluate(all_options)
    write("grid.csv", scores, args.check)
    write("selected.csv", examples, args.check)
    for s in scores:
        if s["example"]:
            print(
                s["check"],
                s["size"],
                s["covered"],
                s["within_fourfold"],
                s["medicines"],
                round(s["median_fraction"], 4),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--local", action="store_true")
    run(p.parse_args())
