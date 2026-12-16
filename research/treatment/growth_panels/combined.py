"""Count repeated observations once across the three searches."""

import csv
import math
import os
from collections import Counter
from pathlib import Path
from statistics import mean


def collect(name, fields=None):
    seen = {}
    records = []
    for env in ("LUNG", "BONE", "NEURON"):
        path = Path(os.environ[env]) / "research/treatment"
        with (
            path / (name + ".csv" if "/" in name else "growth_panels/" + name + ".csv")
        ).open(newline="") as f:
            for r in csv.DictReader(f):
                if fields is not None:
                    k = tuple(r[field] for field in fields.split())
                    if k in seen:
                        if seen[k] != r:
                            raise ValueError(
                                f"Observation changed across projects {name}/{k}"
                            )
                        continue
                    seen[k] = r
                records.append(dict(r, project=env))
    return records


def results():
    maps = collect("coverage")
    print("Comparisons", len(maps), "drugs", len({r["key"] for r in maps}))
    covered = [r for r in maps if r["screens"]]
    print("External data", len(covered), "drugs", len({r["key"] for r in covered}))
    print(
        "Drugs with external data",
        {
            s: len({r["key"] for r in covered if s in r["screens"].split("|")})
            for s in ["legacy", "HTS384", "CTRP"]
        },
    )
    matches = collect("match", "key screen prism_level")
    for s in ("legacy", "HTS384", "CTRP", "earlier PRISM"):
        samples = [r for r in matches if r["screen"] == s]
        variants = [
            ("ptc", "prism", 2),
            ("ptc", "prism", math.sqrt(2)),
            ("ptc", "prism", 1),
            ("same_ptc", "same_prism", 2),
            ("net", "prism", 2),
        ]
        for endpoint, ref, limit in variants:
            selected = [
                r
                for r in samples
                if r[endpoint] and r[ref] and float(r["fold"]) <= limit
            ]
            if not selected:
                continue
            groups = {}
            for r in selected:
                groups.setdefault(r["key"], []).append(r)

            def score(f, groups=groups):
                return round(
                    mean(mean(f(v) for v in g) for g in groups.values()) * 100, 1
                )

            def low(v, ref=ref):
                return float(v[ref]) < 80

            def second(v, endpoint=endpoint):
                return float(v[endpoint]) < 80

            print(
                s,
                endpoint,
                round(limit, 3),
                len(groups),
                len(selected),
                sum(low(v) and not second(v) for v in selected),
                sum(not low(v) and second(v) for v in selected),
                score(lambda v: low(v) == second(v)),
                score(lambda v: not low(v)),
            )
    earlier = collect("earlier", "key dose")
    print(
        "PRISM runs",
        len(earlier),
        len({r["key"] for r in earlier}),
        sum(not v["ptc"] for v in earlier),
    )
    planned = collect("exposure_gaps/measurements")
    previous = {(x["project"], x["key"]): x for x in planned}
    new = collect("proposed")
    print(
        "New",
        len(new),
        len({r["key"] for r in new}),
        sum(int(r["halved"]) for r in new),
    )
    # Flags sometimes come from another PRISM run with no other screen.
    flagged = [r for r in maps if r["warnings_near_plan"]]
    kept = [r for r in maps if r["current_plan"] and not r["warnings_near_plan"]]
    if set(previous) != {(r["project"], r["key"]) for r in flagged + kept}:
        raise ValueError("Old plans")
    offered = [r for r in maps if r["new_panel"]]
    if {(r["project"], r["key"]) for r in new} != {
        (r["project"], r["key"]) for r in offered
    } or any(r["current_plan"] for r in offered):
        raise ValueError("New plans")
    print(
        "Hold",
        len(flagged),
        "previous retained",
        len(kept),
        Counter(r["current_plan"] for r in kept),
    )
    print(
        "Combined",
        len(kept + new),
        len({r["key"] for r in kept + new}),
        sum(int(previous[r["project"], r["key"]]["missing_gene_levels"]) for r in kept)
        + 2 * len(new),
    )
    print(
        "Study sensitivity",
        Counter(previous[r["project"], r["key"]]["sensitivity"] for r in kept),
    )


if __name__ == "__main__":
    results()
