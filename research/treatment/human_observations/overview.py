"""Condense the exposure audit into one identifier per medicine and project."""

import argparse
from collections import defaultdict

from compare_bounds import index
from tables import STUDY, rows, save


def run(check):
    sample = defaultdict(list)
    for r in rows("replay.csv.gz"):
        if (
            r["factor"] == "1"
            and r["view"] == "profile"
            and r["has_estimate"] == "True"
        ):
            sample[r["key"]].append(r)
    base = index(
        [
            r
            for r in rows("bounds.csv.gz")
            if r["source"] == "previous"
            and r["view"] == "profile"
            and r["factor"] == "1"
        ]
    )
    plan = index(rows("brain_plans.csv")) if STUDY == "alz" else {}
    recs = []
    for a in sorted(rows("../parent_levels/current.csv"), key=lambda a: a["name"]):
        k = a["key"]
        fixed = base.get(k, {})
        blood = sample[k]
        peaks = [r for r in blood if r["use"] == "study" and "peak" in r["kind"]]
        possible = [r for r in peaks if r["pair"] == "True"]
        if any(r["pair"] == "True" and r["both_miss"] != "True" for r in blood):
            raise ValueError("update summary")
        p = plan.get(k, {})
        recs.append(
            {
                "key": k,
                "name": a["name"],
                "result": a["result"],
                "gap": a["gap"],
                "base_pair": fixed.get("pair") == "True",
                "miss_at_all_higher": fixed.get("all_miss", ""),
                "miss_at_any_pair": fixed.get("all_alternative_miss", ""),
                "peak_summaries": len(peaks),
                "paired_peaks": len(possible),
                "miss": sum(r["both_miss"] == "True" for r in possible),
                "plates": sum(r["both_plates"] == "True" for r in possible),
                "different_levels": sum(
                    r["original_different_levels"] == "True" for r in possible
                ),
                "lower_than_first_pair": sum(
                    r["original_lost_pair"] == "True" for r in peaks
                ),
                "new_comparison": sum(r["original_new_pair"] == "True" for r in peaks),
                "all_observations": len(blood),
                "all_with_pair": sum(r["pair"] == "True" for r in blood),
                "spinal_fluid": p.get("reading", ""),
                "brain_pair": p.get("both_some_oral", ""),
                "comparisons": p.get("comparisons", ""),
            }
        )
    save("summary.csv", recs, check)
    stats = {
        "previous": sum(r["base_pair"] for r in recs),
        "miss": sum(r["miss_at_all_higher"] == "True" for r in recs),
        "matched": sum(r["peak_summaries"] > 0 for r in recs),
        "examples": sum(r["paired_peaks"] > 0 for r in recs),
        "new": [r["name"] for r in recs if r["new_comparison"]],
        "at_risk": [r["name"] for r in recs if r["lower_than_first_pair"]],
    }
    print(STUDY, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    run(not parser.parse_args().write)
