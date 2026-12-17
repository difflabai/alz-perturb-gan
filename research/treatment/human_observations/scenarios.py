"""Study-by-study replay of reported concentration summaries and bounds."""

import argparse
from collections import defaultdict
from math import inf, isfinite

from compare_bounds import FIELDS, at, compare, miss, verified
from tables import old, rows, save

WHY = ("trial", "outcome", "group", "occasion", "n_reading", "kind", "use")
READOUTS = [
    "high_score",
    "low_score",
    "high_particle_score",
    "low_particle_score",
    "high_direct_pass",
    "low_direct_pass",
    "high_particle_pass",
    "low_particle_pass",
]
REFERENCE = ("original", "revised")


def standard(work, view, k, limit):
    val = old.lab.optional(limit)
    ix = at(work[view, k], val)
    return work[view, k][ix] if ix is not None else None


def classify(series, lo, hi):
    middle = [
        r
        for r in series
        if float(r["start_inclusive_uM"]) <= hi
        and float(r["end_exclusive_uM"] or inf) > lo
    ]
    valid = at(series, lo) is not None
    return {
        "pairs_in_span": len(middle),
        "whole_span_fits": valid,
        "whole_span_missed": valid and all(map(miss, middle)),
        "any_direct": any(r["direct"] == old.POSSIBLE for r in middle),
        "any_particle": any(r["particle"] == old.POSSIBLE for r in middle),
        "every_pair_replicated": valid
        and all(
            min(int(r[w + "_plates"]) for w in ("high", "low")) >= 2 for r in middle
        ),
    }


def load_samples():
    q = rows("samples.csv")
    mass = {r["key"]: r for r in rows("mass.csv")}
    for r in q:
        k = r["key"]
        if r["name"] != mass[k]["name"] or r["route"] not in mass[k]["routes"].split(
            "|"
        ):
            raise ValueError("identity")
        value = old.lab.optional(r["level_uM"])
        if value is None:
            if r["use"] not in ["missing", "mixed amounts"]:
                raise ValueError("missing")
        elif value <= 0 or not isfinite(value):
            raise ValueError("level")
        if not 0 < int(r["n_reading"]) <= int(r["denominator"]):
            raise ValueError("sample size")
    return q


def run(check):
    now, data, audit, ref, work = verified()
    output = []
    cross = defaultdict(list)
    for idx, r in enumerate(load_samples(), 1):
        k = r["key"]
        if k not in now:
            continue
        if r["name"] != now[k]["name"] or k not in ref or now[k]["gap"] == "material":
            raise ValueError(k)
        if r["kind"] == "lung fluid total" and old.STUDY != "copd":
            continue
        old_low = now[k]["free_peak_min_uM"]
        new_low = ref[k]["min_uM"]
        for view in old.VIEWS:
            v = work[view, k]
            prior = standard(work, view, k, old_low)
            revised = standard(work, view, k, new_low)
            for factor in (1, 0.5):
                bound = old.lab.optional(r["level_uM"])
                a = compare(k, r["name"], view, idx, factor, bound, v, data[view, k])
                p = at(v, a["floor_uM"])
                h = v[p] if a["pair"] else {}
                out = {f: a.get(f) for f in FIELDS}
                out.update({f: r[f] for f in WHY})
                out.update({f: h.get(f) for f in READOUTS})
                out.update(
                    result=audit[k]["result"],
                    gap=audit[k]["gap"],
                    original_uM=old_low,
                    revised_uM=new_low,
                    top_tens=audit[k]["top_tens"],
                )
                for name, base in zip(REFERENCE, (prior, revised), strict=True):
                    out[name + "_pair"] = bool(base)
                    out[name + "_new_pair"] = base is None and a["pair"]
                    out[name + "_lost_pair"] = (
                        base is not None and not a["pair"] and bound is not None
                    )
                    out[name + "_different_levels"] = (
                        base is not None
                        and a["pair"]
                        and (base["high_uM"], base["low_uM"])
                        != (h["high_uM"], h["low_uM"])
                    )
                output.append(out)
                if bound is None:
                    continue
                for key in [(r["trial"], r["kind"], r["use"])]:
                    cross[k, view, factor, *key].append(out)
                if "peak" in r["kind"] and r["use"] == "study":
                    cross[k, view, factor, "across groups", "peak", "study"].append(out)

    ranges = []
    for (k, view, factor, trial, kind, use), rr in sorted(cross.items()):
        lo = min(r["floor_uM"] for r in rr)
        hi = max(r["floor_uM"] for r in rr)
        pp = [r for r in rr if r["pair"]]
        ranges.append(
            dict(
                key=k,
                name=now[k]["name"],
                result=now[k]["result"],
                gap=now[k]["gap"],
                view=view,
                factor=factor,
                trial=trial,
                kind=kind,
                use=use,
                readings=len(rr),
                low_uM=lo,
                high_uM=hi,
                pair=len(pp),
                pairs=len({(r["high_uM"], r["low_uM"]) for r in pp}),
                formerly_unavailable=sum(r["original_new_pair"] for r in rr),
                no_longer_available=sum(r["original_lost_pair"] for r in rr),
                new_levels=sum(r["original_different_levels"] for r in rr),
                direct_miss=sum(r["direct"] in old.FAILED for r in pp),
                particle_miss=sum(r["particle"] in old.FAILED for r in pp),
                both_miss=sum(r["both_miss"] for r in pp),
                every_higher_misses=sum(r["all_miss"] for r in pp),
                plates=sum(r["both_plates"] for r in pp),
                **classify(work[view, k], lo, hi),
            )
        )
    save("replay.csv.gz", output, check)
    save("ranges.csv", ranges, check)
    print("comparisons", len(output), "ranges", len(ranges))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
