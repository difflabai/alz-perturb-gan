"""Count questions once. Distinguish the first check within a group from a new decision."""

import argparse
from collections import defaultdict
from itertools import combinations

from compare import assess, prev
from screen import ITEM, idx
from thresholds import ROOT, export, group, index, read


def baseline(now, data):
    gaps = {k for k in now if now[k]["result"] == prev.GAP}
    if gaps != set(index(read(ROOT / "what_changes/gaps.csv"))):
        raise ValueError("incomplete set")
    out = defaultdict(set)
    for k, values in prev.sources(now).items():
        if k in gaps:
            for label, identifier, lo, hi, _ in values:
                if assess(data["profile", k], lo, hi) == "pair":
                    out[k].add(label + " " + str(identifier))
    for r in read(ROOT / "active_parent/observed.csv"):
        k = r["key"]
        if k in gaps and r["view"] == "profile":
            if bool(r["low"]) != (
                assess(data["profile", k], float(r["free_low"]), float(r["free_high"]))
                == "pair"
            ):
                raise ValueError("earlier check")
            if r["low"]:
                out[k].add("active parent " + r["code"])
    for r in read(ROOT / "human_observations/summary.csv"):
        if r["key"] in gaps and int(r["paired_peaks"]) > 0:
            out[r["key"]].add("direct measurement")
    return gaps, out


def flags(r, col):
    if r[col] not in {"True", "False"}:
        raise ValueError(col)
    return r[col] == "True"


def findings(now, data, picks):
    gaps, older = baseline(now, data)
    t = index(read("targets.csv"))
    reviewed = group(read("covered.csv.gz"))
    rr = []
    for k in sorted(gaps, key=lambda k: (now[k]["name"], k)):
        all_groups = [r for r in reviewed[k] if r["use"] == "group"]

        def view(v="profile", scenario="range", all_groups=all_groups):
            return [
                r for r in all_groups if r["view"] == v and r["scenario"] == scenario
            ]

        def pairs(rows):
            return [r for r in rows if r["coverage"] == "pair"]

        def fits(rows):
            return sum(flags(r, "first_covered") for r in rows)

        x = view()
        w = pairs(x)
        alt = pairs(view("wells"))
        half = {idx(r, ITEM): r for r in view(scenario="half")}
        if set(half) != {idx(r, ITEM) for r in x} or len(half) != len(x):
            raise ValueError("duplicate observation")
        stress = [
            r
            for r in w
            if int(r["n"]) >= 10
            and flags(r, "both_plates")
            and half[idx(r, ITEM)]["coverage"] == "pair"
            and flags(half[idx(r, ITEM)], "both_plates")
        ]
        previously = bool(older.get(k))
        methods = [m for m in picks if k in picks[m]]
        if k in t and set(methods) != set(filter(None, t[k]["top_tens"].split("|"))):
            raise ValueError("list changed")
        rr.append(
            {
                "key": k,
                "name": now[k]["name"],
                "previous": previously,
                "from_earlier": "|".join(sorted(older.get(k, []))),
                "screened": k in t,
                "selected": bool(reviewed[k]),
                "groups": len(x),
                "studies": len({r["trial"] for r in x}),
                "first": fits(x),
                "first_studies": len(
                    {r["trial"] for r in x if flags(r, "first_covered")}
                ),
                "first_salt": fits(view(scenario="salt"))
                if view(scenario="salt")
                else None,
                "first_half": fits(view(scenario="half")),
                "dependent": sum(r["coverage"] == "depends" for r in x),
                "pairs": len(w),
                "paired_studies": len({r["trial"] for r in w}),
                "new": bool(w) and not previously,
                "large_repeated_half": len(stress),
                "still_miss": sum(
                    flags(r, "both_miss") and flags(half[idx(r, ITEM)], "both_miss")
                    for r in stress
                ),
                "all_groups": bool(w) and len(w) == len(x),
                "repeated": sum(flags(r, "both_plates") for r in w),
                "gene_miss": sum(flags(r, "direct_miss") for r in w),
                "pg_miss": sum(flags(r, "particle_miss") for r in w),
                "both_miss": sum(flags(r, "both_miss") for r in w),
                "any_either": sum(
                    flags(r, "any_gene") or flags(r, "any_pg") for r in x
                ),
                "lower95_groups": len(view(scenario="lower95")),
                "lower95_pair": len(pairs(view(scenario="lower95"))),
                "half": len(pairs(view(scenario="half"))),
                "ceiling": len(pairs(view(scenario="total"))),
                "individual": len(alt),
                "individual_miss": sum(flags(r, "both_miss") for r in alt),
                "top_tens": len(methods),
                "methods": "|".join(methods),
            }
        )
    return rr


def individual(data):
    cuts = prev.lab.cutoffs()
    plates = defaultdict(list)
    for r in read(ROOT / "individual_wells/plates.csv.gz"):
        plates[prev.lab.unit(r)].append(r)
    agg = {prev.lab.unit(r): r for r in read(ROOT / "equal_repeats/levels.csv.gz")}
    keys = {r["key"]: r["name"] for r in read("covered.csv.gz") if r["use"] == "group"}
    rr = []
    for k in sorted(keys):
        for d, x in sorted(data["profile", k].items()):
            a = plates[k, d]
            y = data["wells", k].get(d)
            n = len(a)
            if n != len({r["rna_plate"] for r in a}):
                raise ValueError("plate")
            direct = [float(r["direct"]) > cuts["direct"] for r in a]
            pg = [float(r["separate"]) > cuts["separate"] for r in a]
            both = sum(left and right for left, right in zip(direct, pg))
            v = agg.get((k, d))
            if v and (n, sum(direct), sum(pg)) != tuple(
                int(v[col]) for col in ["n", "positive", "pg_positive"]
            ):
                raise ValueError(
                    (
                        k,
                        d,
                        v["n"],
                        v["positive"],
                        v["pg_positive"],
                        n,
                        sum(direct),
                        sum(pg),
                    )
                )
            rr.append(
                {
                    "key": k,
                    "name": keys[k],
                    "level": d,
                    "score": x.score,
                    "pg_score": x.pg_score,
                    "threshold": cuts["score"],
                    "direct": x.direct,
                    "particle": x.particle,
                    "growth": x.growth,
                    "profile_plates": x.plates,
                    "well_score": y.score if y else None,
                    "well_pg": y.pg_score if y else None,
                    "well_cut": cuts["direct"],
                    "pg_cut": cuts["separate"],
                    "wells_direct": y.direct if y else None,
                    "wells_pg": y.particle if y else None,
                    "well_plates": n,
                    "plate_direct": sum(direct),
                    "plate_pg": sum(pg),
                    "same_plate": both,
                }
            )
    return rr


def changes(results, picks, now):
    gaps = {r["key"] for r in results}
    fresh = {r["key"] for r in results if r["new"] and r["pairs"] == r["both_miss"]}
    if len(fresh) != sum(r["new"] for r in results):
        raise ValueError("review outcomes before computing the all-miss example")
    before = gaps | {k for k, v in now.items() if v["result"] == prev.MIXED}
    names = lambda ks: "|".join(sorted(now[k]["name"] for k in ks))
    rr = []
    for a, b in combinations(picks, 2):
        delta = (picks[a] ^ picks[b]) & before
        differ = delta & fresh
        rr.append(
            {
                "left": a,
                "right": b,
                "unknown": len(delta),
                "shared": names(picks[a] & picks[b] & fresh),
                "studied_differences": names(differ),
                "removed": len(differ),
                "remaining": len(delta - fresh),
                "resolved": bool(differ) and delta == differ,
                "same_new_drugs": picks[a] & fresh == picks[b] & fresh,
            }
        )
    return rr


def run(write=False):
    now, data = prev.inputs()
    picks = prev.lists()
    rr = findings(now, data, picks)
    export("medicines.csv", rr, write)
    export("levels.csv", individual(data), write)
    diff = changes(rr, picks, now)
    export("lists.csv.gz", diff, write)
    print(
        prev.STUDY,
        "incomplete, previous, group pairs, new, differences touched, resolved",
        len(rr),
        sum(r["previous"] for r in rr),
        sum(r["pairs"] > 0 for r in rr),
        sum(r["new"] for r in rr),
        sum(r["removed"] > 0 for r in diff),
        sum(r["resolved"] for r in diff),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
