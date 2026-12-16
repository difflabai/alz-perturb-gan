"""Write the per-study accounting, including the complete unknown cases."""

import argparse

from assess import IN, LABEL, NO, ONE, PAIR, TEN, UNK, YES
from catalogue import BASE, emit, read
from design import e


def count(rows, condition):
    return sum(bool(condition(r)) for r in rows)


def main(check):
    study = e.STUDY
    archive = read("substance_checks.csv")
    medicine = read("medicines.csv")
    x = [r for r in medicine if r["pool"] == "exact" and r["listed"] == "1"]
    earlier = e.index(read("../original_screens/medicines.csv"))
    tx = e.index(read("../parent_levels/current.csv"))
    for r in x:
        if r["name"] != tx[r["key"]]["name"]:
            raise ValueError("wrong molecule")
        m = earlier[r["key"]]
        r["new_comparison"] = int(
            r["missing"] == "1"
            and r[PAIR] != UNK
            and m["old_known"] == "0"
            and m["salt_answer"] == "0"
        )
        r["old_gene_decision"] = tx[r["key"]]["result"]
        r["status"] = (
            "check exposure"
            if r[IN] == YES
            else "range unresolved"
            if r[IN] == UNK
            else "no pair flagged in range"
        )
    x.sort(key=lambda r: r["name"].lower())
    emit("lookup.csv", x, check)
    growth = read("growth.csv")
    methods = read("methods.csv")
    results = read("comparisons.csv")
    sources = read("assays.csv.gz")
    links = read("overlap.csv.gz")
    by = e.index(read("materials.csv"), ("sid",))
    for r in x:
        if int(r["substances"]) != 1 or by[r["ids"]]["status"] != "exact":
            raise ValueError("aggregate exposure across substances")

    def summary(pool):
        ranks = [r for r in methods if r["pool"] == pool and r["outcome"] == PAIR]
        dif = [
            r
            for r in read("paired.csv.gz")
            if r["pool"] == pool and r["outcome"] == PAIR
        ]
        if len(ranks) != 33 or len(dif) != 528:
            raise ValueError("comparisons")
        slots = [
            "CellGemma drug",
            "ParticleGAN",
            "ParticleGAN repeat",
            "Measured substitute",
            "Measured substitute repeat",
        ]
        rows = [
            {
                "method": r["model"],
                "warnings": int(r["warnings"]),
                "unknown": int(r["unknown"]),
            }
            for r in ranks
            if r["model"] in slots
        ]
        pg = [r for r in dif if (r["first"], r["second"]) in zip(slots[1:3], slots[3:])]
        if len(pg) != 2:
            raise ValueError("PG comparisons")
        return {
            "ranked": int(ranks[0]["n"]),
            "known": int(ranks[0]["known"]),
            "reported": int(ranks[0]["observed"]),
            "compared": sum(
                int(r["min_difference"]) > 0 or int(r["max_difference"]) < 0
                for r in dif
            ),
            "choices": rows,
            "shared": sum(int(r["shared"]) for r in pg),
        }

    def gstat(fold):
        pairs = [
            r for r in growth if float(r["max_ratio"]) == fold and r["cell"] != UNK
        ]
        if len({(r["key"], r["matched"]) for r in pairs}) != len(pairs):
            raise ValueError("repeated level")
        return {
            "medicines": len({r["key"] for r in pairs}),
            "pairs": len(pairs),
            "different": count(pairs, lambda r: r["cell"] != r["prism"]),
            "within": count(pairs, lambda r: r["within"] == "1"),
            "disagree_within": count(
                pairs, lambda r: r["within"] == "1" and r["cell"] != r["prism"]
            ),
        }

    sub = [r for r in x if r["missing"] == "1"]
    added = [r for r in x if r["absent"] == "1"]
    held = [r for r in x if r[PAIR] == YES]
    content = {
        "study": study,
        "broad": len(sources),
        "overlap": count(sources, lambda r: int(r["current"]) > 0),
        "broad_list": len({r["key"] for r in links if r["key"] in tx}),
        "chosen": len({r["key"] for r in results if r["listed"] == "1"}),
        "all_substances": len(archive),
        "unknown": count(archive, lambda r: r[PAIR] == UNK),
        "warn": count(archive, lambda r: r[PAIR] == YES),
        "retained": count(archive, lambda r: r["archive"] != "missing"),
        "lost_warnings": count(
            archive, lambda r: r["archive"] == "missing" and r[PAIR] == YES
        ),
        "present": len(x) - len(added),
        "matched": len(x),
        "extra": len(added),
        "verified": count(x, lambda r: r["no_verified_copy"] == "0"),
        "assessed": count(x, lambda r: r[PAIR] != UNK),
        "unresolved": count(x, lambda r: r[PAIR] == UNK),
        "added_assessed": count(added, lambda r: r[PAIR] != UNK),
        "both_targets": count(x, lambda r: r[ONE] != UNK and r[TEN] != UNK),
        "gaps": len(sub),
        "gaps_tested": count(sub, lambda r: r[PAIR] != UNK),
        "new": sum(r["new_comparison"] for r in x),
        "missing_added": count(sub, lambda r: r["absent"] == "1"),
        "flags": len(held),
        "missing_flags": count(sub, lambda r: r[PAIR] == YES),
        "extra_flags": count(added, lambda r: r[PAIR] == YES),
        "flag_sensitivity": count(x, lambda r: r["Blank flags allowed"] == YES),
        "within_flags": [r["name"] for r in held if r[IN] == YES],
        "within_unknown": count(held, lambda r: r[IN] == UNK),
        "within_no": count(held, lambda r: r[IN] == NO),
        "ten": summary("exact"),
        "salts": summary("with salts"),
        "nearby": gstat(1.25),
        "wide": gstat(2),
    }
    if (
        {r[LABEL] for r in archive} != {NO}
        or content["warn"] != 130
        or content["lost_warnings"] != 71
    ):
        raise ValueError("catalogue counts")
    e.public(BASE / "summary.json", content, check)
    p = [
        {
            "name": r["name"],
            "recorded": int(r["absent"] == "0"),
            "added": int(r["absent"] == "1"),
            "usable": int(r[PAIR] != UNK),
            "warning": int(r[PAIR] == YES),
            "within": r[IN],
            "unknown": int(r[PAIR] == UNK),
        }
        for r in x
    ]
    emit("chart.csv", p, check)
    print(study, content["new"], content["ten"]["compared"], content["nearby"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    main(not p.parse_args().write)
