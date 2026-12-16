"""Audit archived scores on their historical families, reporting unknowns."""

# isort: off
from evidence import read, save
from selection import ROUND, e, ordered

from models import bounds, holm, permutation
# isort: on


def selections(check):
    ranks, picks = ordered(True)
    fam = e.index(e.rows("growth_transfer/families.csv"))
    groups = {k: fam[k]["family"] for k in ranks}
    train = e.rows("repurpose/universe.csv")
    in_dev = {fam[r["key"]]["family"] for r in train if r["role"] == "fit"}
    old = e.index(r for r in e.rows("repurpose/assays.csv") if r["role"] == "history")
    high = e.index(
        r
        for r in read("summaries.csv.gz")
        if e.number(r["dose"]) == 10 and r["key"] in ranks
    )
    if old.keys() != ranks.keys():
        raise ValueError("Original rank mismatch")
    if any(r["calibration"] != "0" for r in high.values()):
        raise ValueError("Reused calibration")
    comparison = []
    detail = []
    measured = {}
    for k, r in ranks.items():
        h = high.get(k, {})
        seen = h.get("split", "") != ""
        if seen:
            measured[k] = int(h["split"])
        result = ("pass" if measured[k] else "fail") if seen else "unknown"
        detail.append(
            {
                "id": k,
                "name": r["name"],
                "old_family": r["family"],
                "family": groups[k],
                "overlap": groups[k] in in_dev,
                "outcome": result,
                "original": old[k]["target_call"],
                "plates": h.get("n", ""),
                "growth": h.get("growth", ""),
                "in_range": h.get("in_range", ""),
                "average": h.get("average", ""),
                "all_plates": h.get("repeat", ""),
                "pg_split": h.get("pg_split", ""),
                "pg_all": h.get("pg_repeat", ""),
                "other_reference": h.get("second", ""),
                "selected_by": "|".join(m for m, ids in picks.items() if k in ids),
            }
        )
    save("historical.csv", detail, check)
    save(
        ROUND / "outcomes.csv",
        [{"id": x["id"], "outcome": x["outcome"]} for x in detail],
        check,
    )
    verified = e.index(detail, ("id",))
    for m, ks in picks.items():
        group = [verified[k] for k in ks]
        pos = [r for r in group if r["outcome"] == "pass"]
        comparison.append(
            {
                "method": m,
                "n": len(ks),
                "families": len({r["family"] for r in group}),
                "expanded_family_overlap": sum(r["overlap"] for r in group),
                "old": sum(r["original"] == "pass" for r in group),
                "first_and_rest": len(pos),
                "unknown": sum(r["outcome"] == "unknown" for r in group),
                "miss": sum(r["outcome"] == "fail" for r in group),
                "on_every_plate": sum(r["all_plates"] == "1" for r in group),
                "pg_split": sum(r["pg_split"] == "1" for r in group),
                "growth_warnings_on_signals": sum(
                    r["growth"] == "warning" for r in pos
                ),
                "signals_in_range": sum(r["in_range"] == "1" for r in pos),
                "signals": "|".join(r["name"] for r in pos),
            }
        )
    save("methods.csv", comparison, check)
    differences = []
    for ref in e.PG:
        for m, ids in picks.items():
            if ref == m:
                continue
            a, b = set(picks[ref]), set(ids)
            lo, hi = bounds(a, b, measured)
            x = a & measured.keys()
            y = b & measured.keys()
            n, p = permutation(x, y, measured, groups)
            differences.append(
                {
                    "reference": ref,
                    "comparison": m,
                    "shared": len(a & b),
                    "reference_measured": len(x),
                    "comparison_measured": len(y),
                    "informative_families": n,
                    "low": lo,
                    "high": hi,
                    "swap_p_observed": p,
                }
            )
    for v, r in zip(
        holm([x["swap_p_observed"] for x in differences]), differences, strict=True
    ):
        r["holm_observed"] = v
    save("differences.csv", differences, check)
    print(
        e.STUDY,
        len(measured),
        sum(measured.values()),
        len(set(groups.values()) & in_dev),
        [
            (r["first_and_rest"], r["unknown"])
            for r in comparison
            if r["method"] in e.PG
        ],
    )
    return detail, comparison, differences


if __name__ == "__main__":
    selections(e.checkarg())
