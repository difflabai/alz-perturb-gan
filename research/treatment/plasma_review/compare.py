"""Independently compare actual reference choices and changes between them."""

import argparse
from collections import Counter

from cohort import (
    close,
    enrolled,
    fold,
    lab,
    nominal,
    read,
    save,
    span,
    states,
    tag,
    windows,
)


def match(r, d):
    if (
        d["key"] != r["key"]
        or any(d[x] != r[x] for x in ("name", "inchikey"))
        or r["source_1"] != "matched"
    ):
        raise ValueError("First identity")
    t1, f1 = lab.positive(d["total_1"]), lab.positive(d["free_1"])
    if not all(
        [
            close(t1, r["total_1"]),
            close(f1, r["peak_1"]),
            close(t1 * (100 - float(d["bound_1"])) / 100, f1),
        ]
    ):
        raise ValueError("First magnitude")
    if not r["total_2"]:
        if d["name"] != "amiloride" or d["unit"]:
            raise ValueError("Second missing")
        return
    if d["edrug_id"] != r["id_2"] or d["second_name"] != r["name_2"]:
        raise ValueError("Second identity")
    unit = {
        "MICROMOLAR": 1,
        "NANOMOLAR": 0.001,
        "MILLIMOLAR": 1000,
        "PICOMOLAR": 0.000001,
    }[d["unit"]]
    t2 = lab.positive(d["peak"]) * unit
    f2 = t2 * (100 - float(d["bound_2"])) / 100
    if not all(
        [
            close(t2, r["total_2"]),
            close(f2, r["peak_2"]),
            close(d["bound_2"], r["binding_2"]),
        ]
    ):
        raise ValueError("Second magnitude")
    # Use archived original precision for the lab boundaries after the independent conversion.
    a, b = lab.positive(r["peak_1"]), lab.positive(r["peak_2"])
    total = fold(t1, t2)
    free = fold(a, b)
    return {
        "name": r["name"],
        "key": r["key"],
        "total_fold": total,
        "free_fold": free,
        "free_fraction_fold": fold(a / t1, b / t2),
        "total_flag": int(total >= 20),
        "free_flag": int(free >= 20),
        "total_1_uM": t1,
        "total_2_uM": t2,
        "free_1_uM": a,
        "free_2_uM": b,
    }


def comparison(pair, levels):
    a, b = pair["free_1_uM"], pair["free_2_uM"]
    first, second = nominal(levels, a), nominal(levels, b)
    rows = list(states(levels, min(a, b), max(a, b)))
    res = {
        "pair_1": tag(first),
        "pair_2": tag(second),
        "changed_coverage": int(tag(first) != tag(second)),
        "changed_levels": int(
            any(first[f] != second[f] for f in ("high_uM", "low_uM"))
        ),
        "boundary_count": len(rows),
    }
    for view in windows.VIEWS:
        res.update(
            {
                view + "_1": first[view],
                view + "_2": second[view],
                view + "_between": span(rows, view),
            }
        )
    for i, x in enumerate([first, second], 1):
        for field in ("high_uM", "low_uM", "high_plates", "low_plates"):
            res[field + "_" + str(i)] = x[field]
    return res


def audit():
    cohort, _refs, data = lab.load()
    en = enrolled()
    database = lab.index(read("database.csv"))
    out = []
    for k, r in sorted(en.items(), key=lambda t: t[1]["name"]):
        if not (r["total_1"] and r["total_2"]) and r["name"] != "amiloride":
            continue
        pair = match(r, database[k])
        if not pair:
            continue
        if cohort[k]["reference"] != "first reference" or not close(
            cohort[k]["free_peak_min_uM"], pair["free_1_uM"]
        ):
            raise ValueError("Reference changed")
        p = comparison(pair, data["profile", k])
        w = comparison(pair, data["wells", k])
        if (cohort[k]["result"] != "Too little data") != (p["pair_1"] == "pair"):
            raise ValueError("Check growth or eligibility " + k)
        out.append(
            {
                **pair,
                "current": cohort[k]["result"],
                **p,
                **{"wells_" + k: v for k, v in w.items()},
            }
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    records = audit()
    print(len(records), Counter((r["pair_1"], r["pair_2"]) for r in records))
    save("agreement.csv", records, not a.write)
