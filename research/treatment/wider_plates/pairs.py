"""Test all original pairs and selected blood ranges without skipping a level."""

from evidence import CELL, audit, previous, save
from selection import e


def both(a, b, key):
    return None if a[key] is None or b[key] is None else bool(a[key] and b[key])


def group(a, b):
    v = {a["growth"], b["growth"]}
    return "warning" if "warning" in v else "unknown" if "unknown" in v else "clear"


def pair(k, r, a, b, end=None):
    if not (0 < 2 * b["dose"] <= a["dose"] <= 10 and (end is None or a["dose"] < end)):
        raise ValueError("invalid levels")
    values = {
        field: both(a, b, field)
        for field in (
            "average",
            "pg_average",
            "first",
            "others",
            "split",
            "pg_split",
            "repeat",
            "pg_repeat",
            "adjusted",
            "pg_adjusted",
            "second",
        )
    }
    rates = group(a, b)
    repeated = values["repeat"]
    clear = rates == "clear"
    return {
        "key": k,
        "name": r["name"],
        "group": r["group"],
        "stage": r["stage"],
        "old_role": r["old_role"],
        "high_uM": a["dose"],
        "low_uM": b["dose"],
        "until_uM": end,
        "high_plates": a["n"],
        "low_plates": b["n"],
        "recovered": int(a["added"]) + int(b["added"]),
        **values,
        "growth": rates,
        "two_growth_levels": None
        if not (a["anchor"] and b["anchor"])
        else a["anchor"] != b["anchor"],
        "repeat_and_growth": None if repeated is None else repeated and clear,
        "high_score": a["score"],
        "low_score": b["score"],
        "high_min": a["weakest"],
        "low_min": b["weakest"],
        "high_pass": a["plates_passing"],
        "low_pass": b["plates_passing"],
        "high_second": a["second"],
        "low_second": b["second"],
        "high_growth": a["growth"],
        "low_growth": b["growth"],
        "high_anchor": a["anchor"],
        "low_anchor": b["anchor"],
        "high_panel": a["panel"],
        "low_panel": b["panel"],
        "high_lung": a["lung"],
        "low_lung": b["lung"],
    }


def select(levels, limit):
    if not limit:
        return None, None
    h = max((d for d in levels if d <= limit), default=None)
    l = max((d for d in levels if 2 * d <= h), default=None) if h else None
    return h, l


def windows(k, r, data):
    doses = sorted(data)
    for i, h in enumerate(doses):
        _, l = select(data, h)
        if l:
            stop = doses[i + 1] if i + 1 < len(doses) else None
            yield pair(k, r, data[h], data[l], stop)


def covers(w, peak):
    return (
        peak
        and float(peak) >= w["high_uM"]
        and (w["until_uM"] is None or float(peak) < w["until_uM"])
    )


def review(src, levels, cuts):
    earlier = e.rows("other_exposures/review.csv")
    by_key = e.index(e.rows("other_exposures/sources.csv"))
    if {r["key"] for r in earlier} != by_key.keys():
        raise ValueError("prior list")
    output = []
    for row in earlier:
        k = row["key"]
        r = src[k]
        if row["name"] != r["name"] or r["inchikey"] != by_key[k]["inchikey"]:
            raise ValueError("identity")
        h, l = map(float, (row["higher_uM"], row["lower_uM"]))
        prev = levels[k]
        if not (prev[h]["old"] and prev[l]["old"]):
            raise ValueError("not a prior positive")
        w = pair(k, r, prev[h], prev[l])
        stop = float(row["until_uM"] or "inf")
        fresh = next(
            (u for u in windows(k, r, prev) if u["high_uM"] == h and u["low_uM"] == l),
            None,
        )
        w.update(
            {
                "earlier_end_uM": row["until_uM"],
                "same_pair_possible": fresh is not None,
                "updated_end_uM": fresh["until_uM"] if fresh is not None else "",
                "direct_cut": cuts["direct"],
                "pg_cut": cuts["separate"],
                "old_high": row["higher_score"],
                "old_low": row["lower_score"],
                "earlier_reference": row["separate_reference"],
                "earlier_particle": row["pg_both"],
                "free_estimate": r["peak"],
            }
        )
        if fresh:
            w["until_uM"] = fresh["until_uM"]
        w.update(previous.compare(by_key[k], h, stop))
        if w["growth"] != "clear" or w["exposure"] != row["exposure"]:
            raise ValueError("earlier comparison")
        output.append(w)
    return output


def evaluate(check):
    src, calib, cuts, levels, held, added = audit()
    sources = e.index(e.rows("other_exposures/sources.csv"))
    drugs = []
    limit_pairs = []
    possible = []
    summarized = []
    signals = []
    steps = []
    for k, r in sorted(src.items()):
        chosen = levels[k]
        old = float(r["low"]) if r["low"] else None
        first = e.number(r["peak"]) if r["peak"] else None
        secondary = e.number(r["peak_2"]) if r["peak_1"] and r["peak_2"] else None
        for d, p in sorted(chosen.items()):
            summarized.append(
                {
                    "key": k,
                    "name": r["name"],
                    "group": r["group"],
                    "calibration": k in calib,
                    "in_range": None if first is None else d <= first,
                    **p,
                }
            )
        q = list(windows(k, r, chosen))
        for u in q:
            u["calibration"] = k in calib
            u["main_peak"] = first
            u["at_main"] = bool(covers(u, first)) if first else None
            u["other_peak"] = secondary
            u["at_other"] = bool(covers(u, secondary)) if secondary else None
            possible.append(u)
            if u["average"] or u["repeat"]:
                signals.append(u)
        supp = sources.get(k)
        supplement = (
            previous.total(supp) * float(supp["free_fraction"])
            if supp and supp["kind"] == "estimate"
            else None
        )
        options = [
            ("main", first),
            ("alternative", secondary),
            ("additional", supplement),
        ]
        detail = {}
        for label, limit in options:
            h, l = select(chosen, limit)
            found = [x for x in q if covers(x, limit)]
            if len(found) != int(l is not None) or (
                found and (h, l) != (found[0]["high_uM"], found[0]["low_uM"])
            ):
                raise ValueError("different peak")
            if found:
                u = found[0]
                limit_pairs.append({"basis": label, "used_peak": limit, **u})
            detail.update(
                {
                    label + "_peak": limit,
                    label + "_high": h,
                    label + "_low": l,
                    label + "_average": found[0]["average"] if found else None,
                    label + "_repeat": found[0]["repeat"] if found else None,
                    label + "_growth": found[0]["growth"] if found else None,
                }
            )
        lo, hi = sorted((first, secondary)) if secondary else (None, None)
        if secondary:
            for bound in sorted({lo, hi} | {d for d in chosen if lo < d < hi}):
                h, l = select(chosen, bound)
                near = next((x for x in q if covers(x, bound)), None)
                steps.append(
                    {
                        "key": k,
                        "name": r["name"],
                        "boundary": bound,
                        "high_uM": h,
                        "low_uM": l,
                        "average": near["average"] if near else None,
                        "repeat": near["repeat"] if near else None,
                        "growth": near["growth"] if near else None,
                    }
                )
        drugs.append(
            {
                "key": k,
                "name": r["name"],
                "inchikey": r["inchikey"],
                "group": r["group"],
                "stage": r["stage"],
                "old_role": r["old_role"],
                "calibration": k in calib,
                "original_levels": r["levels"],
                "levels": len(chosen),
                "recovered": added[k],
                "on_hold": held[k],
                "had_pair": old is not None,
                "old_high": r["high"],
                "old_low": r["low"],
                "pair_added": bool(detail["main_low"] and old is None),
                "same_levels": None
                if not detail["main_low"] or old is None
                else (
                    old == detail["main_low"]
                    and e.number(r["high"]) == detail["main_high"]
                ),
                "any_pair": len(q) > 0,
                "has_repeats": any(x["repeat"] is not None for x in q),
                "any_average": any(x["average"] for x in q),
                "any_average_clear": any(
                    x["average"] and x["growth"] == "clear" for x in q
                ),
                "any_repeat": any(x["repeat"] for x in q),
                "any_repeat_clear": any(x["repeat_and_growth"] for x in q),
                "any_repeat_both_views": any(x["repeat"] and x["pg_repeat"] for x in q),
                **detail,
            }
        )
    save("drugs.csv.gz", drugs, check)
    save("summaries.csv.gz", summarized, check)
    save("windows.csv.gz", possible, check)
    save("signals.csv", signals, check, list(possible[0]))
    save("ranges.csv", steps, check)
    save("blood.csv", limit_pairs, check)
    back = review(src, levels, cuts)
    save("earlier.csv", back, check)
    print(
        CELL,
        "earlier",
        len(back),
        sum(r["average"] for r in back),
        sum(bool(r["repeat"]) for r in back),
    )
    for group_name in ("all", "history", "other"):
        g = [r for r in drugs if group_name == "all" or r["group"] == group_name]
        print(
            group_name,
            len(g),
            [
                sum(bool(r[col]) for r in g)
                for col in (
                    "levels",
                    "recovered",
                    "had_pair",
                    "pair_added",
                    "main_low",
                    "main_average",
                    "main_repeat",
                    "any_average",
                    "any_average_clear",
                    "any_repeat",
                    "any_repeat_clear",
                )
            ],
        )
    return drugs, limit_pairs, back, summarized, possible


if __name__ == "__main__":
    evaluate(e.checkarg())
