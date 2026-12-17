"""Compare a one-sided bound against every higher concentration, by previous rule."""

import argparse
from collections import defaultdict
from math import inf, isfinite

from archive import VIS
from tables import STUDY, old, rows, save

FIELDS = [
    "key",
    "name",
    "view",
    "source",
    "factor",
    "has_estimate",
    "floor_uM",
    "first_pair_uM",
    "pair",
    "could_change_pair",
    "higher_pairs",
    "direct",
    "particle",
    "high_uM",
    "low_uM",
    "high_plates",
    "low_plates",
    "high_growth",
    "low_growth",
    "both_plates",
    "all_repeated",
    "direct_stable",
    "particle_stable",
    "both_miss",
    "all_miss",
    "all_gene_miss",
    "all_both_plates",
    "all_have_repeat_miss",
    "all_alternative_miss",
    "next_change_uM",
    "next_possible_uM",
]


def index(seq):
    out = {r["key"]: r for r in seq}
    if len(seq) != len(out):
        raise ValueError("duplicate key")
    return out


def confirmed():
    readings = rows("measured.csv")
    study = rows("tables_5_6.csv")
    v = [r.copy() for r in readings]
    for r in study:
        if r["study"] == "SHH4610g":
            q = [
                h
                for h in v
                if h["schedule"] == r["schedule"] and h["measure"] == "steady state"
            ]
            if len(q) != 1 or any(
                float(r[f]) != float(q[0][f])
                for f in ("people", "free_uM", "sd_free", "total_uM", "sd_total")
            ):
                raise ValueError("table and registry disagree")
        else:
            if r["study"] != "SHH3925g" or r["stage"] != "single":
                raise ValueError("source")
            v.append(
                {
                    "key": VIS,
                    "name": "vismodegib",
                    "source": r["source"],
                    "outcome": "table 6",
                    "group_id": r["schedule"],
                    "measure": "peak",
                    **{
                        k: r[k]
                        for k in (
                            "study",
                            "stage",
                            "schedule",
                            "people",
                            "total_uM",
                            "sd_total",
                            "free_uM",
                            "sd_free",
                        )
                    },
                }
            )
    if len(v) != 15 or len({(r["study"], r["stage"], r["group_id"]) for r in v}) != len(
        v
    ):
        raise ValueError("duplicate")
    for r in v:
        if not (
            0 < float(r["free_uM"]) < float(r["total_uM"])
            and 0 < int(r["people"]) <= 63
        ):
            raise ValueError("units")
    return v


def verified():
    now, data = old.inputs()
    audit = index(rows("../what_changes/all.csv"))
    ref = index(rows("../target_check/coverage.csv"))
    active = index(rows("../active_parent/decisions.csv"))
    if now.keys() != audit.keys() or now.keys() != ref.keys():
        raise ValueError("cohort")
    workbook = defaultdict(list)
    for r in rows("../what_changes/intervals.csv.gz"):
        workbook[r["view"], r["key"]].append(r)
    for k, r in now.items():
        u = ref[k]
        if (r["name"], r["result"], r["gap"]) != (u["name"], u["result"], u["gap"]):
            raise ValueError("roster")
        for bound in ("min", "max"):
            new = (
                active[k][bound + "_free"]
                if k in active
                else r["free_peak_" + bound + "_uM"]
            )
            if old.lab.optional(new) != old.lab.optional(u[bound + "_uM"]):
                raise ValueError("revision")
        if r["gap"] == "material":
            continue
        for view in old.VIEWS:
            levels = data[view, k]
            intervals = list(old.select_intervals(levels))
            existing = workbook[view, k]
            if len(levels) != int(audit[k][view + "_levels"]) or len(intervals) != len(
                existing
            ):
                raise ValueError("incomplete list")
            for (h, l, end), item in zip(intervals, existing, strict=True):
                if (h, l, end) != (
                    float(item["high_uM"]),
                    float(item["low_uM"]),
                    float(item["end_exclusive_uM"] or inf),
                ):
                    raise ValueError("different interval")
                for s in ["direct", "particle", "agree"]:
                    if old.verdict(levels[h], levels[l], s) != item[s]:
                        raise ValueError("different outcome")
    return now, data, audit, ref, workbook


def at(intervals, floor):
    if floor is None:
        return None
    if floor < 0 or not isfinite(floor):
        raise ValueError("floor")
    selected = [
        i
        for i, r in enumerate(intervals)
        if float(r["start_inclusive_uM"]) <= floor < float(r["end_exclusive_uM"] or inf)
    ]
    if len(selected) > 1:
        raise ValueError("overlap")
    return selected[0] if selected else None


def miss(x):
    return all(x[k] in old.FAILED for k in ["direct", "particle"])


def enough(x):
    return min(int(x["high_plates"]), int(x["low_plates"])) >= 2


def all_alternatives(levels):
    return all(
        old.verdict(levels[h], levels[l], s) in old.FAILED
        for h in levels
        for l in levels
        if 2 * l <= h
        for s in ["direct", "particle"]
    )


def compare(k, name, view, source, factor, bound, intervals, levels):
    floor = None if bound is None else factor * bound
    valid = floor is not None and floor > 0
    sel = at(intervals, floor)
    a = {
        "key": k,
        "name": name,
        "view": view,
        "source": source,
        "factor": factor,
        "has_estimate": valid,
        "floor_uM": floor,
        "first_pair_uM": intervals[0]["high_uM"] if intervals else None,
        "pair": sel is not None,
    }
    if sel is None:
        a.update(direct=old.NOPAIR, particle=old.NOPAIR)
        return a
    suffix = intervals[sel:]
    head = suffix[0]
    for f in [
        "direct",
        "particle",
        "high_uM",
        "low_uM",
        "high_plates",
        "low_plates",
        "high_growth",
        "low_growth",
    ]:
        a[f] = head[f]
    first = (head["direct"], head["particle"])
    changed = [r for r in suffix if (r["direct"], r["particle"]) != first]
    clears = [r for r in suffix if not miss(r)]
    a.update(
        could_change_pair=len(suffix) > 1,
        higher_pairs=len(suffix) - 1,
        both_plates=enough(head),
        all_repeated=all(
            t[f + "_repeated"] == "True" and t[f + "_repeated_pg"] == "True"
            for t in (head,)
            for f in ("high", "low")
        ),
        direct_stable=all(x["direct"] == first[0] for x in suffix),
        particle_stable=all(x["particle"] == first[1] for x in suffix),
        both_miss=miss(head),
        all_miss=not bool(clears),
        all_gene_miss=all(x["direct"] == x["particle"] == old.FAIL for x in suffix),
        all_both_plates=all(map(enough, suffix)),
        all_have_repeat_miss=all(x["repeated_miss"] == "1" for x in suffix),
        all_alternative_miss=all_alternatives(levels),
        next_change_uM=changed[0]["high_uM"] if changed else None,
        next_possible_uM=clears[0]["high_uM"] if clears else None,
    )
    return a


def baseline(now, data, ref, work):
    records = []
    totals = []
    for src in ["previous", "revised"]:
        for view in old.VIEWS:
            for scale in [1, 0.5]:
                lab = []
                for k, r in now.items():
                    if r["gap"] == "material":
                        continue
                    limit = old.lab.optional(
                        r["free_peak_min_uM"] if src == "previous" else ref[k]["min_uM"]
                    )
                    lab.append(
                        compare(
                            k,
                            r["name"],
                            view,
                            src,
                            scale,
                            limit,
                            work[view, k],
                            data[view, k],
                        )
                    )
                records.extend(lab)
                hits = [r for r in lab if r["pair"]]
                t = {
                    "source": src,
                    "view": view,
                    "factor": scale,
                    "identities": len(lab),
                    "positive": sum(r["has_estimate"] for r in lab),
                    "pair": len(hits),
                }
                for field in [
                    "could_change_pair",
                    "both_plates",
                    "all_repeated",
                    "direct_stable",
                    "particle_stable",
                    "both_miss",
                    "all_miss",
                    "all_gene_miss",
                    "all_both_plates",
                    "all_have_repeat_miss",
                    "all_alternative_miss",
                ]:
                    t[field] = sum(r[field] for r in hits)
                t["could_change_result"] = sum(bool(r["next_change_uM"]) for r in hits)
                t["could_reverse"] = sum(
                    r["both_miss"] and not r["all_miss"] for r in hits
                )
                totals.append(t)
    return records, totals


def replay_groups(now, data, work):
    results = []
    exposures = confirmed()
    if VIS not in now:
        return [], []
    if not any(
        r["key"] == VIS
        and r["route"] == "ORAL"
        and r["match"] == "literal"
        and r["ingredient"] == "VISMODEGIB"
        for r in rows("../extended/products.csv")
    ):
        raise ValueError("route")
    if now[VIS]["gap"] != "uncertain":
        raise ValueError("update decision")
    for p in exposures:
        s = p["study"] + " " + p["stage"] + " " + p["schedule"]
        for view in old.VIEWS:
            v = work[view, VIS]
            for factor in [1, 0.5]:
                a = compare(
                    VIS,
                    p["name"],
                    view,
                    s,
                    factor,
                    float(p["free_uM"]),
                    v,
                    data[view, VIS],
                )
                pair = at(v, a["floor_uM"])
                rec = {
                    **{field: a.get(field) for field in FIELDS},
                    "study": p["study"],
                    "epoch": p["stage"],
                    "arm": p["schedule"],
                    "people": p["people"],
                    "measurement": p["measure"],
                    "url": p["source"],
                }
                for f in [
                    "high_score",
                    "low_score",
                    "high_particle_score",
                    "low_particle_score",
                    "high_direct_pass",
                    "low_direct_pass",
                    "high_particle_pass",
                    "low_particle_pass",
                    "high_repeated",
                    "low_repeated",
                    "high_repeated_pg",
                    "low_repeated_pg",
                    "share_anchor",
                ]:
                    rec[f] = None if pair is None else v[pair][f]
                results.append(rec)
    sums = []
    for period in ["all peaks", "first dose", "later peaks", "steady state"]:
        for view in old.VIEWS:
            for factor in [1, 0.5]:
                a = [
                    x
                    for x in results
                    if x["view"] == view
                    and x["factor"] == factor
                    and (
                        {
                            "all peaks": x["measurement"] == "peak",
                            "first dose": x["epoch"] == "single",
                            "later peaks": x["measurement"] == "peak"
                            and x["epoch"] != "single",
                            "steady state": x["measurement"] == "steady state",
                        }
                    )[period]
                ]
                low = min(x["floor_uM"] for x in a)
                high = max(x["floor_uM"] for x in a)
                v = work[view, VIS]
                inside = [
                    x
                    for x in v
                    if old.overlaps(
                        float(x["high_uM"]),
                        float(x["end_exclusive_uM"] or inf),
                        low,
                        high,
                    )
                ]
                hits = [x for x in a if x["pair"]]
                sums.append(
                    {
                        "period": period,
                        "view": view,
                        "factor": factor,
                        "low": low,
                        "high": high,
                        "total": len(a),
                        "pairs": len(hits),
                        "levels": len({(x["high_uM"], x["low_uM"]) for x in hits}),
                        "both_miss": sum(x["both_miss"] for x in hits),
                        "all_miss": sum(x["all_miss"] for x in hits),
                        "plates": sum(x["both_plates"] for x in hits),
                        "intervals": len(inside),
                        "whole_span_missed": at(v, low) is not None
                        and all(map(miss, inside)),
                    }
                )
    return results, sums


def inventory(now, ref, work):
    res = []
    screens = {r["key"] for r in rows("focus.csv") if r["cmax"] == "True"}
    for k, r in now.items():
        if r["gap"] not in ["blood", "uncertain"]:
            continue
        w = work["profile", k]
        res.append(
            {
                "key": k,
                "name": r["name"],
                "gap": r["gap"],
                "previous": r["reference"],
                "earlier_high": r["free_peak_max_uM"],
                "first_profile": w[0]["high_uM"] if w else None,
                "first_wells": work["wells", k][0]["high_uM"]
                if work["wells", k]
                else None,
                "existing_pair": bool(w),
                "well_pair": bool(work["wells", k]),
                "prior_checks": len(w),
                "exact_free_lead": k in screens,
                "observed": k == VIS,
                "any_possible": bool(w) and not all(map(miss, w)),
                "revised_low": ref[k]["min_uM"],
            }
        )
    return res


def run(check):
    now, data, _audit, ref, work = verified()
    q, t = baseline(now, data, ref, work)
    inv = inventory(now, ref, work)
    v, g = replay_groups(now, data, work)
    save("uncertain.csv", inv, check)
    save("bounds.csv.gz", q, check, FIELDS)
    save("limits.csv", t, check)
    if v:
        save("vismodegib.csv", v, check)
        save("groups.csv", g, check)
    info = {
        "study": STUDY,
        "uncertain": len(inv),
        "pair": sum(x["existing_pair"] for x in inv),
        "recovered": sum(x["observed"] for x in inv),
        "results": t[0],
        "revised": t[4],
        "vismodegib": [x for x in g if x["view"] == "profile" and x["factor"] == 1],
    }
    save("counts.json", info, check)
    print(STUDY, info["uncertain"], info["pair"], info["results"])
    for row in info["vismodegib"]:
        print(
            row["period"],
            row["pairs"],
            row["levels"],
            row["plates"],
            row["whole_span_missed"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
