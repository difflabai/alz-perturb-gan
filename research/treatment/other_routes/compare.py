"""Conservative group checks and exact sensitivity over plate selection boundaries."""

import argparse
import math

from routes import (
    STUDY,
    ceiling,
    convert,
    group,
    index,
    needed,
    number,
    possible,
    prior,
    save,
)

REFERENCE = "Existing free fraction"
RANGE = "Binding sensitivity"
HALF = "Half lower estimate"
TOTAL = "Total concentration only"
ORIGINAL = "Earlier product ceiling"
RAW = "Unreviewed catalogue value"
VIEWS = prior.VIEWS
POSITIVES = prior.POSSIBLE
NO_PAIR = prior.NOPAIR


def row_at(d, limit):
    high = ceiling(d, limit)
    low = ceiling(d, high / 2) if high else None
    a, b = d.get(high), d.get(low)

    def verdict(v):
        return prior.verdict(a, b, v) if b is not None else NO_PAIR

    return {
        "high": high,
        "low": low,
        "high_score": a.score if a else None,
        "low_score": b.score if b else None,
        "high_particle": a.pg_score if a else None,
        "low_particle": b.pg_score if b else None,
        "high_direct": a.direct if a else None,
        "low_direct": b.direct if b else None,
        "high_pg": a.particle if a else None,
        "low_pg": b.particle if b else None,
        "high_growth": a.growth if a else None,
        "low_growth": b.growth if b else None,
        "high_plates": a.plates if a else 0,
        "low_plates": b.plates if b else 0,
        "both_repeated": int(bool(b and min(a.plates, b.plates) >= 2)),
        "all_direct": int(bool(b and a.repeated and b.repeated))
        if a and a.repeated is not None
        else None,
        "all_pg": int(bool(b and a.repeated_pg and b.repeated_pg))
        if a and a.repeated_pg is not None
        else None,
        "direct": verdict("direct"),
        "particle": verdict("particle"),
        "agree": verdict("agree"),
    }


def ranges(d, lo, hi):
    if not 0 <= lo <= hi < math.inf:
        raise ValueError("Invalid range")
    points = sorted(
        {lo, *(x for targets in d.values() for x in targets if lo < x <= hi)}
    )
    for i, limit in enumerate(points):
        views = {v: row_at(t, limit) for v, t in d.items()}
        same = bool(
            all(r["low"] for r in views.values())
            and len({(r["high"], r["low"]) for r in views.values()}) == 1
        )
        for view, r in views.items():
            yield dict(
                view=view,
                lower_uM=limit,
                upper_uM=points[i + 1] if i + 1 < len(points) else hi,
                include_upper=int(i + 1 == len(points)),
                same_pair=int(same),
                **r,
            )


def check_source(rows, r):
    k = r["key"]
    if len({s["mass"] for s in rows}) != 1 or any(
        s["name"] != r["name"] or s["key"] != k for s in rows
    ):
        raise ValueError(k)
    if r["route"] not in {s["route"] for s in rows}:
        raise ValueError("New route requires review")
    if (
        r["matrix"] not in {"Plasma", "Serum"}
        or int(r["n"]) < 2
        or r["statistic"] not in {"mean", "median", "geometric mean", "end mean"}
    ):
        raise ValueError("Missing summary")
    if not all(
        r[v]
        for v in (
            "visit",
            "form",
            "binding",
            "source",
            "other_binding",
            "cohort",
            "note",
        )
    ):
        raise ValueError("Missing source")
    if r["source_id"]:
        src = index(rows, "id")[r["source_id"]]
        if (
            src["route"] != r["route"]
            or src["status"] != "Screened"
            or src["units"] != r["units"]
            or src["matrix"].lower() != r["matrix"].lower()
            or src["participants"]
            and src["participants"] != r["n"]
        ):
            raise ValueError(r["group"])
        if (float(src["peak"]) != float(r["peak"])) != (r["group"] in ("M1", "M2")):
            raise ValueError("Unexpected mismatch")
        return float(src["total_uM"])


def conditions(r, rows):
    g = r["group"]
    raw = check_source(rows, r)
    src = rows[0]
    tot = convert(r["peak"], r["units"], src["mass"])
    lo, hi = float(src["free_min"]), float(src["free_max"])
    extra = float(r["additional_fraction"])
    if not 0 < lo <= hi <= 1 or not 0 <= extra <= 1:
        raise ValueError("Fraction")
    windows = [
        (REFERENCE, lo * tot, hi * tot),
        (RANGE, min(lo, extra) * tot, max(hi, extra) * tot),
        (HALF, lo * tot / 2, lo * tot / 2),
        (TOTAL, tot, tot),
    ]
    if raw and raw != tot:
        windows.append((RAW, raw * lo, raw * hi))
    old = number(src["previous_free_min_uM"])
    if old:
        windows.append((ORIGINAL, old, old))
    kind = {"L1": "Upper bound only", "N1": "End of infusion only"}.get(
        g, "Cancer study" if g.startswith("T") else "Group peak"
    )
    return kind, windows


def compare(sources, groups, data):
    windows = []
    for r in groups:
        k = r["key"]
        if k not in sources:
            continue
        kind, conditions_to_run = conditions(r, sources[k])
        for scenario, lo, hi in conditions_to_run:
            for z in ranges({v: data[v, k] for v in VIEWS}, lo, hi):
                windows.append(
                    dict(
                        key=k,
                        name=r["name"],
                        group=r["group"],
                        kind=kind,
                        scenario=scenario,
                        **z,
                    )
                )
    return windows


def report(sources, windows, data):
    rr = []
    for k, records in sorted(sources.items(), key=lambda kv: kv[1][0]["name"]):
        r = records[0]
        s = [t for t in records if t["status"] == "Screened"]
        tot = max((float(x["total_uM"]) for x in s), default=None)
        base = {
            "key": k,
            "name": r["name"],
            "routes": "|".join(sorted({t["route"] for t in records})),
            "original_routes": r["original_routes"],
            "records": len(records),
            "screened": len(s),
            "maximum_total_lead_uM": tot,
            "old_free_min_uM": r["previous_free_min_uM"],
        }
        for v in VIEWS:
            levels = data[v, k]
            a, b = needed(levels)
            options = possible(levels, tot) if tot else []
            reviewed = [
                w
                for w in windows
                if w["key"] == k
                and w["view"] == v
                and w["scenario"] == REFERENCE
                and w["kind"] in ("Group peak", "Cancer study")
            ]
            old = number(r["previous_free_min_uM"])
            fields = {
                "first": a,
                "pair": b,
                "old_pair": int(bool(b and old and b <= old)),
                "lead_at_total": int(bool(options)),
                "one_at_lower": int(any(t[v + "_lower_one"] == "1" for t in s)),
                "pair_at_lower": int(any(t[v + "_lower_pair"] == "1" for t in s)),
                "pairs_up_to_total": len(options),
                "any_direct_with_growth": int(
                    any(prior.verdict(h, l, "direct") == POSITIVES for h, l in options)
                )
                if options
                else None,
                "any_particle_with_growth": int(
                    any(
                        prior.verdict(h, l, "particle") == POSITIVES for h, l in options
                    )
                )
                if options
                else None,
                "groups": len({x["group"] for x in reviewed}),
                "groups_two": len({x["group"] for x in reviewed if x["low"]}),
                "groups_two_repeated": len(
                    {x["group"] for x in reviewed if x["both_repeated"]}
                ),
                "groups_direct": len(
                    {x["group"] for x in reviewed if x["direct"] == POSITIVES}
                ),
                "groups_particle": len(
                    {x["group"] for x in reviewed if x["particle"] == POSITIVES}
                ),
            }
            base.update({v + "_" + tag: x for tag, x in fields.items()})
        rr.append(base)
    return rr


def observations(data, sources):
    rr = []
    for r in prior.read("other_routes/visits.csv"):
        k = r["key"]
        if k not in sources or sources[k][0]["name"] != r["name"]:
            raise ValueError(k)
        for v in VIEWS:
            a, b = needed(data[v, k])
            for x in sorted(data[v, k].values(), key=lambda t: t.dose):
                rr.append(
                    dict(
                        **r,
                        view=v,
                        first_uM=a,
                        pair_uM=b,
                        level=x.dose,
                        score=x.score,
                        direct=x.direct,
                        particle_score=x.pg_score,
                        particle=x.particle,
                        growth=x.growth,
                        plates=x.plates,
                        all_direct=x.repeated,
                        all_particle=x.repeated_pg,
                    )
                )
    return rr


def run(check):
    groups = prior.read("other_routes/groups.csv")
    index(groups, "group")
    src = group(prior.read("other_routes/screen.csv"))
    data = prior.inputs()[1]
    windows = compare(src, groups, data)
    single = observations(data, src)
    report_rows = report(src, windows, data)
    if STUDY == "alz" and windows:
        raise ValueError("Unexpected new exposure")
    if windows:
        save("pairs.csv", windows, check)
    save("medicines.csv", report_rows, check)
    save("visit_levels.csv", single, check)
    print(STUDY, len(windows), "windows,", len(single), "visit comparisons")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
