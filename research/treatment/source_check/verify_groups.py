"""Link each checked study to its exact parent and replay all binding boundaries."""

import argparse
import math
from collections import Counter, defaultdict

from reach import alarm, entry, first, lab, load, prefixed, replay, save, screen, states


def unique(rows, column):
    d = {r[column]: r for r in rows}
    if len(d) != len(rows) or "" in d:
        raise ValueError("duplicate or empty " + column)
    return d


def local_records():
    review = unique(load("review.csv"), "id")
    leads = {
        r["id"]: r for r in lab.read("parent_levels/leads.csv") if r["id"] in review
    }
    for i, r in leads.items():
        if (
            screen.screening(r) != "read source"
            or any(
                r[f] != review[i][f]
                for f in ("name", "url", "route", "matrix", "units")
            )
            or any(float(r[f]) != float(review[i][f]) for f in ("value", "mass"))
        ):
            raise ValueError(("changed source record", i))
    for r in load("flagged.csv"):
        if r["id"] not in leads or r["key"] != leads[r["id"]]["key"]:
            raise ValueError("check missing " + r["id"])
    return leads


def study_groups():
    leads = local_records()
    groups = []
    rows = load("groups.csv")
    unique(rows, "arm")
    for g in rows:
        if g["id"] not in leads:
            continue
        r = leads[g["id"]]
        if g["name"] != r["name"] or g["route"] != r["route"]:
            raise ValueError("wrong analyte or route")
        groups.append(dict(g, key=r["key"], mass=r["mass"], origin="source review"))
    via = {r["key"]: r for r in leads.values()}
    # Comparison material from earlier audits. A different formulation, source
    # or injection route stays in its own row. Do not duplicate FU1, TT1 or AO1.
    for r in lab.read("plasma_review/literature.csv"):
        if r["key"] not in via or r["action"] != "outlier":
            continue
        parent = via[r["key"]]
        if r["route"] != parent["route"].upper() or r["name"] != parent["name"]:
            raise ValueError("outlier reassignment")
        secondary = r["source_id"] == "AM20"
        groups.append(
            {
                "id": "",
                "name": r["name"],
                "arm": r["source_id"],
                "route": parent["route"],
                "matrix": "serum" if secondary else "see prior review",
                "summary": r["summary"],
                "tier": "sensitivity" if secondary else "group",
                "participants": r["participants"],
                "peak": r["peak"],
                "units": r["units"],
                "context": r["context"],
                "url": r["url"],
                "key": r["key"],
                "mass": parent["mass"],
                "origin": "plasma review",
            }
        )
    for r in lab.read("bounds/clinical.csv"):
        if r["key"] not in via or r["active"] != "True":
            continue
        parent = via[r["key"]]
        if (
            r["inchikey"] != parent["analyte_key"]
            or r["name"] != parent["name"]
            or r["peak_low"] != r["peak_high"]
            or not math.isclose(float(r["parent_MW"]), float(parent["mass"]))
        ):
            raise ValueError("check older study")
        nr = len([x for x in groups if x["origin"] == "injection review"]) + 1
        groups.append(
            {
                "id": "",
                "name": r["name"],
                "arm": "AZ" + str(nr),
                "route": r["route"],
                "matrix": "see prior review",
                "summary": "reported peak",
                "tier": "sensitivity" if "unspecified" in r["context"] else "group",
                "participants": "9" if "9 adults" in r["context"] else "",
                "peak": r["peak_low"],
                "units": r["peak_units"].replace("uM", "μM"),
                "context": r["context"],
                "url": r["peak_source"],
                "key": r["key"],
                "mass": parent["mass"],
                "origin": "injection review",
            }
        )
    unique(groups, "arm")
    if {g["key"] for g in groups} != set(via):
        raise ValueError("missing check")
    return groups


def fractions():
    recorded = screen.fractions(screen.before())
    leads = local_records()
    extra = defaultdict(list)
    for r in lab.read("plasma_review/binding.csv"):
        if r["action"] == "outlier":
            extra[r["key"]].extend(float(r[f]) for f in ["free_low", "free_high"])
    for r in load("binding.csv"):
        if r["id"] in leads:
            hit = leads[r["id"]]
            if hit["name"] != r["name"]:
                raise ValueError("check binding")
            extra[hit["key"]].extend(float(r[f]) for f in ["free_low", "free_high"])
    output = {}
    for r in leads.values():
        k = r["key"]
        start, end = recorded[k]
        lo, hi = min([start] + extra[k]), max([end] + extra[k])
        if not 0 <= lo <= start <= end <= hi <= 1:
            raise ValueError(k)
        output[k] = {
            "prior_free_min": start,
            "prior_free_max": end,
            "fraction_min": lo,
            "fraction_max": hi,
        }
    return output


def micromolar(g):
    units = g["units"]
    peak = lab.positive(g["peak"])
    if units in screen.MOLAR:
        return screen.MOLAR[units] * peak
    return screen.MASS[units] * peak / lab.positive(g["mass"])


def summarize(rows):
    if not rows:
        return "no group peak checked"
    if all(r["all"] for r in rows):
        return "pair across studies"
    if any(r["some"] for r in rows):
        return "depends on study or binding"
    return "no pair in checked studies"


def run(check):
    coverage = entry(load("coverage.csv"))
    frac = fractions()
    levels = lab.load()[2]
    out = []
    detail = []
    for g in study_groups():
        k = g["key"]
        c = coverage[k]
        total = micromolar(g)
        lo = frac[k]["fraction_min"] * total
        hi = frac[k]["fraction_max"] * total
        d = levels["profile", k]
        w = levels["wells", k]
        rep = {v: z for v, z in d.items() if z.plates >= 2}
        both = replay(d, lo, hi)
        wr = replay(w, lo, hi)
        two = first(rep)
        out.append(
            {
                **g,
                "result": c["result"],
                "source_flag": c["source_flag"],
                **frac[k],
                "total_uM": total,
                "free_min_uM": lo,
                "free_max_uM": hi,
                "first_pair_uM": c["first_pair_uM"],
                "first_repeated_pair_uM": two or "",
                "two_plates_at_low": int(bool(two and two <= lo)),
                "two_plates_at_high": int(bool(two and two <= hi)),
                **both,
                **prefixed("total", replay(d, total, total)),
                **prefixed("wells", wr),
                **prefixed("wells_total", replay(w, total, total)),
            }
        )
        for view, series in [("profile", d), ("wells", w)]:
            for basis, low, high in [("free", lo, hi), ("total", total, total)]:
                for s in states(series, low, high):
                    detail.append(
                        {
                            "name": g["name"],
                            "key": k,
                            "arm": g["arm"],
                            "view": view,
                            "basis": basis,
                            **s,
                        }
                    )
    save("checked.csv", out, check)
    save("boundaries.csv.gz", detail, check)
    summary = []
    for k, rows in lab.grouped(out).items():
        c = coverage[k]
        group = [x for x in rows if x["tier"] == "group"]
        flag = bool(c["source_flag"])
        summary.append(
            {
                "name": c["name"],
                "key": k,
                "result": c["result"],
                "flagged": int(flag),
                "old_low_uM": c["low_uM"],
                "first_pair_uM": c["first_pair_uM"],
                "group_summaries": len(group),
                "always_pair": sum(r["all"] for r in group),
                "sometimes_pair": sum(r["some"] - r["all"] for r in group),
                "never_pair": sum(1 - r["some"] for r in group),
                "two_plates_at_low": sum(r["two_plates_at_low"] for r in group),
                "possible_passes": "|".join(r["arm"] for r in group if alarm(r)),
                "wells_possible_passes": "|".join(
                    r["arm"]
                    for r in group
                    if alarm(
                        {"direct": r["wells_direct"], "particle": r["wells_particle"]}
                    )
                ),
                "result_in_groups": summarize(group),
                "sensitivity_only": "|".join(
                    r["arm"] for r in rows if r["tier"] != "group"
                ),
                "including_sensitivity": summarize(rows),
            }
        )
    save("summary.csv", summary, check)
    print("Study summaries", len(out), Counter(r["tier"] for r in out))
    print(
        "Flagged comparisons",
        Counter(r["result_in_groups"] for r in summary if r["flagged"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    run(not cli.parse_args().write)
