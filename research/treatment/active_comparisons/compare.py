"""Compare posted treatment groups without giving them an untreated control."""

import argparse
import itertools
import math
import re
from statistics import NormalDist

from archive import emit, load, read, studies, unique


def flatten(t):
    return " ".join(str(t).split())


def counts(d):
    return {
        v["groupId"]: v["value"]
        for row in d.get("denoms", [])
        if row.get("units", "")
        .casefold()
        .startswith(("participant", "subject", "patient"))
        for v in row.get("counts", [])
        if "value" in v
    }


def values(n, i, x):
    groups = unique(x.get("groups", []), "id")
    for a, c in enumerate(x.get("classes", [])):
        for b, row in enumerate(c.get("categories", [])):
            for z in row.get("measurements", []):
                g = z["groupId"]
                count = ""
                source = ""
                for level, term in [(row, "category"), (c, "class"), (x, "outcome")]:
                    count = counts(level).get(g, "")
                    if count != "":
                        source = term
                        break
                # Older records sometimes put the per-visit sample sizes only in the row label.
                label = c.get("title", "")
                match = re.search(
                    r"\bn\s*=\s*([0-9]+(?:,\s*[0-9]+)+)", label, re.IGNORECASE
                )
                if match and source == "outcome":
                    ns = [q.strip() for q in match.group(1).split(",")]
                    if len(ns) == len(groups) and list(groups) == [
                        q["groupId"] for q in row["measurements"]
                    ]:
                        source = "row label"
                        count = ns[list(groups).index(g)]
                yield {
                    "trial": n,
                    "index": i,
                    "category": f"{a}.{b}",
                    "series": c.get("title", ""),
                    "label": row.get("title", ""),
                    "group": g,
                    "treatment": flatten(groups[g]["title"]),
                    "reported_n": count,
                    "n_source": source,
                    "summary": x.get("paramType", ""),
                    "value": z.get("value", ""),
                    "units": x.get("unitOfMeasure", ""),
                    "spread_type": x.get("dispersionType", ""),
                    "spread": z.get("spread", ""),
                    "lower": z.get("lowerLimit", ""),
                    "upper": z.get("upperLimit", ""),
                }


def safety(n, r):
    a = r["safety"]
    for g in a.get("eventGroups", []):
        yield {
            "trial": n,
            "group": g["id"],
            "treatment": g["title"],
            "window": flatten(a.get("timeFrame", "")),
            "people_with_serious_event": g.get("seriousNumAffected", ""),
            "serious_n": g.get("seriousNumAtRisk", ""),
            "deaths": g.get("deathsNumAffected", ""),
            "deaths_n": g.get("deathsNumAtRisk", ""),
        }


def flows(n, r):
    f = r["flow"]
    groups = unique(f["groups"], "id")
    for i, p in enumerate(f["periods"]):
        for m in p.get("milestones", []):
            for a in m.get("achievements", []):
                g = a["groupId"]
                yield {
                    "trial": n,
                    "period": i,
                    "period_title": p.get("title", ""),
                    "group": g,
                    "treatment": groups[g]["title"],
                    "step": m.get("type", ""),
                    "people": a.get("numSubjects", ""),
                    "units": a.get("numUnits", ""),
                }


def reported(n, i, x):
    for j, a in enumerate(x.get("analyses", [])):
        yield {
            "trial": n,
            "index": i,
            "analysis": j,
            "groups": "|".join(a.get("groupIds", [])),
            "contrast": flatten(a.get("groupDescription", "")),
            "method": a.get("statisticalMethod", ""),
            "measure": a.get("paramType", ""),
            "estimate": a.get("paramValue", ""),
            "confidence": a.get("ciPctValue", ""),
            "lower": a.get("ciLowerLimit", ""),
            "upper": a.get("ciUpperLimit", ""),
            "p": a.get("pValue", ""),
        }


def numeric(s):
    try:
        return math.isfinite(float(s))
    except ValueError:
        return False


def shared(v):
    return [
        key
        for key, rows in itertools.groupby(v, key=lambda a: a["category"])
        if len({r["group"] for r in rows if numeric(r["value"])}) >= 2
    ]


def eligibility(n, r, v, a):
    if r["design"].get("allocation") != "RANDOMIZED":
        return "No randomized assignment"
    if n == "NCT02407704":
        return "Both arms used venlafaxine. Exercise differed."
    if n == "NCT04559347":
        return "Pain when coughing is not a breathing measure."
    if n == "NCT04157088":
        return "Only darolutamide reported in this outcome"
    if n == "NCT01691482":
        if a.get("comparison") != "Sequence" or not (
            v[0]["series"].startswith("First agent, albuterol")
            and v[1]["series"].startswith("First agent, ipratropium")
            and all(numeric(e["value"]) for e in v[:2])
        ):
            raise ValueError(n)
        return ""
    if not shared(v):
        return "No two reported values in the same row"
    return ""


def wilson(x, n):
    if not 0 <= x <= n or n <= 0:
        raise ValueError("Invalid count")
    z = NormalDist().inv_cdf(0.975)
    center = (x + z * z / 2) / (n + z * z)
    h = z * math.sqrt(x * (1 - x / n) + z * z / 4) / (n + z * z)
    return center - h, center + h


def newcombe(x, a, y, b):
    l, h = wilson(x, a)
    j, k = wilson(y, b)
    u = x / a
    v = y / b
    return [
        round(100 * q, 4)
        for q in [
            u - v,
            u - v - math.hypot(u - l, k - v),
            u - v + math.hypot(h - u, v - j),
        ]
    ]


def events(n, r, x, v):
    if n not in {"NCT00563381", "NCT00789997", "NCT01119937", "NCT01362686"}:
        return
    if (
        x["unitOfMeasure"].lower() != "participants"
        or r["design"]["interventionModel"] != "PARALLEL"
    ):
        raise ValueError(n)
    rows = [q for q in v if q["category"] == "0.0"]
    data = []
    for q in rows:
        event = int(q["value"])
        count = int(q["reported_n"])
        if n == "NCT01119937":
            if (
                not q["series"].startswith("0 exacerb")
                or sum(int(t["value"]) for t in v if t["group"] == q["group"]) != count
            ):
                raise ValueError(n)
            event = count - event
        data.append((q["treatment"], event, count))
    labels = {
        "NCT00563381": "Hospitalized for flare",
        "NCT00789997": "Treatment failure",
        "NCT01119937": "At least one moderate or severe flare",
        "NCT01362686": "Classed as not taking assigned treatment",
    }
    for (left, u, m), (right, w, k) in itertools.combinations(data, 2):
        diff, lo, hi = newcombe(u, m, w, k)
        yield {
            "trial": n,
            "measure": labels[n],
            "left": left,
            "people_left": u,
            "n_left": m,
            "right": right,
            "people_right": w,
            "n_right": k,
            "raw_pp": diff,
            "low95_pp": lo,
            "high95_pp": hi,
        }


def run(check):
    subset, drugs = studies()
    archive = load()
    m = unique(read("review.csv"))
    if set(m) - set(subset):
        raise ValueError("Unexpected study")
    out = {
        k: []
        for k in [
            "trials",
            "values",
            "analyses",
            "flow",
            "serious",
            "binary",
            "medicines",
        ]
    }
    bykey = {k: [] for k in drugs}
    for n, s in subset.items():
        r = archive[n]
        x = r["results"][s["index"]]
        a = m.get(n, {})
        target = a.get("people", "Related") != "Related"
        if str(target) != s["prior_target"] and n not in {"NCT00674817", "NCT00254566"}:
            raise ValueError(f"Check {n} eligibility")
        v = list(values(n, s["index"], x))
        stop = eligibility(n, r, v, a)
        if target and (stop or not a.get("limits")):
            raise ValueError(n)
        ids = sorted(s["drugs"])
        trial = {
            "trial": n,
            "medicines": " | ".join(drugs[k]["name"] for k in ids),
            "people": a.get("people", "Other population"),
            "comparison": a.get("comparison", "Inventory only"),
            "treatments": a.get("treatments", ""),
            "question": s["question"],
            "outcome": flatten(x["title"]),
            "follow_up": flatten(x.get("timeFrame", "")),
            "target": int(target),
            "coverage": "Excluded"
            if stop
            else "Reviewed"
            if target
            else "Outside target",
            "exclusion": stop,
            "limits": a.get("limits", ""),
            "smoking_pack_years": a.get("smoking_pack_years", ""),
            "eligibility": a.get("eligibility", ""),
            "conditions": " | ".join(r["conditions"]),
            "model": r["design"].get("interventionModel", ""),
            "age_min": r["age"],
            "sex": r["sex"],
            "index": s["index"],
            "role": x.get("type", ""),
            "population": flatten(x.get("populationDescription", "")),
            "earlier_target": s["prior_target"],
            "keys": "|".join(ids),
            "search": "|".join(sorted({p for k in ids for p in s["drugs"][k]})),
            "url": f"https://clinicaltrials.gov/study/{n}?tab=results",
        }
        out["trials"].append(trial)
        for k in ids:
            if n in drugs[k]["after_ids"]:
                raise ValueError("Counted previously")
            bykey[k].append(trial)
        for i, q in r["results"].items():
            out["values"].extend(values(n, i, q))
            out["analyses"].extend(reported(n, i, q))
        out["flow"].extend(flows(n, r))
        out["serious"].extend(safety(n, r))
        out["binary"].extend(events(n, r, x, v))
    for k, t in drugs.items():
        before = int(t["after"])
        hits = [g for g in bykey[k] if not g["exclusion"]]
        direct = [g for g in hits if g["target"]]
        lone = [g for g in direct if g["comparison"] == "Single"]
        other = [g for g in hits if not g["target"]]
        out["medicines"].append(
            {
                "key": k,
                "name": t["name"],
                "lab": t["lab"],
                "lists": t["lists"],
                "kept_plans": t["kept"],
                "earlier": before,
                "earlier_with_narrow_domains": t["including_domains"],
                "reviewed": len(direct),
                "one_for_one": len(lone),
                "elsewhere": len(other),
                "first_reviewed": int(not before and bool(direct)),
                "first_elsewhere_only": int(not before and not direct and bool(other)),
                "target_ids": "|".join(g["trial"] for g in direct),
                "elsewhere_ids": "|".join(g["trial"] for g in other),
                "excluded_ids": "|".join(
                    g["trial"] for g in bykey[k] if g["exclusion"]
                ),
            }
        )
    for name, rows in out.items():
        if (
            not rows
            and name == "binary"
            and not any(
                k in subset
                for k in ["NCT00563381", "NCT00789997", "NCT01119937", "NCT01362686"]
            )
        ):
            continue
        if not rows:
            raise ValueError(name)
        emit(name + ".csv", rows, check)
    print(
        "studies",
        len(subset),
        "reviewed",
        sum(a["target"] for a in out["trials"]),
        "excluded",
        sum(bool(a["exclusion"]) for a in out["trials"]),
    )
    print(
        {
            k: sum(bool(r[k]) for r in out["medicines"])
            for k in (
                "reviewed",
                "first_reviewed",
                "first_elsewhere_only",
                "elsewhere",
                "one_for_one",
            )
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
