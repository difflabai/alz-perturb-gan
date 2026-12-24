"""Extract pinned randomized comparisons without reading a plotted or rounded result."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import counts
from registry import HERE, check, load, read_csv, save_csv, summary


def tsv(filename):
    with (HERE / filename).open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def pair(groups, indices):
    choice = list(map(int, indices.split(":")))
    check(
        len(choice) == len(set(choice)) == 2 and min(choice) >= 0,
        "Two different groups required",
    )
    picked = [groups[i] for i in choice]
    check(picked[0]["id"] != picked[1]["id"], "Same group")
    return picked


def by_id(data, groups):
    rows = {v["groupId"]: v for v in data}
    check(len(rows) == len(data), "Repeated group")
    return [rows[g["id"]] for g in groups]


def named(series, kind, required=True):
    items = [x for x in series if x["type"].lower() == kind.lower()]
    if not items and not required:
        return None
    check(len(items) == 1, f"Wrong number of rows matching {kind}")
    return items[0]


def denominators(metric, block, category, groups):
    # A visit-specific count takes precedence over the full analysis population.
    for parent, level in [
        (category, "category"),
        (block, "stratum"),
        (metric, "overall"),
    ]:
        den = [
            x
            for x in parent.get("denoms", [])
            if x["units"].lower() in ("participants", "subjects")
        ]
        if den:
            check(len(den) == 1, "Mixed denominators")
            return [int(v["value"]) for v in by_id(den[0]["counts"], groups)], level
    raise ValueError("Participant denominator missing")


def independent(table, x, n, y, m):
    table.update(counts.risk(int(x), int(n), int(y), int(m)))


def outcome(d, groups, r):
    z = d["outcomeMeasuresModule"]["outcomeMeasures"][int(r["index"])]
    g = pair(z["groups"], groups["outcome"])
    block = z["classes"][int(r["stratum"])]
    category = {
        ("monitor", "range"): "Within TRR",
        ("monitor", "adherent"): "Completely regular",
    }.get((r["comparison"], r["endpoint"]))
    cats = [
        c for c in block["categories"] if category is None or c.get("title") == category
    ]
    check(len(cats) == 1, "Specify a category")
    cat = cats[0]
    cells = by_id(cat["measurements"], g)
    (n, m), loc = denominators(z, block, cat, g)
    x, y = [v["value"] for v in cells]
    row = {
        "treated": x,
        "n_treated": n,
        "control": y,
        "n_control": m,
        "denominator": loc,
        "role": z["type"],
        "statistic": z.get("paramType", ""),
        "dispersion": z.get("dispersionType", ""),
        "treated_spread": cells[0].get("spread", ""),
        "control_spread": cells[1].get("spread", ""),
    }
    for name, rec in zip(("treated", "control"), cells, strict=True):
        for label, raw in (("lo", "lowerLimit"), ("hi", "upperLimit")):
            row[f"{name}_{label}"] = rec.get(raw, "")
    if r["measure"] == "people":
        check(
            z["unitOfMeasure"].strip().lower()
            in ("participants", "subjects", "number of participants"),
            "Do not round percentages or treat events as people",
        )
        independent(row, x, n, y, m)
    else:
        row["arm_subtraction"] = float(x) - float(y)
    if r["analysis"]:
        a = z["analyses"][int(r["analysis"])]
        check(
            set(a.get("groupIds", [])) == {v["id"] for v in g},
            "Contrast group mismatch",
        )
        for k, v in {
            "reported_type": "paramType",
            "reported_value": "paramValue",
            "ci_lower": "ciLowerLimit",
            "ci_upper": "ciUpperLimit",
            "ci_level": "ciPctValue",
            "reported_p": "pValue",
        }.items():
            row[k] = a.get(v, "")
    return row


def safety_data(d, info):
    # Pooled and ancillary endpoints need their own risk sets. Do not attach
    # safety numbers for only one half of a pair or for an entire parent trial.
    if not info["events"]:
        check(
            not info["flow"] and info["id"] in {"twins", "lungvital"},
            "Missing safety mapping",
        )
        return
    module = d["adverseEventsModule"]
    ev = pair(module["eventGroups"], info["events"])
    if info["flow"]:
        f = d["participantFlowModule"]
        groups = pair(f["groups"], info["flow"])
        period = f["periods"][0]

        def totals(step):
            q = named(period["milestones"], step)
            return [int(v["numSubjects"]) for v in by_id(q["achievements"], groups)]

        n, m = totals("STARTED")
        done, other = totals("COMPLETED")
        yield (
            "incomplete",
            "Did not complete first flow period",
            counts.risk(n - done, n, m - other, m),
        )
        adverse = named(period.get("dropWithdraws", []), "Adverse Event", False)
        if adverse:
            x, y = [int(v["numSubjects"]) for v in by_id(adverse["reasons"], groups)]
            yield "left_ae", "Withdrawal coded adverse event", counts.risk(x, n, y, m)
    for prefix, text in [
        ("serious", "Any serious adverse event"),
        ("deaths", "All-cause death in safety record"),
    ]:
        keys = [prefix + s for s in ("NumAffected", "NumAtRisk")]
        if all(k in q for q in ev for k in keys):
            nums = [g[key] for g in ev for key in keys]
            yield prefix, text, counts.risk(*nums)


def adverse_event(d, info, r):
    area = d["adverseEventsModule"]
    g = pair(area["eventGroups"], info["events"])
    entry = area[r["source"] + "Events"][int(r["index"])]
    check(
        entry["term"].lower() == r["label"].lower()
        or (r["endpoint"] == "serious_copd" and entry["term"] == "COPD Exacerbation"),
        "Event term changed",
    )
    vals = by_id(entry["stats"], g)
    # The count of events can exceed the number of people experiencing an event.
    return counts.risk(*(q[k] for q in vals for k in ("numAffected", "numAtRisk")))


def run(cache, tables):
    links = tsv("groups.tsv")
    spec = tsv("extract.tsv")
    fixed = {
        r["nct_id"]: r
        for file in ("registry.csv", "additional.csv")
        for r in read_csv(tables / file)
    }
    check(len({x["id"] for x in links}) == len(links), "Duplicate group mapping")
    check(
        {x["comparison"] for x in spec} == {x["id"] for x in links} - {"vital"},
        "Comparison mapping",
    )
    rows = []
    for info in links:
        name = info["nct_id"]
        trial = load(cache, name)
        stamp = summary(trial)
        check(
            all(str(x) == fixed[name][k] for k, x in stamp.items())
            and stamp["has_results"]
            and stamp["allocation"] == "RANDOMIZED",
            "Trial version",
        )
        res = trial["resultsSection"]
        common = {"nct_id": name, "comparison": info["id"], "area": info["area"]}
        for r in spec:
            if r["comparison"] != info["id"]:
                continue
            try:
                a = (
                    outcome(res, info, r)
                    if r["source"] == "out"
                    else adverse_event(res, info, r)
                )
            except Exception as e:
                raise ValueError(f"Check {info['id']} {r['endpoint']}") from e
            rows.append(
                {
                    **common,
                    "endpoint": r["endpoint"],
                    "label": r["label"],
                    "source": r["source"],
                    "measure": r["measure"],
                    **a,
                }
            )
        for code, text, values in safety_data(res, info):
            rows.append(
                {
                    **common,
                    "endpoint": code,
                    "label": text,
                    "source": "flow" if code in ("left_ae", "incomplete") else "safety",
                    "measure": "people",
                    **values,
                }
            )
    check(
        len({(r["comparison"], r["endpoint"]) for r in rows}) == len(rows),
        "Duplicate results",
    )
    fields = list(dict.fromkeys(k for r in rows for k in r))
    save_csv(tables / "records.csv", [{k: r.get(k, "") for k in fields} for r in rows])
    print(
        len(links),
        "comparisons",
        len({x["nct_id"] for x in links}),
        "trials",
        len(rows),
        "outcomes",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tables", type=Path, default=HERE / "tables")
    a = parser.parse_args()
    run(a.cache, a.tables)
