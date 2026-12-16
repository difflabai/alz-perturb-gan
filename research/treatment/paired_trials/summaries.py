"""Keep all treatment summaries for reviewed endpoints, including unresolved groups."""

import argparse
import json
import math
import re
from pathlib import Path

from screen import SNAPSHOT, emit, load, sha


def num(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def count(obj, code):
    counts = [
        v["value"]
        for denom in obj.get("denoms", [])
        if denom.get("units") == "Participants"
        for v in denom.get("counts", [])
        if v["groupId"] == code
    ]
    if len(counts) > 1:
        raise ValueError("ambiguous n")
    return counts[0] if counts else ""


def measurements(q, ref):
    groups = {u["id"]: u for u in q.get("groups", [])}
    for i, c in enumerate(q.get("classes", []), 1):
        for j, k in enumerate(c.get("categories", []), 1):
            for v in k.get("measurements", []):
                code = v["groupId"]
                yield {
                    **ref,
                    "class_index": i,
                    "category_index": j,
                    "class_title": c.get("title", ""),
                    "category": k.get("title", ""),
                    "group": code,
                    "group_title": groups[code]["title"],
                    "participants": count(q, code),
                    "n_class": count(c, code),
                    "n_category": count(k, code),
                    "estimate": q.get("paramType", ""),
                    "units": q.get("unitOfMeasure", ""),
                    "value": v.get("value", ""),
                    "dispersion": q.get("dispersionType", ""),
                    "spread": v.get("spread", ""),
                    "lower": v.get("lowerLimit", ""),
                    "upper": v.get("upperLimit", ""),
                    "comment": v.get("comment", ""),
                }


def match(pair, values):
    a, b = pair.split("-")
    if a == b:
        raise ValueError("same group")

    def positions(code):
        return {
            (m["class_index"], m["category_index"])
            for m in values
            if m["group"] == code
            and num(m["value"])
            and int(m["n_category"] or m["n_class"] or m["participants"] or 0) > 0
            and "baseline" != m["class_title"].strip().lower()
            and "baseline" != m["category"].strip().lower()
        }

    return bool(positions(a) & positions(b))


fields = [
    "paramType",
    "paramValue",
    "dispersionType",
    "dispersionValue",
    "ciPctValue",
    "ciNumSides",
    "ciLowerLimit",
    "ciUpperLimit",
    "pValue",
    "statisticalMethod",
    "groupDescription",
    "estimateComment",
    "pValueComment",
    "statisticalComment",
    "nonInferiorityType",
    "nonInferiorityComment",
]


def pairids(x):
    return tuple(x[k] for k in ("trial", "key"))


def extract(folder, check):
    if json.loads((folder / "version.json").read_text())["dataTimestamp"] != SNAPSHOT:
        raise ValueError("snapshot changed")
    index = {pairids(x): x for x in load("frozen.csv")}
    decisions = {pairids(x): x for x in load("design.csv")}
    groups = {pairids(x): x for x in load("groups.csv")}
    if set(index) != set(decisions) or set(groups) != {
        k for k, v in decisions.items() if v["design_review"] == "check"
    }:
        raise ValueError("review changed")
    seen = set()
    records = []
    flow = []
    safety = []
    values = []
    profile = []
    analyses = []
    names = []
    pairs = []
    for trial in sorted({k[0] for k in index}):
        files = {
            x: json.loads((folder / x / (trial + ".json")).read_text())
            for x in ("context", "results")
        }
        res = files["results"]["resultsSection"]
        criteria = files["context"]["protocolSection"]["eligibilityModule"].get(
            "eligibilityCriteria", ""
        )
        outcomes = res.get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
        visits = res.get("participantFlowModule", {})
        arms = {u["id"]: u.get("title", "") for u in visits.get("groups", [])}
        ae = res.get("adverseEventsModule", {})
        records.append(
            {
                "trial": trial,
                "context_sha256": sha(files["context"]),
                "results_sha256": sha(files["results"]),
                "outcomes": len(outcomes),
                "periods": len(visits.get("periods", [])),
                "event_groups": len(ae.get("eventGroups", [])),
                "smoking_eligibility": " | ".join(
                    " ".join(line.split()).lstrip("* ")
                    for line in criteria.splitlines()
                    if re.search(r"(?i)\bsmok|\bpack.?year|tobacco", line)
                )[:800],
            }
        )
        for i, p in enumerate(visits.get("periods", []), 1):
            for stage in p.get("milestones", []):
                if stage["type"].replace("_", " ").upper() not in (
                    "STARTED",
                    "COMPLETED",
                    "NOT COMPLETED",
                ):
                    continue
                for v in stage.get("achievements", []):
                    code = v["groupId"]
                    flow.append(
                        {
                            "trial": trial,
                            "period": i,
                            "title": p.get("title", ""),
                            "group": code,
                            "label": arms[code],
                            "stage": stage["type"],
                            "n": v.get("numSubjects", ""),
                            "note": v.get("comment", ""),
                        }
                    )
        for x in ae.get("eventGroups", []):
            safety.append(
                dict(
                    trial=trial,
                    group=x["id"],
                    label=x["title"],
                    window=ae.get("timeFrame", ""),
                    **{
                        k: x.get(k, "")
                        for k in (
                            "deathsNumAffected",
                            "deathsNumAtRisk",
                            "seriousNumAffected",
                            "seriousNumAtRisk",
                            "otherNumAffected",
                            "otherNumAtRisk",
                        )
                    },
                )
            )
        for k in sorted(k for k in groups if k[0] == trial):
            u = decisions[k]
            assignment = groups[k]
            pos = int(u["primary_check"])
            q = outcomes[pos - 1]
            if q["title"] != u["endpoint"] or assignment["name"] != u["name"]:
                raise ValueError("endpoints changed")
            ref = {"trial": trial, "position": pos}
            arm = {g["id"]: g["title"] for g in q["groups"]}
            if len(arm) != len(q["groups"]):
                raise ValueError("ambiguous arm")
            data = list(measurements(q, ref))
            if (trial, pos) not in seen:
                seen.add((trial, pos))
                values.extend(data)
                profile.append(
                    {
                        **ref,
                        "stage": q["type"],
                        "title": q["title"],
                        "time": q.get("timeFrame", ""),
                        "status": q["reportingStatus"],
                        "population": q.get("populationDescription", ""),
                        "description": q.get("description", ""),
                    }
                )
                for g in q["groups"]:
                    names.append(
                        {
                            **ref,
                            "group": g["id"],
                            "title": g["title"],
                            "description": g.get("description", ""),
                            "participants": count(q, g["id"]),
                        }
                    )
                for j, a in enumerate(q.get("analyses", []), 1):
                    analyses.append(
                        {
                            **ref,
                            "analysis": j,
                            "groupIds": "|".join(a.get("groupIds", [])),
                            **{h: a.get(h, "") for h in fields},
                        }
                    )
            valid = []
            for pair in assignment["pairs"].split("|") if assignment["pairs"] else []:
                a, b = pair.split("-")
                if not (a in arm and b in arm):
                    raise ValueError("missing arm")
                if match(pair, data):
                    valid.append(pair)
            pairs.append(
                {
                    **ref,
                    "key": u["key"],
                    "name": u["name"],
                    "model": index[k]["model"],
                    "stage": q["type"],
                    "population": assignment["population"],
                    "endpoint": q["title"],
                    "time": q.get("timeFrame", ""),
                    "numeric": int(bool(valid)),
                    "matched": "|".join(valid),
                    "note": assignment["note"],
                }
            )
    print(
        "matched",
        sum(q["numeric"] for q in pairs),
        "/",
        len(pairs),
        len({q["trial"] for q in pairs if q["numeric"]}),
        len({q["key"] for q in pairs if q["numeric"]}),
    )
    for filename, rows in [
        ("records.csv", records),
        ("flow.csv.gz", flow),
        ("safety.csv.gz", safety),
        ("profile.csv.gz", profile),
        ("values.csv.gz", values),
        ("labels.csv.gz", names),
        ("analyses.csv.gz", analyses),
        ("pairs.csv", pairs),
    ]:
        emit(filename, rows, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    extract(args.folder, not args.write)
