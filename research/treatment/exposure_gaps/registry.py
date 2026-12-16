"""Replay the published study search and check every selected arm against its record."""

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAMP = {"apiVersion": "2.0.5", "dataTimestamp": "2026-12-15T10:00:05"}


def rows(name):
    with (HERE / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def dump(records):
    buf = io.StringIO()
    t = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    t.writeheader()
    t.writerows(records)
    return buf.getvalue()


def selection():
    review = {}
    for r in rows("reviewed.csv"):
        k = (r["key"], r["registry"], int(r["outcome"]))
        if k in review:
            raise ValueError("Duplicate outcome")
        review[k] = r
    return review


def matches(name, o):
    title = o["title"]
    if not re.search(r"c[ _-]*(?:max|peak)|peak|maximum|highest", title, re.IGNORECASE):
        return 0
    if not re.search(
        r"(?:g[ /.*-]*(?:m[lL]|L)|mol|μM|nM(?!in))", o.get("unitOfMeasure", "")
    ):
        return 0
    text = " ".join(
        [title, o.get("description", ""), o.get("populationDescription", "")]
    )
    return 2 if name in text.lower() else 1


def selected(o, r, adult):
    if not r["class_number"]:
        if not r["reason"] or r["arm_numbers"] or r["route"]:
            raise ValueError("Incomplete exclusion")
        return []
    if not adult or r["reason"]:
        raise ValueError("Review age or exclusion")
    units = o["unitOfMeasure"]
    unit = {
        "pg/ml": "pg/mL",
        "nM": "nM",
        "ng/mL": "ng/mL",
        "ng/ml": "ng/mL",
        "Nanograms per milliliter (ng/mL)": "ng/mL",
    }[units]
    if len(o["denoms"]) != 1:
        raise ValueError("Check group denominators")
    n = {a["groupId"]: a["value"] for a in o["denoms"][0]["counts"]}
    chosen = []
    for i in map(int, r["class_number"].split("|")):
        t = o["classes"][i - 1]
        if t.get("denoms") or len(t["categories"]) != 1:
            raise ValueError("Recheck denominators")
        data = t["categories"][0]["measurements"]
        for j in map(int, r["arm_numbers"].split("|")):
            gid = o["groups"][j - 1]["id"]
            (v,) = [a for a in data if a["groupId"] == gid]
            if int(n[gid]) <= 0 or float(v["value"]) <= 0:
                raise ValueError("Missing measurement")
            chosen.append(
                {
                    "key": r["key"],
                    "name": r["name"],
                    "source_id": f"{r['registry']}.{r['outcome']}.{i}.{gid}",
                    "registry": r["registry"],
                    "outcome": r["outcome"],
                    "class_number": i,
                    "arm_id": gid,
                    "route": r["route"],
                    "summary": o["paramType"].lower(),
                    "participants": n[gid],
                    "peak": v["value"],
                    "units": unit,
                    "url": f"https://clinicaltrials.gov/study/{r['registry']}?tab=results",
                }
            )
    return chosen


def build(cache):
    if json.loads((cache / "version.json").read_text()) != STAMP:
        raise ValueError("New snapshot. Repeat manual review before reuse.")
    decisions = selection()
    measurements = []
    studies = []
    counts = []
    for m in rows("roster.csv"):
        k = m["key"]
        data = (cache / (k + ".json")).read_bytes()
        files = json.loads(data)
        total = number = nselected = 0
        for n, f in sorted(files.items()):
            doc = f["protocolSection"]
            if n != doc["identificationModule"]["nctId"] or not f["hasResults"]:
                raise ValueError("Wrong registry record")
            age = doc["eligibilityModule"].get("minimumAge", "")
            adult = age.endswith(" Years") and int(age.split()[0]) >= 18
            outcomes = (
                f.get("resultsSection", {})
                .get("outcomeMeasuresModule", {})
                .get("outcomeMeasures", [])
            )
            found = []
            mentions = []
            for j, o in enumerate(outcomes, 1):
                level = matches(m["name"], o)
                if level:
                    found.append(str(j))
                if level != 2:
                    continue
                mentions.append(str(j))
                r = decisions.pop((k, n, j))
                if r["name"] != m["name"]:
                    raise ValueError("Drug name")
                chosen = selected(o, r, adult)
                measurements.extend(chosen)
                nselected += len(chosen)
            studies.append(
                {
                    "key": k,
                    "registry": n,
                    "peak_fields": "|".join(found),
                    "reviewed_fields": "|".join(mentions),
                }
            )
            total += len(found)
            number += len(mentions)
        counts.append(
            {
                "key": k,
                "name": m["name"],
                "trials": len(files),
                "peak_fields": total,
                "reviewed": number,
                "measurements": nselected,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    if decisions:
        raise ValueError("Missing study results")
    return {
        "counts.csv": dump(counts),
        "matches.csv": dump(studies),
        "registry.csv": dump(measurements),
    }


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for filename, content in build(args.cache).items():
        path = HERE / filename
        if args.check:
            if content != path.read_text():
                raise ValueError(filename)
        else:
            path.write_text(content)
    print(
        "Reviewed outcomes",
        len(rows("reviewed.csv")),
        "group results",
        len(rows("registry.csv")),
    )


if __name__ == "__main__":
    run()
