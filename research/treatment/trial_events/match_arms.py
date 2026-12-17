"""Match registry arm labels without downloading any event counts."""

import argparse
import csv
import gzip
import json
import re
import sys
from io import StringIO
from pathlib import Path

from collect_labels import fetch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "paired_trials"))
import screen
from inventory import norm, rows, setup

STAMP = "2026-12-17T10:00:07"
GROUPS = {
    "copd": {
        "COPD": [
            "chronic obstructive pulmonary disease",
            "chronic obstructive pulmonary disorder",
            "copd",
            "chronic obstructive airways disease",
            "chronic obstructive lung disease",
        ],
        "flare-up": [
            "copd exacerbation",
            "copd exacerbations",
            "copd worsening",
            "aecopd",
            "exacerbation of copd",
            "moderate copd exacerbation",
            "mild copd exacerbation",
            "severe copd exacerbation",
            "infective exacerbation of chronic obstructive airways disease",
            "acute exacerbation of chronic obstructive pulmonary disorder",
            "acute exacerbation of chronic obstructive pulmonary disease",
            "chronic obstructive pulmonary disease exacerbation",
        ],
        "emphysema": ["emphysema", "pulmonary emphysema"],
    },
    "osteo": {
        "hip": [
            "hip fracture",
            "femoral neck fracture",
            "fracture of neck of femur",
            "intertrochanteric fracture",
            "fracture of hip",
            "fracture hip",
            "fractured hip",
        ],
        "spine": [
            "spinal fracture",
            "spinal compression fracture",
            "thoracic vertebral fracture",
            "lumbar vertebral fracture",
            "vertebral fracture",
            "vertebral fractures",
            "vertebral compression fracture",
            "vertebral compression fractures",
            "fractured vertebra",
            "compression fracture of spine",
        ],
        "wrist or radius": [
            "wrist fracture",
            "radius fracture",
            "distal radius fracture",
            "colles fracture",
            "fracture of wrist",
            "wrist fractures",
        ],
        "upper arm": ["humerus fracture", "proximal humerus fracture"],
    },
    "alz": {
        "dementia": [
            "dementia",
            "dementia alzheimer s type",
            "alzheimer s disease",
            "alzheimer disease",
            "vascular dementia",
            "dementia with lewy bodies",
            "alzheimer s dementia",
        ],
        "thinking": [
            "cognitive disorder",
            "cognitive disturbance",
            "cognitive impairment",
            "mild cognitive impairment",
            "cognitive slowing",
            "cognitive dysfunction",
            "cognitive dysfunction loss of memory",
        ],
        "memory": [
            "memory impairment",
            "memory loss",
            "memory problems",
            "loss of memory",
            "impaired memory",
            "short term memory loss",
            "decreased memory",
            "difficulty with memory",
            "memory difficulty",
            "memory disturbance",
            "memory issues",
            "failing memory",
            "memory impairment neurology",
        ],
        "amnesia": [
            "amnesia",
            "global amnesia",
            "retrograde amnesia",
            "transient global amnesia",
        ],
    },
}


def dictionary(study):
    return {k: v for v, terms in GROUPS[study].items() for k in terms}


def flat(x):
    return " ".join(x.split())


def write(name, values, check=False, fields=None):
    fieldnames = fields or list(values[0])
    s = StringIO(newline="")
    writer = csv.DictWriter(s, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in values:
        writer.writerow({k: flat(str(v)) for k, v in row.items()})
    b = s.getvalue().encode()
    f = HERE / name
    if check:
        assert f.read_bytes() == b, name
    else:
        f.write_bytes(b)


def pages(cache, check):
    if json.loads((cache / "version.json").read_bytes())["dataTimestamp"] != STAMP:
        raise ValueError("Different snapshot")
    manifest = fetch(cache, 400, True)
    assert sum(m[2] for m in manifest) == 40836
    write(
        "pages.csv",
        [{"sha256": k, "page": p, "studies": n} for k, p, n in manifest],
        check,
    )
    for _, p, _ in manifest:
        for z in json.loads(gzip.decompress((cache / p).read_bytes()))["studies"]:
            yield (
                z["protocolSection"],
                z.get("resultsSection", {}).get("adverseEventsModule", {}),
            )


def hits(match, x):
    return {k: w for k, f, w in match([{"type": "DRUG", "name": x}])}


def select(p, a, match):
    ai = p.get("armsInterventionsModule", {})
    items = ai.get("interventions", [])
    names = {k: w for k, f, w in match(items)}
    if not names:
        return
    n = p["identificationModule"]["nctId"]
    base = {"trial": n, "keys": "|".join(names)}
    groups = a.get("eventGroups", [])
    arms = ai.get("armGroups", [])
    ages = set(p.get("eligibilityModule", {}).get("stdAges", []))
    act = [m for m in arms if m.get("type") in ("EXPERIMENTAL", "ACTIVE_COMPARATOR")]
    con = [m for m in arms if m.get("type") == "PLACEBO_COMPARATOR"]
    if not ages or ages - {"ADULT", "OLDER_ADULT"}:
        return base, "age", None
    if len(arms) != 2 or len(act) != 1 or len(con) != 1:
        return base, "protocol arms", None
    if len(groups) != 2:
        return base, "event groups", None
    if len(items) != 2:
        return base, "intervention count", None
    arm = act[0]
    ctrl = con[0]
    if arm["label"] == ctrl["label"]:
        return base, "identical arms", None
    drugs = [
        i
        for i in items
        if i.get("armGroupLabels") == [arm["label"]] and i["type"] == "DRUG"
    ]
    pl = [
        i
        for i in items
        if i.get("armGroupLabels") == [ctrl["label"]]
        and i["type"] in ("DRUG", "OTHER")
        and "placebo" in norm(i["name"]).split()
    ]
    if len(drugs) != 1 or len(pl) != 1:
        return base, "intervention mapping", None
    drug = drugs[0]
    for i, m in [(drug, arm), (pl[0], ctrl)]:
        it = m.get("interventionNames", [])
        if len(it) != 1 or norm(it[0].partition(":")[2]) != norm(i["name"]):
            return base, "arm mapping", None
    if "placebo" in norm(drug["name"]).split():
        return base, "active placebo", None
    gg = [g for g in groups if "placebo" in norm(g.get("title", "")).split()]
    ag = [g for g in groups if g not in gg]
    if (
        len(ag) != 1
        or len(gg) != 1
        or not ag[0].get("id")
        or not gg[0].get("id")
        or ag[0]["id"] == gg[0]["id"]
    ):
        return base, "event labels", None
    g, h = ag[0], gg[0]
    iname = hits(match, drug["name"])
    title = hits(match, g.get("title", ""))
    if len(iname) != 1 or set(iname) != set(title) or set(names) != set(title):
        return base, "inconsistent identity", None
    key = next(iter(iname))
    if set(hits(match, h["title"])) - {key}:
        return base, "different control", None
    fields = [
        arm["label"],
        ctrl["label"],
        drug["name"],
        pl[0]["name"],
        g["title"],
        h["title"],
    ]
    both = " ".join(fields)
    more = " ".join(x.get("description", "") for x in [g, h, a])
    if "+" in both or re.search(
        r"\b(?:plus|both|or|with|add on|combination|combined|and|then|followed|crossover|switch(?:ed)?|vs|versus|pooled|sequential|extension|placebos)\b",
        norm(both),
    ):
        return base, "complex label", None
    if re.search(
        r"\b(?:crossover|cross over|switched to|switched from|open label extension|switched over|pooled across|crossed over|then received|unblinded extension|continued into|rolled over|then placebo)\b",
        norm(more),
    ):
        return base, "complex window", None
    return (
        base,
        "eligible",
        {
            "trial": n,
            "key": key,
            "active": g["id"],
            "control": h["id"],
            "active_label": g["title"],
            "control_label": h["title"],
            "drug_name": drug["name"],
            "placebo_name": pl[0]["name"],
            "active_arm": arm["label"],
            "placebo_arm": ctrl["label"],
            "drug_match": iname[key],
            "arm_match": title[key],
            "active_type": arm["type"],
            "active_details": drug.get("description", ""),
            "control_details": pl[0].get("description", ""),
            "active_group": g.get("description", ""),
            "control_group": h.get("description", ""),
            "window": a.get("timeFrame", ""),
            "report_info": a.get("description", ""),
        },
    )


def target(d, text):
    return int(bool(re.search(r"\b(?:" + screen.TARGET[d] + r")\b", norm(text))))


def screen_trials(cache, check):
    d, _, _, terms, _ = setup()
    match = screen.matches(terms)
    panel = {r["key"]: r for r in rows(ROOT / "hidden_measures/medicines.csv")}
    assert panel.keys() == terms.keys()
    decisions = (
        {r["trial"]: r for r in rows(HERE / "review.csv")}
        if (HERE / "review.csv").is_file()
        else {}
    )
    audit = []
    cohort = []
    used = set()
    labels = dictionary(d)
    for p, a in pages(cache, check):
        result = select(p, a, match)
        if result is None:
            continue
        pre, reason, data = result
        k = pre["trial"]
        if data:
            if k in decisions:
                assert decisions[k]["key"] == data["key"] and decisions[k]["reason"]
                reason = decisions[k]["reason"]
                used.add(k)
            else:
                for omit in (
                    "active_details",
                    "control_details",
                    "active_group",
                    "control_group",
                    "report_info",
                ):
                    data.pop(omit)
                key = data["key"]
                r = panel[key]
                conditions = " | ".join(
                    p.get("conditionsModule", {}).get("conditions", [])
                )
                info = p["designModule"]
                exposure = {
                    name: " | ".join(
                        e["term"]
                        for e in a.get(name, [])
                        if norm(e.get("term", "")) in labels
                    )
                    for name in ["seriousEvents", "otherEvents"]
                }
                cohort.append(
                    dict(
                        name=r["name"],
                        **data,
                        enrollment=info.get("enrollmentInfo", {}).get("count", ""),
                        enrollment_type=info.get("enrollmentInfo", {}).get("type", ""),
                        title=p["identificationModule"]["briefTitle"],
                        conditions=conditions,
                        target=target(d, conditions),
                        ages="|".join(p["eligibilityModule"]["stdAges"]),
                        masking=info["designInfo"]
                        .get("maskingInfo", {})
                        .get("masking", ""),
                        updated=p["statusModule"]["lastUpdatePostDateStruct"]["date"],
                        threshold=a.get("frequencyThreshold", ""),
                        **exposure,
                        lab=r["lab"],
                        prior_direct=r["after"],
                        follow_up=r["kept"],
                        lists=r["lists"],
                        url=f"https://clinicaltrials.gov/study/{k}?tab=results",
                    )
                )
        audit.append(dict(**pre, reason=reason))
    assert set(decisions) == used
    assert len({x["trial"] for x in cohort}) == len(cohort)
    write("cohort.csv", sorted(cohort, key=lambda x: (x["name"], x["trial"])), check)
    write("audit.csv", sorted(audit, key=lambda x: x["trial"]), check)
    print(
        d,
        len(audit),
        len(cohort),
        len({r["key"] for r in cohort}),
        sum(r["target"] for r in cohort),
        sum(bool(r["seriousEvents"] + r["otherEvents"]) for r in cohort),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    screen_trials(args.directory, args.check)
