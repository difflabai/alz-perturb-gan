"""Reconstruct the randomized high-dose benefit, harm and attrition comparisons."""

import json

import pandas as pd
from data import bioc_table, fetch, save
from score import contrast


def international(cache, write):
    registry = json.loads(fetch(cache, "registry"))["resultsSection"]
    measures = []
    for m in registry["outcomeMeasuresModule"]["outcomeMeasures"]:
        assert [g["title"] for g in m["groups"]] == [
            "Donepezil SR 23 mg",
            "Donepezil IR 10 mg",
        ]
        values = m["classes"][0]["categories"][0]["measurements"]
        high, low = (float(r["value"]) for r in values)
        measures.append(
            {
                "outcome": m["title"],
                "estimate_type": m["paramType"],
                "dispersion_type": m["dispersionType"],
                "high_23": high,
                "continue_10": low,
                "high_minus_continue": high - low,
            }
        )
    save(pd.DataFrame(measures), "international_benefit", write)
    flow = registry["participantFlowModule"]["periods"][0]
    counts = {
        r["type"]: [int(c["numSubjects"]) for c in r["achievements"]]
        for r in flow["milestones"]
    }
    (ae,) = (r for r in flow["dropWithdraws"] if r["type"] == "Adverse Event")
    adverse_stop = [int(c["numSubjects"]) for c in ae["reasons"]]
    high, low = counts["STARTED"]
    assert high == 981 and low == 486 and counts["NOT COMPLETED"] == [296, 87]
    rows = []

    def add(name, k, n, l, m, source):
        rows.append(
            {
                "endpoint": name,
                "population": source,
                "high_cases": k,
                "high_n": n,
                "low_cases": l,
                "low_n": m,
                **contrast(k, n, l, m),
            }
        )

    add(
        "all discontinuations",
        counts["NOT COMPLETED"][0],
        high,
        counts["NOT COMPLETED"][1],
        low,
        "randomized",
    )
    add(
        "adverse event discontinuations",
        adverse_stop[0],
        high,
        adverse_stop[1],
        low,
        "registry randomized flow",
    )
    trial = fetch(cache, "pivotal-bioc")
    adverse = bioc_table(trial, "T4") + bioc_table(trial, "T5")
    for term in [
        "Nausea",
        "Vomiting",
        "Anorexia",
        "Diarrhea",
        "Weight decrease",
        "Bradycardia and sinus bradycardia",
        "Patients with ≥1 serious TEAE",
    ]:
        (r,) = (r for r in adverse if r and r[0] == term)
        add(term, int(r[1].split()[0]), 963, int(r[2].split()[0]), 471, "treated")
    save(pd.DataFrame(rows), "international_harm", write)
