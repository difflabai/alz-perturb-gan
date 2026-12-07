"""Read the two ClinicalTrials.gov results records using titled trial arms."""

import argparse
import json
from pathlib import Path

from data import ROOT, TRIALS, record


def extract(trial, folder, write):
    nct = TRIALS[trial]
    j = json.loads((folder / f"{nct}.json").read_bytes())
    p = j["protocolSection"]
    if p["identificationModule"]["nctId"] != nct or not j["hasResults"]:
        raise ValueError(f"Wrong trial record for {nct}")
    r = j["resultsSection"]
    ae = r["adverseEventsModule"]
    (outcome,) = r["outcomeMeasuresModule"]["outcomeMeasures"]
    if "CMAI" not in outcome["title"] or outcome["type"] != "PRIMARY":
        raise ValueError("Unexpected primary outcome")
    flow = r["participantFlowModule"]
    arms = {}
    for name, title in [("placebo", "Placebo"), ("drug", "AXS-05")]:
        (group,) = [g for g in ae["eventGroups"] if g["title"] == title]
        safety = group["otherNumAtRisk"]
        counts = {}
        for event in ae["otherEvents"]:
            (stat,) = [s for s in event["stats"] if s["groupId"] == group["id"]]
            if stat["numAtRisk"] != safety or event["term"] in counts:
                raise ValueError("Inconsistent safety table")
            counts[event["term"]] = stat["numAffected"]
        (out_id,) = [g["id"] for g in outcome["groups"] if g["title"] == title]
        (measurement,) = [
            s
            for s in outcome["classes"][0]["categories"][0]["measurements"]
            if s["groupId"] == out_id
        ]
        (eff_n,) = [
            s["value"] for s in outcome["denoms"][0]["counts"] if s["groupId"] == out_id
        ]
        (flow_id,) = [g["id"] for g in flow["groups"] if g["title"] == title]
        (completed,) = [
            int(s["numSubjects"])
            for m in flow["periods"][0]["milestones"]
            if m["type"] == "COMPLETED"
            for s in m["achievements"]
            if s["groupId"] == flow_id
        ]
        arms[name] = {
            "n": safety,
            "completed": completed,
            "serious_any": group["seriousNumAffected"],
            "listed_nonserious_any": group["otherNumAffected"],
            "terms": counts,
            "cmai_n": int(eff_n),
            "cmai_change": float(measurement["value"]),
        }
    compare = {
        g["id"] for g in outcome["groups"] if g["title"] in ("AXS-05", "Placebo")
    }
    (analysis,) = [a for a in outcome["analyses"] if set(a["groupIds"]) == compare]
    record(
        ROOT / "sources" / f"{trial}.json",
        {
            "id": nct,
            "safety_window": ae["timeFrame"],
            "listing_threshold_percent": ae["frequencyThreshold"],
            "acute_cmai_p": analysis["pValue"],
            "arms": arms,
        },
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("registry_folder", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    for t in TRIALS:
        extract(t, a.registry_folder, a.write)
