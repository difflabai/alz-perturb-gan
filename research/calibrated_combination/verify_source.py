"""Verify the recorded patient counts against a ClinicalTrials.gov v2 study JSON."""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


STUDIES = {
    "NCT00235716": (
        "team",
        ["Placebo", "Memantine (Namenda)", "Vitamin E", "Vitamin E + Memantine"],
    )
}


def verify(path):
    doc = json.loads(path.read_bytes())
    trial_id = doc["protocolSection"]["identificationModule"]["nctId"]
    name, arm_names = STUDIES[trial_id]
    res = doc["resultsSection"]
    flow = res["participantFlowModule"]
    period = flow["periods"][0]
    groups = {g["title"]: g["id"] for g in flow["groups"]}
    milestones = {
        m["type"]: {r["groupId"]: int(r["numSubjects"]) for r in m["achievements"]}
        for m in period["milestones"]
    }
    for arm, title in zip(["neither", "first", "second", "both"], arm_names):
        group = groups[title]
        n = milestones["STARTED"][group]
        measure = next(
            m
            for m in res["outcomeMeasuresModule"]["outcomeMeasures"]
            if m["title"].startswith("Dependence Scale:")
        )
        og = next(
            g["id"]
            for g in measure["groups"]
            if g["title"] == title.replace(" (Namenda)", "")
        )
        assessed = next(
            int(r["value"])
            for r in measure["denoms"][0]["counts"]
            if r["groupId"] == og
        )
        event = next(
            int(r["value"])
            for r in measure["classes"][0]["categories"][0]["measurements"]
            if r["groupId"] == og
        )
        observed = [assessed - event, n - assessed, 0, event]
        with (ROOT / name / f"{arm}.csv").open() as stream:
            locked = {
                (r["first"], r["second"]): int(r["people"])
                for r in csv.DictReader(stream)
            }
        if locked != dict(
            zip([("no", "no"), ("no", "yes"), ("yes", "no"), ("yes", "yes")], observed)
        ):
            raise ValueError(f"{trial_id} count mismatch in {arm}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study_json", type=Path)
    verify(cli.parse_args().study_json)
    print("Verified registry flow and study endpoint counts")
