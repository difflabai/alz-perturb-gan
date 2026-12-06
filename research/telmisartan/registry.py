"""Export randomized arm counts for serious-event terms, preserving trial and strata."""

import argparse
import csv
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "source": (
        "NCT00153101",
        {
            "ont_active": "Telmisartan (ONTARGET)",
            "ont_control": "Ramipril (ONTARGET)",
            "tra_active": "Telmisartan (TRANSCEND)",
            "tra_control": "Placebo (TRANSCEND)",
        },
    ),
    "external": (
        "NCT00153062",
        {
            "asp_active": "Aspirin + Extended Release Dipyridamole / Telmisartan",
            "asp_control": "Aspirin + Extended Release Dipyridamole / Placebo",
            "clop_active": "Clopidogrel / Telmisartan",
            "clop_control": "Clopidogrel / Placebo",
        },
    ),
}


def extract(study, arms):
    module = study["resultsSection"]["adverseEventsModule"]
    groups = {g["title"]: g["id"] for g in module["eventGroups"]}
    if not set(arms.values()) <= groups.keys():
        raise ValueError("randomized arm names changed")
    rows = []
    for event in module["seriousEvents"]:
        stats = {v["groupId"]: v for v in event["stats"]}
        row = {"term": event["term"], "system": event["organSystem"]}
        for name, title in arms.items():
            group = stats[groups[title]]
            affected, risk = group["numAffected"], group["numAtRisk"]
            if not 0 <= affected <= risk or risk <= 0:
                raise ValueError(f"invalid count for {title} / {event['term']}")
            row[name], row[name + "_n"] = affected, risk
        rows.append(row)
    if len({row["term"] for row in rows}) != len(rows):
        raise ValueError("ambiguous serious-event term")
    return sorted(rows, key=lambda x: x["term"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--records", type=Path, help="read saved API JSON files named by NCT ID"
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for name, (nct, arms) in SOURCES.items():
        if args.records is None:
            with urlopen(
                f"https://clinicaltrials.gov/api/v2/studies/{nct}", timeout=30
            ) as r:
                study = json.load(r)
        else:
            study = json.loads((args.records / nct).read_text())
        if study["protocolSection"]["identificationModule"]["nctId"] != nct:
            raise ValueError("wrong registration")
        records = extract(study, arms)
        with (args.output / (name + ".csv")).open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
