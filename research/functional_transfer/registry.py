"""Refresh the named-intervention search in ClinicalTrials.gov API v2."""

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
URL = "https://clinicaltrials.gov/api/v2/studies"
FIELDS = (
    "NCTId,BriefTitle,Condition,InterventionName,OverallStatus,"
    "PrimaryOutcomeMeasure,SecondaryOutcomeMeasure,HasResults"
)


def retrieve(condition, synonyms):
    parameters = {
        "query.cond": condition,
        "query.intr": " OR ".join(synonyms),
        "fields": FIELDS,
        "pageSize": 100,
        "countTotal": "true",
    }
    initial = URL + "?" + urlencode(parameters)
    hits = []
    while True:
        req = Request(
            URL + "?" + urlencode(parameters),
            headers={"User-Agent": "DiffLab-research/1"},
        )
        with urlopen(req, timeout=45) as source:
            page = json.load(source)
        hits.extend(page["studies"])
        if not page.get("nextPageToken"):
            if len(hits) != page["totalCount"]:
                raise ValueError("registry page count changed")
            return initial, hits
        parameters["pageToken"] = page["nextPageToken"]


def search(destination):
    policy = json.loads((ROOT / "registry_queries.json").read_text())
    rows, counts = [], []
    for name, synonyms in policy["interventions"].items():
        query, found = retrieve(policy["condition"], synonyms)
        counts.append(
            dict(
                compound=name,
                returned=len(found),
                posted_results=sum(s.get("hasResults", False) for s in found),
                query=query,
            )
        )
        for study in found:
            protocol = study["protocolSection"]
            identity = protocol["identificationModule"]
            outcomes = protocol.get("outcomesModule", {})
            rows.append(
                dict(
                    compound=name,
                    nct_id=identity["nctId"],
                    title=identity["briefTitle"],
                    status=protocol["statusModule"]["overallStatus"],
                    results_posted=study.get("hasResults", False),
                    conditions=" | ".join(protocol["conditionsModule"]["conditions"]),
                    interventions=" | ".join(
                        i["name"]
                        for i in protocol.get("armsInterventionsModule", {}).get(
                            "interventions", []
                        )
                    ),
                    primary_measures=" | ".join(
                        o["measure"] for o in outcomes.get("primaryOutcomes", [])
                    ),
                )
            )
    destination.mkdir(parents=True, exist_ok=True)
    for name, records, keys in [
        (
            "registry_counts",
            counts,
            ["compound", "returned", "posted_results", "query"],
        ),
        (
            "registry_studies",
            rows,
            [
                "compound",
                "nct_id",
                "title",
                "status",
                "results_posted",
                "conditions",
                "interventions",
                "primary_measures",
            ],
        ),
    ]:
        with (destination / (name + ".csv")).open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows(
                sorted(records, key=lambda r: (r["compound"], r.get("nct_id", "")))
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir", type=Path, help="Destination for the refreshed snapshot"
    )
    search(parser.parse_args().output_dir)
