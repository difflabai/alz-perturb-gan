"""Compare critical registered trial fields with the dated extract beside this script."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def extract(study):
    protocol = study["protocolSection"]
    status = protocol["statusModule"]
    trial_id = protocol["identificationModule"]["nctId"]
    record = {
        "trial_id": trial_id,
        "registry_updated": status["lastUpdatePostDateStruct"]["date"],
        "trial_status": status["overallStatus"],
        "registered_enrollment": protocol["designModule"]["enrollmentInfo"],
        "registered_primary_completion": status["primaryCompletionDateStruct"],
        "randomized": protocol["designModule"]["designInfo"]["allocation"]
        == "RANDOMIZED",
        "arms": [
            arm["label"] for arm in protocol["armsInterventionsModule"]["armGroups"]
        ],
        "primary_endpoints": [
            {k: item[k] for k in ("measure", "timeFrame")}
            for item in protocol["outcomesModule"]["primaryOutcomes"]
        ],
        "has_posted_results": study["hasResults"],
    }
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry-file",
        type=Path,
        help="Read a ClinicalTrials.gov v2 response from disk",
    )
    args = parser.parse_args()
    saved = json.loads((ROOT / "registry.json").read_text())
    if args.registry_file:
        study = json.loads(args.registry_file.read_text())
    else:
        url = "https://clinicaltrials.gov/api/v2/studies/" + saved["trial_id"]
        with urlopen(url, timeout=30) as response:
            study = json.load(response)
    if extract(study) != saved:
        raise SystemExit(
            "Registry differs from the archived extract. Review the dated record and any newly posted outcomes."
        )
    print("Registered trial fields match the dated extract.")
