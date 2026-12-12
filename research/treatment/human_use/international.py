"""Capture only the dated trial status, without participant or investigator records."""

import argparse
import json
from pathlib import Path

import requests

KEY = "NCT04520412"
URL = "https://clinicaltrials.gov/api/v2/studies/" + KEY


def summary(obj):
    protocol = obj["protocolSection"]
    assert protocol["identificationModule"]["nctId"] == KEY
    s = protocol["statusModule"]
    return {
        "source": URL,
        "verified": s["statusVerifiedDate"],
        "last_post": s["lastUpdatePostDateStruct"]["date"],
        "status": s["overallStatus"],
        "reason": s.get("whyStopped"),
        "results_posted": obj["hasResults"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    path = Path(__file__).with_name("international.json")
    r = requests.get(URL, timeout=(15, 60))
    r.raise_for_status()
    data = summary(r.json())
    if args.write:
        path.write_text(json.dumps(data, indent=2) + "\n")
    elif data != json.loads(path.read_text()):
        raise ValueError("Public status changed since the recorded snapshot")
    print(data)
