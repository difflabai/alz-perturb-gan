"""Recover registered LEV-AD contrasts and cross-check the longer trial's clinical scales."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from study import record


def trial(nct, file, folder):
    if folder:
        raw = (folder / file).read_bytes()
    else:
        with urlopen(
            f"https://clinicaltrials.gov/api/v2/studies/{nct}", timeout=30
        ) as res:
            raw = res.read()
    s = json.loads(raw)
    assert s["protocolSection"]["identificationModule"]["nctId"] == nct
    return s["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"]


def outcomes(folder):
    measures = trial("NCT02002819", "pmcreg", folder)
    names = [
        "Changes in Executive Function as Measured by the NIH EXAMINER Computer Battery",
        "Changes in Stroop Interference Naming",
        "Changes in ADAS-cog",
        "Clinical Dementia Rating Sum of Boxes (CDR-SOB)",
        "Changes in Behavior and Level of Disability - ADCS-ADL",
        "Stroop Interference in AD With Epileptiform Activity",
    ]
    estimates = {}
    for name in names:
        item = next(m for m in measures if m["title"] == name)
        a = item["analyses"][0]
        assert (
            a["paramType"] == "Mean Difference (Net)" and float(a["ciPctValue"]) == 95
        )
        estimates[name] = {
            "net": float(a["paramValue"]),
            "ci95": [float(a["ciLowerLimit"]), float(a["ciUpperLimit"])],
            "n": int(item["denoms"][0]["counts"][0]["value"]),
        }
    groups = {}
    for item in trial("NCT03486938", "hope-reg", folder):
        assert item["groups"][0]["title"].lower().startswith("placebo")
        m = item["classes"][0]["categories"][0]["measurements"]
        groups[item["title"]] = {
            "means_placebo_drug": [float(v["value"]) for v in m],
            "sd_placebo_drug": [float(v["spread"]) for v in m],
        }
    return {"lev_ad": estimates, "hope4mci": groups}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    record("registered.json", outcomes(a.folder), a.write)
