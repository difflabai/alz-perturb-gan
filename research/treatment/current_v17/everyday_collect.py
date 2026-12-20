"""Hash the registered trial records and keep downloads outside the repository."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from everyday_screen import N_KEEP, OUT, PRIOR, D, read, save, stamp

sys.path.insert(0, str(PRIOR))
import fetch

FIELDS = fetch.EFFECTS + ",BaselineCharacteristicsModule,EligibilityModule"
LOCKS = {
    "copd": [
        "fe61f6e11be0850b556173de2c2e4ab50e66bf6b",
        "5017735a1cbbc6d8efd2ecc72ada45c83c036dcf051515ebc8d925c6cc2cafcb",
    ],
    "osteo": [
        "7c1c6c8730870d7bc85340bd4c560d0c00f9c987",
        "d3807a5e4be279375780e3028c2bdab9e11d48873b235fe7840aa1ca84103a95",
    ],
    "alz": [
        "ba5a0ccd51e031ff0694cab64cfba63e3137b558",
        "5ea2b22c6dfc354eda1b1190c2fa558a03602a8b4552075b1bd0600eadd069e0",
    ],
}


def study(root, trial):
    path = root / "outcomes" / (trial + ".json")
    x = json.loads(path.read_bytes())
    prot = x["protocolSection"]
    if (
        prot["identificationModule"]["nctId"] != trial
        or not x["hasResults"]
        or not x.get("resultsSection")
    ):
        raise ValueError("Wrong record")
    return x


def gather(root, download, check):
    if root.resolve().is_relative_to(OUT.parents[3]):
        raise ValueError("Use a separate folder")
    if download and check:
        raise ValueError("Verify locally or download")
    verified = json.loads((OUT / "lock.json").read_text())
    for f, h in verified.items():
        if stamp(OUT.parents[2] / f) != h:
            raise ValueError("Picks changed")
    if not LOCKS[D] or stamp(OUT / "lock.json") != LOCKS[D][1]:
        raise ValueError("Unknown ranking receipt")
    t = read(OUT / "protocols.csv")
    if t.trial.nunique() != len(t) or len(t) != N_KEEP[D]:
        raise ValueError("Incomplete register")
    if download:
        fetch.collect(set(t.trial), root, [("outcomes", FIELDS)])
    v = json.loads((root / "version.json").read_text())
    rows = []
    changed = []
    for r in t.itertuples():
        u = study(root, r.trial)
        status = u["protocolSection"]["statusModule"]
        day = status["lastUpdatePostDateStruct"]["date"]
        if day != r.updated:
            changed.append((r.trial, day, r.updated))
        reports = u["resultsSection"]
        rows.append(
            {
                "trial": r.trial,
                "last_update": day,
                "protocol_sha256": r.protocol_sha256,
                "outcomes_sha256": stamp(root / "outcomes" / (r.trial + ".json")),
                "results": len(
                    reports.get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
                ),
                "events": len(
                    reports.get("adverseEventsModule", {}).get("eventGroups", [])
                ),
                "data_timestamp": v["dataTimestamp"],
                "registry_release": v["apiVersion"],
                "registration": LOCKS[D][0],
            }
        )
    if changed:
        raise ValueError(f"Review changed study records {changed}")
    save("reports.csv", pd.DataFrame(rows), check)
    print(D, len(rows), v["dataTimestamp"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    gather(a.cache, a.download, a.check)
