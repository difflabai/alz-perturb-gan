"""Store pinned public outcome tables outside the code tree. Never copy individual records."""

import argparse
import json
import time
from pathlib import Path

from outside_search import (
    HERE,
    canonical,
    get,
    rows,
    save,
    stamp,
    write,
)
from responder_screen import ID, OUT, verify

FIELDS = "NCTId,BriefTitle,HasResults,EligibilityModule,DesignModule,ArmsInterventionsModule,OutcomeMeasuresModule,ParticipantFlowModule,AdverseEventsModule,ConditionsModule,StatusModule"
DATA = OUT / "records.csv"
INFO = OUT / "records.json"


def study(root, trial):
    f = root / "outcomes" / (trial + ".json")
    if not f.is_file():
        raise ValueError("Unknown study")
    v = json.loads(f.read_bytes())
    protocol = v["protocolSection"]
    if (
        protocol["identificationModule"]["nctId"] != trial
        or not v.get("hasResults")
        or protocol["designModule"]["designInfo"]["allocation"] != "RANDOMIZED"
    ):
        raise ValueError("Unexpected study")
    return v


def identity():
    return {p.name: stamp(p) for p in [ID, DATA, HERE / "responder_fetch.py"]}


def frozen(root):
    selected, info = verify()
    records = rows(DATA)
    if json.loads(INFO.read_bytes()) != identity() or [x["trial"] for x in records] != [
        x["trial"] for x in selected
    ]:
        raise ValueError("Changed archive")
    for item in records:
        if item["version"] != info["version"]["dataTimestamp"] or item[
            "sha256"
        ] != stamp(root / "outcomes" / (item["trial"] + ".json")):
            raise ValueError("Changed file " + item["trial"])
    return records


def run(folder, check, download):
    if check and download or folder.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Review target directory or mode")
    candidates, meta = verify()
    target = folder / "outcomes"
    if download:
        if get("version", {}) != meta["version"]:
            raise ValueError("New data need a fresh screen")
        target.mkdir(parents=True, exist_ok=True)
    roster = []
    for row in candidates:
        key = row["trial"]
        file = target / (key + ".json")
        if download and not file.exists():
            obj = get("studies/" + key, {"fields": FIELDS})
            file.write_bytes(canonical(obj))
            time.sleep(0.4)
        trial = study(folder, key)
        values = trial["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"]
        roster.append(
            {
                "trial": key,
                "version": meta["version"]["dataTimestamp"],
                "last_update": trial["protocolSection"]["statusModule"][
                    "lastUpdatePostDateStruct"
                ]["date"],
                "count": len(values),
                "sha256": stamp(file),
            }
        )
        if len(roster) % 10 == 0:
            print(len(roster), key, flush=True)
    if download and get("version", {}) != meta["version"]:
        raise ValueError("Changed during download")
    save(DATA, roster, check)
    write(
        INFO, (json.dumps(identity(), sort_keys=True, indent=2) + "\n").encode(), check
    )
    frozen(folder)
    print(len(roster), "pinned", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--download", action="store_true")
    run(**vars(cli.parse_args()))
